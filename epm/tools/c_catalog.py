#!/usr/bin/env python3
# epm/tools/c_catalog.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Generate a module's C signature catalog: <module>/build/c-catalog.json.

The catalog records the C a
module binds -- every `FOREIGN BIND` function and `FOREIGN BIND CONSTANT` its .ev sources name --
resolved by clang against the system headers and the module's own C (native/*.c, native/*.h).

    python3 epm/tools/c_catalog.py <module-dir> [-- <flag> ...]

Every run regenerates the catalog, so it always matches the module's bindings and this schema; a
developer never deletes it by hand. The file is replaced only when its bytes change, because the
catalog is an input to emit: an unchanged catalog keeps its timestamp, and its module is not
re-emitted. `--force` is accepted and ignored, since every run already regenerates.

Everything after the first `--` is extra compile flags, appended to every clang call. The headers
are HEADERS plus the module manifest's declared C headers (foreign.headers, then each
external-dependencies entry's headers and its platform's), each kept only if it compiles alone.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CC = os.environ.get("CC") or "clang"  # an empty CC is unset

HEADERS = [
    "stdint.h", "stddef.h", "stdbool.h", "errno.h", "limits.h", "float.h", "math.h", "stdio.h",
    "stdlib.h", "string.h", "strings.h", "unistd.h", "fcntl.h", "signal.h", "pthread.h",
    "sched.h", "time.h", "sys/types.h", "sys/stat.h", "sys/file.h", "sys/time.h", "sys/wait.h",
    "sys/socket.h", "sys/uio.h", "sys/mman.h", "netinet/in.h", "netinet/tcp.h", "arpa/inet.h",
    "netdb.h", "poll.h", "dirent.h",
]

LOWERING_NAMES = [
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "ssize_t", "intptr_t", "uintptr_t", "ptrdiff_t", "off_t", "pid_t", "mode_t",
    "socklen_t", "time_t", "wchar_t",
]

SCALARS = [
    "char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int",
    "long", "unsigned long", "long long", "unsigned long long", "_Bool", "float", "double",
    "long double",
]
INT128_SCALARS = ["__int128", "unsigned __int128"]

# A generic binding names its type parameters before the `(`: `FOREIGN BIND
# ev_arr_reserve[T](…, LAYOUT OF T)` is the one C function `ev_arr_reserve`
# (native-array-primitive-design §16).
_BIND = re.compile(r"^\s*FOREIGN BIND\s+(?:CONSTANT\s+\S+\s+(\w+)|(\w+)\s*(?:\[[\w\s,]*\]\s*)?\()", re.M)
# `FOREIGN_TYPE BIND (<C spelling>) Name`; the opaque form names no C type.
_TYPE_BIND = re.compile(r"^\s*FOREIGN_TYPE BIND\s*\(([^)]*)\)", re.M)

# The C types UNSAFE.MUTEX and UNSAFE.CONDVAR point at, recorded in every catalog.
FIXED_TYPES = ["pthread_mutex_t", "pthread_cond_t"]

_KEYWORDS = {"const", "volatile", "signed", "unsigned", "char", "short", "int", "long", "float",
             "double", "void", "_Bool", "struct", "union", "enum"}
_TAGS = {"struct", "union", "enum"}
_NOISE_WORDS = re.compile(r"\b(?:restrict|__restrict|_Nullable|_Nonnull|_Null_unspecified|"
                          r"__unsafe_indexable)\b")
_PAREN_NOISE = ("__attribute__", "__counted_by", "__sized_by", "__ended_by")


class Fail(Exception):
    pass


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def warn(msg):
    print(f"c_catalog: warning: {msg}", file=sys.stderr)


def run(args, check=True):
    p = subprocess.run(args, capture_output=True, text=True, errors="replace")
    if check and p.returncode != 0:
        raise Fail(f"c_catalog: `{' '.join(map(str, args))}` failed:\n{p.stderr.strip()}")
    return p


def rel(p):
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).resolve().as_posix()


# ── step 1 ──────────────────────────────────────────────────────────────────────────────


def spelling_key(t):
    """One spelling per C type, whatever the spacing: `FILE*` and `FILE *` are `FILE *`.
    The analyzer keys its lookups the same way (compiler/common/c_catalog.spelling_key)."""
    t = re.sub(r"\s*\*\s*", "*", " ".join(t.split()))
    return re.sub(r"(?<=[^*\s])\*", " *", t, count=1)


def module_sources(root):
    """The module's own `.ev` files: every one under `root`, except under `tests/` or `build/`,
    and except inside a subfolder that holds its own module manifest. A nested module
    (`diagnostics/foreignscalar` inside `diagnostics`) is compiled on its own, with its own
    headers, so its FOREIGN declarations are not this module's: reading them made the parent's
    catalog lay out `struct termios` without `termios.h`, and warn."""
    root = Path(root)
    nested = {}

    def is_module(d):
        if d not in nested:
            nested[d] = _manifest(d) is not None
        return nested[d]

    out = []
    for ev in sorted(root.rglob("*.ev")):
        parts = ev.relative_to(root).parts
        if "tests" in parts or "build" in parts:
            continue
        # every folder between the root and the file: parts[:i] for i < len(parts)
        if any(is_module(root.joinpath(*parts[:i])) for i in range(1, len(parts))):
            continue
        out.append(ev)
    return out


def bound_names(root):
    """(functions, constants, types): the names the module's FOREIGN BINDs bind, and the C
    spellings its FOREIGN_TYPE BINDs name, whitespace collapsed."""
    functions, constants, types = set(), set(), set()
    for ev in module_sources(root):
        text = ev.read_text(encoding="utf-8")
        for const, func in _BIND.findall(text):
            (constants if const else functions).add(const or func)
        types.update(spelling_key(t) for t in _TYPE_BIND.findall(text))
    return functions, constants, types


#: a FOREIGN_TYPE BIND with a body: `FOREIGN_TYPE BIND (struct timeval) TimeVal { int64 tv_sec ... }`
_TYPE_BODY = re.compile(r"^\s*FOREIGN_TYPE BIND\s*\(([^)]*)\)\s*\w+\s*\{([^}]*)\}", re.M)


def bound_type_fields(root):
    """{C spelling: [field names]}: the fields each FOREIGN_TYPE BIND declares, in order. The
    declaration may name only some of the C struct's fields (AddrInfo declares 6 of addrinfo's 8),
    so these are the fields whose OFFSETS the catalog asks C for -- never a layout by themselves."""
    out = {}
    for ev in module_sources(root):
        for spelling, body in _TYPE_BODY.findall(ev.read_text(encoding="utf-8")):
            names = [m.group(1) for line in body.splitlines()
                     if (m := re.match(r"^\s*[\w:<>\[\],]+\s+(\w+)\s*$", line.split("//")[0]))]
            if names:
                out[spelling_key(spelling)] = names
    return out


# ── step 4: canonical types ─────────────────────────────────────────────────────────────


def _strip_paren_noise(t):
    for kw in _PAREN_NOISE:
        while True:
            m = re.search(r"\b" + kw + r"\s*\(", t)
            if not m:
                break
            i, depth = m.end(), 1
            while i < len(t) and depth:
                if t[i] == "(":
                    depth += 1
                elif t[i] == ")":
                    depth -= 1
                i += 1
            t = t[:m.start()] + " " + t[i:]
    return t


def strip_noise(t):
    t = _strip_paren_noise(t)
    t = _NOISE_WORDS.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def canon(t, typedefs, depth=0):
    t = strip_noise(t)
    if "(" in t:
        return t
    star = t.find("*")
    if star >= 0:
        base, ptr = t[:star].strip(), t[star:].replace(" ", "")
    else:
        base, ptr = t, ""
    words = base.split()
    suffix = ""
    for _ in range(20):
        idx = None
        for i, w in enumerate(words):
            if w in _KEYWORDS or (i > 0 and words[i - 1] in _TAGS):
                continue
            if w in typedefs:
                idx = i
                break
        if idx is None:
            break
        others = words[:idx] + words[idx + 1:]
        if depth > 20:
            break
        exp = canon(typedefs[words[idx]], typedefs, depth + 1)
        if "*" in exp or "(" in exp:
            # an expansion with its own pointer part: qualifiers go after it
            words = exp.split()
            suffix = (" " + " ".join(others)) if others else ""
            break
        words = others + exp.split()
    result = " ".join(words) + suffix
    return result + (" " + ptr if ptr else "")


# ── step 3: ASTs ────────────────────────────────────────────────────────────────────────


_CHUNK = 64 * 1024 * 1024
_OBJ_START = b"\n    {\n"
_OBJ_END = b"\n    }"
_KIND = re.compile(rb'^      "kind": "([^"]+)"', re.M)
_NAME = re.compile(rb'^      "name": "([^"]+)"', re.M)


def recorded_libraries(module_name):
    """{library: version} for the external C libraries this module needs, as ./install.sh
    recorded them in build/libraries.mk (epm/tools/lib_versions.py). Not re-probed here."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lib_versions import read_recorded
    out = {}
    for name, f in read_recorded(REPO / "build" / "libraries.mk").items():
        if module_name in f.get("MODULES", "").split(","):
            out[name] = f.get("VERSION", "unknown")
    return out


def top_level_decls(cmd, wanted):
    """Stream clang's -ast-dump=json and decode only the top-level decls we use: every
    TypedefDecl, and each FunctionDecl whose name is in `wanted`. Clang's JSON is 2-space
    indented, so a top-level decl inside the TU's "inner" opens with b"\n    {\n" and closes at
    the first b"\n    }" after it. Returns (decls, returncode, stderr)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err_chunks = []
    t = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()))
    t.start()
    decls = []
    buf = b""
    while True:
        chunk = proc.stdout.read(_CHUNK)
        if not chunk:
            break
        buf += chunk
        pos = 0
        while True:
            start = buf.find(_OBJ_START, pos)
            if start < 0:
                # keep a tail long enough to hold a split start marker
                pos = max(pos, len(buf) - len(_OBJ_START))
                break
            end = buf.find(_OBJ_END, start + 1)
            if end < 0:
                pos = start
                break
            obj = buf[start + 5:end + len(_OBJ_END)]
            pos = end + len(_OBJ_END)
            m = _KIND.search(obj)
            kind = m.group(1) if m else None
            if kind == b"TypedefDecl":
                decls.append(json.loads(obj))
            elif kind == b"FunctionDecl":
                n = _NAME.search(obj)
                if n and n.group(1).decode() in wanted:
                    decls.append(json.loads(obj))
        buf = buf[pos:]
    proc.stdout.close()
    rc = proc.wait()
    t.join()
    return decls, rc, b"".join(err_chunks).decode(errors="replace")


def ast_decls(base, path, wanted):
    return top_level_decls(
        [CC, *base, "-fsyntax-only", "-Xclang", "-ast-dump=json", str(path)], wanted)


def _manifest(mdir):
    """The module's manifest as a dict (the one named for the folder, else the first),
    or None when the folder has none."""
    manifests = []
    for f in sorted(Path(mdir).glob("*.json")):
        if not f.is_file():
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if isinstance(d, dict) and "name" in d:
            manifests.append(d)
    if not manifests:
        return None
    return next((d for d in manifests if d.get("name") == Path(mdir).name), manifests[0])


def declared_headers(mdir):
    """The module manifest's declared C headers, in manifest order, C++ headers skipped."""
    m = _manifest(mdir)
    if m is None:
        return []
    plat = "darwin" if sys.platform == "darwin" else "linux"
    out = []

    def add(hs):
        if isinstance(hs, list):
            out.extend(h for h in hs if isinstance(h, str))

    foreign = m.get("foreign")
    if isinstance(foreign, dict):
        add(foreign.get("headers"))
    deps = m.get("external-dependencies")
    if isinstance(deps, list):
        for e in deps:
            if not isinstance(e, dict):
                continue
            add(e.get("headers"))
            plats = e.get("platforms")
            if isinstance(plats, dict) and isinstance(plats.get(plat), dict):
                add(plats[plat].get("headers"))
    return [h for h in out if not h.endswith((".hpp", ".hh", ".hxx"))]


def _source_includes(mdir):
    """`-I` for each vendored external (`form: "source"`): its `include` is relative to
    the module ROOT (external-dependencies-design §4), and the module compiles that C
    itself, so no prefix, no registry and no epm resolution is involved — the
    directory is simply part of the module."""
    m = _manifest(mdir)
    out = []
    for e in (m.get("external-dependencies") or []) if isinstance(m, dict) else []:
        if isinstance(e, dict) and e.get("form") == "source" and isinstance(e.get("include"), str):
            out += ["-I", str((Path(mdir) / e["include"]).resolve())]
    return out


def _external_includes(mdir):
    """`-I` for each installed external (any form but "source"): its headers live under the
    prefix the registry finds (build-config.json `nativeDeps`: $VAR, pkg-config, brew, then
    the candidates, each verified), the same resolver evbuild uses for a build flag. Without
    it a catalog made outside epm (a harness, a regeneration by hand) could not compile
    `pcre2.h`, and every name the module binds from it stayed unresolved, so unchecked. A
    package the registry does not know, or cannot find here, adds nothing: its headers are
    then reported as not compiling, which is the honest answer."""
    m = _manifest(mdir)
    deps = (m.get("external-dependencies") or []) if isinstance(m, dict) else []
    if not deps:
        return []
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evbuild  # noqa: PLC0415

    cfg = evbuild.load_config()
    plat = "darwin" if sys.platform == "darwin" else "linux"
    out = []
    for e in deps:
        if not isinstance(e, dict):
            continue
        plats = e.get("platforms")
        if isinstance(plats, dict) and isinstance(plats.get(plat), dict):
            e = {**e, **plats[plat]}
        # A header that will not compile without a macro (pcre2.h refuses unless
        # PCRE2_CODE_UNIT_WIDTH is set) declares it in the external's `defines`, and epm
        # passes each one as `-D` to every compile (Externals.compilerFlags). The probe
        # passes the same ones, so it compiles the header the way the build does.
        defines = e.get("defines") or []
        out += [f"-D{d}" for d in defines if isinstance(d, str) and d]
        if e.get("form") == "source" or not isinstance(e.get("package"), str):
            continue
        prefix = evbuild.resolve_native_dep(e["package"], cfg)
        if prefix is not None and (Path(prefix) / "include").is_dir():
            out += ["-I", str(Path(prefix) / "include")]
    return out


def walk_tu(tu, origin, is_h, typedefs, records):
    for node in tu.get("inner", []):
        kind = node.get("kind")
        if kind == "TypedefDecl":
            if node.get("isImplicit"):
                continue
            name = node.get("name")
            if name and name not in typedefs:
                typedefs[name] = node["type"]["qualType"]
        elif kind == "FunctionDecl":
            if node.get("isImplicit") or node.get("storageClass") == "static":
                continue
            name = node.get("name")
            if not name:
                continue
            inner = node.get("inner", [])
            # clang's own desugaring where it gives one: a parameter declared `size_t` is
            # `unsigned long`, whatever sugar a given clang prints for it.
            params = [c["type"].get("desugaredQualType") or c["type"]["qualType"]
                      for c in inner if c.get("kind") == "ParmVarDecl"]
            defines = any(c.get("kind") == "CompoundStmt" for c in inner)
            variadic = bool(node.get("variadic"))
            rec = {"qual": node["type"]["qualType"], "params": params, "variadic": variadic,
                   "origin": origin, "from_h": is_h}
            old = records.get(name)
            if old is None:
                records[name] = rec
                continue
            old["variadic"] = old["variadic"] or variadic
            if (old["origin"] != "system" and old["from_h"] and origin != "system"
                    and not is_h and defines):
                rec["variadic"] = old["variadic"]
                records[name] = rec


# ── main ────────────────────────────────────────────────────────────────────────────────


def compile_with_drops(build, src_path, write_src, names, label):
    """write_src(names) -> (text, {line: name}); build(path) -> CompletedProcess.
    Drops the names owning error lines; at most 10 rounds. Returns (kept names, dropped)."""
    names = list(names)
    dropped = []
    for _ in range(10):
        text, owners = write_src(names)
        src_path.write_text(text, encoding="utf-8")
        p = build()
        if p.returncode == 0:
            return names, dropped
        bad = {}
        pattern = re.escape(src_path.name) + r":(\d+):\d+: (?:fatal )?error: (.*)"
        for m in re.finditer(pattern, p.stderr):
            line = int(m.group(1))
            if line in owners:
                bad.setdefault(owners[line], m.group(2).strip())
        if not bad:
            raise Fail(f"c_catalog: {label} failed to compile:\n{p.stderr.strip()}")
        # A name no header declares is simply unresolved: the count reports it, and it is
        # not news. A name that IS declared but will not compile is, so that one is said.
        for n in sorted(bad):
            if f"undeclared identifier '{n}'" not in bad[n]:
                warn(f"{n}: {bad[n]}")
        dropped += sorted(bad)
        names = [n for n in names if n not in bad]
    raise Fail(f"c_catalog: {label} still fails after 10 rounds")


def errno_accessor(extra, tmp):
    """The platform's errno ACCESSOR, read from clang's own IR for `&errno`.

    `errno` is a macro over a function returning `int *` (`__error` on Darwin,
    `__errno_location` on glibc). Lowering `&errno` names that function, and the
    module's `declare` line is its declaration, written as `functions[*].llvm` is
    (attribute groups dropped). translate calls it and loads an i32 through the
    pointer, so nothing about the platform is spelled outside this catalog
    (translate/REQUEST_structured_errno.md; Brian, 2026-10-20, design §12.4 Q2)."""
    src = tmp / "errno.c"
    out = tmp / "errno.ll"
    src.write_text("#include <errno.h>\nint *__ev_errno_loc(void) { return &errno; }\n",
                   encoding="utf-8")
    run([CC, "-std=gnu11", *extra, "-S", "-emit-llvm", "-O0", "-o", str(out), str(src)])
    ll = out.read_text(encoding="utf-8")
    body = re.search(r"^define [^\n]*@__ev_errno_loc\(.*?^}", ll, re.M | re.S)
    if body is None:
        die("errno: clang emitted no body for the errno probe")
    called = re.findall(r"call [^@\n]*@(\"[^\"]+\"|[\w.$]+)\(", body.group(0))
    if len(called) != 1:
        die(f"errno: expected one accessor call in the probe, found {called!r}")
    fn = called[0].strip('"')
    for line in ll.splitlines():
        m = re.match(r'^declare .*?@("[^"]+"|[\w.$]+)\(', line)
        if m and m.group(1).strip('"') == fn:
            return {"function": fn, "llvm": re.sub(r"\s+#\d+$", "", line)}
    die(f"errno: no declare line for {fn}")


def generate(mdir, module, extra):
    functions_b, constants_b, types_b = bound_names(mdir)
    native = mdir / "native"
    base = ["-x", "c", "-std=gnu11"]
    inc = []
    sources = []
    if native.is_dir():
        inc = ["-I", str(native)]
        sources = sorted(native.glob("*.c")) + sorted(native.glob("*.h"))
    # THE MODULE'S OWN buildFlags.compiler (Networking's `-I${OPENSSL_PREFIX}/include`), expanded by evbuild,
    # the one expander: a header the build compiles against is a header the catalog finds. Without it every
    # OpenSSL binding was `unresolved` (21 in Networking, 2026-11-13).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evbuild  # noqa: PLC0415

    # A flag evbuild cannot expand (a native dependency not found, a denied flag) is
    # the COMPILER's diagnostic to report, located at the manifest — E9043 for a missing
    # dependency. evbuild refuses with SystemExit, which is right for a build; here it
    # would leave no catalog, and evc would stop at E9064 before it could say why. So
    # the catalog is made without those flags, and says so.
    try:
        module_compile = evbuild.module_flags(mdir, evbuild.load_config())["compiler"]
    except SystemExit as refusal:
        first = (str(refusal).strip().splitlines() or ["(no reason given)"])[0]
        warn(f"the module's buildFlags were not expanded ({first}); "
             f"the compiler reports it — names they would reveal stay unresolved")
        module_compile = []
    # The staged lib/ last, after the module's own headers: a module may bind kernel C directly
    # (Json binds EV_bytescan.h, json-codec-design.md §2.1), and lib/ is where the build finds it.
    staged = ["-I", str(REPO / "lib")] if (REPO / "lib").is_dir() else []
    extra = module_compile + _source_includes(mdir) + _external_includes(mdir) + list(extra) + staged  # every clang call
    base = base + inc + extra

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        headers = list(HEADERS)
        probe = tmp / "probe.c"
        for h in declared_headers(mdir):
            if h in headers:
                continue
            probe.write_text(f"#include <{h}>\n", encoding="utf-8")
            r = run([CC, *base, "-fsyntax-only", str(probe)], check=False)
            if r.returncode == 0:
                headers.append(h)
            else:
                # LOUD, not silent: a declared header left out leaves every name it declares unresolved
                first = (r.stderr.strip().splitlines() or ["(no diagnostic)"])[0]
                warn(f"{h}: declared by the manifest but does not compile; every name it declares stays "
                     f"unresolved ({first})")
        includes = "".join(f"#include <{h}>\n" for h in headers)

        # step 3
        typedefs, records = {}, {}
        sysc = tmp / "sys.c"
        sysc.write_text(includes, encoding="utf-8")
        decls, rc, err = ast_decls(base, sysc, functions_b)
        if rc != 0:
            raise Fail(f"c_catalog: the system headers do not parse:\n{err.strip()}")
        walk_tu({"inner": decls}, "system", False, typedefs, records)
        parsed = []
        for src in sources:
            decls, rc, _ = ast_decls(base, src, functions_b)
            if rc != 0:
                # Silent: a source no binding reaches is not the module's problem here, and
                # one a binding does reach leaves that name unresolved, which is counted.
                continue
            parsed.append(src)
            walk_tu({"inner": decls}, rel(src), src.suffix == ".h", typedefs, records)
        native_h = [s for s in parsed if s.suffix == ".h"]
        h_includes = "".join(f'#include "{s.resolve()}"\n' for s in native_h)

        cat_fns = {}
        for name in sorted(functions_b):
            r = records.get(name)
            if r is None:
                continue
            qual = r["qual"]
            # the parameter list opens at the first "(": clang writes "int (int)" but
            # "void *(void *)" -- there is no space before it when the return is a pointer
            lp = qual.find("(")
            head = qual[:lp].rstrip() if lp >= 0 else qual
            sep = "" if head.endswith("*") else " "
            spelled = f"{head}{sep}{name}{qual[lp:]}" if lp >= 0 else qual
            cat_fns[name] = {
                "returns": canon(head, typedefs),
                "params": [canon(x, typedefs) for x in r["params"]],
                "spelled": spelled,
                "variadic": r["variadic"],
                "link": None,
                "llvm": None,
                "origin": r["origin"],
                "shadowed_by_macro": False,
            }

        # step 5
        tuc = tmp / "tu.c"
        tuc.write_text(includes + h_includes, encoding="utf-8")
        p = run([CC, *base, "-E", "-dM", str(tuc)])
        macros = set(re.findall(r"^#define (\w+)\(", p.stdout, re.M))
        for name, f in cat_fns.items():
            f["shadowed_by_macro"] = name in macros

        # The return types, desugared by clang itself. A function's printed type keeps the
        # compiler's sugar (clang 22 prints size_t as `__size_t`, which no header declares),
        # so each return is read back from `__typeof__` of a call: the typedef's
        # desugaredQualType is clang's answer. The name is parenthesized so that a
        # function-like macro of the same name does not take the call. A line clang rejects
        # is dropped, and that function keeps the typedef-chain answer above.
        retc = tmp / "ret.c"

        def write_ret(names):
            lines = (includes + h_includes).splitlines()
            owners = {}
            for n in names:
                args = ", ".join(f"*(__typeof__({t}) *)0" for t in cat_fns[n]["params"])
                lines.append(f"typedef __typeof__(({n})({args})) __ev_ret_{n};")
                owners[len(lines)] = n
            return "\n".join(lines) + "\n", owners

        kept_r, _ = compile_with_drops(
            lambda: run([CC, *base, "-fsyntax-only", str(retc)], check=False),
            retc, write_ret, list(cat_fns), "ret.c")
        if kept_r:
            rdecls, _, _ = ast_decls(base, retc, set())
            for d in rdecls:
                n = d.get("name", "")
                if n.startswith("__ev_ret_") and n[len("__ev_ret_"):] in cat_fns:
                    t = d.get("type", {})
                    got = t.get("desugaredQualType") or t.get("qualType")
                    if got:
                        cat_fns[n[len("__ev_ret_"):]]["returns"] = canon(got, typedefs)

        # step 6
        refc = tmp / "ref.c"
        refll = tmp / "ref.ll"

        def write_ref(names):
            lines = (includes + h_includes).splitlines()
            owners = {}
            for n in names:
                f = cat_fns[n]
                if f["origin"] == "system":
                    continue
                params = ", ".join(f["params"]) or "void"
                if f["variadic"]:
                    params += ", ..."
                lines.append(f"extern {f['returns']} {n}({params});")
                owners[len(lines)] = n
            for n in names:
                lines.append(f"void *__ev_ref_{n} = (void *)&{n};")
                owners[len(lines)] = n
            return "\n".join(lines) + "\n", owners

        kept, dropped = compile_with_drops(
            lambda: run([CC, *base, "-S", "-emit-llvm", "-O0", "-o", str(refll), str(refc)],
                        check=False),
            refc, write_ref, list(cat_fns), "ref.c")
        for n in dropped:
            del cat_fns[n]

        target = run([CC, "-print-target-triple"]).stdout.strip()
        ll = refll.read_text(encoding="utf-8") if kept else ""
        syms = {}
        for m in re.finditer(r'^@__ev_ref_(\w+) = .*?global ptr (@"[^"]+"|@[\w.$]+)', ll, re.M):
            syms[m.group(1)] = m.group(2)[1:].strip('"')
        declares = {}
        for line in ll.splitlines():
            if not line.startswith("declare"):
                continue
            m = re.match(r'^declare .*?@("[^"]+"|[\w.$]+)\(', line)
            if m:
                declares[m.group(1).strip('"')] = re.sub(r"\s+#\d+$", "", line)
        for n in list(cat_fns):
            sym = syms.get(n)
            if sym is None or sym not in declares:
                warn(f"{n}: no declare line in ref.ll; unresolved")
                del cat_fns[n]
                continue
            if sym.startswith("\\01"):
                link = sym[3:]
            else:
                link = ("_" + sym) if "apple" in target else sym
            cat_fns[n]["link"] = link
            cat_fns[n]["llvm"] = declares[sym]

        # step 7
        constants = {}
        if constants_b:
            constc = tmp / "const.c"
            constx = tmp / "const"
            preamble = (
                "#include <stdio.h>\n"
                'static void ev_i(const char *n, long long v) { printf("%s\\tint\\t%lld\\n", n, v); }\n'
                'static void ev_u(const char *n, unsigned long long v) { printf("%s\\tunsigned\\t%llu\\n", n, v); }\n'
                'static void ev_d(const char *n, double v) { printf("%s\\tdouble\\t%.17g\\n", n, v); }\n'
                "#define EV_EMIT(n, x) _Generic((x), float: ev_d, double: ev_d, long double: ev_d, "
                "unsigned char: ev_u, unsigned short: ev_u, unsigned int: ev_u, unsigned long: ev_u, "
                "unsigned long long: ev_u, default: ev_i)(n, x)\n"
                "int main(void) {\n"
            )

            def write_const(names):
                lines = (includes + h_includes + preamble).splitlines()
                owners = {}
                for n in names:
                    lines.append(f'EV_EMIT("{n}", ({n}));')
                    owners[len(lines)] = n
                lines.append("return 0; }")
                return "\n".join(lines) + "\n", owners

            kept_c, _ = compile_with_drops(
                lambda: run([CC, "-std=gnu11", *inc, *extra, str(constc), "-o", str(constx)],
                                   check=False),
                constc, write_const, sorted(constants_b), "const.c")
            if kept_c:
                out = run([str(constx)]).stdout
                for line in out.splitlines():
                    parts = line.split("\t")
                    if len(parts) != 3:
                        continue
                    n, t, v = parts
                    constants[n] = {"value": float(v) if t == "double" else int(v), "type": t}

        # step 8
        generated_by = run([CC, "--version"]).stdout.splitlines()[0]
        errno_loc = errno_accessor(extra, tmp)
        lowerings = {n: canon(n, typedefs) for n in LOWERING_NAMES if n in typedefs}
        # The canonical type of each FOREIGN_TYPE BIND spelling: the developer writes the
        # typedef (FILE), the prototypes say what it resolves to (struct __sFILE), and the
        # analyzer compares the two through this map.
        types = {t: canon(t, typedefs) for t in sorted(types_b | set(FIXED_TYPES))}

        sc = tmp / "scalars.c"
        sx = tmp / "scalars"
        body = ["#include <stdio.h>", "#include <limits.h>", "int main(void) {"]
        for t in SCALARS:
            signed = "1" if t in ("float", "double", "long double") else f"(({t})-1 < ({t})0)"
            body.append(f'printf("%s\\t%d\\t%d\\n", "{t}", (int)(sizeof({t}) * CHAR_BIT), '
                        f"(int)({signed}));")
        # The 128-bit integers Envzn's int128 / uint128 cross as, where the target has them
        # (a 32-bit target does not, and its probe must still compile).
        body.append("#ifdef __SIZEOF_INT128__")
        for t in INT128_SCALARS:
            body.append(f'printf("%s\\t%d\\t%d\\n", "{t}", (int)(sizeof({t}) * CHAR_BIT), '
                        f"(int)((({t})-1 < ({t})0)));")
        body.append("#endif")
        body.append("return 0; }")
        sc.write_text("\n".join(body) + "\n", encoding="utf-8")
        run([CC, "-std=gnu11", *extra, str(sc), "-o", str(sx)])
        scalars = {}
        for line in run([str(sx)]).stdout.splitlines():
            t, bits, s = line.split("\t")
            scalars[t] = {"bits": int(bits), "signed": s == "1"}
        # Each C enum a catalogued prototype names is a scalar too: its size and sign are
        # clang's (an enum's underlying type is the compiler's choice), read by a probe that
        # includes the headers declaring it. One clang rejects is left out, and unchecked.
        enum_names = sorted(set(re.findall(r"\benum \w+", " ".join(
            t for f in cat_fns.values() for t in [f["returns"], *f["params"]]))))
        if enum_names:
            ec2 = tmp / "enums.c"
            ex2 = tmp / "enums"

            def write_enums(names):
                lines = (includes + h_includes + "#include <stdio.h>\n#include <limits.h>\n"
                         + "int main(void) {\n").splitlines()
                owners = {}
                for t in names:
                    lines.append(f'printf("%s\\t%d\\t%d\\n", "{t}", (int)(sizeof({t}) * CHAR_BIT), '
                                 f"(int)(({t})-1 < ({t})0));")
                    owners[len(lines)] = t
                lines.append("return 0; }")
                return "\n".join(lines) + "\n", owners

            kept_e, _ = compile_with_drops(
                lambda: run([CC, *base, str(ec2), "-o", str(ex2)], check=False),
                ec2, write_enums, enum_names, "enums.c")
            if kept_e:
                for line in run([str(ex2)]).stdout.splitlines():
                    t, bits, sgn = line.split("\t")
                    scalars[t] = {"bits": int(bits), "signed": sgn == "1"}

        # THE LAYOUT OF EACH STRUCT A FOREIGN_TYPE BIND DECLARES FIELDS OF: its size, its alignment
        # and the byte offset of each declared field, as C lays it out -- the declaration is the
        # Envzn view and may skip fields, so only C can say where a field is. For a pointer binding
        # (`struct addrinfo *`) it is the struct pointed to. A field C does not have is dropped and
        # said, like any name that does not compile.
        # EVERY BY-VALUE BINDING is laid out too, fields or not (`sigset_t`, `nfds_t`): a local held
        # by value needs C's size and alignment for its slot, and they differ by platform (`sigset_t`
        # is 4 bytes on Darwin, 128 on glibc). Its `fields` and `types` are empty
        # (translate/REQUEST_foreign_type_layout.md). A pointer binding with no fields has none.
        layouts = {}
        fields_b = bound_type_fields(mdir)
        sized = list(fields_b) + sorted(t for t in types_b if not t.endswith("*") and t not in fields_b)
        if sized:
            lc = tmp / "layouts.c"
            lx = tmp / "layouts"

            def pointee(t):
                return t[:-1].strip() if t.endswith("*") else t

            probes = [f"{t}\t" for t in sized] + [f"{t}\t{f}" for t, fs in fields_b.items() for f in fs]

            def write_layouts(names):
                lines = (includes + h_includes + "#include <stdio.h>\n#include <stddef.h>\n"
                         + "int main(void) {\n").splitlines()
                owners = {}
                for n in names:
                    t, f = n.split("\t")
                    if f:
                        lines.append(f'printf("%s\\t%s\\t%d\\n", "{t}", "{f}", (int)offsetof({pointee(t)}, {f}));')
                    else:
                        lines.append(f'printf("%s\\t\\t%d\\t%d\\n", "{t}", (int)sizeof({pointee(t)}), '
                                     f"(int)_Alignof({pointee(t)}));")
                    owners[len(lines)] = n
                lines.append("return 0; }")
                return "\n".join(lines) + "\n", owners

            kept_l, _ = compile_with_drops(
                lambda: run([CC, *base, str(lc), "-o", str(lx)], check=False),
                lc, write_layouts, probes, "layouts.c")
            if kept_l:
                for line in run([str(lx)]).stdout.splitlines():
                    parts = line.split("\t")
                    t = parts[0]
                    entry = layouts.setdefault(
                        t, {"struct": pointee(t), "pointer": t.endswith("*"), "fields": {}, "types": {}})
                    if parts[1]:
                        entry["fields"][parts[1]] = int(parts[2])
                    else:
                        entry["size"], entry["align"] = int(parts[2]), int(parts[3])
                # a struct whose size did not compile (an incomplete type) has no layout to state
                layouts = {t: e for t, e in layouts.items() if "size" in e}
            # THE C TYPE OF EACH DECLARED FIELD, canonical (schema 3, foreign-scalar-type-design
            # P4): what the analyzer compares a field's Envzn type with, by width and sign, as it
            # compares a parameter. `typedef __typeof__(((T *)0)->f)` asks clang, and its
            # desugared type is the canonical one (`suseconds_t` -> `int` on Darwin, `long` on
            # glibc). A field whose type does not compile is left out, and stays unchecked.
            pairs = [(t, f) for t, e in layouts.items() for f in e["fields"]]
            if pairs:
                fc = tmp / "fields.c"
                fc.write_text(includes + h_includes + "".join(
                    f"typedef __typeof__((({pointee(t)} *)0)->{f}) __ev_field_{i};\n"
                    for i, (t, f) in enumerate(pairs)), encoding="utf-8")
                fdecls, frc, _ = ast_decls(base, fc, set())
                if frc == 0:
                    for d in fdecls:
                        n = d.get("name", "")
                        if not n.startswith("__ev_field_"):
                            continue
                        t, f = pairs[int(n[len("__ev_field_"):])]
                        ty = d.get("type", {})
                        printed = ty.get("desugaredQualType") or ty.get("qualType")
                        if printed:
                            layouts[t].setdefault("types", {})[f] = printed

        # The name clang prints for each scalar in this translation unit, which is the name
        # the desugared prototypes carry (`_Bool` prints as `bool` once stdbool.h is in).
        # Each is recorded under that name too, so the analyzer finds it as printed.
        pc = tmp / "printed.c"
        pc.write_text(includes + h_includes + "".join(
            f"typedef {t} __ev_scalar_{i};\n" for i, t in enumerate(SCALARS)), encoding="utf-8")
        pdecls, prc, _ = ast_decls(base, pc, set())
        if prc == 0:
            for d in pdecls:
                n = d.get("name", "")
                if not n.startswith("__ev_scalar_"):
                    continue
                t = SCALARS[int(n[len("__ev_scalar_"):])]
                ty = d.get("type", {})
                printed = ty.get("desugaredQualType") or ty.get("qualType")
                if printed and printed != t and t in scalars:
                    scalars.setdefault(printed, scalars[t])

    unresolved = sorted((functions_b | constants_b) - set(cat_fns) - set(constants))
    return {
        "schema": 3,
        "module": module,
        "target": target,
        "generated_by": generated_by,
        "libraries": recorded_libraries(Path(module).name),
        "headers": headers,
        "sources": [rel(s) for s in parsed],
        "lowerings": lowerings,
        "scalars": scalars,
        "errno": errno_loc,
        "types": types,
        "layouts": layouts,
        "functions": {n: cat_fns[n] for n in sorted(cat_fns)},
        "constants": {n: constants[n] for n in sorted(constants)},
        "unresolved": unresolved,
    }


def main(argv):
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    args = [a for a in argv if a != "--force"]
    if len(args) != 1:
        die("usage: c_catalog.py <module-dir> [-- <flag> ...]")
    mdir = Path(args[0]).resolve()
    if not mdir.is_dir():
        die(f"c_catalog: {args[0]}: not a directory")
    module = rel(mdir)
    out = mdir / "build" / "c-catalog.json"
    try:
        first = run([CC, "--version"]).stdout.splitlines()
    except (Fail, OSError) as e:
        die(f"c_catalog: the catalog needs clang (found: {e})")
    first = first[0] if first else ""
    if "clang" not in first:
        die(f"c_catalog: the catalog needs clang (found: {first})")
    try:
        cat = generate(mdir, module, extra)
    except Fail as e:
        die(str(e))
    text = json.dumps(cat, indent=1) + "\n"
    counts = (f"{len(cat['functions'])} functions, {len(cat['constants'])} constants, "
              f"{len(cat['unresolved'])} unresolved")
    try:
        unchanged = out.read_text(encoding="utf-8") == text
    except OSError:
        unchanged = False
    if unchanged:
        # Left in place, timestamp and all, so nothing that reads it is rebuilt.
        print(f"  [catalog] {module}: unchanged ({counts})")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpname = tempfile.mkstemp(dir=out.parent, prefix=".c-catalog.", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(tmpname, 0o644)  # mkstemp makes 0600; a build artifact is world-readable
    os.replace(tmpname, out)
    print(f"  [catalog] {module}: generated {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
