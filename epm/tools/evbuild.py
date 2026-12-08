#!/usr/bin/env python3
# epm/tools/evbuild.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""evbuild — the single definition of build policy, for make AND epm.

Neither make nor epm ever CONSTRUCTS a compiler argument. Both order and execute
argv computed here, from the authored `epm/build-config.json`. One implementation,
two consumers: `install.sh` renders `build/platform.mk` for make, and epm calls
`evbuild flags` per module. Porting the four flag algorithms into Envzn as well
would mean fixing every future bug twice — `_dedup_flags` exists because of
`-framework Accelerate`, the deny-list runs post-expansion because of `${EVIL}`,
and each was found once and fixed in one place.

epm already shells to `python3` on every build to invoke evc, so calling this
costs no new dependency.

  evbuild config --json          resolved toolchain as JSON
  evbuild config --json --stack-bytes N   …with mainStackArgs substituted (M5.D)
  evbuild config --make          the same as a .mk fragment (install.sh)
  evbuild flags <module> --json  resolved compiler/linker flags for one module

The four algorithms below are ports of `bin/compiler/module_driver.py`
(`_anchor_buildflag_paths` :282, `_dedup_flags` :322, `_reject_banned_buildflags`
:419, `_expand_buildflag_vars` :451). They are ports, not reinventions: the
argv they produce must match evc's byte-for-byte, which is this phase's gate.

The Data Science Group, LLC (c) 2026
SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
CONFIG = REPO / "epm" / "build-config.json"

# `-framework Accelerate` is ONE logical flag written as TWO tokens, and that is
# invisible to a per-token de-dup. Mirrors module_driver._ARG_TAKING_FLAGS :316.
_ARG_TAKING = frozenset({
    "-framework", "-weak_framework", "-F", "-isystem", "-iquote", "-idirafter",
    "-arch", "-u", "-Xlinker", "-Xpreprocessor",
})


def _dedup_rpaths(args):
    """Drop repeated `-Wl,-rpath,DIR` flags, keeping the FIRST of each.

    The kernel and every dependency each contribute their own rpath, and
    `make install` stages all of them into the SAME lib/ directory — so the
    paths collide by construction, and any module with a staged dependency
    links with the flag twice. `ld` ignores the repeat and the binary is
    correct, but it says so:

        ld: warning: duplicate -rpath '.../lib' ignored

    which is the last thing a first-time user sees at the end of their first
    build, on a machine that has never built Envzn before. A correct build
    should not look like a broken one.

    ONLY rpaths are deduplicated. `-l` is deliberately left alone: repeated
    library flags can be load-bearing for archives with circular references,
    and link order is not ours to rewrite. `-L` is left alone for the same
    reason — cheap to keep, and not worth a second judgement call here.

    Order is preserved, because `dyld` tries rpaths in sequence and the
    absolute-before-relative ordering is relied upon (epm/src/Builder.ev:890).
    """
    seen = set()
    out = []
    for a in args:
        if a.startswith("-Wl,-rpath,"):
            if a in seen:
                continue
            seen.add(a)
        out.append(a)
    return out


def _merge(base: dict, over: dict) -> dict:
    """`over` laid onto `base`: objects merge key by key, anything else replaces,
    and a null deletes the key. Keys starting `_` are comments and are not merged."""
    out = dict(base)
    for k, v in over.items():
        if k.startswith("_"):
            continue
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def host_platform() -> str:
    """"darwin", "linux" or "freebsd": the key `platformOverrides` and the track
    `platforms` lists are written in. Asked in ONE place, and reported in
    `config --json`, so epm never decides it again for itself.

    ANY OTHER HOST IS REFUSED, not mapped. This returned "linux" for everything
    that was not a Mac, so a FreeBSD box would have been handed the Linux
    settings silently. A new platform is a new `platformOverrides` block, added
    on purpose (2026-10-08)."""
    p = sys.platform
    if p == "darwin":
        return "darwin"
    if p.startswith("linux"):
        return "linux"
    if p.startswith("freebsd"):
        return "freebsd"
    raise SystemExit(f"evbuild: unsupported platform {p!r}; epm/build-config.json "
                     "describes darwin, linux and freebsd")


# The four package targets (design §6.1): Rust-style triples, because every
# channel a package ships through (Homebrew, a deb, a container) maps them
# mechanically.
PACKAGE_TARGETS = ("aarch64-apple-darwin", "x86_64-apple-darwin",
                   "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")


def normalize_target(raw: str) -> str:
    """The package target a compiler's `-print-target-triple` names (design §6.1).

    `arm64` is `aarch64`. Darwin's OS version is dropped: it is the BUILDER's
    macOS (E22), and a package states the macOS it needs through its deployment
    target instead (ruling R3). Apple also spells the OS `macosx`. On Linux the
    vendor field varies (`pc`, `unknown`, or none) and means nothing here, so it
    becomes `unknown`; the ABI must be `gnu`, since musl is another runtime
    contract. Anything else is a ValueError naming the triple: never a guess."""
    triple = raw.strip()
    parts = triple.split("-")
    arch = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64"}.get(parts[0], "")
    target = ""
    if arch and len(parts) >= 3 and parts[1] == "apple" and \
            (parts[2].startswith("darwin") or parts[2].startswith("macosx")):
        target = f"{arch}-apple-darwin"
    elif arch and parts[-2:] == ["linux", "gnu"] and len(parts) in (3, 4):
        target = f"{arch}-unknown-linux-gnu"
    if target not in PACKAGE_TARGETS:
        raise ValueError(f"{triple!r} is not one of the four package targets "
                         f"({', '.join(sorted(PACKAGE_TARGETS))})")
    return target


def host_target(cfg: dict) -> str:
    """This host's package target, asked of the toolchain's own C compiler — the
    track's clang unless $EV_CC/$CC names another — so the answer is about the
    compiler that will build the package, not whichever clang PATH finds first."""
    cc = toolchain(cfg, None)["cc"]
    try:
        r = subprocess.run([cc, "-print-target-triple"], capture_output=True, text=True, timeout=30)
    except OSError as e:
        raise ValueError(f"cannot run {cc}: {e.strerror}") from e
    if r.returncode != 0:
        raise ValueError(f"{cc} -print-target-triple exited {r.returncode}: {r.stderr.strip()}")
    return normalize_target(r.stdout)


def package_config(cfg: dict) -> dict:
    """Everything `epm package` needs from this platform, resolved (design §24.10 step
    1b.4): the host's target, the relink rpath, the deployment target and its compile
    argument, the SHA and link-table commands, and the Mach-O tools by absolute path.

    Its own subcommand, not part of `config`, so an ordinary build never pays for the
    `xcrun` lookups and the clang triple query. A platform with no package values, a
    tool that does not resolve, or a host outside the four targets is a ValueError
    naming what is missing: a package is never built from a guess."""
    plat = cfg["platform"]
    if "packageRpathArgs" not in plat:
        raise ValueError(f"no package values for {host_platform()} in build-config.json "
                         "(epm package is macOS-only until P2)")
    tools = {}
    for name, resolve in plat["packageTools"].items():
        path = _first_of(resolve)
        if not path:
            raise ValueError(f"cannot resolve {name} ({', '.join(resolve)})")
        tools[name] = path
    target = plat["macosDeploymentTarget"]
    host = host_target(cfg)
    brew_prefix = plat["packageBrewPrefix"].get(host)
    if not brew_prefix:
        raise ValueError(f"no Homebrew prefix for {host} in platform.packageBrewPrefix")
    # A formula under <prefix>/opt/ is declared when a nativeDeps entry names it as a
    # runtime brew package (step 1b.6, R1); the value is that entry, for the receipt.
    formulas = {f: name for name, dep in cfg["nativeDeps"].items()
                for f in dep.get("runtimePackages", {}).get("brew", [])}
    return {
        "hostTarget":       host,
        "brewPrefix":       brew_prefix,
        "runtimeFormulas":  formulas,
        "rpathArgs":        list(plat["packageRpathArgs"]),
        "deploymentTarget": target,
        "deploymentArgs":   [a.replace("{target}", target) for a in plat["packageDeploymentArgs"]],
        "shaCommand":       list(plat["packageShaCommand"]),
        "linkTableCommand": [a.replace("{otool}", tools.get("otool", "")) for a in plat["packageLinkTableCommand"]],
        "tools":            tools,
    }


def load_config(path: Path | None = None) -> dict:
    """build-config.json, with `platformOverrides.<this platform>` merged in.

    THE ONE PLACE the platform is applied. The base file describes macOS; a reader
    that parsed the JSON itself saw a Mac on every machine, which is how the Linux
    install probe came to demand Apple's `ld-1200` from GNU ld 2.46 (2026-10-08)."""
    cfg = json.loads((path or CONFIG).read_text())
    over = cfg.pop("platformOverrides", {}).get(host_platform())
    return _merge(cfg, over) if over else cfg


# ── the four algorithms ──────────────────────────────────────────────────────

def anchor_paths(flags: list[str], base: Path) -> list[str]:
    """Resolve RELATIVE -I/-L against the module that DECLARED them (Bug #274).

    SQLite's manifest carries `-I./SQLiteCpp/include`; builds run from bootstrap/,
    so a cwd-relative path resolved to bootstrap/SQLiteCpp/include. A manifest
    describes its OWN module, so its relative paths can only mean "relative to
    this module". `${VAR}` forms are left alone — they expand later."""
    out = []
    for f in flags:
        for opt in ("-I", "-L"):
            if f.startswith(opt) and len(f) > len(opt):
                p = f[len(opt):]
                if not p.startswith("$") and not os.path.isabs(p):
                    f = f"{opt}{(base / p).resolve()}"
                break
        out.append(f)
    return out


def dedup(flags: list[str]) -> list[str]:
    """Order-preserving de-dup by LOGICAL flag, keeping a separated argument with
    the flag that owns it. A per-token dedup turns
    ['-framework','Accelerate','-framework','Metal'] into
    ['-framework','Accelerate','Metal'] — and Metal becomes a bare input file."""
    # `seen` holds a lone flag, or a flag with the argument it owns.
    out: list[str] = []
    seen: set[str | tuple[str, str]] = set()
    i, n = 0, len(flags)
    while i < n:
        f = flags[i]
        if f in _ARG_TAKING and i + 1 < n:
            key = (f, flags[i + 1])
            if key not in seen:
                seen.add(key)
                out += [f, flags[i + 1]]
            i += 2
            continue
        if f not in seen:
            seen.add(f)
            out.append(f)
        i += 1
    return out


def denied(flag: str, cfg: dict) -> str | None:
    """The reason `flag` is denied, or None. Run POST-expansion: a pre-expansion
    check is bypassed by hiding the payload in `${EVIL}`."""
    for rule in cfg.get("flagPolicy", {}).get("deny", []):
        if re.search(rule["pattern"], flag):
            return rule["reason"]
    return None


def resolve_native_dep(name: str, cfg: dict) -> str | None:
    """env -> pkg-config -> brew -> candidates, each verified by the config's
    header/lib globs. Runs ONLY when a flag references the dep's var, so a box
    without OpenSSL still builds every module that does not need it."""
    spec = cfg.get("nativeDeps", {}).get(name)
    if not spec:
        return None

    def ok(prefix: str) -> bool:
        p = Path(prefix)
        v = spec.get("verify", {})
        if v.get("header") and not (p / v["header"]).exists():
            return False
        if v.get("lib") and not list(p.glob(v["lib"])):
            return False
        return True

    env = os.environ.get(spec.get("var", ""))
    if env and ok(env):
        return env
    if spec.get("pkgConfig") and shutil.which("pkg-config"):
        try:
            r = subprocess.run(["pkg-config", "--variable=prefix", spec["pkgConfig"]],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip() and ok(r.stdout.strip()):
                return r.stdout.strip()
        except Exception:
            pass
    if spec.get("brew") and shutil.which("brew"):
        try:
            r = subprocess.run(["brew", "--prefix", spec["brew"]],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip() and ok(r.stdout.strip()):
                return r.stdout.strip()
        except Exception:
            pass
    for cand in spec.get("candidates", []):
        if ok(cand):
            return cand
    return None


def expand_vars(flags: list[str], cfg: dict) -> list[str]:
    """Expand ${VAR} for every configured nativeDep, discovering lazily."""
    out = []
    for f in flags:
        for name, spec in cfg.get("nativeDeps", {}).items():
            var = spec.get("var")
            if var and f"${{{var}}}" in f:
                val = os.environ.get(var) or resolve_native_dep(name, cfg)
                if val is None:
                    inst = spec.get("install", {})
                    raise SystemExit(
                        f"evbuild: {name} not found (needed by a buildFlag referencing "
                        f"${{{var}}}).\n  macOS: {inst.get('brew','-')}\n"
                        f"  Linux: {inst.get('apt','-')}\n  or set ${var}")
                f = f.replace(f"${{{var}}}", val)
        out.append(os.path.expandvars(f))
    return out


# ── toolchain resolution ─────────────────────────────────────────────────────

def resolve_tool(spec, cfg: dict) -> str:
    if isinstance(spec, str):
        return spec
    for e in spec.get("env", []):
        if os.environ.get(e):
            return os.environ[e]
    return spec.get("default", "")


def _tool_version(path: str) -> str:
    """The version string a tool reports, or "" if it cannot be run."""
    try:
        r = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
    except Exception:
        return ""
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", r.stdout or "")
    return m.group(0) if m else ""


def _linker_version(path: str) -> str:
    """`ld-NNNN`, the tag Apple's linker reports. Matched BEFORE any dotted
    number: `ld -v` mentions `armv8.1m.main` among its target list, and a greedy
    dotted regex happily returns "8.1" from it."""
    if not path:
        return ""
    try:
        r = subprocess.run([path, "-v"], capture_output=True, text=True, timeout=10)
    except Exception:
        return ""
    text = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"ld-?\d+", text)
    return m.group(0) if m else ""


def _expand(p: str) -> str:
    return os.path.expanduser(os.path.expandvars(p))


def select_track(cfg: dict) -> dict:
    """The first toolchain in `toolchains._order` whose tools are actually here.

    A TRACK, not a tool. `clang >= 15` was never the requirement — the
    requirement is that the producer and the consumer were built together,
    because mixing them does not fail at the link, it crashes in llc with no
    source location. So the unit of selection is the whole set, and picking one
    means picking its cc, its cxx and its llc from a single prefix.

    Returns `{name, bin, cc, cxx, llc, why}` — `bin` empty for a track that is
    just whatever is on PATH (apple-21). `why` records what disqualified the
    tracks ahead of the winner, because "it silently used the other one" is the
    failure this whole ordering exists to make impossible to have unnoticed."""
    tcs = cfg.get("toolchains", {})
    order = tcs.get("_order", [])
    plat = host_platform()
    skipped: list[str] = []

    for name in order:
        spec = tcs.get(name) or {}
        if plat not in spec.get("platforms", [plat]):
            skipped.append(f"{name}: not for {plat}")
            continue
        find = spec.get("find", {})
        dirs = find.get(plat) if isinstance(find.get(plat), list) else None

        if dirs is None:
            # A PATH-resolved track (apple-21): the tools are wherever the
            # platform puts them, and `find` holds a command per tool.
            cc = _first_of(find.get("clang", []))
            cxx = _first_of(find.get("clang++", []))
            if not (cc and cxx):
                skipped.append(f"{name}: clang/clang++ not found")
                continue
            return {"name": name, "bin": "", "cc": cc, "cxx": cxx, "llc": "",
                    "why": skipped}

        # A PREFIX track (llvm-22): every tool comes out of one bin dir.
        want = str((spec.get("pin") or {}).get("llvm", ""))
        wantmaj = want.split(".")[0] if want else ""
        for d in dirs:
            d = _expand(d)
            cc, cxx, llc = (str(Path(d) / t) for t in ("clang", "clang++", "llc"))
            if not all(Path(x).exists() for x in (cc, cxx, llc)):
                continue
            have = _tool_version(llc)
            if wantmaj and have and have.split(".")[0] != wantmaj:
                skipped.append(f"{name}: {d} is {have}, need {want}")
                continue
            return {"name": name, "bin": d, "cc": cc, "cxx": cxx, "llc": llc,
                    "why": skipped}
        skipped.append(f"{name}: no prefix in {dirs} has clang+clang+++llc")

    return {"name": "", "bin": "", "cc": "", "cxx": "", "llc": "", "why": skipped}


def _first_of(cmds: list) -> str:
    """First entry that resolves — either a `xcrun -f X` command or a literal path."""
    for c in cmds:
        c = _expand(c)
        if " " in c:
            try:
                r = subprocess.run(c.split(), capture_output=True, text=True, timeout=10)
                if r.returncode == 0 and r.stdout.strip():
                    return r.stdout.strip()
            except Exception:
                pass
        elif Path(c).exists():
            return c
    return ""


def resolve_linker(cfg: dict) -> str:
    """PINNED, not discovered — Homebrew clang takes the first ld on PATH, which
    on the dev machine is Anaconda's ld64-530 (2022) and rejects DWARF 5."""
    for cmd in cfg.get("linker", {}).get("resolve", []):
        try:
            r = subprocess.run(cmd.split(), capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except Exception:
            pass
    return ""


def extra_flags(cfg: dict) -> list[str]:
    """`$EV_EXTRA_CXXFLAGS`, deny-list filtered.

    Read HERE, not by a consumer, because this module is the single flag
    assembly and that is the whole invariant. It was previously read only by
    `module_driver.py`, which meant it reached clang on the delegating path and
    was SILENTLY DROPPED on the plan path — and its one caller is
    `run_elision_verify.sh`, which sets `-DEV_VERIFY_ELISION` to compile in the
    runtime oracle for check elision. A dropped define there does not fail: the
    sweep builds, runs, and reports zero violations from instrumentation that
    was never compiled in. A memory-safety gate reporting green because it did
    not run is the worst shape a defect can take, and it would have arrived the
    day the plan path became the default. (2026-09-04.)

    The deny list applies, unlike before. Its documented use is `-D` defines for
    instrumented sweeps, which no rule touches; what it stops is this env var
    being the one hole through which `-include` or `-fplugin` reaches every
    compile in the build.
    """
    out: list[str] = []
    for f in os.environ.get("EV_EXTRA_CXXFLAGS", "").split():
        why = denied(f, cfg)
        if why:
            print(f"evbuild: EV_EXTRA_CXXFLAGS: refusing {f!r} ({why})", file=sys.stderr)
            continue
        out.append(f)
    return out


def toolchain(cfg: dict, profile: str | None = None, lib: str | None = None,
              lib_name: str | None = None, stack_bytes: int | None = None) -> dict:
    prof = profile or cfg.get("defaultProfile", "dev")
    pflags = cfg.get("profiles", {}).get(prof, {}).get("flags", [])
    plat = cfg["platform"]
    # NO DEFAULT for the library naming. A missing `platform.sharedLib` is a broken
    # config, and a fallback spelled "dylib" here is the hardcoding that made a
    # Linux build name its libraries for a Mac. Let it fail, loudly, here.
    lib_prefix = plat["sharedLib"]["prefix"]
    lib_ext = plat["sharedLib"]["ext"]
    if lib_name and not lib:
        # The caller names the MODULE; the file name is this config's to decide.
        lib = f"{lib_prefix}{lib_name}.{lib_ext}"
    # Both languages, deliberately: the sweeps that use this set a `-D` that has
    # to reach the native `.c` units too — `EV_clonecount_native.c` IS the clone
    # counter. Same reasoning as the compiler's own read of it.
    xflags = extra_flags(cfg)
    # The TRACK decides cc/cxx unless the environment overrides. `resolve_tool`
    # checks $EV_CC/$CC first and falls back to the config default, which is the
    # bare name `clang` — i.e. whatever PATH says. That default is only correct
    # for the PATH-resolved track; for a prefix track it would silently pair one
    # vendor's clang with another's llc, which is the exact mix a track exists to
    # prevent. So the track's answer wins over the default, and the environment
    # wins over both.
    track = select_track(cfg)
    cc = resolve_tool(cfg["toolchain"]["cc"], cfg)
    cxx = resolve_tool(cfg["toolchain"]["cxx"], cfg)
    if track.get("cc") and not _env_set(cfg["toolchain"]["cc"]):
        cc = track["cc"]
    if track.get("cxx") and not _env_set(cfg["toolchain"]["cxx"]):
        cxx = track["cxx"]
    return {
        "profile":  prof,
        "track":    track.get("name", ""),
        "trackBin": track.get("bin", ""),
        "trackWhy": track.get("why", []),
        "llc":      track.get("llc", ""),
        "cc":       cc,
        "cxx":      cxx,
        # Recorded here, at probe time, rather than shelled out by make on every
        # invocation. It is also the version that was VALIDATED against the
        # track's pin — a fresh `--version` at build time would report whatever
        # is there now, which is a different question from the one install.sh
        # already answered.
        "ccVersion":  _tool_version(cc),
        "cxxVersion": _tool_version(cxx),
        "cflags":   cfg["toolchain"]["cflags"] + pflags + xflags,
        "cxxflags": cfg["toolchain"]["cxxflags"] + pflags + xflags,
        "objflags": cfg["toolchain"]["objflags"],
        # Profile flags apply (a `-O3 -march=native` prod build wants the target
        # features on an IR unit too); objflags deliberately do not — see
        # `_llflags_comment` in build-config.json.
        "llflags":  cfg["toolchain"].get("llflags", []) + pflags + xflags,
        "platform":  host_platform(),
        "libPrefix": lib_prefix,
        "libExt":    lib_ext,
        # SUBSTITUTED here when the caller names the library, so no consumer ever
        # does string surgery on a compiler argument. `{lib}` is the neutral token
        # in build-config.json; make's renderer turns it into $(1), and epm asks
        # for it pre-substituted via `--lib`.
        "sonameArgs": [a.replace("{lib}", lib) for a in plat["sonameArgs"]]
                      if lib else plat["sonameArgs"],
        # M5.D — SUBSTITUTED here, like sonameArgs, so epm never splices a size into
        # a flag. `{hexbytes}` is the main-thread stack size in hex (ld64 reads hex).
        # Without a size the template is returned as-is, for make's renderer; epm only
        # asks for (and applies) it when the plan carries a size.
        "mainStackArgs": [a.replace("{hexbytes}", hex(stack_bytes)) for a in plat["mainStackArgs"]]
                         if stack_bytes else plat["mainStackArgs"],
        "ld":        resolve_linker(cfg),
        "ldVersion": _linker_version(resolve_linker(cfg)),
        "llvmBin":   track.get("bin", "") or cfg.get("llvm", {}).get("bin", ""),
    }


def _env_set(spec) -> bool:
    """Did the caller name a compiler explicitly? Then nothing overrides them."""
    if isinstance(spec, str):
        return False
    return any(os.environ.get(e) for e in spec.get("env", []))


# ── per-module flags ─────────────────────────────────────────────────────────

def module_flags(folder: Path, cfg: dict) -> dict:
    """The module's own manifest buildFlags, anchored, expanded, policy-checked.
    Dependency flags are merged by the caller in dependency order."""
    man = None
    for cand in folder.glob("*.json"):
        if cand.name in ("entrypoint.json", "buildinfo.json", "dependencies.json"):
            continue
        try:
            d = json.loads(cand.read_text())
        except Exception:
            continue
        if d.get("name"):
            man = d
            break
    bf = (man or {}).get("buildFlags", {}) or {}
    comp = anchor_paths(list(bf.get("compiler", [])), folder)
    link = anchor_paths(list(bf.get("linker", [])), folder)
    comp, link = expand_vars(comp, cfg), expand_vars(link, cfg)
    for f in comp + link:
        why = denied(f, cfg)
        if why:
            raise SystemExit(f"evbuild: denied buildFlag {f!r} in {folder.name}: {why}")
    return {"compiler": dedup(comp), "linker": dedup(link)}


def render_mk(tc: dict) -> str:
    q = lambda xs: " ".join(xs)
    lines = [
        "# AUTO-GENERATED by install.sh from epm/build-config.json. Do not edit.",
        "# Regenerate: ./install.sh",
        "",
        "# EV_TOOLCHAIN names the SET these tools came from. It is here so a build",
        "# log says which one was used: the two differ by a major version, and the",
        "# symptom of using the wrong one is a crash with no source location.",
        f"EV_TOOLCHAIN := {tc.get('track') or 'unknown'}",
        "# EV_CXX_RECORDED is what install.sh probed. The Makefile compares it",
        "# against EV_CXX so an override cannot be reported with a stale version.",
        f"EV_CXX_RECORDED := {tc['cxx']}",
        f"EV_CC_VERSION  := {tc.get('ccVersion') or 'unknown'}",
        f"EV_CXX_VERSION := {tc.get('cxxVersion') or 'unknown'}",
        f"EV_LD_VERSION  := {tc.get('ldVersion') or 'unknown'}",
        f"EV_PROFILE   := {tc['profile']}",
        f"EV_CC        := {tc['cc']}",
        f"EV_CXX       := {tc['cxx']}",
        f"EV_CFLAGS    := {q(tc['cflags'])}",
        f"EV_CXXFLAGS  := {q(tc['cxxflags'])}",
        f"EV_OBJFLAGS  := {q(tc['objflags'])}",
        f"EV_LLFLAGS   := {q(tc.get('llflags', []))}",
        f"EV_LIB_PREFIX:= {tc['libPrefix']}",
        f"EV_LIB_EXT   := {tc['libExt']}",
        f"EV_LD        := {tc['ld']}",
        f"EV_LLVM_BIN  := {tc['llvmBin']}",
        f"EV_LLC       := {tc.get('llc', '')}",
        "# {lib} is substituted with the library filename by the consumer.",
        f"EV_SONAME_TEMPLATE := {q(tc['sonameArgs'])}",
        "# {hexbytes} is the main-thread stack size in hex, substituted by the consumer.",
        f"EV_MAIN_STACK_TEMPLATE := {q(tc['mainStackArgs'])}",
        "",
    ]
    return "\n".join(lines)


def render_plan_mk(plan: dict, prefix: str) -> str:
    """Project `module_plan.json` into make variables.

    Make builds its DAG from RULES, not from files on disk, so it never needs to
    SEE a .cpp to know one can be made. What it cannot know is the SET of files a
    single evc call emits — 127 headers for the kernel, named only once evc has
    run. This fragment carries that set, and the Makefile `-include`s it: on a
    cold tree make builds it, restarts, and re-reads. That restart is GNU make's
    remake-of-included-makefiles, which exists for exactly this shape.

    Emits paths and objects only. No compiler, no flags beyond the module's own
    manifest-declared ones — the toolchain comes from platform.mk."""
    q = lambda xs: " ".join(xs)
    units_c   = [u["src"] for u in plan["units"] if u["lang"] == "c"]
    units_cxx = [u["src"] for u in plan["units"] if u["lang"] == "cxx"]
    units_ll  = [u["src"] for u in plan["units"] if u["lang"] == "llvm-ir"]
    lines = [
        f"# AUTO-GENERATED from {plan['module']}'s module_plan.json. Do not edit.",
        "# Regenerate: evbuild plan <module> --make",
        "",
        f"{prefix}_MODULE   := {plan['module']}",
        f"{prefix}_TARGET   := {plan['target']}",
        f"{prefix}_OUTPUT   := {plan['output']}",
        f"{prefix}_SRC_C    := {q(units_c)}",
        f"{prefix}_SRC_CXX  := {q(units_cxx)}",
        f"{prefix}_SRC_LL   := {q(units_ll)}",
        f"{prefix}_OBJS     := {q(u['obj'] for u in plan['units'])}",
        f"{prefix}_INCLUDES := {q('-I' + d for d in plan['includeDirs'])}",
        f"{prefix}_LINKARGS := {q(_dedup_rpaths(plan['link']['kernelArgs'] + plan['link']['depArgs'] + plan['link']['foreignArgs']))}",
        f"{prefix}_MF_CC    := {q(plan['manifestBuildFlags']['compiler'])}",
        f"{prefix}_MF_LD    := {q(plan['manifestBuildFlags']['linker'])}",
        f"{prefix}_EMITTED_HPP := {q(plan.get('emitted', {}).get('headers', []))}",
        f"{prefix}_STAGE_SRC := {q(a for a, _ in plan.get('stage', []))}",
        f"{prefix}_STAGE_DST := {q(b for _, b in plan.get('stage', []))}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(prog="evbuild")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config"); c.add_argument("--json", action="store_true")
    c.add_argument("--make", action="store_true"); c.add_argument("--profile")
    c.add_argument("--lib", help="library filename; substitutes {lib} in sonameArgs")
    c.add_argument("--lib-name", help="module name; the library filename is built from "
                   "platform.sharedLib, then substituted as --lib is")
    c.add_argument("--stack-bytes", type=int, help="main-thread stack size in bytes; substitutes {hexbytes} in mainStackArgs")
    f = sub.add_parser("flags"); f.add_argument("module"); f.add_argument("--json", action="store_true")
    f.add_argument("--profile")
    pl = sub.add_parser("plan"); pl.add_argument("module")
    pl.add_argument("--make", action="store_true"); pl.add_argument("--prefix", default="M")
    sub.add_parser("host-target", help="print this host's package target (design §6.1)")
    pc = sub.add_parser("package-config", help="what epm package needs, resolved (step 1b.4)")
    pc.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.cmd == "package-config":
        try:
            print(json.dumps(package_config(cfg), indent=2))
        except ValueError as e:
            print(f"evbuild package-config: {e}", file=sys.stderr)
            return 1
        return 0
    if a.cmd == "host-target":
        try:
            print(host_target(cfg))
        except ValueError as e:
            print(f"evbuild host-target: {e}", file=sys.stderr)
            return 1
        return 0
    if a.cmd == "config":
        tc = toolchain(cfg, a.profile, getattr(a, "lib", None), getattr(a, "lib_name", None),
                       getattr(a, "stack_bytes", None))
        sys.stdout.write(render_mk(tc) if a.make else json.dumps(tc, indent=2) + "\n")
        return 0
    if a.cmd == "plan":
        folder = Path(a.module).resolve()
        pj = folder / "build" / "module_plan.json"
        if not pj.exists():
            pj = folder / "module_plan.json"      # flat module
        if not pj.exists():
            raise SystemExit(f"evbuild: no module_plan.json under {folder} — build it first")
        plan = json.loads(pj.read_text())
        sys.stdout.write(render_plan_mk(plan, a.prefix) if a.make
                         else json.dumps(plan, indent=2) + "\n")
        return 0
    tc = toolchain(cfg, a.profile)
    out = {"toolchain": tc, "module": module_flags(Path(a.module).resolve(), cfg)}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
