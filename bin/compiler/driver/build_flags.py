# compiler/driver/build_flags.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Manifest build flags: the platform's shared-library shape, the OpenSSL prefix lookup,
`${VAR}` expansion, path anchoring, de-duplication, and the banned-flag check."""

from __future__ import annotations

from pathlib import Path
import os
import re
import subprocess
import sys

from compiler.common import ces


# The driver's shared-library link shape is the ONLY platform-dependent surface
# (everything else — `-l`/`-L`, `-std=c++20`, `-fPIC`, `-O3` — is portable).
# Rule: detect what the platform *dictates* (ABI shape), configure what the user
# *chooses* (the C++ compiler). macOS stays byte-identical: the `darwin` branch
# reproduces today's exact strings, so `run_golden.sh` must diff clean.
_DARWIN = sys.platform == "darwin"


def _shared_lib_name(name: str) -> str:
    """Does:    spells the platform's shared-library file name for a module.
    When:    driver/module_build.compile_module (the staleness targets and the install's
             stage list) and driver/build_plan._write_module_plan.
    Expects: name: the module's name.
    Returns: `lib<name>.dylib` on macOS (Mach-O), `lib<name>.so` everywhere else (ELF).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"lib{name}." + ("dylib" if _DARWIN else "so")


def _is_openssl_prefix(prefix) -> bool:
    """Does:    tests whether `prefix` carries OpenSSL's headers and libraries.
    When:    _resolve_openssl_prefix, on every candidate, and _expand_buildflag_vars, on an
             explicit $OPENSSL_PREFIX.
    Expects: prefix: a directory path, or None/"".
    Returns: True when `<prefix>/include/openssl/ssl.h` exists and libssl sits in
             `<prefix>/lib`, in a multiarch subdirectory of it, or the prefix is `/usr` or
             `/usr/local`.
    Mutates: nothing.
    Fails:   returns False for None or "".
    Errors:  never.
    """
    import glob

    if not (prefix and os.path.isfile(os.path.join(prefix, "include", "openssl", "ssl.h"))):
        return False
    # libssl directly in <prefix>/lib (macOS / brew / opt), in a multiarch
    # subdir (<prefix>/lib/<triplet>/, Debian/Ubuntu), or under a system
    # prefix whose lib dir the linker searches by default (the header being
    # present means the -dev package — and thus the lib — is installed).
    return bool(
        glob.glob(os.path.join(prefix, "lib", "libssl.*"))
        or glob.glob(os.path.join(prefix, "lib", "*", "libssl.*"))
        or prefix in ("/usr", "/usr/local")
    )


def _resolve_openssl_prefix():
    """Does:    finds the OpenSSL install prefix for `${OPENSSL_PREFIX}` expansion in a
             manifest's buildFlags.
    When:    _expand_buildflag_vars, when a flag references OPENSSL_PREFIX and
             $OPENSSL_PREFIX is unset.
    Expects: nothing; it reads $OPENSSL_PREFIX and runs pkg-config and brew when present.
    Returns: the first verified prefix along the ladder `$OPENSSL_PREFIX` env →
             `pkg-config --variable=prefix openssl` → `brew --prefix openssl@3` → the
             well-known dirs `/opt/homebrew/opt/openssl@3`, `/usr/local/opt/openssl@3`,
             `/usr`, `/usr/local`.
    Mutates: nothing.
    Fails:   returns None when OpenSSL is nowhere to be found. A tool that fails to run is
             skipped.
    Errors:  never.

    Each candidate is VERIFIED to actually carry the headers + libs before being accepted
    (so a wrong env value or a bare `/usr` without -dev installed is rejected, not
    silently mis-linked).
    """
    import shutil

    _ok = _is_openssl_prefix
    env = os.environ.get("OPENSSL_PREFIX")
    if _ok(env):
        return env
    for tool, args in (
        ("pkg-config", ["pkg-config", "--variable=prefix", "openssl"]),
        ("brew", ["brew", "--prefix", "openssl@3"]),
    ):
        if shutil.which(tool):
            try:
                r = subprocess.run(args, capture_output=True, text=True)
                if r.returncode == 0 and _ok(r.stdout.strip()):
                    return r.stdout.strip()
            except Exception:
                pass
    for cand in ("/opt/homebrew/opt/openssl@3", "/usr/local/opt/openssl@3", "/usr", "/usr/local"):
        if _ok(cand):
            return cand
    return None


def _anchor_buildflag_paths(flags: list[str], base: Path) -> list[str]:
    """Does:    resolves RELATIVE `-I` / `-L` paths in a manifest's buildFlags against the
             module folder that DECLARED them, not the process cwd.
    When:    driver/module_build.compile_module, on the module's own flags and on each
             dependency's, before they are merged.
    Expects: flags: one list of flags (compiler or linker). base: the declaring module's
             folder.
    Returns: a new list: each relative `-I<p>` / `-L<p>` rewritten to the resolved
             `base/p`; absolute paths, `$`-prefixed paths, a bare `-I`/`-L` and every
             other flag unchanged.
    Mutates: nothing; the input list is left as it was.
    Fails:   never.
    Errors:  never.

    SQLite's manifest carries `-I./SQLiteCpp/include`. Module builds run from
    `bootstrap/`, so a cwd-relative path resolved to `bootstrap/SQLiteCpp/include` and the
    header was never found. A manifest describes ITS OWN module, so its relative paths can
    only sensibly mean "relative to this module" — anchoring them here makes that true and
    makes a manifest independent of where the compiler happens to be invoked from.

    Applied per-source: a dependency's flags anchor at the DEPENDENCY's folder, so a
    consumer inherits paths that still point at the dep's own tree. Absolute paths and
    non-path flags pass through untouched; `${VAR}` forms are expanded later, and an
    unexpanded `$` is left alone so the anchoring cannot corrupt it.
    """
    out: list[str] = []
    for f in flags:
        for opt in ("-I", "-L"):
            if f.startswith(opt) and len(f) > len(opt):
                p = f[len(opt) :]
                if not p.startswith("$") and not os.path.isabs(p):
                    f = f"{opt}{(base / p).resolve()}"
                break
        out.append(f)
    return out


# Flags whose ARGUMENT is a separate argv entry. `-framework Accelerate` is ONE
# logical flag written as TWO tokens, and that distinction is invisible to a
# per-token de-dup.
#
# The joined spellings (`-F/opt/x`, `-isystem/opt/x`) are single tokens and are
# matched by EQUALITY here, so they fall through to the ordinary path — which is
# correct, since a joined flag carries its own argument.
_ARG_TAKING_FLAGS: frozenset[str] = frozenset(
    {
        "-framework",
        "-weak_framework",
        "-F",
        "-isystem",
        "-iquote",
        "-idirafter",
        "-arch",
        "-u",
        "-Xlinker",
        "-Xpreprocessor",
    }
)


def _dedup_flags(flags: list) -> list:
    """Does:    removes duplicate flags by LOGICAL flag, in order, keeping a separated
             argument attached to the flag that owns it.
    When:    driver/module_build.compile_module, on the merged compiler and linker flags;
             also tests/test_buildflag_merge.py.
    Expects: flags: a list of flag tokens.
    Returns: a new list with the first occurrence of each flag, a flag in
             _ARG_TAKING_FLAGS de-duplicated on the (flag, argument) pair. Such a flag
             as the last token, with no argument after it, is treated as an ordinary flag.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A per-token `dict.fromkeys` silently corrupts a two-token flag. Two
    dependencies naming different frameworks merged to:

        ['-framework','Accelerate','-framework','Metal']
            -> ['-framework','Accelerate','Metal']

    …and `Metal` is then a bare INPUT FILE to clang, not a framework. Only
    `AdvancedMath` declares a framework today, which is the sole reason this has
    never fired; adding a second framework anywhere in a dependency graph is all
    it would take. Merging more flags from more sources, as transitive propagation
    does, is exactly the condition that triggers it.

    De-duping on the PAIR also keeps the honest case working: the same
    `-framework Accelerate` arriving from three dependencies still collapses to
    one.
    """
    out: list = []
    seen: set = set()
    i = 0
    n = len(flags)
    while i < n:
        f = flags[i]
        if f in _ARG_TAKING_FLAGS and i + 1 < n:
            key = (f, flags[i + 1])
            if key not in seen:
                seen.add(key)
                out.append(f)
                out.append(flags[i + 1])
            i += 2
            continue
        if f not in seen:
            seen.add(f)
            out.append(f)
        i += 1
    return out


#
# A manifest's `buildFlags` are spliced verbatim into argv with no validation of
# any kind. Both the `compiler` AND the `linker` list reach the COMPILE line
# (see the splice below `includes +`), so a flag hidden under `"linker"` still
# reaches `clang++ -c` — a denylist that inspects only one key is defeated by
# moving one character.
#
# The flags below execute code in the toolchain, or inject arbitrary content
# into the victim's translation unit, and they have zero legitimate use in
# `.ev` development. `-fplugin` is arbitrary code execution at the developer's
# build time, as the developer's user, with no C++ required. The sanctioned way
# to reach native code is `FOREIGN BIND` plus a separately-compiled
# `nativeSources` TU — never a raw toolchain flag.
#
# BAN-FOR-ALL, including the root manifest: a root-only exemption is a hole with
# a trivial key, since any attacker-influenced manifest can claim to be a root.
# It costs nothing — a sweep of every manifest in the tree (23 carrying
# buildFlags) found ZERO violations; the real corpus is entirely `-I`/`-L`/`-l`
# /`-D`, which is Layer B's business, not this one.
#
# `-Wl,*` bans with no loss: the one linker directive with a legitimate need is
# `-rpath`, and it is already driver-owned (`_soname_args` + the per-dependency
# rpath entries synthesized at link time). The driver already emits what a
# manifest would otherwise have to ask for.
#
# PREFIX-MATCHED, not `(=|$)`-anchored: clang accepts the JOINED spelling
# `-imacros/tmp/evil.h` with no separator at all, and a pattern requiring one
# lets it straight through. That was measured, not reasoned.
#
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_BANNED_BUILDFLAGS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("translation-unit injection", re.compile(r"^-(include|imacros)")),
    ("clang internal option",      re.compile(r"^-X")),          # -Xclang, -Xlinker, any -X*
    ("compiler plugin",            re.compile(r"^-fplugin")),
    ("plugin load",                re.compile(r"^-load$")),      # the arg after `-Xclang`
    ("linker pass-through",        re.compile(r"^-Wl,")),
    ("response file",              re.compile(r"^@")),           # ANCHORED — `openssl@3` is a live path
    ("toolchain directory",        re.compile(r"^-B")),
    ("linker selection",           re.compile(r"^-fuse-ld")),
    ("spec file",                  re.compile(r"^-specs")),
)
# fmt: on


def _banned_buildflag(flag: str) -> str | None:
    """Does:    looks up why a build flag is banned, against _BANNED_BUILDFLAGS.
    When:    _reject_banned_buildflags, for every flag; also tests/test_buildflag_merge.py.
    Expects: flag: one flag token.
    Returns: the reason of the first pattern that matches; None when no pattern does.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Shared by both check sites so the parse-time and post-expansion passes can never
    disagree about what a ban is.
    """
    for reason, rx in _BANNED_BUILDFLAGS:
        if rx.search(flag):
            return reason
    return None


def _reject_banned_buildflags(build_flags, source: str, *, expanded: bool) -> None:
    """Does:    rejects a banned flag in either the compiler or the linker list.
    When:    driver/manifests._parse_module_deps (at parse, expanded=False) and
             driver/module_build.compile_module (after _expand_buildflag_vars,
             expanded=True).
    Expects: build_flags: a BuildFlags, or anything carrying `compiler`/`linker` lists.
             source: the file the diagnostic is reported against. expanded: whether the
             flags have already been through variable expansion, for the message.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no flag is banned.
    Errors:  E9051 on the first banned flag, fatal, so the build fails; with no CES engine
             active, a ValueError carrying E9051.

    Called TWICE, and both calls are load-bearing:

      * at PARSE, on the literal manifest text — catches the ordinary case with a
        location the developer can act on (the manifest that declared it);
      * after `_expand_buildflag_vars`, on the post-expansion strings — the
        AUTHORITATIVE check. `os.path.expandvars` runs over every flag, so a
        manifest reading `"${EVIL}"` with `EVIL=-fplugin=/tmp/x.dylib` is a
        banned flag wearing a hat. It passes the parse check and is caught only
        here. **A ban that runs only before expansion is security theatre** —
        that is measured (X2), not assumed.
    """
    for key in ("compiler", "linker"):
        for flag in getattr(build_flags, key, None) or []:
            reason = _banned_buildflag(str(flag))
            if reason is None:
                continue
            where = "after variable expansion" if expanded else "in the manifest"
            if ces._ces:
                ces._ces.report_fatal(
                    9051,
                    source,
                    0,
                    0,
                    detail=(
                        f"buildFlags.{key} carries {flag!r} ({reason}), {where}. "
                        f"This flag can execute code or inject source at build "
                        f"time. Declare native code with FOREIGN BIND and a "
                        f"nativeSources translation unit instead."
                    ),
                )
            raise ValueError(
                f"E9051: banned build flag {flag!r} ({reason}) in buildFlags.{key} of {source}"
            )


def _expand_buildflag_vars(build_flags):
    """Does:    expands `${OPENSSL_PREFIX}` (and any env var) in the merged buildFlags.
    When:    driver/module_build.compile_module, after the flags are merged and
             de-duplicated, before the post-expansion ban check; also
             tests/test_native_prefix_override.py.
    Expects: build_flags: the merged BuildFlags.
    Returns: nothing.
    Mutates: build_flags.compiler and build_flags.linker, each replaced by its expanded
             list; os.environ["OPENSSL_PREFIX"], set to the prefix found, when a flag
             references OPENSSL_PREFIX.
    Fails:   an unknown variable is left unexpanded, as os.path.expandvars does.
    Errors:  E9043 when a flag references OPENSSL_PREFIX and $OPENSSL_PREFIX names no
             OpenSSL install, or is unset and discovery finds none; fatal, so the build
             fails. With no CES engine active, an EnvironmentError.

    The OpenSSL discovery ladder runs ONLY when a flag actually references
    `OPENSSL_PREFIX` — so the kernel and other non-network modules never require OpenSSL,
    and a box without it still builds them (relocate cost inward). The env var is the
    override; discovery is the default, so the common case needs no configuration. An
    explicit $OPENSSL_PREFIX is checked and never silently replaced by discovery.
    """
    refs_ssl = any("OPENSSL_PREFIX" in f for f in (*build_flags.compiler, *build_flags.linker))
    if refs_ssl:
        # An explicit $OPENSSL_PREFIX is the developer's choice, so it is checked
        # and never silently replaced by discovery; a wrong one is E9043 here
        # rather than a header-not-found from clang later. Unset, discovery runs.
        override = os.environ.get("OPENSSL_PREFIX")
        if override:
            prefix = override if _is_openssl_prefix(override) else None
        else:
            prefix = _resolve_openssl_prefix()
        if prefix is None:
            # 9043: OpenSSL missing. Location-less like 9024 — the fault is a
            # missing system library, not a place in the developer's source.
            # NOT SyntaxError: that type makes the top-level handler print
            # "error: parse error", blaming the dev's .ev for a missing install.
            if ces._ces:
                ces._ces.report_fatal(
                    9043,
                    "",
                    0,
                    0,
                    situation="openssl",
                    detail=(
                        f"$OPENSSL_PREFIX is {override}, which holds no "
                        "include/openssl/ssl.h and libssl · point it at an "
                        "OpenSSL install, or unset it to search"
                        if override
                        else "macOS: brew install openssl@3 · "
                        "Linux: apt-get install libssl-dev · "
                        "or set $OPENSSL_PREFIX to an existing install"
                    ),
                )
            raise EnvironmentError(
                "OpenSSL not found: a dependency's buildFlags reference "
                "${OPENSSL_PREFIX} but no OpenSSL install was located. Set "
                "$OPENSSL_PREFIX, or install OpenSSL (pkg-config openssl / "
                "brew install openssl@3 / apt-get install libssl-dev)."
            )
        os.environ["OPENSSL_PREFIX"] = prefix
    build_flags.compiler = [os.path.expandvars(f) for f in build_flags.compiler]
    build_flags.linker = [os.path.expandvars(f) for f in build_flags.linker]
