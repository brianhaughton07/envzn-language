# compiler/driver/build_flags.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Manifest build flags: the platform's shared-library shape, the OpenSSL/BLAS prefix lookups,
`${VAR}` expansion, path anchoring, de-duplication, and the banned-flag check. Moved out of
module_driver.py in Phase 3 of 11 of the compiler stage restructure."""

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
    """`lib<name>.dylib` on macOS (Mach-O), `lib<name>.so` on Linux (ELF)."""
    return f"lib{name}." + ("dylib" if _DARWIN else "so")


def _is_openssl_prefix(prefix) -> bool:
    """True when `prefix` carries OpenSSL's headers and libraries."""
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
    """Resolve the OpenSSL install prefix for `${OPENSSL_PREFIX}` expansion in a
    manifest's buildFlags (#33 / public-release §7). Ladder: `$OPENSSL_PREFIX`
    env → `pkg-config --variable=prefix openssl` → `brew --prefix openssl@3` →
    probe well-known dirs. Each candidate is VERIFIED to actually carry the
    headers + libs before being accepted (so a wrong env value or a bare `/usr`
    without -dev installed is rejected, not silently mis-linked). Returns the
    prefix str, or None if OpenSSL is nowhere to be found."""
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


# DEAD-CANDIDATE 2026-11-29 — the compiler's own ${BLAS_PREFIX} discovery is
# platform-BLIND: on macOS it found Homebrew's OpenBLAS, the wrong library for
# the platform. No manifest uses ${BLAS_PREFIX} (AdvancedMath declares BLAS per
# platform in `external-dependencies`, which epm resolves: Accelerate on darwin,
# openblas on linux), so the one place that picks a BLAS is now epm reading the
# JSON. Remove after a clean full-suite run.
# def _resolve_blas_prefix():
#     """Resolve the BLAS/LAPACK install prefix for `${BLAS_PREFIX}` expansion in a
#     manifest's buildFlags — the AdvancedMath `LinearAlgebra` module's Linux path
#     (macOS uses `-framework Accelerate` and never references this placeholder).
#     Mirrors `_resolve_openssl_prefix`: `$BLAS_PREFIX` env → `pkg-config
#     --variable=prefix openblas` → probe well-known dirs. Each candidate is VERIFIED
#     to carry the CBLAS/LAPACKE headers + the OpenBLAS lib before being accepted, so
#     a wrong env value or a bare `/usr` without `-dev` is rejected, not mis-linked.
#     Returns the prefix str, or None if BLAS is nowhere to be found."""
#     import shutil
#     import glob
#     def _ok(prefix):
#         if not prefix:
#             return False
#         # A CBLAS or LAPACKE header must be present (i.e. the -dev package) …
#         if not (os.path.isfile(os.path.join(prefix, "include", "cblas.h"))
#                 or os.path.isfile(os.path.join(prefix, "include", "lapacke.h"))):
#             return False
#         # … alongside libopenblas directly in <prefix>/lib, in a multiarch subdir
#         # (<prefix>/lib/<triplet>/, Debian/Ubuntu), or under a default system prefix.
#         return bool(glob.glob(os.path.join(prefix, "lib", "libopenblas.*"))
#                     or glob.glob(os.path.join(prefix, "lib", "*", "libopenblas.*"))
#                     or prefix in ("/usr", "/usr/local"))
#     env = os.environ.get("BLAS_PREFIX")
#     if _ok(env):
#         return env
#     if shutil.which("pkg-config"):
#         try:
#             r = subprocess.run(["pkg-config", "--variable=prefix", "openblas"],
#                                capture_output=True, text=True)
#             if r.returncode == 0 and _ok(r.stdout.strip()):
#                 return r.stdout.strip()
#         except Exception:
#             pass
#     for cand in ("/usr/local/opt/openblas", "/opt/homebrew/opt/openblas",
#                  "/usr", "/usr/local"):
#         if _ok(cand):
#             return cand
#     return None


def _anchor_buildflag_paths(flags: list[str], base: Path) -> list[str]:
    """Resolve RELATIVE `-I` / `-L` paths in a manifest's buildFlags against the module
    folder that DECLARED them, not the process cwd.

    Bug #274: SQLite's manifest carries `-I./SQLiteCpp/include`. Module builds run from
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
    """Order-preserving de-dup by LOGICAL flag, keeping a separated argument
    attached to the flag that owns it.

    A per-token `dict.fromkeys` silently corrupts a two-token flag. Two
    dependencies naming different frameworks merged to:

        ['-framework','Accelerate','-framework','Metal']
            -> ['-framework','Accelerate','Metal']

    …and `Metal` is then a bare INPUT FILE to clang, not a framework. Only
    `AdvancedMath` declares a framework today, which is the sole reason this has
    never fired; adding a second framework anywhere in a dependency graph is all
    it would take. Found by X3 while measuring the transitive-propagation shape
    (`build-flag-trust-design.md`), where merging more flags from more sources is
    exactly the condition that triggers it.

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
# lets it straight through. That was measured, not reasoned — it is the bypass
# the X2 probe found in this design's own first draft.
#
# Design: docs/specifications-drafted/build-flag-trust-design.md (D1),
# sequenced as step 0 of epm-build-integration-design.md §9.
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
    """The reason `flag` is banned, or None. Shared by both check sites so the
    parse-time and post-expansion passes can never disagree about what a ban is."""
    for reason, rx in _BANNED_BUILDFLAGS:
        if rx.search(flag):
            return reason
    return None


def _reject_banned_buildflags(build_flags, source: str, *, expanded: bool) -> None:
    """Fire E9051 on any banned flag in either key.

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
    """Expand `${OPENSSL_PREFIX}` (and any env var) in the merged buildFlags, in
    place. The OpenSSL discovery ladder runs ONLY when a flag actually references
    `OPENSSL_PREFIX` — so the kernel and other non-network modules never require
    OpenSSL, and a box without it still builds them (relocate cost inward). The
    env var is the override; discovery is the default, so the common case needs
    no configuration."""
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
    # DEAD-CANDIDATE 2026-11-29 — see _resolve_blas_prefix above: BLAS is chosen
    # by epm from the manifest's per-platform `external-dependencies`, never by a
    # platform-blind search here. Remove after a clean full-suite run.
    # # `${BLAS_PREFIX}` — same lazy discover-verify as OpenSSL. Fires ONLY when a
    # # flag references it, so macOS (LinearAlgebra links `-framework Accelerate`,
    # # no placeholder) and every non-numeric module never touch BLAS discovery.
    # refs_blas = any("BLAS_PREFIX" in f
    #                 for f in (*build_flags.compiler, *build_flags.linker))
    # if refs_blas and not os.environ.get("BLAS_PREFIX"):
    #     prefix = _resolve_blas_prefix()
    #     if prefix is None:
    #         # 9043 again, `blas` situation. See the note above on why this is
    #         # not a SyntaxError, and why both libraries share one code.
    #         if ces._ces:
    #             ces._ces.report_fatal(
    #                 9043, "", 0, 0, situation="blas",
    #                 detail="Linux: apt-get install libopenblas-dev liblapacke-dev · "
    #                        "macOS: link -framework Accelerate instead of "
    #                        "${BLAS_PREFIX} · or set $BLAS_PREFIX")
    #         raise EnvironmentError(
    #             "BLAS/LAPACK not found: a module's buildFlags reference "
    #             "${BLAS_PREFIX} but no OpenBLAS/LAPACKE install was located. Set "
    #             "$BLAS_PREFIX, or install it (pkg-config openblas / apt-get "
    #             "install libopenblas-dev liblapacke-dev). On macOS use "
    #             "`-framework Accelerate` instead of ${BLAS_PREFIX}.")
    #     os.environ["BLAS_PREFIX"] = prefix
    build_flags.compiler = [os.path.expandvars(f) for f in build_flags.compiler]
    build_flags.linker = [os.path.expandvars(f) for f in build_flags.linker]
