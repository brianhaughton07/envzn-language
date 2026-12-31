#!/usr/bin/env python3
# epm/tools/probe_toolchain.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Probe the toolchain named in build-config.json `requires`.

Emits one `name|path|version|min|optional|ok|hint` line per requirement for install.sh; `hint`
is the install command a requirement names for when it is missing or too old.
Checks VERSIONS, not presence — a too-old clang fails deep inside a build at
`-std=c++20` or on `char8_t`, with an error that reads as a compiler bug.

It also enforces COHERENCE, which presence-checking cannot see:
  · clang and llc must share a MAJOR version. Apple clang 21 IR into Homebrew
    llc 22 crashes in AArch64FunctionInfo with no source location.
  · `ld` is RESOLVED (xcrun -f ld), never taken from PATH. Homebrew clang has no
    pinned toolchain and picks the first ld it finds; on the dev machine that is
    Anaconda's ld64-530 (2022), which rejects the DWARF 5 both clangs emit.
Both measured 2026-09-03.

The Data Science Group, LLC (c) 2026
SPDX-License-Identifier: MIT
"""
from __future__ import annotations
import json, re, shutil, subprocess, sys
from pathlib import Path


def run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception:
        return ""


def version_of(text: str) -> str:
    """The tool's version. The ld TAG is matched FIRST, deliberately.

    `ld -v` prints `PROJECT:ld-1267` on line 1 and then
    `configured to support archs: ... armv8.1m.main ...` on line 3 — a greedy
    dotted-version pattern happily returns "8.1" from the ARCH LIST and reports a
    current linker as ancient. Found the first time this ran, 2026-09-03."""
    m = re.search(r"(ld64-\d+|ld-\d+)", text)
    if m:
        return m.group(1)
    m = re.search(r"(\d+\.\d+(?:\.\d+)?)", text)
    return m.group(1) if m else ""


def ge(have: str, want: str) -> bool:
    """Compare dotted versions, or ld-NNNN tags."""
    if not have or not want:
        return bool(have)
    hl, wl = re.findall(r"\d+", have), re.findall(r"\d+", want)
    if not hl or not wl:
        return True
    return [int(x) for x in hl] >= [int(x) for x in wl[:len(hl)]]


def major(v: str) -> str:
    m = re.match(r"(\d+)", v)
    return m.group(1) if m else ""


def main() -> int:
    rows, seen = [], {}

    # WHICH SET, decided first, because it decides what the rest of this report
    # is even about. Probing PATH and then rendering the track's compilers into
    # platform.mk produced a report that contradicted the build: it said clang
    # 21 while every object was built by clang 22. A check that describes tools
    # the build does not use is worse than no check — it is a check that agrees
    # with you while being wrong. (2026-09-04.)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    empty = {"name": "", "bin": "", "cc": "", "cxx": "", "llc": "", "why": []}

    # A MISSING evbuild.py IS OUR PACKAGING ERROR, NOT A BROKEN MACHINE, and the
    # two must not print the same sentence. A bare `except Exception` here used
    # to swallow the ImportError and report "NO USABLE SET — see
    # toolchains._order", which sends the reader off to inspect a toolchain that
    # is very likely fine. Measured 2026-09-21: copying this file to a scratch
    # directory WITHOUT evbuild.py beside it produced exactly that message on a
    # machine carrying a working LLVM 22 — and it is a realistic shipping
    # mistake, because `epm/tools/` reached the published payload only after the
    # omission broke a build from a clone.
    try:
        from evbuild import select_track, load_config
    except ImportError as exc:
        print(f"probe_toolchain: cannot import evbuild ({exc}). It must sit "
              f"beside this file, in {Path(__file__).resolve().parent}",
              file=sys.stderr)
        rows.append("toolchain||INCOMPLETE TOOLING — evbuild.py is missing "
                    "beside probe_toolchain.py; this is a packaging fault, not "
                    "your machine|||0")
        select_track = None

    # The PLATFORM-RESOLVED config, from the same loader evbuild uses. Parsing the
    # JSON here gave this probe the macOS values on every machine (2026-10-08).
    if select_track is None:
        cfg = json.loads(Path(sys.argv[1]).read_text())
    else:
        cfg = load_config(Path(sys.argv[1]))

    if select_track is None:
        track = empty
    else:
        # Selection itself may still fail on a genuinely unusable machine; that
        # IS the "no usable set" case, and it keeps the message that names the
        # preference order to check.
        try:
            track = select_track(cfg)
        except Exception as exc:                       # noqa: BLE001 — reported, not hidden
            print(f"probe_toolchain: selecting a toolchain failed: {exc}",
                  file=sys.stderr)
            track = empty
        if track.get("name"):
            rows.append(f"toolchain|{track['bin'] or '(PATH)'}|{track['name']}|||1")
            for w in track.get("why", []):
                rows.append(f"  skipped|{w}|||1|1")
        else:
            rows.append("toolchain||NO USABLE SET — see toolchains._order|||0")

    # The track's own binaries are what the build will run, so they are what
    # gets version-checked. Only these three move; everything else (make,
    # pkg-config, the linker) is outside any track.
    _from_track = {"clang": track.get("cc"), "clang++": track.get("cxx"),
                   "llc": track.get("llc")}

    for name, spec in cfg.get("requires", {}).items():
        opt = "1" if spec.get("optional") else "0"
        path = _from_track.get(name) or ""
        if path and not Path(path).exists():
            path = ""
        if not path and spec.get("resolve"):
            path = run(spec["resolve"].split()) or ""
            path = path if path and Path(path).exists() else ""
        for d in ([] if path else spec.get("dirs", [])):
            # A config-named directory wins over PATH: llc lives in the LLVM
            # install, not on PATH, and taking a PATH llc would defeat the
            # major-version match below.
            cand = Path(d.replace("${llvm.bin}", cfg.get("llvm", {}).get("bin", ""))) / spec["probe"][0]
            if cand.exists():
                path = str(cand)
                break
        hint = spec.get("hint", "")
        if not path and spec.get("candidates"):
            # Several names for one tool, as make is on macOS: `make` is Apple's
            # GNU make 3.81 and a newer one is `gmake`. The first new enough wins;
            # if none is, the first found is reported, so the row names what is
            # there and why it is refused.
            found = []
            for cand in spec["candidates"]:
                p = shutil.which(cand)
                if p:
                    found.append((p, version_of(run([p] + spec["probe"][1:]))))
            good = [f for f in found if ge(f[1], spec.get("min", ""))]
            if good or found:
                path, ver = (good or found)[0]
                ok = "1" if good else "0"
                seen[name] = ver
                rows.append(f"{name}|{path}|{ver or 'unknown'}|{spec.get('min','')}|{opt}|{ok}|{hint}")
                continue
        if not path:
            path = shutil.which(spec["probe"][0]) or ""
        if not path:
            rows.append(f"{name}||not found|{spec.get('min','')}|{opt}|0|{hint}")
            continue
        ver = version_of(run([path] + spec["probe"][1:]))
        ok = "1" if ge(ver, spec.get("min", "")) else "0"
        seen[name] = ver
        rows.append(f"{name}|{path}|{ver or 'unknown'}|{spec.get('min','')}|{opt}|{ok}|{hint}")

    # coherence: the .ll producer and consumer must share a major version.
    # A PREFIX track already guarantees this by construction — its cc and llc
    # come out of one directory — so the check is only meaningful when the tools
    # were resolved independently.
    if (not track.get("bin")) and cfg.get("llvm", {}).get("requireMajorMatch") \
            and seen.get("llc") and seen.get("clang"):
        if major(seen["llc"]) != major(seen["clang"]):
            # ADVISORY today, fatal once a module emits .ll. Nothing does yet, and
            # the C++ path is unaffected by the mismatch — but the moment an .ll
            # unit exists this is a hard crash in llc with no source location, so
            # it is reported loudly now rather than discovered then.
            rows.append(
                f"llvm-match|(advisory until .ll ships)|clang {seen['clang']} vs llc "
                f"{seen['llc']} — MAJOR MISMATCH, .ll units will crash llc||1|0")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
