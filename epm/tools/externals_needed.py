#!/usr/bin/env python3
# epm/tools/externals_needed.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Which external C libraries the modules in this tree need, and which are missing.

install.sh's question, answered from the DECLARATIONS rather than from a list in the
installer. Every module states its C libraries in its manifest's
`external-dependencies`; build-config.json's `nativeDeps` registry says how to find
each one and what each package manager calls it. This reads both, for THIS platform,
and prints one line per library:

    <package>|<present|missing|unknown>|<packages to install>|<modules that need it>

A declaration that needs nothing installed is left out: `form: source` (the code ships
in the module, as SQLite's does), `link: system` (pthread) and `link: framework`
(Accelerate, part of macOS). `unknown` means the registry has no entry, or no package
name for this manager; install.sh reports it rather than guessing.

Why this exists (2026-10-08): install.sh acquired OpenSSL and PCRE2 by name and nothing
else, and install2.sh checked only the base workspace, so OpenBLAS, which AdvancedMath
declares for Linux, was never offered and data-science failed to build on Ubuntu.

Usage: externals_needed.py <repo-root> <brew|apt|dnf|pkg>
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evbuild import host_platform, load_config  # noqa: E402

SKIP_FORMS = {"source"}
SKIP_LINKS = {"system", "framework"}


def declarations(root: Path):
    """(module, flattened declaration) for every member of every workspace here."""
    for ws in sorted(root.glob("*-workspace.json")):
        for member in json.loads(ws.read_text()).get("members", []):
            manifest = root / member / f"{Path(member).name}.json"
            if not manifest.exists():
                continue
            for dep in json.loads(manifest.read_text()).get("external-dependencies", []):
                flat = {k: v for k, v in dep.items() if k != "platforms"}
                plat = (dep.get("platforms") or {})
                if plat and host_platform() not in plat:
                    continue          # declared for other platforms only
                flat.update(plat.get(host_platform(), {}))
                yield Path(member).name, flat


def present(entry: dict) -> bool:
    """pkg-config first, then the registry's header + library under each candidate prefix.
    Multiarch layouts (Debian's include/<triplet>/, lib/<triplet>/) are searched too."""
    pc = entry.get("pkgConfig")
    if pc and shutil.which("pkg-config"):
        if subprocess.run(["pkg-config", "--exists", pc]).returncode == 0:
            return True
    verify = entry.get("verify") or {}
    header, lib = verify.get("header", ""), verify.get("lib", "")
    prefixes = list(entry.get("candidates", []))
    brew = shutil.which("brew")
    if brew and entry.get("brew"):
        r = subprocess.run([brew, "--prefix", entry["brew"]], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            prefixes.insert(0, r.stdout.strip())
    for p in prefixes:
        hdr_ok = not header or any(
            glob.glob(str(Path(p) / g)) for g in (header, header.replace("include/", "include/*/", 1)))
        lib_ok = not lib or any(
            glob.glob(str(Path(p) / g)) for g in (lib, lib.replace("lib*/", "lib*/*/", 1)))
        if hdr_ok and lib_ok:
            return True
    return False


def main() -> int:
    root, manager = Path(sys.argv[1]).resolve(), sys.argv[2]
    registry = load_config(root / "epm" / "build-config.json").get("nativeDeps", {})
    needed: dict[str, list[str]] = {}
    for module, dep in declarations(root):
        if dep.get("form") in SKIP_FORMS or dep.get("link") in SKIP_LINKS:
            continue
        needed.setdefault(dep.get("package", "?"), []).append(module)
    for package, modules in sorted(needed.items()):
        entry = registry.get(package)
        pkgs = ((entry or {}).get("packages") or {}).get(manager, [])
        if entry is None or not pkgs:
            status = "present" if entry is not None and present(entry) else "unknown"
        else:
            status = "present" if present(entry) else "missing"
        print(f"{package}|{status}|{' '.join(pkgs)}|{','.join(sorted(set(modules)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
