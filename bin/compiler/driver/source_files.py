# compiler/driver/source_files.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Finding a module's `.ev` source files, in parse order, and keeping every one of them
inside the project (E9052). A build concern rather than a parse one, so it lives in the
driver; the parse driver receives the list."""

from __future__ import annotations

from pathlib import Path

from compiler.driver.dependencies import _reject_escaping_read


def _collect_ev_files(folder: Path) -> list[Path]:
    """Does:    lists a module's `.ev` source files in parse order: interfaces.ev, enums.ev,
             structs.ev first, then the rest alphabetically.
    When:    driver/module_build.py, before parsing a module; the kernel path relies on it
             too (driver/kernel_paths.py).
    Expects: folder: the module folder. Its sources sit in `<folder>/src/` when that
             directory exists, otherwise in the folder itself.
    Returns: the files as Paths; empty when the scanned directory holds no `.ev` file. Only
             names starting with a letter are kept.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E9052, fatal, so the build fails, when the scanned directory or any file in it
             resolves outside `folder` (_reject_escaping_read); a ValueError instead when no
             CES engine is live.

    Discovery is single-level (a flat glob, never recursive). New-layout modules
    keep their sources under `<folder>/src/`; if that directory exists the glob
    scans `src/`, otherwise it scans the module root exactly as before. The
    `src/` gate is what keeps every flat folder (kernel, smokes, negatives,
    kernel_probe, unmigrated modules) on the identical path → byte-identical emit.

    Editor crud is filtered: Emacs lockfiles (`.#name`), Emacs autosaves
    (`#name#`), and dotfiles (`.foo`) all have `.ev` substrings or suffixes
    that would otherwise be picked up by the glob. Real source files start
    with a letter per the I.N.g naming rules, so a leading letter filter is safe.

    The scan is contained against `folder`, and the DIRECTORY check is not
    redundant with the file check — `is_dir()` returns true THROUGH a symlink, so
    a symlinked `src/` moves the entire scan outside the module while every file
    it yields still looks like a child of `scan_dir`. A per-file check alone
    passes all of them. Both checks run BEFORE `read_text()` at the call site,
    so an escaping file is never opened — that is the security property; the
    diagnostic is only how it is reported.
    """
    src_dir = folder / "src"
    scan_dir = src_dir if src_dir.is_dir() else folder
    _reject_escaping_read(
        scan_dir, folder, "the module's source directory", scan_dir.name, str(folder)
    )
    priority_names = {"interfaces.ev": 0, "enums.ev": 1, "structs.ev": 2}
    all_ev = [f for f in sorted(scan_dir.glob("*.ev")) if f.name and f.name[0].isalpha()]
    for _f in all_ev:
        _reject_escaping_read(_f, folder, "a source file", _f.name, str(_f))
    priority = sorted(
        [f for f in all_ev if f.name in priority_names], key=lambda p: priority_names[p.name]
    )
    rest = [f for f in all_ev if f.name not in priority_names]
    return priority + rest
