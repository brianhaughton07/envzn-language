# compiler/driver/source_files.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Finding a module's `.ev` source files, in parse order, and keeping every one of them
inside the project (E9052). A build concern rather than a parse one, so it lives in the
driver; the parse driver receives the list. Moved out of module_driver.py in Phase 4 of
11 of the compiler stage restructure."""

from __future__ import annotations

from pathlib import Path

from compiler.driver.dependencies import _reject_escaping_read


def _collect_ev_files(folder: Path) -> list[Path]:
    """Return .ev files in parse order: the three grouping files first
    (interfaces.ev → enums.ev → structs.ev), then the per-class files
    alphabetically.

    Discovery is single-level (a flat glob, never recursive). New-layout modules
    keep their sources under `<folder>/src/`; if that directory exists the glob
    scans `src/`, otherwise it scans the module root exactly as before. The
    `src/` gate is what keeps every flat folder (kernel, smokes, negatives,
    kernel_probe, unmigrated modules) on the identical path → byte-identical emit.

    Editor crud is filtered: Emacs lockfiles (`.#name`), Emacs autosaves
    (`#name#`), and dotfiles (`.foo`) all have `.ev` substrings or suffixes
    that would otherwise be picked up by the glob. Real source files start
    with a letter per §17 naming rules, so a leading `[A-Za-z]` filter is
    safe.

    #36a: contained against `folder`, and the DIRECTORY check is not redundant
    with the file check — `is_dir()` returns true THROUGH a symlink, so a
    symlinked `src/` moves the entire scan outside the module while every file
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
