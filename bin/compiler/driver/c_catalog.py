# compiler/driver/c_catalog.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The driver's half of the C catalog check (c-signature-catalog-design.md §3).

`<module>/build/c-catalog.json` is made before evc runs: by epm, by `make kernel`, and
by every harness that invokes evc on a module. evc only reads it. A module build that
finds no catalog, one it cannot read, or one of an older schema stops with E9064
(Brian, 2026-10-20). The analyzer compares each FOREIGN BIND with it
(`analyze/foreign_bind_diagnostics.check_against_c_catalog`).

`EV_C_CATALOG=report` is the census switch: the analyzer records its findings rather
than failing, and `write_census` puts them in `<module>/build/c-catalog-census.tsv`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from compiler.common import ces
from compiler.common.c_catalog import SCHEMA

CENSUS_HEADER = ("module", "file", "line", "name", "rule", "code", "position", "detail")


def catalog_path(folder: Path) -> Path:
    return folder / "build" / "c-catalog.json"


def _refuse(folder: Path, manifest, why: str) -> None:
    path = catalog_path(folder)
    detail = (
        f"{path}: {why}. It is made before evc runs (epm build, make kernel); "
        f"make it with `python3 epm/tools/c_catalog.py {folder} --force`"
    )
    # Reported only inside a CES session (the evc CLI), where report_fatal stops the build.
    if ces._ces:
        ces._ces.report_fatal(9064, str(folder / f"{manifest.name}.json"), 0, 0, detail=detail)
    raise ValueError(f"E9064 {detail}")


def load_c_catalog(folder: Path, manifest) -> None:
    """Load the module's catalog onto `manifest`, or stop the build with E9064."""
    path = catalog_path(folder)
    if not path.is_file():
        _refuse(folder, manifest, "no C catalog")
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        _refuse(folder, manifest, f"the C catalog cannot be read ({e})")
    if not isinstance(catalog, dict) or catalog.get("schema") != SCHEMA:
        found = catalog.get("schema") if isinstance(catalog, dict) else None
        _refuse(
            folder,
            manifest,
            f"the C catalog is schema {found}; this compiler reads schema {SCHEMA}. "
            f"Delete it and rebuild",
        )
    manifest.c_catalog = catalog
    manifest.c_catalog_report = os.environ.get("EV_C_CATALOG", "") == "report"


def write_census(folder: Path, manifest) -> None:
    """In report mode, write every finding as one row of the module's census."""
    if not manifest.c_catalog_report:
        return
    module = (manifest.c_catalog or {}).get("module", manifest.name)
    lines = ["\t".join(CENSUS_HEADER)]
    for row in manifest.c_catalog_findings:
        file, line, f = row[0], row[1], row[2]
        try:
            file = str(Path(file).resolve().relative_to(folder.resolve()))
        except ValueError:
            pass
        position = "" if f.index is None else ("return" if f.index < 0 else str(f.index))
        code = "" if f.code is None else str(f.code)
        detail = f.detail.replace("\t", " ").replace("\n", " ")
        lines.append(
            "\t".join((module, file, str(line), f.name, f.rule.label, code, position, detail))
        )
    out = folder / "build" / "c-catalog-census.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
