# compiler/driver/c_catalog.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The driver's half of the C catalog check.

`<module>/build/c-catalog.json` is made before evc runs: by epm, by `make kernel`, and
by every harness that invokes evc on a module. evc only reads it. A module build that
finds no catalog, one it cannot read, or one of an older schema stops with E9064.
The analyzer compares each FOREIGN BIND with it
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
    """Does:    names the file a module's C catalog lives in: `<folder>/build/c-catalog.json`.
    When:    load_c_catalog, reading the catalog, and _refuse, naming it in the E9064 detail.
    Expects: folder: the module's folder.
    Returns: the path; whether the file exists is not checked.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return folder / "build" / "c-catalog.json"


def _refuse(folder: Path, manifest, why: str) -> None:
    """Does:    stops a module build whose C catalog is missing, unreadable or of another schema,
             and tells the developer how to make it.
    When:    load_c_catalog, on each of its three refusals.
    Expects: folder: the module's folder. manifest: the module's manifest; its `name` names
             the manifest file the diagnostic points at. why: what is wrong, as a clause.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E9064 inside a CES session (the evc CLI), fatal, so the build fails. Outside
             one, a ValueError whose message starts `E9064`.
    """
    path = catalog_path(folder)
    detail = (
        f"{path}: {why}. epm build and make regenerate it before every build, so evc was "
        f"run without them; build through `epm build`, or run "
        f"`python3 epm/tools/c_catalog.py {folder}` first"
    )
    # Reported only inside a CES session (the evc CLI), where report_fatal stops the build.
    if ces._ces:
        ces._ces.report_fatal(9064, str(folder / f"{manifest.name}.json"), 0, 0, detail=detail)
    raise ValueError(f"E9064 {detail}")


def load_c_catalog(folder: Path, manifest) -> None:
    """Does:    reads the module's C catalog onto `manifest`, or stops the build with E9064.
    When:    driver/module_build.compile_module, after the manifest is read and before any
             file is parsed, so every FOREIGN BIND can be checked against the catalog.
    Expects: folder: the module's folder. manifest: its loaded manifest.
    Returns: nothing.
    Mutates: manifest.c_catalog, set to the parsed catalog; manifest.c_catalog_report, True
             when the environment variable EV_C_CATALOG is `report`.
    Fails:   never; each failure is an error.
    Errors:  E9064 (through _refuse) when the file is absent, cannot be read or parsed, is
             not a JSON object, or carries a `schema` other than this compiler's SCHEMA; it
             is fatal, so the build fails. Outside a CES session, a ValueError instead.
    """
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
            f"the C catalog is schema {found}; this compiler reads schema {SCHEMA}",
        )
    manifest.c_catalog = catalog
    manifest.c_catalog_report = os.environ.get("EV_C_CATALOG", "") == "report"


def write_census(folder: Path, manifest) -> None:
    """Does:    in report mode, writes every C catalog finding as one tab-separated row of
             `<folder>/build/c-catalog-census.tsv`, under a header row.
    When:    driver/module_build.compile_module, after the module's source set is checked.
    Expects: folder: the module's folder. manifest: its manifest, already through
             load_c_catalog, with `c_catalog_findings` as (file, line, finding) rows.
    Returns: nothing.
    Mutates: creates `<folder>/build/` if needed and overwrites the census file.
    Fails:   does nothing when the census switch (`EV_C_CATALOG=report`) is off. A finding
             whose file lies outside `folder` keeps its path as given rather than a
             relative one.
    Errors:  none of its own; an OSError writing the file propagates.

    The module column is the catalog's own `module`, falling back to the manifest name. The
    position column is empty for no index, `return` for a negative one, else the index;
    tabs and newlines in the detail become spaces so a row stays one line.
    """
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
