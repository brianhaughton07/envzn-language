# compiler/analyze/symbol_json.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Symbol export for `--symbols-out` — DESIGN_QUEUE #30 Phase 4 (§6.2).

The editor half of the toolchain needs to answer "where is this declared?" and
"what is in this file?". Every declaration already carries `name`, `line`, `col`
and `source_file`, and `SymbolTables` already indexes them across the module and
its deps — so this is a projection, not an analysis. It runs off the SAME
`--lint` invocation that produces diagnostics, which is why go-to-def costs no
extra compiler run.

THE COORDINATE CONTRACT is `diagnostic_json`'s, deliberately and by reuse:

    internal   line 1-based, column 1-based, in UNICODE CODE POINTS
    exported   line 0-based, character 0-based, in UTF-16 CODE UNITS (LSP)

A second hand-rolled conversion is exactly how two coordinate systems drift, so
`_pos` below is imported, not reimplemented. What this module does NOT do is
emit LSP `DocumentSymbol` objects: those need an END position for every
declaration, and the front end records where a declaration STARTS, not where its
body closes. Inventing an end here would be a guess wearing a schema; the
consumer composes the shape it needs from honest facts.
"""

from __future__ import annotations

import json
from typing import Any
from compiler.common.supertype_edges import parent_refs, class_interface_refs

SCHEMA_VERSION = 1

# Declaration tables on `SymbolTables`, and the kind each one exports as.
_TABLES = (
    ("classes", "class"),
    ("interfaces", "interface"),
    ("structs", "struct"),
    ("enums", "enum"),
    ("groups", "group"),
    ("unions", "union"),
)


def _pos(path: str, line: int, col: int) -> dict:
    """One LSP Position, through the diagnostic path's tested converter."""
    from compiler.common.diagnostic_json import _pos as diagnostic_pos

    return diagnostic_pos(path, line, col)


def _type_name(tref: Any) -> str | None:
    """The bare name of a declared type, or None.

    Only the NAME travels: a full type rendering is the emitter's job, and a
    consumer looking up `Dictionary` does not want `Dictionary[String, int32]`.
    """
    if tref is None:
        return None
    for attr in ("name", "base", "base_name"):
        val = getattr(tref, attr, None)
        if isinstance(val, str) and val:
            return val
    return None


def _member(decl: Any, kind: str, file: str) -> dict | None:
    name = getattr(decl, "name", None)
    line = int(getattr(decl, "line", 0) or 0)
    if not name or not line:
        return None  # unlocatable: exporting it helps nobody
    col = int(getattr(decl, "col", 0) or 0) or 1
    out = {
        "name": name,
        "kind": kind,
        "position": _pos(file, line, col),
    }
    declared = _type_name(getattr(decl, "type", None) or getattr(decl, "return_type", None))
    if declared:
        out["type"] = declared
    return out


def _members(decl: Any, file: str) -> list[dict]:
    out: list[dict] = []
    for attr, kind in (
        ("methods", "method"),
        ("fields", "field"),
        ("cases", "enum-case"),
        ("members", "member"),
    ):
        for child in getattr(decl, attr, None) or ():
            member = _member(child, kind, file)
            if member:
                out.append(member)
    out.sort(key=lambda m: (m["position"]["line"], m["position"]["character"]))
    return out


def _declaration(
    name: str, decl: Any, kind: str, symbols: Any, dep_files: dict[str, str] | None = None
) -> dict | None:
    file = getattr(decl, "source_file", "") or ""
    line = int(getattr(decl, "line", 0) or 0)
    module = (getattr(symbols, "declared_in", {}) or {}).get(
        name, getattr(symbols, "current_module", "")
    )
    if not file:
        # A DEP declaration. `parse_headers_file` gives it a line but no
        # `source_file`, and its line is relative to the `.headers` file it was
        # parsed from — so that is the file, and the position is already right.
        # Without this, 173 of the 177 declarations visible to a Json build
        # (every kernel type) would be dropped and go-to-def would only ever
        # reach the module you are standing in.
        file = (dep_files or {}).get(module, "")
    if not file or not line:
        return None
    col = int(getattr(decl, "col", 0) or 0) or 1
    out: dict = {
        "name": name,
        "kind": kind,
        "file": file,
        "position": _pos(file, line, col),
        "module": module,
        "members": _members(decl, file),
    }
    # The EXTENDS parents by name, read from the edge refs: a single string for a
    # class and a comma list for an interface (2026-09-14), matching how the
    # .headers file spells it. A STRUCT or a UNION has none.
    extends = ", ".join(n for n in (_type_name(e) for e in parent_refs(decl)) if n)
    if extends:
        out["extends"] = extends
    implements = [n for n in (_type_name(i) for i in class_interface_refs(decl)) if n]
    if implements:
        out["implements"] = implements
    return out


def build(symbols: Any, dep_files: dict[str, str] | None = None) -> dict:
    """The document written by `--symbols-out`.

    Keyed by QUALIFIED name where the table has one, so `Json::Writer` and a
    local `Writer` do not collide; `name` carries the bare name a consumer
    matches against source text. Dep-module declarations travel too — go-to-def
    into the kernel is the whole point of having them.
    """
    seen: set[tuple] = set()
    out: list[dict] = []
    for table, kind in _TABLES:
        for name, decl in (getattr(symbols, table, None) or {}).items():
            # A decl is indexed under both its bare and qualified names; export
            # it once, under the bare name a consumer will actually search for.
            identity = (
                kind,
                getattr(decl, "source_file", ""),
                getattr(decl, "line", 0),
                getattr(decl, "name", name),
            )
            if identity in seen:
                continue
            seen.add(identity)
            record = _declaration(
                getattr(decl, "name", name) or name, decl, kind, symbols, dep_files
            )
            if record:
                out.append(record)
    out.sort(key=lambda d: (d["file"], d["position"]["line"], d["name"]))
    return {
        "version": SCHEMA_VERSION,
        "module": getattr(symbols, "current_module", ""),
        "declarations": out,
    }


def dump(symbols: Any, path: str, dep_files: dict[str, str] | None = None) -> None:
    """Write the document, never failing the build over it.

    A build that succeeds and an export that fails must not become a build that
    fails — the export is a convenience for tooling, not a compilation step.
    """
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(build(symbols, dep_files), fh, indent=2)
            fh.write("\n")
    except Exception:
        pass
