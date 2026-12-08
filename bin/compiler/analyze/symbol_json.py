# compiler/analyze/symbol_json.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Symbol export for `--symbols-out`.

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
    """Does:    converts an internal location to one LSP Position, through the diagnostic path's
             tested converter (diagnostic_json._pos).
    When:    _member and _declaration, for every exported position.
    Expects: path: the source file. line: the 1-based line. col: the 1-based code-point
             column.
    Returns: `{"line": ..., "character": ...}`, 0-based, the character in UTF-16 units.
    Mutates: nothing here; the shared source provider may cache the file it reads.
    Fails:   as diagnostic_json._pos: an unreadable line leaves the character unconverted.
    Errors:  never.
    """
    from compiler.common.diagnostic_json import _pos as diagnostic_pos

    return diagnostic_pos(path, line, col)


def _type_name(tref: Any) -> str | None:
    """Does:    reads the bare name of a declared type. Only the NAME travels: a full type
             rendering is the emitter's job, and a consumer looking up `Dictionary` does not
             want `Dictionary[String, int32]`.
    When:    _member, for a member's type; _declaration, for EXTENDS and IMPLEMENTS names.
    Expects: tref: a TypeRef or similar, or None.
    Returns: the first non-empty string among its `name`, `base` and `base_name` attributes;
             None for None or when none is set.
    Mutates: nothing.
    Fails:   returns None when no name can be read.
    Errors:  never.
    """
    if tref is None:
        return None
    for attr in ("name", "base", "base_name"):
        val = getattr(tref, attr, None)
        if isinstance(val, str) and val:
            return val
    return None


def _member(decl: Any, kind: str, file: str) -> dict | None:
    """Does:    builds the export record of one member of a declaration: its name, kind,
             position and, when it has one, its type's bare name.
    When:    _members, for each method, field, enum case and union member.
    Expects: decl: the member's AST node. kind: the kind it exports as. file: the file its
             position is converted against.
    Returns: `{"name", "kind", "position"}` plus `"type"` when a type or return type names
             one; None for a member with no name or no line. A missing column becomes 1.
    Mutates: nothing.
    Fails:   returns None for an unlocatable member: exporting it helps nobody.
    Errors:  never.
    """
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
    """Does:    lists the export records of a declaration's methods, fields, enum cases and
             union members, in source order.
    When:    _declaration, for its `members` list.
    Expects: decl: a class, interface, struct, enum, group or union declaration. file: the
             file the positions are converted against.
    Returns: the records sorted by line then character; empty when it has none.
    Mutates: nothing.
    Fails:   leaves out a member _member cannot locate.
    Errors:  never.
    """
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
    """Does:    builds the export record of one top-level declaration: name, kind, file,
             position, module, members, and the EXTENDS and IMPLEMENTS names.
    When:    build, for each declaration in the symbol tables.
    Expects: name: the bare name to export. decl: the declaration. kind: the kind it exports
             as. symbols: the SymbolTables (`declared_in`, `current_module` are read).
             dep_files: each dependency module -> its `.headers` file, or None.
    Returns: the record; `extends` is a single string for a class and a comma list for an
             interface, matching how the .headers file spells it, and is left
             out when empty, as is `implements`. None when no file or no line is known.
    Mutates: nothing.
    Fails:   returns None for a declaration that cannot be located.
    Errors:  none of its own; an error from parent_refs or class_interface_refs propagates.

    A DEP declaration has a line but no `source_file`: `parse_headers_file` gives it a line
    relative to the `.headers` file it was parsed from, so that is the file, and the position
    is already right. Without this, 173 of the 177 declarations visible to a Json build
    (every kernel type) would be dropped and go-to-definition would only ever reach the
    module you are standing in.
    """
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
    # class and a comma list for an interface, matching how the
    # .headers file spells it. A STRUCT or a UNION has none.
    extends = ", ".join(n for n in (_type_name(e) for e in parent_refs(decl)) if n)
    if extends:
        out["extends"] = extends
    implements = [n for n in (_type_name(i) for i in class_interface_refs(decl)) if n]
    if implements:
        out["implements"] = implements
    return out


def build(symbols: Any, dep_files: dict[str, str] | None = None) -> dict:
    """Does:    builds the document written by `--symbols-out`: every declaration the symbol
             tables hold, this module's and its dependencies' (go-to-definition into the
             kernel is the whole point of having them).
    When:    dump; the editor tools (editors/lsp) read the file it writes.
    Expects: symbols: the SymbolTables. dep_files: each dependency module -> its `.headers`
             file, or None.
    Returns: `{"version", "module", "declarations"}`, the declarations sorted by file, line
             and name.
    Mutates: nothing.
    Fails:   leaves out a declaration that cannot be located.
    Errors:  none of its own; an error from _declaration propagates.

    A declaration is indexed under both its bare and qualified names; it is exported once,
    by (kind, file, line, name), under the bare name a consumer matches against source text.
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
    """Does:    writes the `--symbols-out` document to `path` as indented JSON, never failing the
             build over it.
    When:    analyze/driver, right after the symbol tables are complete and before the
             analyzer pipeline, when `--symbols-out` was passed, so a module that fails
             analysis still exports what it declared.
    Expects: symbols: the SymbolTables. path: the file to write. dep_files: each dependency
             module -> its `.headers` file, or None.
    Returns: nothing.
    Mutates: writes the file at `path`.
    Fails:   swallows every exception, so a failed export writes nothing (or part of the
             file) and the build goes on.
    Errors:  never.

    A build that succeeds and an export that fails must not become a build that fails: the
    export is a convenience for tooling, not a compilation step.
    """
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(build(symbols, dep_files), fh, indent=2)
            fh.write("\n")
    except Exception:
        pass
