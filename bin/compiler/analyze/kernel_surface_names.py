# compiler/analyze/kernel_surface_names.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""`_declared_type_names` — the bare type names a Program declares, read from
its symbol tables. Split out of `compiler/kernel_glue.py` in Phase 6 of 11 of the
compiler stage restructure (experiment E26); unchanged."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.symbols import build_symbol_tables

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _declared_type_names(p: "Program | None") -> set[str]:
    """Return the set of declared type names (classes, structs, interfaces,
    enums, groups) in a Program. Empty for None.

    Phase 0: thin wrapper over `SymbolTables` so all callers eventually
    consume the same source of truth. The set built here is bare-name-
    only — it predates the qualified-name machinery in SymbolTables and
    callers (e.g. namespace validation) want a flat set of bare names
    for the dep-vs-current-vs-ENVZN comparison.
    """
    # No program (e.g. no dependency loaded) declares nothing.
    if p is None:
        return set()
    tables = build_symbol_tables(p, dep_programs=None)
    # Bare names only — strip qualified entries (none here, since no
    # dep_programs were passed, but defensive).
    names = {
        declared_name for declared_name in tables.all_declared_names() if "::" not in declared_name
    }
    # PRIVATE class-nested ENUM / STRUCT names. They are not declared at
    # the module level, but consumers within the owning class reference
    # them by bare name; the namespace validator (§17 4B.3) needs to
    # recognise them as legal bare references. Privacy enforcement is a
    # follow-up — for now, the names are visible module-wide.
    for _owning_class, nested in tables.class_nested_enums.items():
        names.update(nested.keys())
    for _owning_class, nested in tables.class_nested_structs.items():  # type: ignore[assignment]  # `nested` reused across dict-value types
        names.update(nested.keys())
    return names
