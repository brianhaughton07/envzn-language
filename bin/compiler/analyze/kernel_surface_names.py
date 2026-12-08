# compiler/analyze/kernel_surface_names.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""`_declared_type_names` — the bare type names a Program declares, read from
its symbol tables."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.symbols import build_symbol_tables

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _declared_type_names(p: "Program | None") -> set[str]:
    """Does:    collects the bare type names a Program declares: classes, structs, interfaces,
             enums, groups, plus every class-nested ENUM and STRUCT name.
    When:    the driver's kernel and header code (driver/kernel_paths.py,
             driver/headers_writer.py) and analyze/cross_module_diagnostics.py, comparing
             dependency, current-module and ENVZN names; also tests/test_staged_kernel.py.
    Expects: p: the Program to read, or None.
    Returns: the set of bare names; an empty set for None. A name holding `::` is left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from build_symbol_tables propagates.

    Phase 0: thin wrapper over `SymbolTables` so all callers eventually consume the same
    source of truth. The set built here is bare-name-only: it predates the qualified-name
    machinery in SymbolTables, and callers (e.g. namespace validation) want a flat set of
    bare names for the dep-vs-current-vs-ENVZN comparison. The class-nested names are
    included because the namespace validator (I.N.d) must accept them as bare
    references; privacy enforcement is a follow-up, so for now they are visible
    module-wide.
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
    # them by bare name; the namespace validator (I.N.d) needs to
    # recognise them as legal bare references. Privacy enforcement is a
    # follow-up — for now, the names are visible module-wide.
    for _owning_class, nested in tables.class_nested_enums.items():
        names.update(nested.keys())
    for _owning_class, nested in tables.class_nested_structs.items():  # type: ignore[assignment]  # `nested` reused across dict-value types
        names.update(nested.keys())
    return names
