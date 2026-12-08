# compiler/analyze/array_allocation.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""An array allocation's arguments.

`CREATE(...)` with no class named allocates the 1-D array slot it lands in, so it
names no class for the CREATE rules to resolve against, and every one of them
returned before judging it: `CREATE("x")` reached clang, `CREATE(2.5)` silently
allocated 2 slots. A native array has three INITs, and an allocation is one of them:

  CREATE()          an empty array
  CREATE(n)         room for n elements — `n` admitted into int64
  CREATE(source)    a copy of `source`, an array of the slot's own element type, each
                    element DUPLICATEd (the sanctioned copy)

Anything else is refused: E2057 for more than one argument (no INIT of that arity),
E2074 for one argument of the wrong type. An allocation is judged where
its slot's type is known — a declaration, an assignment, a field write — and left to
the other rules anywhere else.
"""

from __future__ import annotations

from compiler.common import ces
from compiler.common.resolved_type import TypeKind

_ARRAYS = frozenset({TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY})
# The slots a NativeArray backs: `T[]` and `T[N+]` (an allocation of a fixed `T[N]`
# is the fixed-array rules').
_ALLOCATED = frozenset({TypeKind.ARRAY, TypeKind.SSO_ARRAY})


def _strip(resolved):
    """Does:    looks through a REFERENCE to the type it refers to.
    When:    allocation_fits, reading the slot's and the argument's types.
    Expects: resolved: a ResolvedType, or None.
    Returns: the REFERENCE's first type argument; any other value, None included, unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def allocation_fits(program, value, slot, hierarchy=None) -> "bool | None":
    """Does:    judges whether the allocation `value` is one of the three INITs of the 1-D array
             `slot`: CREATE(), CREATE(n) with n admitted into int64, or CREATE(source) with
             source an array of the slot's own element types.
    When:    diagnose_array_allocations, and conversion_proofs proving an allocation's
             place converts.
    Expects: program: the analyzed Program. value: the CreateExpr. slot: the resolved type
             of the slot it lands in, or None. hierarchy: the type hierarchy, or None.
    Returns: True when it fits; False for more than one argument, an array argument of other
             element types, or a non-integer (a float such as `2.5` is no count) or one the
             algebra does not admit into int64; None when not judged.
    Mutates: nothing.
    Fails:   returns None when `slot` is no proven `T[]` or `T[N+]` (a fixed `T[N]` is the
             fixed-array rules'), or when the argument's type is unproven.
    Errors:  none of its own; an error from resolve_operand or slot_verdict propagates.
    """
    from compiler.analyze.acceptance.proof import is_proven, proven_type
    from compiler.analyze.resolve_names import resolve_operand
    from compiler.analyze.support import SlotVerdict, slot_verdict
    from compiler.common.ast_nodes import TypeRef

    slot = _strip(slot)
    if not (is_proven(slot) and slot.kind in _ALLOCATED):
        return None
    arguments = list(getattr(value, "args", None) or [])
    if not arguments:
        return True
    if len(arguments) > 1:
        return False
    given = proven_type(program, arguments[0])
    if not is_proven(given):
        return None
    source = _strip(given)
    if source.kind in _ARRAYS:
        return tuple(source.args) == tuple(slot.args)
    # A capacity is a count: an integer the algebra admits into int64. The literal
    # `2.5` is a float64, and a float is no count however the slot rule would land it.
    from compiler.analyze.operator_proofs import category

    if category(given) != "integer":
        return False
    int64 = resolve_operand(program, TypeRef("int64"))
    return slot_verdict(given, int64, hierarchy, (), expr=arguments[0]) is SlotVerdict.ADMITTED


def slot_of_allocation(program, entry):
    """Does:    resolves the type of the slot an allocation lands in, where its statement says
             it: a declaration's type, an assignment's bound target, a SELF field's type.
    When:    diagnose_array_allocations, for each CREATE that names no class.
    Expects: program: the analyzed Program, carrying symbols. entry: the CreateExpr's index
             entry (its parent, field_name and declaration_chain are read).
    Returns: the resolved slot type, or None.
    Mutates: nothing.
    Fails:   returns None anywhere else (a chained assignment, a call argument, ...), when the
             target or field is not found, or when resolution raises CompilerInvariantError.
    Errors:  never.
    """
    from compiler.analyze.resolve_names import resolve_operand
    from compiler.common.ces import CompilerInvariantError

    parent, field = entry.parent, entry.field_name
    kind = type(parent).__name__
    written = None
    tables = getattr(program, "symbols", None)
    if kind == "VarDecl" and field == "init":
        written = parent.type
    elif kind == "AssignStmt" and field == "expr" and tables is not None and not parent.chain:
        written = tables.bound_assign_targets.get(parent.nid)
    elif kind == "SelfAssignStmt" and field == "expr" and not parent.chain:
        owner = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )
        declared = next(
            (f for f in (owner.fields if owner is not None else ()) if f.name == parent.field), None
        )
        written = declared.type if declared is not None else None
    if written is None:
        return None
    try:
        return resolve_operand(program, written)
    except CompilerInvariantError:
        return None


def diagnose_array_allocations(program, index) -> None:
    """Does:    rejects a class-less CREATE whose arguments are none of a native array's INITs.
    When:    the analyzer pipeline's array_allocations pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying symbols and expression types. index: the
             node index.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine active; skips a CREATE that names a class or
             whose slot is not judged.
    Errors:  E2057 for more than one argument (no INIT of that arity), E2074 for one argument
             of the wrong type; each is fatal, so the build fails.
    """
    if not ces._ces:
        return
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    tables = getattr(program, "symbols", None)
    hierarchy = build_type_hierarchy(tables) if tables is not None else None
    for entry in index.nodes_of_kind("CreateExpr"):
        value = entry.node
        if value.class_name:
            continue
        if allocation_fits(program, value, slot_of_allocation(program, entry), hierarchy) is False:
            # Too many arguments is E2057 (no INIT of that arity); one of the wrong
            # type is E2074.
            where = (
                entry.source_file or "",
                getattr(value, "line", 0) or 0,
                getattr(value, "col", 0) or 0,
            )
            detail = (
                "an array is allocated as CREATE(), CREATE(n) with an integer n, or "
                "CREATE(source) to copy an array of the same element type"
            )
            if len(value.args or []) > 1:
                ces._ces.report_fatal(2057, *where, at=value, detail=detail)
            else:
                ces._ces.report_fatal(2074, *where, at=value, detail=detail)
