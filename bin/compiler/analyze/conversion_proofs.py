# compiler/analyze/conversion_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Stored values, proven to convert (Phase 9 of 11, step 4, types-expressions T3).

A value stored into a place — a declaration's initializer, an assignment, a field
write, an element write — must convert to the place's type. The rules that refuse
a bad store are many and spread across passes (the literal and non-literal arms of
E2002, the narrowing rule E2007, the boolean rule E10096, the lens rule E2176), and
none of them has one branch that says "this store is good". So the proof is the one
question all of them answer a part of, asked strictly: does the conversion algebra
ADMIT the value's type into the place's type (`support.slot_verdict`, never
`slot_fits`, which also passes what it declines to judge)?

One more landing is legal and not a widening: a `:=` or `=@` that narrows along
one EXTENDS / IMPLEMENTS line — a class seen through a parent or an interface,
recovered as the class that is it — is checked at run time (LENS_LOWERING_DESIGN
Q17, Q23). A rule that refuses the store still fails the build; a store whose place
or value has no proven type stays owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch
from compiler.analyze.support import SlotVerdict, _type_key, slot_verdict, target_is_ancestor
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind

_RULE = "conversion_proofs"

# The moves that may narrow along a line, checked at run time.
_CHECKED_NARROWING_OPERATORS = frozenset({":=", "=@"})
_OBJECT_KINDS = frozenset({TypeKind.CLASS, TypeKind.INTERFACE})


def prove_conversions(program, context) -> None:
    """Vouch for every store whose value the conversion algebra admits."""
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    tables = getattr(program, "symbols", None)
    hierarchy = build_type_hierarchy(tables) if tables is not None else None
    declared = getattr(program, "resolved_declared_types", None) or {}
    node_index = context.node_index

    def lands(value, place_type, operator, type_params) -> bool:
        if _is_allocation(value) and allocation_lands(value, place_type):
            return True
        if empty_is_handle(value, place_type):
            return True  # EMPTY into an object-handle slot
        value_type = proven_type(program, value)
        if not (is_proven(value_type) and is_proven(place_type)):
            return False
        if (
            slot_verdict(value_type, place_type, hierarchy, type_params, expr=value)
            is SlotVerdict.ADMITTED
        ):
            return True
        return (
            operator in _CHECKED_NARROWING_OPERATORS
            and hierarchy is not None
            and _strip(value_type).kind in _OBJECT_KINDS
            and _strip(place_type).kind in _OBJECT_KINDS
            and target_is_ancestor(hierarchy, _type_key(place_type), _type_key(value_type))
        )

    def allocation_lands(value, place_type) -> bool:
        """An array allocation (`CREATE(n)`, or `CREATE()` as an EmptyLit) takes the
        type of the 1-D array slot it lands in: no arguments, or one integer capacity
        the algebra admits into `int64`. No rule judges this yet (gh #529); this is
        the positive half, so a fractional or extra argument stays owed."""
        from compiler.analyze.array_allocation import allocation_fits

        if allocation_fits(program, value, place_type, hierarchy) is not True:
            return False  # the three INITs, judged by E2057 (gh #529)
        if type(value).__name__ in ("CreateExpr", "EmptyLit"):
            vouch(program, value, owed.CREATE_TYPED, _RULE)
            vouch(program, value, owed.CREATE_INIT_RESOLVED, _RULE)
            vouch(program, value, owed.CREATE_ARGS_CONVERT, _RULE)
        return True

    def empty_lands(value, place_type, written=None, entry=None) -> None:
        """EMPTY_SLOT_IS_HANDLE: an EMPTY stored into an object-handle slot — a class
        or interface, never a REFERENCE (E2169), a primitive or an always-present
        String / ByteBuffer (E5006). EMPTY has no type of its own; its slot does.
        A slot WRITTEN as a type parameter takes EMPTY as that type's default
        (I.D.iv, Brian 2026-11-21, gh #423): `written` is the TypeRef the slot was
        declared with, in the generic body or in an instance of it."""
        if empty_is_handle(value, place_type) or (
            type(value).__name__ == "NoneLit" and _stands_for_type_parameter(written, entry)
        ):
            vouch(program, value, owed.EMPTY_SLOT_IS_HANDLE, _RULE)

    def type_default(value, written, entry) -> bool:
        """EMPTY written to a slot declared with a type parameter is that type's
        default (I.D.iv, gh #423): it converts to the slot's type by definition."""
        return type(value).__name__ == "NoneLit" and _stands_for_type_parameter(written, entry)

    def empty_is_handle(value, place_type) -> bool:
        if not (
            type(value).__name__ == "NoneLit"
            and is_proven(place_type)
            and place_type.decl is not None
        ):
            return False
        if place_type.kind is TypeKind.PRIMITIVE:
            # An UNSAFE handle is cleared with `= EMPTY` (I.I.viii(b), Brian 2026-11-20).
            return place_type.decl.name in ("HANDLE", "MUTEX", "CONDVAR")
        return (
            place_type.kind in _OBJECT_KINDS
            and place_type.decl.name not in primitives.always_present_type_names()
        )

    from compiler.analyze.resolve_names import _scope_of

    # DEAD-CANDIDATE 2026-11-21 — read only by the allocation check, which moved to
    # array_allocation.allocation_fits (gh #529).
    # from compiler.analyze.resolve_names import resolve_operand
    # from compiler.common.ast_nodes import TypeRef
    # int64 = resolve_operand(program, TypeRef("int64"))
    for entry in node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        written = getattr(declaration, "type", None)
        if declaration.init is not None and written is not None:
            empty_lands(declaration.init, declared.get(written.nid), written, entry)
        if (
            declaration.init is not None
            and written is not None
            and lands(declaration.init, declared.get(written.nid), declaration.op, _scope_of(entry))
        ):
            vouch(program, declaration, owed.ASSIGNMENT_TYPES_COMPATIBLE, _RULE)
            if _is_allocation(declaration.init) and not is_proven(
                proven_type(program, declaration.init)
            ):
                # The allocation's type is the slot's; the typer leaves it unknown.
                vouch(program, declaration, owed.ASSIGNMENT_VALUE_TYPED, _RULE)
    bound_targets = getattr(tables, "bound_assign_targets", None) or {}
    for entry in node_index.nodes_of_kind("AssignStmt"):
        assignment = entry.node
        binding = bound_targets.get(assignment.nid)
        if binding is None:
            continue
        # A chained target (`base.f = v`) lands in the last field: the typer's fold
        # of the chain (`chained_target_types`), resolved in the statement's scope.
        place = (
            _chained_place(program, tables, assignment, entry)
            if assignment.chain
            else declared.get(getattr(binding, "nid", None))
        )
        empty_lands(assignment.expr, place, None if assignment.chain else binding, entry)
        if lands(assignment.expr, place, assignment.op, _scope_of(entry)):
            vouch(program, assignment, owed.ASSIGNMENT_TYPES_COMPATIBLE, _RULE)
            if _is_allocation(assignment.expr) and not is_proven(
                proven_type(program, assignment.expr)
            ):
                vouch(program, assignment, owed.ASSIGNMENT_VALUE_TYPED, _RULE)
    for entry in node_index.nodes_of_kind("SelfAssignStmt"):
        write = entry.node
        if write.chain:
            place = _chained_place(program, tables, write, entry)
        else:
            field = _own_field(entry, write.field)
            place = declared.get(field.type.nid) if field is not None else None
        written = None if write.chain or field is None else field.type
        empty_lands(write.expr, place, written, entry)
        if lands(write.expr, place, write.op, _scope_of(entry)) or type_default(
            write.expr, written, entry
        ):
            vouch(program, write, owed.VALUE_CONVERTS, _RULE)
    # A RETURN's slot is the enclosing method's RETURNS type.
    for entry in node_index.nodes_of_kind("ReturnStmt"):
        method = entry.nearest_declaration
        written = getattr(method, "return_type", None)
        value = getattr(entry.node, "expr", None)
        if written is not None and value is not None:
            empty_lands(value, declared.get(written.nid), written, entry)
    for entry in node_index.nodes_of_kind("IndexedAssignStmt"):
        write = entry.node
        written = _element_written(entry, write.target)
        empty_lands(write.expr, proven_type(program, write.target), written, entry)
        if lands(
            write.expr, proven_type(program, write.target), write.op, _scope_of(entry)
        ) or type_default(write.expr, written, entry):
            vouch(program, write, owed.VALUE_CONVERTS, _RULE)


def _is_allocation(value) -> bool:
    """`CREATE(n)` with no class named (an array's allocation), or `CREATE()` — the
    EmptyLit the parser makes of an allocation with nothing in it."""
    kind = type(value).__name__
    return kind == "EmptyLit" or (kind == "CreateExpr" and not value.class_name)


def _chained_place(program, tables, statement, entry):
    """A chained target's resolved type, or None (the chain did not resolve)."""
    from compiler.analyze.resolve_names import _scope_of, resolve_operand
    from compiler.common.ces import CompilerInvariantError

    written = (getattr(tables, "chained_target_types", None) or {}).get(statement.nid)
    if written is None:
        return None
    try:
        return resolve_operand(program, written, _scope_of(entry))
    except CompilerInvariantError:
        return None  # a name nothing declares proves nothing


def _strip(resolved):
    """The type a REFERENCE refers to; any other type as it is."""
    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def _own_field(entry, name: str):
    """The field `name` of the class the statement sits in, or None."""
    for declaration in reversed(entry.declaration_chain):
        if type(declaration).__name__ == "ClassDecl":
            return next((field for field in declaration.fields if field.name == name), None)
    return None


def _stands_for_type_parameter(written, entry) -> bool:
    """`written` (a slot's declared TypeRef) was written as a type parameter: the
    parameter's own name in a generic body, or — in an instance — the occurrence
    substitution replaced (`substitute_typeref` records the parameter it was)."""
    if written is None or entry is None:
        return False
    if vars(written).get("_type_parameter"):
        return True
    from compiler.analyze.resolve_names import _scope_of

    return getattr(written, "name", None) in _scope_of(entry)


def _element_written(entry, target):
    """The declared TypeRef of the array an element write indexes — a local's, a
    parameter's, or this class's field's (`fk[i]`, `.vals[s]`) — whose head is the
    element type as written; None for any other place."""
    if type(target).__name__ != "IndexExpr":
        return None
    root = target.obj
    method = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("MethodDecl", "InitDecl", "ConversionOp")
        ),
        None,
    )
    if type(root).__name__ == "VarRef" and method is not None:
        from compiler.analyze.ownership_proofs import _declarations_in

        found = [p.type for p in (getattr(method, "params", None) or ()) if p.name == root.name]
        found += [d.type for d in _declarations_in(method) if d.name == root.name]
        return found[0] if len(found) == 1 else None
    if type(root).__name__ == "FieldAccess" and type(root.obj).__name__ == "SelfRef":
        field = _own_field(entry, root.field)
        return field.type if field is not None else None
    return None
