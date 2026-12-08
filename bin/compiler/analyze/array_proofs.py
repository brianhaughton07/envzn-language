# compiler/analyze/array_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Arrays and collections, proven (Phase 9 of 11, step 4, arrays-collections).

Two kinds of proof. An array's parts carry some claims directly: a subscript's
receiver proven an array, a literal index that is not negative, a literal
dimension in range, an array literal whose elements share one type. And a claim
about arrays is vacuous where there is no array: a field read on a receiver that
is not one, set algebra on an operator that is not, a whole-array store into a
place that is not a fixed array. Anything this module cannot read stays owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch, written_type
from compiler.analyze.operator_proofs import _SET_ALGEBRA, category
from compiler.common.resolved_type import TypeKind

_RULE = "array_proofs"
_ARRAYS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    }
)
# A `T[N+]` IS a growable `T[]` that starts at N (resolved_type.SSO_ARRAY).
_GROWABLE = frozenset({TypeKind.ARRAY, TypeKind.SSO_ARRAY})
_ONE_AXIS = _GROWABLE | {TypeKind.FIXED_ARRAY}
_ND = frozenset({TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY})
_PLACES = frozenset({"VarRef", "IndexExpr", "MultiIndexExpr", "FieldAccess"})
_MAX_FIXED_BOUND = 32768


def _strip(resolved):
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def _negative_literal(expr) -> bool:
    if type(expr).__name__ == "IntLit":
        return expr.value < 0
    return (
        type(expr).__name__ == "UnaryExpr"
        and expr.op == "-"
        and type(expr.expr).__name__ == "IntLit"
    )


def prove_arrays(program, context) -> None:
    """Vouch for every array claim its parts, or the absence of an array, make true."""
    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}

    def kind_of(expr):
        resolved = _strip(proven_type(program, expr)) if expr is not None else None
        return resolved.kind if is_proven(resolved) else None

    def not_fixed(resolved) -> bool:
        resolved = _strip(resolved)
        return is_proven(resolved) and resolved.kind is not TypeKind.FIXED_ARRAY

    for entry in node_index.nodes_of_kind("IndexExpr"):
        node = entry.node
        receiver_kind = kind_of(node.obj)
        if receiver_kind is not None and receiver_kind is not TypeKind.PRIMITIVE:
            # E2056 refuses a subscript on a scalar primitive only; an array or a
            # class (String, a container) is not one.
            vouch(program, node, owed.SUBSCRIPT_TARGET_INDEXABLE, _RULE)
        if not _negative_literal(node.index):
            vouch(program, node, owed.INDEX_NOT_NEGATIVE, _RULE)
    for entry in node_index.nodes_of_kind("IndexedAssignStmt"):
        statement = entry.node
        target, field_write = statement.target, False
        while type(target).__name__ == "FieldAccess":  # `pts[1, 2].x = 4`
            target, field_write = target.obj, True
        kind = type(target).__name__
        if not (
            (kind == "IndexExpr" and kind_of(target.obj) in _ONE_AXIS)
            or (kind == "MultiIndexExpr" and kind_of(target.obj) in _ND)
        ):
            continue
        # Writing one cell never grows or shrinks the array (E2172 is a growth call).
        vouch(program, statement, owed.FIXED_ARRAY_NOT_RESIZED, _RULE)
        indices = [target.index] if kind == "IndexExpr" else list(target.indices)
        if indices and all(category(proven_type(program, i)) == "integer" for i in indices):
            vouch(program, statement, owed.TARGET_INDEXABLE, _RULE)
        # A field written inside a cell is no cell store: the cell rules do not apply.
        if field_write or _cell_operator_fits(program, statement, target):
            vouch(program, statement, owed.CELL_OPERATOR_FITS, _RULE)
    for entry in node_index.nodes_of_kind("IntDim"):
        if 0 < entry.node.value <= _MAX_FIXED_BOUND:
            vouch(program, entry.node, owed.DIM_POSITIVE, _RULE)
    for entry in node_index.nodes_of_kind("ArrayLit"):
        types = [_strip(proven_type(program, e)) for e in entry.node.elements]
        if not types or (all(is_proven(t) for t in types) and len({t.decl for t in types}) == 1):
            vouch(program, entry.node, owed.ELEMENTS_UNIFORM, _RULE)
    for entry in node_index.nodes_of_kind("FieldAccess"):
        kind = kind_of(entry.node.obj)
        # E6085 judges a chained ASSIGNMENT's base; a field read is never one.
        reading = not (
            type(entry.parent).__name__ == "IndexedAssignStmt" and entry.field_name == "target"
        )
        if reading or (kind is not None and kind not in _ARRAYS):
            vouch(program, entry.node, owed.RECEIVER_NOT_ARRAY_MEMBER, _RULE)
    for entry in node_index.nodes_of_kind("BinaryExpr"):
        if entry.node.op not in _SET_ALGEBRA or _primitive_set(
            proven_type(program, entry.node.left)
        ):
            # No set algebra, or a Set of a primitive: no class element to clone (E2036).
            vouch(program, entry.node, owed.SET_CLASS_ELEMENTS_CLONEABLE, _RULE)
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        receiver_kind = kind_of(call.obj) if call.obj is not None else None
        if call.method != "equals" or (receiver_kind is not None and receiver_kind not in _ARRAYS):
            vouch(program, call, owed.ARRAY_EQUALS_EQUATABLE, _RULE)
    for entry in node_index.nodes_of_kind("VarDecl"):
        if not_fixed(declared.get(getattr(entry.node.type, "nid", None))):
            vouch(program, entry.node, owed.FIXED_ARRAY_NOT_WHOLE_ASSIGNED, _RULE)
    for entry in node_index.nodes_of_kind(("AssignStmt", "SelfAssignStmt")):
        statement = entry.node
        if statement.chain:
            # The chain's final place (E2046 judges it since gh #548).
            from compiler.analyze.conversion_proofs import _chained_place

            target = _chained_place(program, getattr(program, "symbols", None), statement, entry)
        elif type(statement).__name__ == "AssignStmt":
            bound = getattr(getattr(program, "symbols", None), "bound_assign_targets", None) or {}
            target = declared.get(getattr(bound.get(statement.nid), "nid", None))
        else:
            field = _own_field(entry, statement.field)
            target = declared.get(field.type.nid) if field is not None else None
        if not_fixed(target):
            vouch(program, statement, owed.FIXED_ARRAY_NOT_WHOLE_ASSIGNED, _RULE)
    from compiler.analyze.iterator_diagnostics import iterator_classes

    iterators = iterator_classes(program, context.dep_programs)
    for entry in node_index.nodes_of_kind("TypeRef"):
        written = entry.node
        if _placeholder(entry):
            # `found, value := f()` into existing names writes no type: the slot is a
            # placeholder, and each name's own declaration carries these claims.
            vouch(program, written, owed.TYPE_SHAPE_LEGAL, _RULE)
            vouch(program, written, owed.TYPE_PLACEMENT_LEGAL, _RULE)
            continue
        if _shape_legal(written):
            vouch(program, written, owed.TYPE_SHAPE_LEGAL, _RULE)
        if _placement_legal(entry, written_type(program, entry), iterators):
            vouch(program, written, owed.TYPE_PLACEMENT_LEGAL, _RULE)


def _cell_operator_fits(program, statement, target) -> bool:
    """The cell rules (E2048, E5025) have nothing to say: the element is a
    primitive, or an object cell is moved into with `:=`, or given a new value by
    `=` from something that is not an existing place (a CREATE, NONE, a result)."""
    array = _strip(proven_type(program, target.obj))
    element = array.args[0] if is_proven(array) and array.args else None
    if not is_proven(element):
        return False
    if element.kind in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.STRUCT):
        return True  # a value cell: both rules concern an object one
    if statement.op == ":=":
        return True
    return statement.op == "=" and type(statement.expr).__name__ not in _PLACES


def _placeholder(entry) -> bool:
    """A multi-assign slot that writes no type: the first slot into a name already
    declared, or a `$?` discard (`$?, int32 b, $? := .triple()`)."""
    if type(entry.parent).__name__ != "MultiAssignStmt":
        return False
    return entry.node.name == "?" or (
        entry.field_name == "first_type" and entry.parent.first_is_existing
    )


def _primitive_set(resolved) -> bool:
    """A `Set` whose element type is a primitive — `Set[int32, …]`, or the instance
    a use is retargeted to (`ENVZN:Set[int32,ENVZN:DefaultHasher[int32]]`)."""
    from compiler.common import primitives, template_names

    resolved = _strip(resolved)
    if not is_proven(resolved) or resolved.kind is not TypeKind.CLASS or resolved.decl is None:
        return False
    name = resolved.decl.name
    if template_names.is_instance_name(name):
        _module, head, arguments = template_names.origin(name)
        return (
            head == "Set"
            and bool(arguments)
            and primitives.get(primitives.canonical(arguments[0]) or arguments[0]) is not None
        )
    return name == "Set" and bool(resolved.args) and resolved.args[0].kind is TypeKind.PRIMITIVE


def _own_field(entry, name: str):
    for declaration in reversed(entry.declaration_chain):
        if type(declaration).__name__ == "ClassDecl":
            return next((f for f in declaration.fields if f.name == name), None)
    return None


def _shape_legal(written) -> bool:
    """No shape, or the plain growable `T[]`; a fixed, N+ or N-D shape stays owed."""
    fixed = written.fixed_dims or written.is_sso or written.is_ndarray or written.nd_dims
    return not fixed


_NATIVE_ARRAYS = frozenset({"ENVZN:NativeArray", "ENVZN:NativeNdArray"})


def _inside_native_array(entry) -> bool:
    """The body of a native array's instance over a C-ABI element: that array is
    the sanctioned exception (I.D.x), and its own body names the element it holds
    (`SIZE OF T`, `ev_arr_at[T]`)."""
    return any(
        getattr(d, "template_id", None) in _NATIVE_ARRAYS
        for d in entry.declaration_chain
        if type(d).__name__ == "ClassDecl"
    )


def _fixed_extent(written) -> bool:
    """A compile-time extent: `T[N]`, or an N-D `T[3,4]`. `T[]`, `T[N+]` and a
    runtime-shaped `T[,]` go anywhere a type goes."""
    return bool(written.fixed_dims and not written.is_sso) or bool(
        written.is_ndarray
        and any(getattr(d, "value", None) is not None for d in written.nd_dims or [])
    )


def _placement_legal(entry, resolved, iterators=frozenset()) -> bool:
    """None of the placement rule's five cases can apply: no fixed shape, no boolean
    element of a collection, no C-ABI or `_cxx` type, and no class in a field
    position (where the iterator rule looks)."""
    written = entry.node
    name = written.name or ""
    if not is_proven(resolved):
        return False
    if _fixed_extent(written) and type(entry.parent).__name__ not in ("VarDecl", "FieldDecl"):
        return False  # a fixed extent is a field's or a local's (E2040)
    if name.startswith("_cxx"):
        return False
    if name.startswith("C.") and not any(
        type(d).__name__ == "ForeignDecl" for d in entry.declaration_chain
    ):
        # A C-ABI type outside a FOREIGN declaration (E2143) — except a LOCAL native
        # array of one, which a C function fills or reads (I.D.x, 2026-11-02).
        native_array = written.is_array or written.fixed_dims or written.is_ndarray
        if not (
            (native_array and type(entry.parent).__name__ == "VarDecl")
            or _inside_native_array(entry)
        ):
            return False
    # DEAD-CANDIDATE 2026-11-29 — I.J(k) amended (gh #553): a `boolean` is an
    # ordinary native-array element; E2083 covers only a kernel collection's
    # `boolean` argument (the branch below). Remove after a clean full-suite run.
    #     if name == "boolean" and written.is_array:
    #         return False                      # I.J(k): `boolean[]` is E2083 (gh #553)
    if name == "boolean" and type(entry.parent).__name__ == "TypeRef":
        # E2083: a boolean argument only of a backing that cannot hold one.
        from compiler.analyze.array_bool_diagnostics import holds_no_boolean
        from compiler.analyze.templates import uses as template_uses

        if holds_no_boolean(template_uses.head(entry.parent)):
            return False
    if type(entry.parent).__name__ == "FieldDecl":
        # A data field holds no iterator (E1112), by the rule's own test over every
        # iterator class this build can see.
        from compiler.analyze.iterator_diagnostics import holds_iterator

        return not holds_iterator(written, iterators)
    return True
