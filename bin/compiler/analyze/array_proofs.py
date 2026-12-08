# compiler/analyze/array_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Arrays and collections, proven.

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
    """Does:    looks through a REFERENCE to the type it refers to.
    When:    prove_arrays and the helpers below, before reading an array kind.
    Expects: resolved: a ResolvedType, or None.
    Returns: the REFERENCE's first type argument; any other value, None included, unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def _negative_literal(expr) -> bool:
    """Does:    tests whether an index is a negative integer literal: an IntLit below zero, or a
             unary minus on an IntLit.
    When:    prove_arrays, for INDEX_NOT_NEGATIVE.
    Expects: expr: the index expression.
    Returns: True for a negative literal; False for anything else, a non-literal included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(expr).__name__ == "IntLit":
        return expr.value < 0
    return (
        type(expr).__name__ == "UnaryExpr"
        and expr.op == "-"
        and type(expr.expr).__name__ == "IntLit"
    )


def prove_arrays(program, context) -> None:
    """Does:    vouches for every array claim its parts, or the absence of an array, make true.
    When:    the analyzer pipeline's array_proofs pass (pipeline_definition), after the
             verdict ledger opens; also tests/test_array_proofs.py.
    Expects: program: the analyzed Program, carrying resolved_declared_types, symbols,
             expression types and its verdict_ledger. context: the pass context, carrying
             node_index and dep_programs.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   leaves a claim owed wherever it cannot read the answer off a proven type or a
             literal.
    Errors:  none of its own; an error from a callee propagates.

    Claims by node. IndexExpr: SUBSCRIPT_TARGET_INDEXABLE when the receiver is proven and not
    a scalar primitive (E2056 refuses only that), INDEX_NOT_NEGATIVE unless the index is a
    negative literal. IndexedAssignStmt into a 1-D or N-D array cell: FIXED_ARRAY_NOT_RESIZED
    (writing one cell never resizes; E2172 is a growth call), TARGET_INDEXABLE when every
    index is an integer, CELL_OPERATOR_FITS when a field is written inside the cell or
    _cell_operator_fits says so. IntDim: DIM_POSITIVE for 1..32768. ArrayLit: ELEMENTS_UNIFORM
    when every element is proven and of one declaration (or there are none). FieldAccess:
    RECEIVER_NOT_ARRAY_MEMBER for a read (E6085 judges only a chained assignment's base) or a
    proven non-array receiver. BinaryExpr: SET_CLASS_ELEMENTS_CLONEABLE without set algebra or
    over a Set of a primitive (E2036). A call: ARRAY_EQUALS_EQUATABLE unless it is `equals` on
    an array or an unproven receiver. VarDecl, AssignStmt, SelfAssignStmt:
    FIXED_ARRAY_NOT_WHOLE_ASSIGNED when the place is proven and not a fixed array (a chain's
    final place is judged by E2046). TypeRef: TYPE_SHAPE_LEGAL and
    TYPE_PLACEMENT_LEGAL, both for a multi-assign placeholder slot.
    """
    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}

    def kind_of(expr):
        """Does:    reads the TypeKind of an expression's proven type, looking through a REFERENCE.
        When:    prove_arrays, for receivers and targets.
        Expects: expr: an expression node, or None.
        Returns: the TypeKind; None for None or an unproven type.
        Mutates: nothing.
        Fails:   returns None when the type is not proven.
        Errors:  never.
        """
        resolved = _strip(proven_type(program, expr)) if expr is not None else None
        return resolved.kind if is_proven(resolved) else None

    def not_fixed(resolved) -> bool:
        """Does:    tests whether a place's type is proven and is not a fixed array.
        When:    prove_arrays, for FIXED_ARRAY_NOT_WHOLE_ASSIGNED.
        Expects: resolved: the place's resolved type, or None.
        Returns: True for a proven type other than FIXED_ARRAY, looking through a REFERENCE;
                 False otherwise.
        Mutates: nothing.
        Fails:   returns False for an unproven or missing type.
        Errors:  never.
        """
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
            # The chain's final place (E2046 judges it).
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
    """Does:    tests whether the cell rules (E2048, E5025) have nothing to say about a cell
             store.
    When:    prove_arrays, for CELL_OPERATOR_FITS on an IndexedAssignStmt.
    Expects: program: the analyzed Program. statement: the IndexedAssignStmt. target: the
             IndexExpr or MultiIndexExpr it writes.
    Returns: True when the element is a primitive, enum or struct (a value cell: both rules
             concern an object one), when an object cell is moved into with `:=`, or when it
             is given a new value by `=` from something that is not an existing place (a
             CREATE, NONE, a result); False otherwise.
    Mutates: nothing.
    Fails:   returns False when the array or its element type is unproven.
    Errors:  never.
    """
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
    """Does:    tests whether a TypeRef is a multi-assign slot that writes no type: the first
             slot into a name already declared, or a `$?` discard (`$?, int32 b, $? :=
             .triple()`).
    When:    prove_arrays, before judging a TypeRef's shape and placement.
    Expects: entry: the TypeRef's index entry.
    Returns: True for such a slot; False for any TypeRef outside a MultiAssignStmt.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(entry.parent).__name__ != "MultiAssignStmt":
        return False
    return entry.node.name == "?" or (
        entry.field_name == "first_type" and entry.parent.first_is_existing
    )


def _primitive_set(resolved) -> bool:
    """Does:    tests whether a type is a `Set` whose element type is a primitive:
             `Set[int32, ...]`, or the instance a use is retargeted to
             (`ENVZN:Set[int32,ENVZN:DefaultHasher[int32]]`).
    When:    prove_arrays, for SET_CLASS_ELEMENTS_CLONEABLE on set algebra.
    Expects: resolved: the left operand's resolved type, or None.
    Returns: True for such a Set; False otherwise.
    Mutates: nothing.
    Fails:   returns False for an unproven type or a class with no declaration.
    Errors:  never.
    """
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
    """Does:    finds the field `name` of the class the statement sits in.
    When:    prove_arrays, for a SelfAssignStmt's place.
    Expects: entry: the statement's index entry. name: the field name.
    Returns: the FieldDecl; None when the innermost class has no such field or no class
             encloses the statement.
    Mutates: nothing.
    Fails:   returns None when not found.
    Errors:  never.
    """
    for declaration in reversed(entry.declaration_chain):
        if type(declaration).__name__ == "ClassDecl":
            return next((f for f in declaration.fields if f.name == name), None)
    return None


def _shape_legal(written) -> bool:
    """Does:    tests whether a written type has no shape, or the plain growable `T[]`.
    When:    prove_arrays, for TYPE_SHAPE_LEGAL.
    Expects: written: a TypeRef.
    Returns: True then; False for a fixed, N+ or N-D shape, which stays owed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    fixed = written.fixed_dims or written.is_sso or written.is_ndarray or written.nd_dims
    return not fixed


_NATIVE_ARRAYS = frozenset({"ENVZN:NativeArray", "ENVZN:NativeNdArray"})


def _inside_native_array(entry) -> bool:
    """Does:    tests whether a node sits in the body of a native array's instance
             (ENVZN:NativeArray or ENVZN:NativeNdArray) over a C-ABI element: that array is
             the sanctioned exception (I.D.x), and its own body names the element it holds
             (`SIZE OF T`, `ev_arr_at[T]`).
    When:    _placement_legal, for a `C.` type; method_sig_diagnostics, for the same
             exception.
    Expects: entry: the node's index entry.
    Returns: True when any enclosing ClassDecl's template_id names a native array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return any(
        getattr(d, "template_id", None) in _NATIVE_ARRAYS
        for d in entry.declaration_chain
        if type(d).__name__ == "ClassDecl"
    )


def _fixed_extent(written) -> bool:
    """Does:    tests whether a written type has a compile-time extent: `T[N]`, or an N-D
             `T[3,4]`. `T[]`, `T[N+]` and a runtime-shaped `T[,]` go anywhere a type goes.
    When:    _placement_legal.
    Expects: written: a TypeRef.
    Returns: True for a fixed extent; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(written.fixed_dims and not written.is_sso) or bool(
        written.is_ndarray
        and any(getattr(d, "value", None) is not None for d in written.nd_dims or [])
    )


def _placement_legal(entry, resolved, iterators=frozenset()) -> bool:
    """Does:    tests whether none of the type-placement rule's cases can apply to a written
             type: a fixed extent outside a field or a local (E2040), a `_cxx` type, a C-ABI
             type outside a FOREIGN declaration (E2143), a `boolean` argument of a backing
             that cannot hold one (E2083), and an iterator in a data field (E1112).
    When:    prove_arrays, for TYPE_PLACEMENT_LEGAL.
    Expects: entry: the TypeRef's index entry. resolved: its resolution, or None. iterators:
             every iterator class this build can see.
    Returns: True when none applies; a `C.` type is allowed in a local native array (which a C
             function fills or reads, I.D.x) and inside a native array's body.
    Mutates: nothing.
    Fails:   returns False for an unproven type, so the claim stays owed.
    Errors:  none of its own; an error from holds_no_boolean or holds_iterator propagates.
    """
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
        # array of one, which a C function fills or reads (I.D.x).
        native_array = written.is_array or written.fixed_dims or written.is_ndarray
        if not (
            (native_array and type(entry.parent).__name__ == "VarDecl")
            or _inside_native_array(entry)
        ):
            return False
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
