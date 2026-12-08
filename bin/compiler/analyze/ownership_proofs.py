# compiler/analyze/ownership_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Ownership claims a primitive makes vacuous.

A primitive is a value: never moved, never borrowed, never EMPTY, and `=` always
copies it. So a claim about a primitive place holds by its type, and a class whose
data fields are all primitive has nothing to initialize, bind, or leave moved out.
These are the proofs this module makes. A handle's claims are the flow rules' —
the move, borrow and EMPTY walks — and stay owed here.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import is_proven, names_a_type, proven_type, vouch
from compiler.common.resolved_type import TypeKind

_RULE = "ownership_proofs"


def _primitive(resolved) -> bool:
    """Does:    tests whether a resolved type is a copyable value: a primitive, a STATUS or an enum,
             never moved, never borrowed (`=@` refuses one, E2075), never EMPTY.
    When:    the vacuous-ownership proofs here: prove_vacuous_ownership, _subscripts_lent,
             _argument_fits_mode and prove_call_and_target_ownership.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for a proven PRIMITIVE, STATUS or ENUM; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return is_proven(resolved) and resolved.kind in (
        TypeKind.PRIMITIVE,
        TypeKind.STATUS,
        TypeKind.ENUM,
    )


def prove_vacuous_ownership(program, context) -> None:
    """Does:    vouches every ownership claim a primitive place, or SELF, makes true: a class whose
             data fields are all primitive has nothing to initialize, bind or leave moved out; a
             primitive name is never moved or borrowed; a receiver that cannot be EMPTY.
    When:    the analyzer pipeline's ownership_proofs pass (pipeline_definition);
             tests/test_ownership_proofs.py.
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index. The program also carries
             resolved_declared_types.
    Returns: nothing.
    Mutates: the program's verdict ledger: REFERENCE_FIELDS_BOUND, CLASS_FIELDS_INITIALIZED,
             FIELDS_INITIALIZED and FIELDS_RESTORED_AT_EXIT for an all-primitive class;
             NAME_NOT_MOVED, VIEW_SOURCE_LIVE and REFERENCE_BOUND_BEFORE_READ for a primitive name;
             RECEIVER_NOT_EMPTY for a field read whose receiver cannot be EMPTY; FIELD_NOT_MOVED_OUT
             for a primitive field read; LOCAL_HANDLE_MODE_STABLE for a primitive local.
    Fails:   does nothing when no ledger is open (every vouch is then a no-op); a claim it cannot
             prove stays owed for the flow rules.
    Errors:  never.
    """
    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}

    def written(type_ref):
        """Does:    looks up a written TypeRef's resolved type.
        When:    prove_vacuous_ownership and all_fields_primitive.
        Expects: type_ref: a TypeRef, or None.
        Returns: its entry in resolved_declared_types, or None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return declared.get(getattr(type_ref, "nid", None))

    def all_fields_primitive(cls) -> bool:
        """Does:    tests whether every data field of a class is CONSTANT or primitive.
        When:    prove_vacuous_ownership, for each ClassDecl.
        Expects: cls: a ClassDecl.
        Returns: True when so, including for a class with no fields.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return all(f.is_constant or _primitive(written(f.type)) for f in cls.fields)

    for entry in node_index.nodes_of_kind("ClassDecl"):
        cls = entry.node
        if not all_fields_primitive(cls):
            continue
        vouch(program, cls, owed.REFERENCE_FIELDS_BOUND, _RULE)
        vouch(program, cls, owed.CLASS_FIELDS_INITIALIZED, _RULE)
        for init in [cls.init, *(cls.extra_inits or [])]:
            if init is not None:
                vouch(program, init, owed.FIELDS_INITIALIZED, _RULE)
        for method in cls.methods:
            vouch(program, method, owed.FIELDS_RESTORED_AT_EXIT, _RULE)
    for entry in node_index.nodes_of_kind("VarRef"):
        if _primitive(proven_type(program, entry.node)):
            vouch(program, entry.node, owed.NAME_NOT_MOVED, _RULE)
            vouch(program, entry.node, owed.VIEW_SOURCE_LIVE, _RULE)
            vouch(program, entry.node, owed.REFERENCE_BOUND_BEFORE_READ, _RULE)
    for entry in node_index.nodes_of_kind("FieldAccess"):
        node = entry.node
        receiver_entry = node_index.entry_of(node.obj)
        receiver_type = proven_type(program, node.obj)
        if (
            type(node.obj).__name__ == "SelfRef"
            or _never_empty(receiver_type)
            or _always_present(receiver_type)
            or (is_proven(receiver_type) and receiver_type.kind is TypeKind.REFERENCE)
            or _self_reference_field(entry, node.obj)
            or _reference_parameter(entry, node.obj)
            or type(node.obj).__name__ in ("MethodCallExpr", "CreateExpr")
            or _collection_element(program, node_index, entry, node.obj)
            or _invariant_field(program, node_index, node.obj)
            or (receiver_entry is not None and names_a_type(program, receiver_entry) is not None)
        ):
            vouch(program, node, owed.RECEIVER_NOT_EMPTY, _RULE)  # no instance to be EMPTY
        if _primitive(proven_type(program, node)):
            vouch(program, node, owed.FIELD_NOT_MOVED_OUT, _RULE)
    for entry in node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        if not _primitive(written(declaration.type)):
            continue
        vouch(program, declaration, owed.LOCAL_HANDLE_MODE_STABLE, _RULE)


def _never_empty(resolved) -> bool:
    """Does:    tests whether a type can never be EMPTY: a REFERENCE, a STRUCT or VALUE CLASS
             (stored inline), or a native array (EMPTY is the absence of a bare class handle,
             I.D.iv).
    When:    the receiver, argument and return proofs here;
             path_validity_proofs.ProgramFacts.present.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for those kinds; False otherwise, including for an unproven type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not is_proven(resolved):
        return False
    return resolved.kind in (
        TypeKind.REFERENCE,
        TypeKind.STRUCT,
        TypeKind.VALUE_CLASS,
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    )


def _always_present(resolved) -> bool:
    """Does:    tests whether a value is always present: a primitive, an enum (always one of its
             cases, I.D.iv(c)), a value that is never EMPTY (String, ByteBuffer, ...), or a native
             value-array, which EMPTY initialises to zero length (I.J.i(j)). One REFERENCE is seen
             through.
    When:    the receiver, argument and return proofs here;
             path_validity_proofs.ProgramFacts.present; element_receiver_diagnostics.
    Expects: resolved: a ResolvedType, or None.
    Returns: True in those cases; False otherwise, including for an unproven type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common import primitives

    if not is_proven(resolved):
        return False
    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        resolved = resolved.args[0]
    if resolved.kind in (
        TypeKind.ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    ):
        return True
    if resolved.kind is TypeKind.ENUM:
        return True  # an enum is always one of its cases; EMPTY is no enum (I.D.iv(c))
    name = getattr(resolved.decl, "name", "") if resolved.decl is not None else ""
    return resolved.kind is TypeKind.PRIMITIVE or name in primitives.always_present_type_names()


_PLACES = frozenset({"VarRef", "FieldAccess", "IndexExpr", "SelfRef"})


def _slots_for(params, args):
    """Does:    pairs each argument of a call with the parameter it lands in; a variadic last
             parameter takes every argument past the others.
    When:    prove_call_and_target_ownership, for CALL_ARGUMENT_MODES.
    Expects: params: the callee's parameters, or None. args: the call's arguments.
    Returns: the parameter per argument; None when there are no parameters to read or the counts
             cannot line up.
    Mutates: nothing.
    Fails:   returns None for a count mismatch.
    Errors:  never.
    """
    if params is None:
        return None
    if params and getattr(params[-1], "variadic", False):
        if len(args) < len(params) - 1:
            return None
        return list(params[:-1]) + [params[-1]] * (len(args) - len(params) + 1)
    return list(params) if len(params) == len(args) else None


def _mutable_param(param) -> bool:
    """Does:    tests whether a parameter is one the callee writes: MUTABLE REFERENCE, or a FOREIGN
             LOAD.
    When:    prove_call_and_target_ownership, counting a call's written slots (E6055).
    Expects: param: a Param or lambda slot.
    Returns: True when it is; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        getattr(param, "is_mutable_reference", False)
        or getattr(param, "is_load", False)
        or getattr(getattr(param, "type", None), "is_mutable_reference", False)
    )


class _LambdaSlot:
    """A lambda parameter's mode: REFERENCE. The lambda
    is lent the caller's value, as its `auto&&` lowering already passes it."""

    is_reference = True
    is_mutable_reference = False
    is_load = False
    variadic = False
    type = None


def _collection_element(program, node_index, entry, receiver) -> bool:
    """Does:    tests whether a receiver is `s` in `FOR s IN xs { ... }` over a kernel collection
             (`Array[T]`, ...), whose store refuses EMPTY (I.L(f)): every element it yields is
             present, unless the body rebinds the name.
    When:    prove_vacuous_ownership, prove_call_and_target_ownership and _argument_present.
    Expects: program: the analyzed Program. node_index: its node index. entry: the node's node-index
             entry. receiver: the receiver expression.
    Returns: True when the nearest FOR-IN binding the name iterates a kernel collection class and
             its body never assigns or redeclares the name.
    Mutates: nothing.
    Fails:   answers False for anything but a bare name, or when no enclosing FOR-IN binds it.
    Errors:  never.
    """
    if type(receiver).__name__ != "VarRef":
        return False
    for ancestor in node_index.ancestors(entry):
        loop = ancestor.node
        if type(loop).__name__ != "ForInStmt" or loop.var != receiver.name:
            continue
        from compiler.analyze.expr_diagnostics import _collection_class_names
        from compiler.analyze.path_validity_proofs import _subtree

        iterable = proven_type(program, loop.iterable)
        if is_proven(iterable) and iterable.kind is TypeKind.REFERENCE and iterable.args:
            iterable = iterable.args[0]
        name = getattr(getattr(iterable, "decl", None), "name", None) or ""
        name = name.split("[", 1)[0].rsplit(":", 1)[-1]  # `ENVZN:Array[ENVZN:Path]` is an Array
        if not (
            is_proven(iterable)
            and iterable.kind is TypeKind.CLASS
            and name in _collection_class_names()
        ):
            return False
        return not any(
            type(n).__name__ in ("AssignStmt", "VarDecl") and getattr(n, "name", None) == loop.var
            for n in _subtree(loop.body or [])
        )
    return False


import weakref

_INVARIANT_FIELDS: "weakref.WeakKeyDictionary" = (
    weakref.WeakKeyDictionary()
)  # node index → {class: fields}


def _invariant_field(program, node_index, receiver) -> bool:
    """Does:    tests whether `x.f` reads a field that is always present: every INIT of x's class
             sets it, and nothing in the program writes it EMPTY or moves it out (I.I(e)).
    When:    prove_vacuous_ownership, prove_call_and_target_ownership and _argument_present.
    Expects: program: the analyzed Program, with symbols. node_index: its node index. receiver: the
             receiver expression.
    Returns: True when the field is among the class's always-set fields.
    Mutates: the module-level `_INVARIANT_FIELDS` cache: the always-set fields per class, per node
             index (weakly held; an index that cannot be weakly held gets a throwaway cache).
    Fails:   answers False for anything but a field read, or an owner class it cannot resolve.
    Errors:  never.
    """
    if type(receiver).__name__ != "FieldAccess":
        return False
    owner = proven_type(program, receiver.obj)
    if is_proven(owner) and owner.kind is TypeKind.REFERENCE and owner.args:
        owner = owner.args[0]
    decl = getattr(owner, "decl", None) if is_proven(owner) else None
    tables = getattr(program, "symbols", None)
    if decl is None or tables is None:
        return False
    cls = tables.declaration("classes", decl.name, decl.module)
    if cls is None:
        return False
    try:
        per_index = _INVARIANT_FIELDS.setdefault(node_index, {})
    except TypeError:  # an index that cannot be weakly held
        per_index = {}
    key = (decl.name, decl.module)
    if key not in per_index:
        per_index[key] = _always_set_fields(program, node_index, cls)
    return receiver.field in per_index[key]


def _always_set_fields(program, node_index, cls) -> frozenset:
    """Does:    computes the fields of a class that every INIT sets and that nothing in the program
             writes EMPTY or moves out.
    When:    _invariant_field, once per class per node index.
    Expects: program: the analyzed Program. node_index: its node index. cls: the ClassDecl.
    Returns: the field names; empty for a class with no data fields or no INIT.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; field_validity_diagnostics._compute_initial_state's propagate.

    A `.f = EMPTY` counts only in a body of the class itself; a chained write ends in some
    other object's field and is judged by name. A `:=` from a field read that may be the
    class's own (_may_be_field_of) removes it: moved out somewhere.
    """
    from compiler.analyze.field_validity_diagnostics import POPULATED, _compute_initial_state

    # Every data field: whether its type can be EMPTY is the reader's question, and
    # a dependency's class (a kernel DateTime) is one this module's tables omit.
    tracked = [
        f for f in (getattr(cls, "fields", None) or []) if not getattr(f, "is_constant", False)
    ]
    names = {f.name for f in tracked}
    if not names or (cls.init is None and not getattr(cls, "extra_inits", None)):
        return frozenset()
    state = _compute_initial_state(cls, tracked, set())
    present = {n for n in names if state.get(n) == POPULATED}
    for kind in ("SelfAssignStmt", "AssignStmt", "VarDecl", "IndexedAssignStmt"):
        for entry in node_index.nodes_of_kind(kind):
            n = entry.node
            if kind == "SelfAssignStmt":
                written = [n.field, *(getattr(n, "chain", None) or [])]
                # `.f = EMPTY` empties THIS class's field only when it is written
                # here; a chain ends in some other object's field, judged by name.
                if type(n.expr).__name__ == "NoneLit" and (
                    len(written) > 1 or _in_class(entry, cls)
                ):
                    present -= set(written[-1:])
            elif kind == "AssignStmt" and getattr(n, "chain", None):
                if type(n.expr).__name__ == "NoneLit":
                    present -= {n.chain[-1]}
            source = n.init if kind == "VarDecl" else n.expr
            if (
                getattr(n, "op", "") == ":="
                and type(source).__name__ == "FieldAccess"
                and _may_be_field_of(program, entry, source, cls)
            ):
                present -= {source.field}  # moved out somewhere
    return frozenset(present)


def _in_class(entry, cls) -> bool:
    """Does:    tests whether an entry sits in a body of a class, or of an instance of it.
    When:    _always_set_fields and _may_be_field_of.
    Expects: entry: the node's node-index entry. cls: the ClassDecl.
    Returns: True when the innermost enclosing class is `cls` or has its name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    host = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )
    return host is cls or (host is not None and host.name == cls.name)


def _may_be_field_of(program, entry, access, cls) -> bool:
    """Does:    tests whether a field read may be a class's own field: SELF's in a body of the
             class, or a receiver whose resolved class is it, or one whose class is not resolved,
             which is judged as if it were.
    When:    _always_set_fields, for each `:=` from a field read.
    Expects: program: the analyzed Program. entry: the node's node-index entry. access: the
             FieldAccess. cls: the ClassDecl.
    Returns: True in those cases; False for a same-named field of another class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(access.obj).__name__ == "SelfRef":
        return _in_class(entry, cls)
    receiver = proven_type(program, access.obj)
    if is_proven(receiver) and receiver.kind is TypeKind.REFERENCE and receiver.args:
        receiver = receiver.args[0]
    if not is_proven(receiver) or receiver.decl is None:
        return True
    return receiver.decl.name == cls.name


def _argument_present(program, node_index, call_entry, argument) -> bool:
    """Does:    decides whether the argument of a REFERENCE or MUTABLE REFERENCE slot is never EMPTY
             where the call reads it, by a rule the analyzer already holds.
    When:    prove_call_and_target_ownership, for every non-plain slot and every RETURN;
             _prove_lambda_call.
    Expects: program: the analyzed Program. node_index: its node index. call_entry: the call's (or
             RETURN's) entry. argument: the argument expression.
    Returns: True for a REFERENCE value (never EMPTY, I.I.iv); SELF or a REFERENCE parameter; an
             element a kernel collection yields or stores (its store refuses EMPTY, I.L(f)); a field
             every INIT sets and nothing empties (I.I(e)); a local whose single binding in its
             method is a present value and which nothing moves out; or a field path an IS VALID test
             still covers (path_validity). False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    resolved = proven_type(program, argument)
    if is_proven(resolved) and resolved.kind is TypeKind.REFERENCE:
        return True
    kind = type(argument).__name__
    if kind == "SelfRef":
        return True
    if kind == "VarRef" and (
        _reference_parameter(call_entry, argument)
        or _collection_element(program, node_index, call_entry, argument)
        or _bound_present(program, call_entry, argument)
    ):
        return True
    if kind == "FieldAccess" and _invariant_field(program, node_index, argument):
        return True
    if kind == "IndexExpr" and _store_element(program, call_entry, argument):
        return True
    from compiler.analyze.path_validity_proofs import ProgramFacts, _proven, path_of

    path = path_of(argument) if kind in ("FieldAccess", "IndexExpr") else None
    argument_entry = node_index.entry_of(argument) if path is not None else None
    return (
        path is not None
        and argument_entry is not None
        and _proven(node_index, argument_entry, path, ProgramFacts(program))
    )


_STORE_HOLDERS = frozenset({"Array", "OrderedArray"})  # `.data` is their `T[]` store


def _store_element(program, entry, element) -> bool:
    """Does:    tests whether an element is `.data[i]` inside `Array` (or `OrderedArray`, which
             extends it), read from its own `T[]` store, which never holds EMPTY: append, insertAt
             and the other writes refuse an EMPTY value with FAILURE before any change (Array.ev).
    When:    prove_call_and_target_ownership and _argument_present.
    Expects: program: the analyzed Program. entry: the node's node-index entry. element: an
             IndexExpr.
    Returns: True when it is; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(element.obj).__name__ != "FieldAccess" or type(element.obj.obj).__name__ != "SelfRef":
        return False
    host = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )
    if host is None:
        return False
    name = (getattr(host, "template_id", None) or host.name).rsplit(":", 1)[-1].split("[", 1)[0]
    return name in _STORE_HOLDERS and element.obj.field == "data"


_PRESENT_VALUES = frozenset(
    {
        "CreateExpr",
        "StringLit",
        "IntLit",
        "BinaryLit",
        "FloatLit",
        "CharLit",
        "BoolLit",
        "ComplexLit",
        "MethodCallExpr",
        "PipeResultExpr",
    }
)


def _bound_present(program, entry, local) -> bool:
    """Does:    tests whether a local of the enclosing method is bound exactly once, to a present
             value, and never moved out or handed to an owning parameter.
    When:    _argument_present, for a bare-name argument.
    Expects: program: the analyzed Program, with call_resolutions. entry: the node's node-index
             entry. local: the VarRef.
    Returns: True when its one declaration and every reassignment bind a present value (a CREATE, a
             literal, a DUPLICATE of one, a call's result, trusted as present as a local bound from
             a call is) and no `x := local` or plain-parameter argument takes it.
    Mutates: nothing.
    Fails:   answers False for a parameter, a name inside a LAMBDA, a bare declaration (`T x` binds
             EMPTY and proves nothing), a `=@` binding, a destructuring write, or more than one
             declaration.
    Errors:  never.
    """
    from compiler.analyze.path_validity_proofs import ProgramFacts, _subtree

    method = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("MethodDecl", "InitDecl", "ConversionOp")
        ),
        None,
    )
    if method is None or any(type(d).__name__ == "LambdaExpr" for d in entry.declaration_chain):
        return False
    if any(
        not isinstance(p, str) and p.name == local.name
        for p in (getattr(method, "params", None) or ())
    ):
        return False
    facts = ProgramFacts(program)
    records = getattr(program, "call_resolutions", None) or {}

    def present(value) -> bool:
        """Does:    tests whether a value is present: a CREATE, a literal, a call's result, an
                 element of a pipe result, a DUPLICATE of a present value, or one ProgramFacts
                 proves never EMPTY.
        When:    _bound_present, for each binding.
        Expects: value: the bound expression.
        Returns: True when present; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        kind = type(value).__name__
        if kind == "DuplicateExpr":
            return present(value.value)
        if kind == "IndexExpr" and type(value.obj).__name__ == "PipeResultExpr":
            return True
        return kind in _PRESENT_VALUES or facts.present(value)

    bindings = 0
    for node in _subtree(method.body or []):
        kind = type(node).__name__
        if kind == "VarDecl" and node.name == local.name:
            if node.init is None or getattr(node, "op", "=") == "=@" or not present(node.init):
                return False
            bindings += 1
        elif kind == "AssignStmt" and node.name == local.name and not node.chain:
            if getattr(node, "op", "=") == "=@" or not present(node.expr):
                return False
        elif kind == "MultiAssignStmt" and local.name in (
            node.first_name,
            *(node.extra_names or ()),
        ):
            return False
        moved = node.init if kind == "VarDecl" else node.expr if kind == "AssignStmt" else None
        if (
            getattr(node, "op", "") == ":="
            and moved is not None
            and type(moved).__name__ == "VarRef"
            and moved.name == local.name
        ):
            return False
        if kind == "MethodCallExpr":
            decl = getattr(records.get(node.nid), "decl", None)
            lent = type(decl).__name__ == "Param"  # a LAMBDA lends each argument
            params = list(getattr(decl, "params", None) or []) if not lent else []
            for i, arg in enumerate(node.args or []):
                if type(arg).__name__ != "VarRef" or arg.name != local.name or lent:
                    continue
                slot = params[i] if i < len(params) else (params[-1] if params else None)
                if slot is None or _plain_param(slot):
                    return False
    return bindings == 1


def _recovered_error(node_index, entry, receiver) -> bool:
    """Does:    tests whether a receiver is `e` in `RECOVER (SomeError e) { ... }`: a PANIC always
             carries its error object, so the binding is never EMPTY unless the clause rebinds it.
    When:    prove_call_and_target_ownership, for CALL_RECEIVER_NOT_EMPTY.
    Expects: node_index: the node index. entry: the node's node-index entry. receiver: the receiver
             expression.
    Returns: True when the nearest RECOVER clause binding the name never assigns, redeclares or
             destructures it.
    Mutates: nothing.
    Fails:   answers False for anything but a bare name, or when no RECOVER clause binds it.
    Errors:  never.
    """
    if type(receiver).__name__ != "VarRef":
        return False
    for ancestor in node_index.ancestors(entry):
        clause = ancestor.node
        if type(clause).__name__ == "RecoverClause" and clause.bind_name == receiver.name:
            from compiler.analyze.path_validity_proofs import _subtree

            return not any(
                type(n).__name__ in ("AssignStmt", "VarDecl", "MultiAssignStmt")
                and receiver.name
                in (
                    getattr(n, "name", None),
                    getattr(n, "first_name", None),
                    *(getattr(n, "extra_names", None) or ()),
                )
                for n in _subtree(clause.body or [])
            )
    return False


def _subscripts_lent(program, call, decl) -> bool:
    """Does:    tests whether every subscript argument of a call is copied (a primitive element) or
             lent (a LAMBDA's argument, or a REFERENCE / MUTABLE REFERENCE parameter), so none
             removes its element (E3043's positive branch).
    When:    prove_call_and_target_ownership, for SUBSCRIPT_NOT_REMOVAL.
    Expects: program: the analyzed Program. call: the MethodCallExpr. decl: its resolved callee, or
             None.
    Returns: True when so; False for a subscript landing in a plain parameter or past the parameter
             list.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    lambda_call = type(decl).__name__ == "Param" and getattr(decl.type, "name", None) == "LAMBDA"
    params = list(getattr(decl, "params", None) or []) if decl is not None else []
    for i, arg in enumerate(call.args or []):
        if type(arg).__name__ not in ("IndexExpr", "MultiIndexExpr"):
            continue
        if _primitive(proven_type(program, arg)) or lambda_call:
            continue
        if i >= len(params):
            return False
        p = params[i]
        if not (
            getattr(p, "is_reference", False)
            or getattr(p, "is_mutable_reference", False)
            or getattr(getattr(p, "type", None), "is_reference", False)
            or getattr(getattr(p, "type", None), "is_mutable_reference", False)
        ):
            return False
    return True


def _prove_lambda_call(program, call, decl, node_index=None, entry=None) -> None:
    """Does:    vouches the argument claims of a call of a LAMBDA parameter (`func(.data[i])`): each
             argument is lent, so it fits a REFERENCE slot exactly as an ordinary call's would
             (CALL_ARGUMENT_MODES); the lambda's parameters are untyped and take each argument's own
             type, so every proven argument lands (CALL_ARGUMENTS_CONVERT).
    When:    prove_call_and_target_ownership, for a callee that is a LAMBDA parameter.
    Expects: program: the analyzed Program, whose verdict ledger is open. call: the call. decl: the
             LAMBDA Param. node_index, entry: the node index and the call's entry, or None.
    Returns: nothing.
    Mutates: the program's verdict ledger: each claim the call still owes and meets.
    Fails:   leaves a claim owed when an argument does not fit or is unproven.
    Errors:  AttributeError when no ledger is open (it reads `program.verdict_ledger` directly): the
             pipeline always opens one first.
    """
    ledger = program.verdict_ledger
    arguments = list(call.args or [])
    admitted = getattr(program, "reference_arguments_admitted", None) or set()
    types = [proven_type(program, a) for a in arguments]
    if (
        ledger.has_entry(call)
        and owed.CALL_ARGUMENT_MODES.name in ledger.entry_of(call).outstanding
        and all(
            _argument_fits_mode(
                _LambdaSlot(),
                a,
                t,
                getattr(a, "nid", None) in admitted
                or (node_index is not None and _argument_present(program, node_index, entry, a)),
                True,
                program,
                False,
            )
            for a, t in zip(arguments, types)
        )
    ):
        vouch(program, call, owed.CALL_ARGUMENT_MODES, _RULE)
    if (
        all(is_proven(t) for t in types)
        and ledger.has_entry(call)
        and owed.CALL_ARGUMENTS_CONVERT.name in ledger.entry_of(call).outstanding
    ):
        vouch(program, call, owed.CALL_ARGUMENTS_CONVERT, _RULE)


def _argument_fits_mode(
    param,
    argument,
    argument_type,
    admitted: bool = False,
    sole_mutable: bool = False,
    program=None,
    bind: bool = False,
) -> bool:
    """Does:    decides whether an argument fits its parameter's mode.
    When:    prove_call_and_target_ownership, per argument; _prove_lambda_call, with a REFERENCE
             lambda slot.
    Expects: param: the Param or lambda slot. argument: the argument expression. argument_type: its
             proven type, or None. admitted: whether the null-safety rule admitted it
             (`reference_arguments_admitted`) or it is proven present. sole_mutable: whether this is
             the call's only written slot. program: the analyzed Program. bind: True for a FOREIGN
             BIND's call.
    Returns: True when: a LOAD gets a named variable (E2102) that is not a read-only borrow
             (E6067) in the call's only written slot (E6055); a MUTABLE REFERENCE gets a writable
             place, in the only written slot, that is admitted or cannot be EMPTY; a plain variadic
             slot gets any value but EMPTY; a REFERENCE gets an admitted argument, a literal (never
             EMPTY, and alive for the call, E3021 being about STORING a temporary), or a place whose
             type cannot be EMPTY; a plain slot gets a proven non-borrow, a borrow when the callee
             is a BIND (C reads it, I.N h), or a borrow into a primitive slot (read by copy; E3038
             refuses one only for an owning class or type-parameter slot). False otherwise.
    Mutates: nothing.
    Fails:   answers False for an unproven argument to a plain slot.
    Errors:  never.
    """
    if getattr(param, "is_load", False):
        # The C function writes it: a named variable (E2102), never a read-only
        # borrow (E6067), and the call's only written slot (E6055).
        from compiler.analyze.arg_ownership_diagnostics import _arg_is_readonly_borrow
        from compiler.analyze.resolve_names import resolved_table

        return (
            sole_mutable
            and type(argument).__name__ == "VarRef"
            and not _arg_is_readonly_borrow(argument, resolved_table(program))
        )
    mutable = getattr(param, "is_mutable_reference", False) or getattr(
        getattr(param, "type", None), "is_mutable_reference", False
    )
    reference = getattr(param, "is_reference", False) or getattr(
        getattr(param, "type", None), "is_reference", False
    )
    if mutable:
        # A writable place (E6067: no read-only borrow widened — the rule's own test),
        # the call's only MUTABLE slot (E6055: no place lands in two), and not EMPTY
        # (E2080's ref-arg case, admitted by the null-safety rule).
        from compiler.analyze.arg_ownership_diagnostics import _arg_is_readonly_borrow
        from compiler.analyze.resolve_names import resolved_table

        return (
            sole_mutable
            and type(argument).__name__ in _PLACES
            and not _arg_is_readonly_borrow(argument, resolved_table(program))
            and (admitted or _never_empty(argument_type) or _always_present(argument_type))
        )
    if getattr(param, "variadic", False) and not reference:
        return type(argument).__name__ != "NoneLit"
    if reference:
        # The null-safety rule admitted it (a POPULATED place, or a temporary — E2080 /
        # E2169), or it is a place whose type cannot be EMPTY at all.
        # A literal is never EMPTY, and lives for the call it is read in (E3021 is
        # about STORING a temporary as a REFERENCE, which a parameter does not).
        return (
            admitted
            or type(argument).__name__ in _LITERAL_RECEIVERS
            or (
                type(argument).__name__ in _PLACES
                and (
                    _primitive(argument_type)
                    or _never_empty(argument_type)
                    or _always_present(argument_type)
                )
            )
        )
    if not is_proven(argument_type):
        return False
    if argument_type.kind is not TypeKind.REFERENCE:
        return True
    if bind:
        # A FOREIGN BIND's plain parameter is marshalled for C to READ (I.N h): C
        # never owns it, so a borrow is what it should be given.
        return True
    # A borrow into a plain slot: E3038 refuses it only for an owning class (or a type
    # parameter's) slot; a primitive slot reads the borrowed value by copy.
    from compiler.common import primitives

    return primitives.is_primitive(getattr(getattr(param, "type", None), "name", "") or "")


def _plain_param(param) -> bool:
    """Does:    tests whether a parameter is plain (owning): not REFERENCE, MUTABLE REFERENCE or
             LOAD.
    When:    prove_call_and_target_ownership (arguments and PARAM_MODE_LEGAL) and _bound_present.
    Expects: param: a Param.
    Returns: True when plain; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not (
        getattr(param, "is_reference", False)
        or getattr(param, "is_mutable_reference", False)
        or getattr(param, "is_load", False)
        or getattr(getattr(param, "type", None), "is_reference", False)
        or getattr(getattr(param, "type", None), "is_mutable_reference", False)
    )


def prove_call_and_target_ownership(program, context) -> None:
    """Does:    vouches the call, parameter, return and write-target claims that hold by what the
             node is.
    When:    the analyzer pipeline's call_ownership_proofs pass (pipeline_definition);
             tests/test_ownership_proofs.py and the floor-rule and census tests.
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index. The program also carries
             resolved_declared_types, call_resolutions, foreigns and symbols.
    Returns: nothing.
    Mutates: the program's verdict ledger: CALL_RECEIVER_NOT_EMPTY for a SELF or never-EMPTY
             receiver or a returned handle (trusted as present, as a local bound from a call
             is); the four receiver claims for a callee that is not MODIFY, and
             SELF_MODIFY_IN_MODIFY in a NAMESPACE (stateless, I.O(d)); SUBSCRIPT_NOT_REMOVAL;
             CALL_ARGUMENT_MODES; PARAM_MODE_LEGAL; RETURN_NOT_EMPTY_HANDLE; TARGETS_NOT_LOCKED;
             TARGET_NOT_LOCKED and TARGET_NOT_BORROWED_SOURCE for a primitive write target (no
             REFERENCE can borrow a primitive: `=@` refuses one, E2075), an unborrowed name, a `=@`
             rebind or a SYNCHRONIZED `m.data` write; and REFERENCE_BOUND_BEFORE_READ for a name
             that is not a REFERENCE (a REFERENCE read owes its binding only when it is one).
    Fails:   does nothing when no ledger is open (every vouch is then a no-op); a claim it cannot
             prove stays owed for the flow rules.
    Errors:  none of its own; _prove_lambda_call's AttributeError with no ledger open propagates.
    """
    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}
    records = getattr(program, "call_resolutions", None) or {}

    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        receiver = call.obj
        decl = getattr(records.get(call.nid), "decl", None)
        foreign = type(receiver).__name__ == "VarRef" and receiver.name == "FOREIGN"
        receiver_entry = node_index.entry_of(receiver) if receiver is not None else None
        if (
            receiver is None
            or foreign
            or type(receiver).__name__ == "SelfRef"
            or _always_present(proven_type(program, receiver))
            or _never_empty(proven_type(program, receiver))
            or type(receiver).__name__ in _LITERAL_RECEIVERS
            or _reference_parameter(entry, receiver)
            or _recovered_error(node_index, entry, receiver)
            or (type(receiver).__name__ == "VarRef" and receiver.name == "__super__")
            or type(receiver).__name__ in ("MethodCallExpr", "CreateExpr")
            or _collection_element(program, node_index, entry, receiver)
            or (type(receiver).__name__ == "IndexExpr" and _store_element(program, entry, receiver))
            or _invariant_field(program, node_index, receiver)
            or (receiver_entry is not None and names_a_type(program, receiver_entry) is not None)
        ):
            vouch(program, call, owed.CALL_RECEIVER_NOT_EMPTY, _RULE)
        if type(decl).__name__ == "Param" or (
            type(decl).__name__ in ("MethodDecl", "ForeignDecl", "MethodSig")
            and not getattr(decl, "is_modify", False)
        ):
            # A lambda value's call, or a plain method's or interface signature's
            # (an implementation keeps its signature's MODIFY), modifies no receiver: the
            # four receiver rules have nothing to judge. A MODIFY call is each rule's
            # own to vouch (CALL_RECEIVER_MUTABLE is split per rule).
            for claim in (
                owed.RECEIVER_NOT_READ_ONLY,
                owed.RECEIVER_NOT_BORROWED,
                owed.RECEIVER_NOT_LOCKED,
                owed.SELF_MODIFY_IN_MODIFY,
            ):
                vouch(program, call, claim, _RULE)
        host = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )
        if host is not None and host.is_namespace:
            # A NAMESPACE — a CONVERSIONS block parses as one — is stateless: no
            # variable field (E1107), no MODIFY (E1108), no SELF to modify (I.O(d)).
            vouch(program, call, owed.SELF_MODIFY_IN_MODIFY, _RULE)
        if not any(type(a).__name__ in ("IndexExpr", "MultiIndexExpr") for a in call.args or []):
            vouch(program, call, owed.SUBSCRIPT_NOT_REMOVAL, _RULE)
        elif _subscripts_lent(program, call, decl):
            vouch(program, call, owed.SUBSCRIPT_NOT_REMOVAL, _RULE)
        if decl is None and foreign:
            # A FOREIGN call: its BIND, which the call-resolution records do not hold.
            decl = next(
                (f for f in (getattr(program, "foreigns", None) or []) if f.name == call.method),
                None,
            )
        if (
            decl is not None
            and type(decl).__name__ == "Param"
            and getattr(decl.type, "name", None) == "LAMBDA"
        ):
            _prove_lambda_call(program, call, decl, node_index, entry)
            continue
        params = list(getattr(decl, "params", None) or []) if decl is not None else None
        slots = _slots_for(params, call.args or [])
        admitted = getattr(program, "reference_arguments_admitted", None) or set()
        sole_mutable = slots is not None and sum(1 for p in slots if _mutable_param(p)) <= 1
        bind = type(decl).__name__ == "ForeignDecl"
        if not call.args or (
            slots is not None
            and all(
                _argument_fits_mode(
                    p,
                    a,
                    proven_type(program, a),
                    getattr(a, "nid", None) in admitted
                    or (not _plain_param(p) and _argument_present(program, node_index, entry, a)),
                    sole_mutable,
                    program,
                    bind,
                )
                for p, a in zip(slots, call.args)
            )
        ):
            vouch(program, call, owed.CALL_ARGUMENT_MODES, _RULE)
    for entry in node_index.nodes_of_kind("Param"):
        param = entry.node
        in_bind = any(type(d).__name__ == "ForeignDecl" for d in entry.declaration_chain)
        # Outside a FOREIGN BIND, both mode rules fire in the parser (E1143, E2100):
        # a parameter that reached analysis has a legal mode. Inside one, a plain or
        # LOAD parameter is legal; a REFERENCE prefix is judged against the module's
        # STRUCTs (foreign_bind_diagnostics) and stays owed here.
        if (
            not in_bind
            or _plain_param(param)
            or (
                getattr(param, "is_load", False)
                and not (param.is_reference or param.is_mutable_reference)
            )
            or _bind_reference_param_legal(program, entry, param)
        ):
            vouch(program, param, owed.PARAM_MODE_LEGAL, _RULE)
    for entry in node_index.nodes_of_kind("ReturnStmt"):
        method = entry.nearest_declaration
        slot = declared.get(getattr(getattr(method, "return_type", None), "nid", None))
        value = entry.node.expr
        # Only a REFERENCE slot requires a non-EMPTY value: a bare class slot may
        # hold EMPTY (I.D.iv).
        reference_slot = (
            getattr(method, "returns_is_reference", False)
            or getattr(method, "returns_is_mutable_reference", False)
            or (slot is not None and slot.kind is TypeKind.REFERENCE)
        )
        value_type = proven_type(program, value) if value is not None else None
        # A pipe method's STATUS leaves no handle; a REFERENCE is never EMPTY (I.I.iv),
        # its `=@` having been judged where it was bound (E2169 / E2080).
        returns_no_empty = is_proven(value_type) and value_type.kind in (
            TypeKind.STATUS,
            TypeKind.REFERENCE,
        )
        if (
            value is None
            or not reference_slot
            or _always_present(slot)
            or _always_present(value_type)
            or returns_no_empty
            or _argument_present(program, node_index, entry, value)
        ):
            # The last: a value proven present as a REFERENCE argument is (an element
            # of a collection's store, a field every INIT sets, a guarded path).
            vouch(program, entry.node, owed.RETURN_NOT_EMPTY_HANDLE, _RULE)
    for entry in node_index.nodes_of_kind("MultiAssignStmt"):
        # TARGETS_NOT_LOCKED (E5003): no name the destructure writes is one a live
        # borrow in its method can hold — the multi-target form of TARGET_NOT_LOCKED.
        destructure = entry.node
        method = next(
            (
                d
                for d in reversed(entry.declaration_chain)
                if type(d).__name__ in ("MethodDecl", "InitDecl", "ConversionOp")
            ),
            None,
        )
        names = [destructure.first_name, *(destructure.extra_names or [])]
        if (
            method is not None
            and not any(type(d).__name__ == "LambdaExpr" for d in entry.declaration_chain)
            and not (set(names) & _borrowed_in(method))
        ):
            vouch(program, destructure, owed.TARGETS_NOT_LOCKED, _RULE)
    bound = getattr(getattr(program, "symbols", None), "bound_assign_targets", None) or {}
    for entry in node_index.nodes_of_kind("AssignStmt"):
        assignment = entry.node
        method = next(
            (
                d
                for d in reversed(entry.declaration_chain)
                if type(d).__name__ in ("MethodDecl", "InitDecl", "ConversionOp")
            ),
            None,
        )
        # A chained write `x.f = …` mutates x's storage: x is what must be unborrowed.
        enclosing = tuple(a.node for a in node_index.ancestors(entry))
        unborrowed = (
            method is not None
            and not any(type(d).__name__ == "LambdaExpr" for d in entry.declaration_chain)
            and assignment.name not in _borrowed_in(method, enclosing)
        )
        # A `=@` rebind moves the handle and changes no referent, so a borrow taken
        # through it (`value =@ cursor.value`) still holds what it held; only a
        # lock on the name itself (a FOR-IN, SYNCHRONIZED or iterator over it)
        # constrains it. And `m.data := …` inside `SYNCHRONIZED m` is the write the
        # lock exists for (I.Q).
        rebind = (
            method is not None
            and not assignment.chain
            and getattr(assignment, "op", None) == "=@"
            and assignment.name not in _locked_in(method)
        )
        guarded = assignment.chain == ["data"] and any(
            type(d.node).__name__ == "SynchronizedStmt"
            and type(getattr(d.node, "mutex_expr", None)).__name__ == "VarRef"
            and d.node.mutex_expr.name == assignment.name
            for d in node_index.ancestors(entry)
        )
        if (
            (
                not assignment.chain
                and _primitive(declared.get(getattr(bound.get(assignment.nid), "nid", None)))
            )
            or unborrowed
            or rebind
            or guarded
        ):
            # A copyable value, or a name no `=@`, FOR-IN or SYNCHRONIZED in its
            # method reads: no borrow of it can be live (E5003/E6048).
            vouch(program, assignment, owed.TARGET_NOT_LOCKED, _RULE)
            vouch(program, assignment, owed.TARGET_NOT_BORROWED_SOURCE, _RULE)
    type_names = getattr(getattr(program, "symbols", None), "type_name_varrefs", None) or set()
    for entry in node_index.nodes_of_kind("VarRef"):
        name = entry.node
        resolved = proven_type(program, name)
        # Not a REFERENCE, a type name, or a REFERENCE parameter (bound by the call).
        if (
            (is_proven(resolved) and resolved.kind is not TypeKind.REFERENCE)
            or getattr(name, "nid", None) in type_names
            or _a_parameter(entry)
            or (name.name == "FOREIGN" and entry.field_name == "obj")
            or names_a_type(program, entry) is not None
        ):
            vouch(program, name, owed.REFERENCE_BOUND_BEFORE_READ, _RULE)


def _locked_in(method) -> set:
    """Does:    collects every name a FOR-IN / FOR-EACH, a SYNCHRONIZED or an `->iterator()` /
             `->view()` in a method holds: the locks, as against the `=@` borrows.
    When:    prove_call_and_target_ownership, judging a `=@` rebind.
    Expects: method: a method-like declaration with a body.
    Returns: the root names locked; `*` added as soon as a LAMBDA is met, since a LAMBDA may hold
             anything and nothing is judged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    names: set = set()
    stack = [getattr(method, "body", None)]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        if not dataclasses.is_dataclass(item) or isinstance(item, type):
            continue
        kind = type(item).__name__
        source = (
            getattr(item, "iterable", None)
            if kind in ("ForInStmt", "ForEachStmt", "NdForEachStmt")
            else getattr(item, "mutex_expr", None)
            if kind == "SynchronizedStmt"
            else getattr(item, "obj", None)
            if kind == "MethodCallExpr" and getattr(item, "method", None) in ("iterator", "view")
            else None
        )
        while type(source).__name__ in ("FieldAccess", "IndexExpr"):
            source = getattr(source, "obj")
        if source is not None and type(source).__name__ == "VarRef":
            names.add(source.name)
        if kind == "LambdaExpr":
            return names | {"*"}  # a LAMBDA may hold anything: judge nothing
        for f in dataclasses.fields(item):
            stack.append(getattr(item, f.name))
    return names


def _borrowed_in(method, within=None) -> set:
    """Does:    collects every name (`x`) or SELF field (`.f`) a `=@`, a FOR-IN / FOR-EACH, a
             SYNCHRONIZED, an `->iterator()` / `->view()` or a LAMBDA in a method reads: every place
             a live borrow can hold.
    When:    prove_call_and_target_ownership, for TARGETS_NOT_LOCKED and TARGET_NOT_LOCKED.
    Expects: method: a method-like declaration with a body. within: the statements (the nodes
             themselves) enclosing the write being judged, or None.
    Returns: the names and `.field` spellings. `cursor =@ cursor.next` walks the borrow forward and
             is no borrow of `cursor`; a LAMBDA counts as a capture of everything it names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A FOR-IN, FOR-EACH or SYNCHRONIZED borrow is lexical — live only inside that
    statement — so with `within` given it counts only when the write sits inside it. The
    other borrows outlive their statement and always count.
    """
    import dataclasses

    sources: list = []
    stack = [getattr(method, "body", None)]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        if not dataclasses.is_dataclass(item) or isinstance(item, type):
            continue
        kind = type(item).__name__
        if (
            kind in ("VarDecl", "AssignStmt", "SelfAssignStmt")
            and getattr(item, "op", None) == "=@"
        ):
            source = getattr(item, "init" if kind == "VarDecl" else "expr")
            root = source
            while type(root).__name__ in ("FieldAccess", "IndexExpr"):
                root = getattr(root, "obj")
            # `cursor =@ cursor.next` walks the borrow forward: `cursor` is lent to no
            # other holder by it, so it is no borrow of `cursor`.
            if not (
                kind == "AssignStmt"
                and type(root).__name__ == "VarRef"
                and getattr(root, "name") == getattr(item, "name")
            ):
                sources.append(source)
        elif kind in ("ForInStmt", "ForEachStmt", "NdForEachStmt"):
            if within is None or any(item is s for s in within):
                sources.append(getattr(item, "iterable"))
        elif kind == "SynchronizedStmt":
            if within is None or any(item is s for s in within):
                sources.append(getattr(item, "mutex_expr"))
        elif kind == "MethodCallExpr" and getattr(item, "method") in ("iterator", "view"):
            sources.append(getattr(item, "obj"))  # the mutation lock's two borrows (E5003)
        elif kind == "LambdaExpr":
            sources.append(item)  # a capture, conservatively a borrow
        stack.extend(getattr(item, f.name, None) for f in dataclasses.fields(item))
    names: set = set()
    stack = sources
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        if not dataclasses.is_dataclass(item) or isinstance(item, type):
            continue
        if type(item).__name__ == "VarRef":
            names.add(getattr(item, "name"))
        elif (
            type(item).__name__ == "FieldAccess"
            and type(getattr(item, "obj")).__name__ == "SelfRef"
        ):
            names.add("." + getattr(item, "field"))
        stack.extend(getattr(item, f.name, None) for f in dataclasses.fields(item))
    return names


# A receiver that is a literal (`5->toString()`) or a CREATE — which is what the format
# rewrite makes of `("$1 x")->format(n)`'s template — is a fresh value, never EMPTY.
_LITERAL_RECEIVERS = frozenset(
    {"StringLit", "IntLit", "BinaryLit", "FloatLit", "CharLit", "BoolLit", "CreateExpr"}
)


def _reference_parameter(entry, receiver) -> bool:
    """Does:    tests whether a receiver names a REFERENCE or MUTABLE REFERENCE parameter of its
             method that no local shadows: a REFERENCE is never EMPTY (E2169 refuses one at every
             call).
    When:    prove_vacuous_ownership, prove_call_and_target_ownership and _argument_present.
    Expects: entry: the node's node-index entry. receiver: the receiver expression.
    Returns: True when it does; False for a qualified name, a lambda's bare-name parameter (no
             Param, so no mode), or a parameter a local shadows.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(receiver).__name__ != "VarRef" or receiver.qualifier:
        return False
    method = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("MethodDecl", "InitDecl", "LambdaExpr")
        ),
        None,
    )
    # A lambda's parameters may be bare names (no Param node, so no mode): never a
    # REFERENCE parameter.
    param = next(
        (
            p
            for p in (getattr(method, "params", None) or ())
            if not isinstance(p, str) and p.name == receiver.name
        ),
        None,
    )
    if param is None or not (
        param.is_reference
        or param.is_mutable_reference
        or getattr(param.type, "is_reference", False)
        or getattr(param.type, "is_mutable_reference", False)
    ):
        return False
    return not any(d.name == receiver.name for d in _declarations_in(method))


def _a_parameter(entry) -> bool:
    """Does:    tests whether a VarRef's name is a parameter of its method that no local in the
             method shares.
    When:    prove_call_and_target_ownership, for REFERENCE_BOUND_BEFORE_READ (a parameter is bound
             by the call).
    Expects: entry: the node's node-index entry.
    Returns: True when so; False outside a method, INIT or LAMBDA.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    method = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("MethodDecl", "InitDecl", "LambdaExpr")
        ),
        None,
    )
    if method is None:
        return False
    name = entry.node.name
    if not any(getattr(p, "name", None) == name for p in getattr(method, "params", None) or ()):
        return False
    return not any(getattr(d, "name", None) == name for d in _declarations_in(method))


def _declarations_in(method):
    """Does:    yields every VarDecl in a method's body, at any depth, not descending into a LAMBDA
             or a nested class.
    When:    _reference_parameter, _a_parameter and prove_stable_handle_modes; access_proofs and
             conversion_proofs.
    Expects: method: anything with a `body` (a method, or a stand-in holding one block).
    Returns: a generator of VarDecls; nothing for no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    stack = [getattr(method, "body", None)]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            if type(item).__name__ == "VarDecl":
                yield item
            if type(item).__name__ in ("LambdaExpr", "ClassDecl"):
                continue
            stack.extend(getattr(item, f.name, None) for f in dataclasses.fields(item))


def _shared_mutable_reference(field) -> bool:
    """Does:    tests whether a field is a SHARED MUTABLE REFERENCE.
    When:    prove_field_ownership.
    Expects: field: a FieldDecl.
    Returns: True when it carries SHARED and is a MUTABLE REFERENCE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "SHARED" in (field.modifiers or []) and bool(field.is_mutable_reference)


_BODIES = frozenset({"MethodDecl", "InitDecl", "LambdaExpr", "ConversionOp"})


def prove_unmovable_names(program, context) -> None:
    """Does:    vouches NAME_NOT_MOVED and VIEW_SOURCE_LIVE where the move checker has nothing to
             walk: a type name (no value to move), and a name outside every executable body (a
             CONSTANT or field initializer, where no local exists to be moved).
    When:    the analyzer pipeline's unmovable_name_proofs pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger: the two claims on each such VarRef.
    Fails:   does nothing when no ledger is open (every vouch is then a no-op); a claim it cannot
             prove stays owed for the flow rules.
    Errors:  never.
    """
    for entry in context.node_index.nodes_of_kind("VarRef"):
        from compiler.analyze.control_flow_scope import body_owner

        outside = (
            body_owner(context.node_index, entry) is None
            and not any(type(d).__name__ in _BODIES for d in entry.declaration_chain)
            and context.node_index.entry_of(entry.node) is not None
            and not any(a.kind in _BODIES for a in context.node_index.ancestors(entry))
        )
        if outside or names_a_type(program, entry) is not None:
            vouch(program, entry.node, owed.NAME_NOT_MOVED, _RULE)
            vouch(program, entry.node, owed.VIEW_SOURCE_LIVE, _RULE)


def prove_field_ownership(program, context) -> None:
    """Does:    vouches the SHARED MUTABLE REFERENCE claims that are vacuous:
             SHARED_REFERENCE_TARGET on any other field, and SMR_REFERENT_NOT_SELF on a SELF write
             (chained ones included) whose field is not one.
    When:    the analyzer pipeline's field_ownership_proofs pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger: those two claims.
    Fails:   skips a SELF write whose field it cannot find. does nothing when no ledger is open
             (every vouch is then a no-op); a claim it cannot prove stays owed for the flow rules.
    Errors:  never.
    """
    node_index = context.node_index
    for entry in node_index.nodes_of_kind("FieldDecl"):
        if not _shared_mutable_reference(entry.node):
            vouch(program, entry.node, owed.SHARED_REFERENCE_TARGET, _RULE)
    from compiler.analyze.access_proofs import chained_self_field

    for entry in node_index.nodes_of_kind("SelfAssignStmt"):
        write = entry.node
        owner = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )
        field = next((f for f in (owner.fields if owner else ()) if f.name == write.field), None)
        if write.chain:
            # The field the chain ends at, so a chained SELF write is judged.
            field = chained_self_field(program, owner, write)
        if field is None:
            continue
        if not _shared_mutable_reference(field):
            vouch(program, write, owed.SMR_REFERENT_NOT_SELF, _RULE)


def prove_operator_fit(program, context) -> None:
    """Does:    vouches DECLARED_BINDING_FORM, read from the parser's stamp: it checked that a
             REFERENCE declaration took `=@` (E1111) and an owned one did not (E6038).
    When:    the analyzer pipeline's operator_fit_proofs pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger: DECLARED_BINDING_FORM on each initialized VarDecl stamped
             `binding_form_checked`.
    Fails:   does nothing when no ledger is open (every vouch is then a no-op); a claim it cannot
             prove stays owed for the flow rules.
    Errors:  never.
    """
    for entry in context.node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        if declaration.init is not None and getattr(declaration, "binding_form_checked", False):
            vouch(program, declaration, owed.DECLARED_BINDING_FORM, _RULE)


def prove_stable_handle_modes(program, context) -> None:
    """Does:    vouches LOCAL_HANDLE_MODE_STABLE (E3039): the local is never re-bound in another
             mode — a `=@` local is never reassigned with `=` or `:=`, and any other local is never
             re-bound with `=@`.
    When:    the analyzer pipeline's handle_mode_proofs pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger: LOCAL_HANDLE_MODE_STABLE where it holds.
    Fails:   leaves owed a name declared twice in its method unless its own block holds exactly one
             declaration of it (one per WHEN arm; E3012 refuses a shadow), then judges only that
             block's writes. does nothing when no ledger is open (every vouch is then a no-op); a
             claim it cannot prove stays owed for the flow rules.
    Errors:  never.

    A `MUTABLE REFERENCE <primitive>` local's `=` writes through to the referent rather
    than rebinding it, so it does not count against a `=@` declaration.
    """
    for entry in context.node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        method = next(
            (
                d
                for d in reversed(entry.declaration_chain)
                if type(d).__name__ in ("MethodDecl", "InitDecl", "LambdaExpr", "ConversionOp")
            ),
            None,
        )
        if method is None:
            continue
        name = declaration.name
        operators = {a.op for a in _assignments_in(method) if a.name == name and not a.chain}
        if not operators:
            # Never re-bound at all: whichever declaration of the name, its mode stays.
            vouch(program, declaration, owed.LOCAL_HANDLE_MODE_STABLE, _RULE)
            continue
        if sum(1 for d in _declarations_in(method) if d.name == name) != 1:
            # Declared again elsewhere in the method (one per WHEN arm): judge the
            # writes in this declaration's own block, where no other declaration
            # of the name can stand (E3012 refuses a shadow).
            from types import SimpleNamespace

            block = getattr(entry.parent, entry.field_name, None)
            scope = SimpleNamespace(body=block)
            if (
                not isinstance(block, list)
                or sum(1 for d in _declarations_in(scope) if d.name == name) != 1
            ):
                continue
            operators = {a.op for a in _assignments_in(scope) if a.name == name and not a.chain}
        handle = declaration.op == "=@"
        if handle and _writes_through(declaration):
            operators = operators - {"="}  # `m = v` writes the referent
        if (handle and not operators & {"=", ":="}) or (not handle and "=@" not in operators):
            vouch(program, declaration, owed.LOCAL_HANDLE_MODE_STABLE, _RULE)


def _writes_through(declaration) -> bool:
    """Does:    tests whether a local is a `MUTABLE REFERENCE <primitive>`, whose `=` writes through
             it to the referent rather than rebinding it (reference_field_diagnostics).
    When:    prove_stable_handle_modes.
    Expects: declaration: a VarDecl.
    Returns: True when so; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common import primitives

    declared = declaration.type
    return bool(
        getattr(declared, "is_mutable_reference", False)
        and primitives.is_primitive(getattr(declared, "name", "") or "")
    )


def _assignments_in(method):
    """Does:    yields every AssignStmt in a method's body, at any depth, not descending into a
             LAMBDA or a nested class.
    When:    prove_stable_handle_modes.
    Expects: method: anything with a `body`.
    Returns: a generator of AssignStmts; nothing for no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    stack = [getattr(method, "body", None)]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            if type(item).__name__ == "AssignStmt":
                yield item
            if type(item).__name__ in ("LambdaExpr", "ClassDecl"):
                continue
            stack.extend(getattr(item, f.name, None) for f in dataclasses.fields(item))


def prove_fields_initialized(program, context) -> None:
    """Does:    vouches FIELDS_INITIALIZED, derived per INIT: its class assigns every class-typed
             field (CLASS_FIELDS_INITIALIZED, E2079) and binds every REFERENCE field
             (REFERENCE_FIELDS_BOUND, E1121) in every INIT, and the move analysis, fatal on an owned
             field left moved out (E3026), has run.
    When:    the analyzer pipeline's fields_initialized_proofs pass (pipeline_definition), after the
             moves are computed.
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, with node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger: FIELDS_INITIALIZED on each INIT that owes it.
    Fails:   does nothing when no ledger is open; skips an INIT with no class, an unledgered class,
             or one still owing either field claim.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    for entry in context.node_index.nodes_of_kind("InitDecl"):
        cls = (
            entry.nearest_declaration
            if type(entry.nearest_declaration).__name__ == "ClassDecl"
            else next(
                (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"),
                None,
            )
        )
        if cls is None or not ledger.has_entry(cls):
            continue
        still_owed = ledger.entry_of(cls).outstanding  # `owes` is "declares"
        if (
            owed.CLASS_FIELDS_INITIALIZED.name in still_owed
            or owed.REFERENCE_FIELDS_BOUND.name in still_owed
        ):
            continue
        if ledger.has_entry(entry.node) and ledger.entry_of(entry.node).owes(
            owed.FIELDS_INITIALIZED.name
        ):
            vouch(program, entry.node, owed.FIELDS_INITIALIZED, _RULE)


def _bind_reference_param_legal(program, entry, param) -> bool:
    """Does:    tests whether a FOREIGN BIND's `REFERENCE` / `MUTABLE REFERENCE` parameter is one
             the E1143 rule admits: the bind's own `T`, or a STRUCT or UNION (the module's or the
             kernel's), never an array of either.
    When:    prove_call_and_target_ownership, for PARAM_MODE_LEGAL inside a BIND.
    Expects: program: the analyzed Program, with symbols and unions. entry: the node's node-index
             entry. param: the Param.
    Returns: True when admitted; False for a plain parameter, no type, or an array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A UNION crosses as a STRUCT does: `REFERENCE NumStore store` is a `const NumStore *`.
    """
    t = param.type
    if (
        not (param.is_reference or param.is_mutable_reference)
        or t is None
        or t.is_array
        or t.fixed_dims
        or t.is_ndarray
    ):
        return False
    bind = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ForeignDecl"), None
    )
    if bind is not None and t.name in (bind.type_params or ()):
        return True
    tables = getattr(program, "symbols", None)
    # A UNION crosses as a STRUCT does (the bind rule admits the module's unions
    # beside its structs): `REFERENCE NumStore store` is a `const NumStore *`.
    unions = {u.name for u in (getattr(program, "unions", None) or [])}
    return (tables is not None and t.name in tables.structs) or t.name in unions


def _self_reference_field(entry, receiver) -> bool:
    """Does:    tests whether a receiver is `.f` where the enclosing class declares `f` a (MUTABLE)
             REFERENCE: never EMPTY (I.I.iv); the typer reads it as its referent's class.
    When:    prove_vacuous_ownership, for RECEIVER_NOT_EMPTY.
    Expects: entry: the node's node-index entry. receiver: the receiver expression.
    Returns: True when so; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(receiver).__name__ != "FieldAccess" or type(receiver.obj).__name__ != "SelfRef":
        return False
    cls = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )
    field = next(
        (f for f in (cls.fields if cls is not None else ()) if f.name == receiver.field), None
    )
    return field is not None and (field.is_reference or field.is_mutable_reference)
