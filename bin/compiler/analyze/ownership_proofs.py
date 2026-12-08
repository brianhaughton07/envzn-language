# compiler/analyze/ownership_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Ownership claims a primitive makes vacuous (Phase 9 of 11, step 4,
references-ownership).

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
    """A copyable value: a primitive, a STATUS or an enum — never moved, never
    borrowed (`=@` refuses one, E2075), never EMPTY."""
    return is_proven(resolved) and resolved.kind in (
        TypeKind.PRIMITIVE,
        TypeKind.STATUS,
        TypeKind.ENUM,
    )


def prove_vacuous_ownership(program, context) -> None:
    """Vouch for every ownership claim a primitive place, or SELF, makes true."""
    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}

    def written(type_ref):
        return declared.get(getattr(type_ref, "nid", None))

    def all_fields_primitive(cls) -> bool:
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
        # DEAD-CANDIDATE 2026-11-19 — INIT_OPERATOR_FITS split per rule (option A).
        # if (declaration.init is not None and declaration.op == "="
        #         and _primitive(proven_type(program, declaration.init))):
        #     vouch(program, declaration, owed.INIT_OPERATOR_FITS, _RULE)
    # DEAD-CANDIDATE 2026-11-19 — ASSIGN_OPERATOR_FITS split per rule (option A).
    # bound = getattr(getattr(program, "symbols", None), "bound_assign_targets", None) or {}
    # for entry in node_index.nodes_of_kind("AssignStmt"):
    #     assignment = entry.node
    #     binding = bound.get(assignment.nid)
    #     target = written(binding)         # the binding's written TypeRef
    #     if (not assignment.chain and assignment.op == "=" and _primitive(target)
    #             and _primitive(proven_type(program, assignment.expr))):
    #         vouch(program, assignment, owed.ASSIGN_OPERATOR_FITS, _RULE)


def _never_empty(resolved) -> bool:
    """A REFERENCE (never EMPTY), a STRUCT or a VALUE CLASS (stored inline), or a
    native array (EMPTY is the absence of a bare class handle, I.D.iv)."""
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
    """A primitive, a value that is never EMPTY (String, ByteBuffer, …), or a native
    value-array, which EMPTY initialises to zero length (I.J.i(j))."""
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
    """The parameter each argument lands in — a variadic last parameter takes every
    argument past the others — or None when the counts cannot line up."""
    if params is None:
        return None
    if params and getattr(params[-1], "variadic", False):
        if len(args) < len(params) - 1:
            return None
        return list(params[:-1]) + [params[-1]] * (len(args) - len(params) + 1)
    return list(params) if len(params) == len(args) else None


def _mutable_param(param) -> bool:
    """A parameter the callee writes: MUTABLE REFERENCE, or a FOREIGN LOAD."""
    return bool(
        getattr(param, "is_mutable_reference", False)
        or getattr(param, "is_load", False)
        or getattr(getattr(param, "type", None), "is_mutable_reference", False)
    )


class _LambdaSlot:
    """A lambda parameter's mode: REFERENCE (Brian, 2026-11-21, gh #568). The lambda
    is lent the caller's value, as its `auto&&` lowering already passes it."""

    is_reference = True
    is_mutable_reference = False
    is_load = False
    variadic = False
    type = None


def _collection_element(program, node_index, entry, receiver) -> bool:
    """`s` in `FOR s IN xs { … s->m() … }` over a kernel collection (`Array[T]`, …),
    whose store refuses EMPTY (I.L(f)): every element it yields is present, unless
    the body rebinds the name."""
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
    """`x.f` where `f` is always present: every INIT of x's class sets it, and
    nothing in the program writes it EMPTY or moves it out (I.I(e))."""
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
    """`entry` sits in a body of `cls` (or of an instance of it)."""
    host = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )
    return host is cls or (host is not None and host.name == cls.name)


def _may_be_field_of(program, entry, access, cls) -> bool:
    """The field `access` reads may be `cls`'s own: SELF's in a body of `cls`, or a
    receiver whose resolved class is `cls` — or one whose class is not resolved,
    which is judged as if it were. A same-named field of another class is not."""
    if type(access.obj).__name__ == "SelfRef":
        return _in_class(entry, cls)
    receiver = proven_type(program, access.obj)
    if is_proven(receiver) and receiver.kind is TypeKind.REFERENCE and receiver.args:
        receiver = receiver.args[0]
    if not is_proven(receiver) or receiver.decl is None:
        return True
    return receiver.decl.name == cls.name


def _argument_present(program, node_index, call_entry, argument) -> bool:
    """The argument of a REFERENCE or MUTABLE REFERENCE slot is never EMPTY where the
    call reads it, by a rule the analyzer already holds (Phase 9 of 11, step 4):
    a REFERENCE value (never EMPTY, I.I.iv); SELF or a REFERENCE parameter; an
    element a kernel collection yields or stores (its store refuses EMPTY, I.L(f));
    a field every INIT sets and nothing empties (I.I(e)); a local whose every
    binding in its method is a present value or a call's result and which nothing
    moves out; or a field path an IS VALID test still covers (path_validity)."""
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
    """`.data[i]` inside `Array` (or `OrderedArray`, which extends it), read from its
    own `T[]` store: Array never stores EMPTY — append, insertAt and the other
    writes refuse an EMPTY value with FAILURE before any change (Array.ev)."""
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
    """`local` is a local of the enclosing method each of whose bindings is a present
    value — a CREATE, a literal, a DUPLICATE of a present value, a call's result
    (trusted as present, as a local bound from a call is: Brian, 2026-11-24) — and
    which no statement of the method moves out (`x := local`) or hands to an
    owning parameter. A bare declaration (`T x`) binds EMPTY and proves nothing."""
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
    """`e` in `RECOVER (SomeError e) { … e->message() … }`: a PANIC always carries
    its error object, so the binding is never EMPTY unless the clause rebinds it."""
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
    """Every subscript argument of `call` is copied (a primitive element) or lent
    (a LAMBDA's argument, or a REFERENCE / MUTABLE REFERENCE parameter), so none
    removes its element (E3043's positive branch)."""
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
    """A call of a LAMBDA parameter (`func(.data[i])`): each argument is lent, so it
    fits a REFERENCE slot exactly as an ordinary call's would (CALL_ARGUMENT_MODES);
    the lambda's parameters are untyped and take each argument's own type, so every
    proven argument lands (CALL_ARGUMENTS_CONVERT)."""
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
    """A plain (owning) parameter takes a value that is not a borrow — a variadic
    one any value (the ownership rule passes over it, E3038); a read REFERENCE
    takes a place whose type cannot be EMPTY. A MUTABLE REFERENCE or a LOAD is not
    proven here (its rules read the whole call)."""
    if getattr(param, "is_load", False):
        # The C function writes it: a named variable (E2102), never a read-only
        # borrow (E6067, gh #556), and the call's only written slot (E6055).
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
    return not (
        getattr(param, "is_reference", False)
        or getattr(param, "is_mutable_reference", False)
        or getattr(param, "is_load", False)
        or getattr(getattr(param, "type", None), "is_reference", False)
        or getattr(getattr(param, "type", None), "is_mutable_reference", False)
    )


def prove_call_and_target_ownership(program, context) -> None:
    """The call, parameter, return and write-target claims that hold by what the
    node is: a SELF or never-EMPTY receiver, a returned handle (trusted as present,
    as a local bound from a call is — Brian, 2026-11-24), a callee that is not MODIFY, no
    subscript among the arguments, a plain parameter, a slot that is never a
    handle, and a primitive write target (no REFERENCE can borrow a primitive:
    `=@` refuses one, E2075). A REFERENCE read owes its binding only when it is one."""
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
            # own to vouch (CALL_RECEIVER_MUTABLE split per rule, 2026-11-18).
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


# DEAD-CANDIDATE 2026-11-18 — CALL_RECEIVER_MUTABLE was split per rule (Brian, option A);
# each receiver rule now vouches its own claim, so this whole-method approximation of
# four rules has no caller. Remove after a clean full-suite run.
# def _owned_unborrowed_receiver(program, entry) -> bool:
#     """A MODIFY call's receiver the caller owns outright and nothing borrows: a plain
#     local or plain parameter, or — from an INIT or a MODIFY method — a field of
#     SELF, of no REFERENCE type (E6071), never the source of a `=@`, a FOR-IN or a
#     SYNCHRONIZED in the method (E6048/E5003/E6047), outside any LAMBDA (a capture)."""
#     receiver = entry.node.obj
#     if any(type(d).__name__ == "LambdaExpr" for d in entry.declaration_chain):
#         return False
#     method = next((d for d in reversed(entry.declaration_chain)
#                    if type(d).__name__ in ("MethodDecl", "InitDecl")), None)
#     if method is None:
#         return False
#     if receiver is None or type(receiver).__name__ == "SelfRef":
#         # An implicit-SELF call: from an INIT or a MODIFY method (E1098), with no
#         # field of SELF under a borrow in the method.
#         modifies = type(method).__name__ == "InitDecl" or getattr(method, "is_modify", False)
#         return modifies and not any(k.startswith(".") for k in _borrowed_in(method))
#     resolved = proven_type(program, receiver)
#     if type(receiver).__name__ == "VarRef" and not receiver.qualifier:
#         param = next((p for p in getattr(method, "params", None) or () if p.name == receiver.name), None)
#         mutable = param is not None and (getattr(param, "is_mutable_reference", False) or getattr(
#             getattr(param, "type", None), "is_mutable_reference", False))
#         if mutable and not any(d.name == receiver.name for d in _declarations_in(method)):
#             # A MUTABLE REFERENCE parameter: writable through (E6071 is a read-only one).
#             return receiver.name not in _borrowed_in(method)
#     if not is_proven(resolved) or resolved.kind is TypeKind.REFERENCE:
#         return False
#     if type(receiver).__name__ == "VarRef" and not receiver.qualifier:
#         key = receiver.name
#         param = next((p for p in getattr(method, "params", None) or () if p.name == key), None)
#         local = [d for d in _declarations_in(method) if d.name == key]
#         if param is not None:
#             if local or not _plain_param(param):
#                 return False
#         elif len(local) != 1 or local[0].op == "=@" or getattr(local[0].type, "is_reference", False) \
#                 or getattr(local[0].type, "is_mutable_reference", False):
#             return False
#     elif (type(receiver).__name__ == "FieldAccess" and type(receiver.obj).__name__ == "SelfRef"):
#         if not (type(method).__name__ == "InitDecl" or getattr(method, "is_modify", False)):
#             return False
#         key = "." + receiver.field
#     else:
#         return False
#     return key not in _borrowed_in(method)


def _locked_in(method) -> set:
    """Every name a FOR-IN / FOR-EACH, a SYNCHRONIZED or an `->iterator()` /
    `->view()` in the method holds — the locks, as against the `=@` borrows."""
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
    """Every name (`x`) or SELF field (`.f`) a `=@`, a FOR-IN / FOR-EACH, a
    SYNCHRONIZED, an `->iterator()` / `->view()` or a LAMBDA in the method reads —
    every place a live borrow can hold.

    `within`, when given, is the statements (the nodes themselves) enclosing the
    write being judged. A FOR-IN, FOR-EACH or SYNCHRONIZED borrow is lexical — it is
    live only inside that statement — so it counts only when the write sits inside
    it. The other borrows outlive their statement and always count."""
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
    """`receiver` names a REFERENCE or MUTABLE REFERENCE parameter of its method that
    no local shadows: a REFERENCE is never EMPTY (E2169 refuses one at every call)."""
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
    """The name is a parameter of its method and no local in that method shares it."""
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
    """Every VarDecl in a method's body (any depth)."""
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
    return "SHARED" in (field.modifiers or []) and bool(field.is_mutable_reference)


_BODIES = frozenset({"MethodDecl", "InitDecl", "LambdaExpr", "ConversionOp"})


def prove_unmovable_names(program, context) -> None:
    """NAME_NOT_MOVED and VIEW_SOURCE_LIVE where the move checker has nothing to
    walk: a type name (no value to move), and a name outside every executable body
    — a CONSTANT or field initializer, where no local exists to be moved."""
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
    """The SHARED MUTABLE REFERENCE claims are vacuous on any other field, and a
    primitive field written with `=` from a primitive value fits its operator."""
    node_index = context.node_index
    # declared = getattr(program, "resolved_declared_types", None) or {}   # DEAD-CANDIDATE 2026-11-19: read only by the retired ASSIGN_OPERATOR_FITS vouch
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
            # The field the chain ends at (gh: chained SELF writes were never judged).
            field = chained_self_field(program, owner, write)
        if field is None:
            continue
        if not _shared_mutable_reference(field):
            vouch(program, write, owed.SMR_REFERENT_NOT_SELF, _RULE)
        # DEAD-CANDIDATE 2026-11-19 — ASSIGN_OPERATOR_FITS split per rule (option A).
        # if (write.op == "=" and _primitive(declared.get(getattr(field.type, "nid", None)))
        #         and _primitive(proven_type(program, write.expr))):
        #     vouch(program, write, owed.ASSIGN_OPERATOR_FITS, _RULE)


# DEAD-CANDIDATE 2026-11-19 — INIT_OPERATOR_FITS / ASSIGN_OPERATOR_FITS were split per
# rule (Brian, option A); each rule now vouches its own claim, so this one-function
# approximation of five rules has no claim left to prove. Remove after a clean
# full-suite run.
# _FRESH_VALUES = frozenset({"CreateExpr", "EmptyLit", "NoneLit"})
#
#
# def _operator_fits(op: str, target, value, value_type) -> bool:
#     """The operator fits the target and the value (E1111/E1120/E6038 a REFERENCE
#     needs `=@` and only it; E2020 a text `=` needs a literal; E3023/E5025 an object
#     or object array takes `:=`; E6040/E3025 `:=` moves nothing out of a REFERENCE).
#     Anything this does not recognise is not proven."""
#     if not is_proven(target):
#         return False
#     from compiler.common import primitives
#     if target.kind is TypeKind.REFERENCE:
#         return op == "=@"
#     if op == "=@":
#         return False
#     if _primitive(target):
#         return op == "=" and _primitive(value_type)
#     text = getattr(target.decl, "name", "") in primitives.always_present_type_names()
#     if op == "=":
#         return text and type(value).__name__ == "StringLit"
#     if op != ":=":
#         return False
#     if type(value).__name__ in _FRESH_VALUES or (text and type(value).__name__ == "StringLit"):
#         return True
#     return is_proven(value_type) and value_type.kind is not TypeKind.REFERENCE
#
#
# def prove_operator_fit(program, context) -> None:
#     """INIT_OPERATOR_FITS and ASSIGN_OPERATOR_FITS wherever `_operator_fits` holds."""
#     node_index = context.node_index
#     declared = getattr(program, "resolved_declared_types", None) or {}
#     bound = getattr(getattr(program, "symbols", None), "bound_assign_targets", None) or {}
#     for entry in node_index.nodes_of_kind("VarDecl"):
#         declaration = entry.node
#         if declaration.init is None:
#             continue
#         target = declared.get(getattr(declaration.type, "nid", None))
#         if _operator_fits(declaration.op, target, declaration.init,
#                           proven_type(program, declaration.init)):
#             vouch(program, declaration, owed.INIT_OPERATOR_FITS, _RULE)
#     for entry in node_index.nodes_of_kind("AssignStmt"):
#         assignment = entry.node
#         if assignment.chain:
#             continue
#         target = declared.get(getattr(bound.get(assignment.nid), "nid", None))
#         if _operator_fits(assignment.op, target, assignment.expr, proven_type(program, assignment.expr)):
#             vouch(program, assignment, owed.ASSIGN_OPERATOR_FITS, _RULE)
#     for entry in node_index.nodes_of_kind("SelfAssignStmt"):
#         write = entry.node
#         if write.chain:
#             continue
#         owner = next((d for d in reversed(entry.declaration_chain)
#                       if type(d).__name__ == "ClassDecl"), None)
#         field = next((f for f in (owner.fields if owner else ()) if f.name == write.field), None)
#         if field is None:
#             continue
#         target = declared.get(getattr(field.type, "nid", None))
#         if field.is_reference or field.is_mutable_reference:
#             # A REFERENCE field: the declared TypeRef carries no mode of its own.
#             if write.op == "=@":
#                 vouch(program, write, owed.ASSIGN_OPERATOR_FITS, _RULE)
#             continue
#         if _operator_fits(write.op, target, write.expr, proven_type(program, write.expr)):
#             vouch(program, write, owed.ASSIGN_OPERATOR_FITS, _RULE)


def prove_operator_fit(program, context) -> None:
    """DECLARED_BINDING_FORM, read from the parser's stamp: it checked that a
    REFERENCE declaration took `=@` (E1111) and an owned one did not (E6038)."""
    for entry in context.node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        if declaration.init is not None and getattr(declaration, "binding_form_checked", False):
            vouch(program, declaration, owed.DECLARED_BINDING_FORM, _RULE)


def prove_stable_handle_modes(program, context) -> None:
    """LOCAL_HANDLE_MODE_STABLE (E3039): the local is never re-bound in another mode —
    a `=@` local is never reassigned with `=` or `:=`, and any other local is never
    re-bound with `=@`. A name declared twice in its method is left owed."""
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
            operators = operators - {"="}  # `m = v` writes the referent (Bug #178)
        if (handle and not operators & {"=", ":="}) or (not handle and "=@" not in operators):
            vouch(program, declaration, owed.LOCAL_HANDLE_MODE_STABLE, _RULE)


def _writes_through(declaration) -> bool:
    """A `MUTABLE REFERENCE <primitive>` local, whose `=` writes through it to the
    referent rather than rebinding it (reference_field_diagnostics, Bug #178)."""
    from compiler.common import primitives

    declared = declaration.type
    return bool(
        getattr(declared, "is_mutable_reference", False)
        and primitives.is_primitive(getattr(declared, "name", "") or "")
    )


def _assignments_in(method):
    """Every AssignStmt in a method's body (any depth, lambdas excluded)."""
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
    """FIELDS_INITIALIZED, derived per INIT: its class assigns every class-typed
    field (CLASS_FIELDS_INITIALIZED, E2079) and binds every REFERENCE field
    (REFERENCE_FIELDS_BOUND, E1121) in every INIT, and the move analysis — fatal
    on an owned field left moved out (E3026) — has run (Phase 9 of 11, step 4)."""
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
    """A FOREIGN BIND's `REFERENCE` / `MUTABLE REFERENCE` parameter the E1143 rule
    admits: the bind's own `T`, or a STRUCT — the module's or the kernel's (§19.6
    item 3) — never an array of either."""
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
    """`receiver` is `.f` where the enclosing class declares `f` a (MUTABLE)
    REFERENCE — never EMPTY (I.I.iv); the typer reads it as its referent's class."""
    if type(receiver).__name__ != "FieldAccess" or type(receiver.obj).__name__ != "SelfRef":
        return False
    cls = next(
        (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
    )
    field = next(
        (f for f in (cls.fields if cls is not None else ()) if f.name == receiver.field), None
    )
    return field is not None and (field.is_reference or field.is_mutable_reference)
