# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/call_resolutions.py — each call's resolution, recorded once.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.call_resolutions
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The analyzer decides which overload a call names (`support.resolve_callee`,
#   over resolved argument types) and which class a static call is made on;
#   build_ir must not decide both again from the AST. This prepare records the
#   analyzer's decision per call node, so build_ir reads it:
#
#     program.call_resolutions   MethodCallExpr nid -> common.call_resolution.CallResolution
#
#   A call the resolver could not settle (UNDECIDABLE, NO_MATCH, AMBIGUOUS, a
#   receiver it cannot read) gets no entry — the record states a decision, it
#   never guesses one.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.call_resolutions — the call-resolution prepare."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch
from compiler.analyze.control_flow_scope import index_for
from compiler.analyze.resolve_names import resolved_table, run_universe
from compiler.common.call_resolution import CallResolution

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program
    from compiler.common.resolved_type import TypeId
    from compiler.common.type_universe import TypeUniverse


# The rule a proof recorded here names (acceptance/proof.vouch).
_RULE = "call_resolutions"


def record_call_resolutions(program: "Program", context=None) -> None:
    """Does:    records every method call's resolution — the overload the analyzer chose, the class
             that declares it, and a static call's owner — on `program.call_resolutions`, and
             vouches for each call it resolves.
    When:    the analyzer pipeline's `call_resolutions` prepare (pipeline_definition), after the
             octet adoption, so the argument types are final; tests/harness.py;
             tests/test_call_resolutions.py.
    Expects: program: the analyzed Program, carrying `callee_index`, `symbols` and resolved
             expression types. context: the analysis context, carrying `node_index`, or None.
    Returns: nothing.
    Mutates: program.call_resolutions: MethodCallExpr nid -> CallResolution (a FOREIGN bind, a SUPER
             parent's method, a type-parameter receiver's callee, a LAMBDA parameter, or an ordinary
             or static call; a static call is recorded even when no declaration resolves); the
             verdict ledger: CALL_CALLEE_RESOLVED and CALL_ARITY_MATCHES per resolved call,
             NAME_RESOLVED for the FOREIGN sentinel.
    Fails:   leaves the table empty when the callee index, the symbol tables or the resolved types
             are missing; a call the resolver could not settle (UNDECIDABLE, NO_MATCH, AMBIGUOUS, an
             unreadable receiver) gets no entry — the record states a decision, it never guesses
             one.
    Errors:  never.

    Build_ir reads the record instead of resolving the call again.
    A LAMBDA parameter's call is tried only after every declaration, as the checker does; its arity
    is proven where the invocations agree, and every lambda literal passed to the method is held to
    it where it is written (E7027, option A): V1 lambdas do not escape.
    """
    from compiler.analyze.support import (
        ARRAY_RECEIVER,
        Resolution,
        call_arg_types,
        lambda_parameter,
        home_of,
        receiver_type_key,
        resolve_callee,
    )

    records: dict = {}
    program.call_resolutions = records
    index = getattr(program, "callee_index", None)
    tables = getattr(program, "symbols", None)
    node_index = index_for(
        program, getattr(context, "node_index", None), getattr(program, "source_file", "") or ""
    )
    resolved = resolved_table(program, node_index)
    if index is None or tables is None or resolved is None:
        return
    universe = run_universe(program)
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    hierarchy = build_type_hierarchy(tables)
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        obj = getattr(call, "obj", None)
        if type(obj).__name__ == "VarRef" and getattr(obj, "name", None) == "FOREIGN":
            # `FOREIGN::name(...)` calls the bind of that name: the index keeps the
            # binds under the reserved owner "FOREIGN" (one entry per distinct
            # signature), and the bind is the call's declaration.
            sig, why = resolve_callee(
                index,
                "FOREIGN",
                getattr(call, "method", None),
                call_arg_types(call, resolved),
                list(getattr(call, "args", None) or []),
            )
            decl = getattr(sig, "decl", None) if why is Resolution.RESOLVED else None
            if decl is not None:
                records[call.nid] = CallResolution(decl=decl, callee_kind="foreign")
                _vouch_resolved(program, call)
                # The FOREIGN sentinel resolves to the bind the call names.
                vouch(program, obj, owed.NAME_RESOLVED, _RULE)
            continue
        if type(obj).__name__ == "VarRef" and getattr(obj, "name", None) == "__super__":
            # `SUPER->m(args)` calls the enclosing class's DIRECT parent's `m`.
            parent = _super_owner(entry)
            sig, why = (
                resolve_callee(
                    index,
                    parent,
                    getattr(call, "method", None),
                    call_arg_types(call, resolved),
                    list(getattr(call, "args", None) or []),
                )
                if parent is not None
                else (None, None)
            )
            decl = getattr(sig, "decl", None) if why is Resolution.RESOLVED else None
            if decl is not None:
                records[call.nid] = CallResolution(
                    decl=decl,
                    declaring_owner=_declaring_owner(parent, decl, tables, hierarchy, universe),
                )
                _vouch_resolved(program, call)
            continue
        static_owner = static_call_owner(obj, universe)
        if static_owner is not None and obj is not None:
            owner: Any = (obj.name, obj.qualifier) if obj.qualifier else obj.name
        else:
            owner = receiver_type_key(call, resolved, home_of(tables))
            if owner is ARRAY_RECEIVER:
                owner = array_receiver_owner(resolved.get(getattr(obj, "nid", None)), index)
            if owner is None or owner == "FOREIGN":
                continue
        sig, why = resolve_callee(
            index,
            owner,
            getattr(call, "method", None),
            call_arg_types(call, resolved),
            list(getattr(call, "args", None) or []),
        )
        decl = getattr(sig, "decl", None) if why is Resolution.RESOLVED else None
        if decl is None and why is Resolution.UNDECIDABLE and static_owner is None:
            # A receiver typed by a type parameter: `T` names no class, but what T
            # is, is stated — by the WHEN arm the call sits in, else by T's
            # template constraint.
            owner, decl = _type_parameter_callee(
                entry,
                node_index,
                owner,
                call,
                resolved,
                index,
                tables,
                resolve_callee,
                call_arg_types,
                Resolution,
            )
        if decl is None and static_owner is None:
            # An implicit-self call no method answers may name a LAMBDA parameter
            # of the enclosing method (`pred(cell)` inside `countWhere(LAMBDA
            # pred)`) — tried only after every declaration, as the checker does.
            parameter = (
                lambda_parameter(_enclosing_method(entry), call.method)
                if why is Resolution.NOT_FOUND and type(obj).__name__ == "SelfRef"
                else None
            )
            if parameter is not None:
                records[call.nid] = CallResolution(decl=parameter, callee_kind="lambda")
                # The callee is the parameter. A bare `LAMBDA` declares no parameter
                # types; its arity is the one its invocations agree on, and every
                # lambda literal passed to the method is held to it where it is
                # written (E7027, option A): V1 lambdas do not
                # escape, so each one the method receives is checked at a call.
                vouch(program, call, owed.CALL_CALLEE_RESOLVED, _RULE)
                if lambda_arity_agreed(_enclosing_method(entry), call.method) is not None:
                    vouch(program, call, owed.CALL_ARITY_MATCHES, "lambda_arity_at_call_site")
            continue
        records[call.nid] = CallResolution(
            decl=decl,
            declaring_owner=(
                _declaring_owner(owner, decl, tables, hierarchy, universe)
                if decl is not None
                else None
            ),
            static_owner=static_owner,
        )
        if decl is not None:
            _vouch_resolved(program, call)


def _vouch_resolved(program, call) -> None:
    """Does:    vouches that a call resolved to one declaration, matched on the right number of
             arguments.
    When:    record_call_resolutions, on each RESOLVED call: the positive branch.
    Expects: program: the Program. call: the MethodCallExpr.
    Returns: nothing.
    Mutates: the verdict ledger: CALL_CALLEE_RESOLVED and CALL_ARITY_MATCHES.
    Fails:   does nothing when no ledger is open.
    Errors:  none of its own; the ledger's CompilerInvariantError propagates on a misuse (a compiler
             bug).
    """
    vouch(program, call, owed.CALL_CALLEE_RESOLVED, _RULE)
    vouch(program, call, owed.CALL_ARITY_MATCHES, _RULE)


def _type_parameters(entry) -> dict:
    """Does:    maps each type parameter in scope to the qualifier that states it, for the class and
             method enclosing an indexed node.
    When:    _type_parameter_callee.
    Expects: entry: a node index entry.
    Returns: {type parameter: its declaration's qualifier, or None}, innermost winning; a
             qualifier's own type parameters are included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: dict = {}
    for declaration in entry.declaration_chain:
        qualifier = getattr(declaration, "qualifier", None)
        for name in getattr(declaration, "type_params", None) or []:
            out[name] = qualifier
        for name in getattr(qualifier, "type_params", None) or []:
            out[name] = qualifier
    return out


def _type_parameter_owners(entry, node_index, parameter: str, qualifier, tables) -> list:
    """Does:    lists the types a call on a `parameter`-typed receiver may be a call of, as
             callee-index owner keys, in the order they decide.
    When:    _type_parameter_callee.
    Expects: entry: the call's node index entry. node_index: the NodeIndex, for the call's
             ancestors. parameter: the type parameter's name. qualifier: the qualifier that states
             it, or None. tables: the symbol tables.
    Returns: first each WHEN arm that holds around the call, innermost first — `IMPLEMENTS I` or `IS
             C` as a one-key list, `IS <GROUP>` as one single-key alternative per member — then,
             when the constraint has alternatives, one group listing each alternative's atom names.
    Mutates: nothing.
    Fails:   returns an empty list when nothing states the parameter; a `VALUE CLASS` or `CLASS` arm
             and an arm the call is not inside are skipped.
    Errors:  never.
    """
    from compiler.analyze.group_diagnostics import group_members

    arms: list = []
    chain = [entry] + node_index.ancestors(entry)
    for below, above in zip(chain, chain[1:]):
        when = above.node
        if (
            type(when).__name__ != "WhenImplementsStmt"
            or getattr(when, "type_param_name", None) != parameter
            or getattr(when, "interface_name", None) in ("VALUE CLASS", "CLASS")
        ):
            continue
        if (below.field_name == "if_body") != bool(getattr(when, "negated", False)):
            ns = getattr(when, "interface_name_namespace", None)
            key = (when.interface_name, ns) if ns else when.interface_name
            members = (
                group_members(tables, key)
                if getattr(when, "predicate", "IMPLEMENTS") == "IS"
                else frozenset()
            )
            arms.append([[_member_key(m)] for m in sorted(members)] if members else [key])
    alternatives: list = []
    if qualifier is not None:
        from compiler.analyze.template_qualifier_diagnostics import _constraint_for

        constraint = _constraint_for(qualifier, parameter)
        for conjunction in getattr(constraint, "alternatives", None) or []:
            alternatives.append(
                [
                    getattr(atom, "name", None)
                    for atom in (getattr(conjunction, "atoms", None) or [])
                    if getattr(atom, "name", None)
                ]
            )
    return arms + ([alternatives] if alternatives else [])


def _member_key(member: str):
    """Does:    turns a group member's name into its callee-index key.
    When:    _type_parameter_owners, for an `IS <GROUP>` arm.
    Expects: member: a member name, `mod::X` or bare.
    Returns: `(X, mod)` for a qualified name; the bare name itself otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    module, _, name = member.rpartition("::")
    return (name, module) if module else name


def _type_parameter_callee(
    entry,
    node_index,
    owner,
    call,
    resolved,
    index,
    tables,
    resolve_callee,
    call_arg_types,
    Resolution,
):
    """Does:    resolves a call on a type-parameter receiver to one declaration.
    When:    record_call_resolutions, for a call left UNDECIDABLE that is not static.
    Expects: entry: the call's node index entry. node_index: the NodeIndex. owner: the receiver's
             key (a type parameter's name to be answered). call: the MethodCallExpr. resolved: the
             resolved expression types. index: the callee index. tables: the symbol tables.
             resolve_callee, call_arg_types, Resolution: support's resolver, argument typer and
             verdict enum, passed in from the caller's lazy import.
    Returns: `(owner key, declaration)`; `(owner, None)` when the owner is not a type parameter in
             scope or nothing settles on one declaration.
    Mutates: nothing.
    Fails:   returns `(owner, None)` rather than pick between two declarations.
    Errors:  never.

    An enclosing WHEN arm decides alone: inside it T is that interface. Otherwise the constraint
    decides when every alternative names the SAME declaration (one atom per alternative answering):
    `T IS Hashable` names `Hashable.hash`; `T IS Cloneable, PRIMITIVE` names `Cloneable.clone`,
    since every primitive it admits is Cloneable intrinsically (an alternative of primitives answers
    through the value interfaces they satisfy). When every alternative is primitives only (`V IS
    PRIMITIVE (EXCEPT opaque, boolean)`), a value method answers through its one value interface.
    """
    parameters = _type_parameters(entry)
    if not isinstance(owner, str) or owner not in parameters:
        return owner, None
    method = getattr(call, "method", None)
    arg_types = call_arg_types(call, resolved)
    args = list(getattr(call, "args", None) or [])

    def answer(key):
        """Does:    asks the resolver for `method` on one owner key.
        When:    _type_parameter_callee, for each candidate key.
        Expects: key: a callee-index owner key.
        Returns: the declaration when the call resolves there; None otherwise.
        Mutates: nothing.
        Fails:   returns None for any verdict but RESOLVED.
        Errors:  never.
        """
        sig, why = resolve_callee(index, key, method, arg_types, args)
        return getattr(sig, "decl", None) if why is Resolution.RESOLVED else None

    groups = _type_parameter_owners(entry, node_index, owner, parameters[owner], tables)
    for group in groups:
        if group and not isinstance(group[0], list):  # a WHEN arm
            decl = answer(group[0])
            if decl is not None:
                return group[0], decl
            continue
        found: list = []  # the constraint
        primitive_only: list = []
        for position, atoms in enumerate(group):
            hits = [(key, d) for key in atoms for d in (answer(key),) if d is not None]
            if not hits and _admits_only_primitives(
                entry, owner, parameters[owner], position, tables
            ):
                # A primitive answers no method by declaration, but satisfies the
                # value interfaces intrinsically (`x->equals(y)` on an int32): it
                # is judged below, against the declaration the others name.
                primitive_only.append(position)
                continue
            if len({d.nid for _, d in hits}) != 1:
                return owner, None
            found.append(hits[0])
        if found and len({d.nid for _, d in found}) == 1:
            key, decl = found[0]
            if all(
                _primitives_answer(key, entry, owner, parameters[owner], position, tables)
                for position in primitive_only
            ):
                return key, decl
        elif not found and primitive_only and method in _VALUE_METHODS:
            # Every alternative is primitives only (`V IS PRIMITIVE (EXCEPT opaque,
            # boolean)`): a value method belongs to one value interface, which
            # answers when every admitted primitive satisfies it intrinsically.
            key = _VALUE_METHODS[method]
            decl = answer(key)
            if decl is not None and all(
                _primitives_answer(key, entry, owner, parameters[owner], position, tables)
                for position in primitive_only
            ):
                return key, decl
    return owner, None


# The value interfaces a primitive satisfies intrinsically, by the one method each
# declares (I.K.iv).
_VALUE_METHODS = {
    "equals": "Equatable",
    "hash": "Hashable",
    "isLessThan": "Comparable",
    "clone": "Cloneable",
}


def _alternative(qualifier, parameter: str, position: int):
    """Does:    reads alternative `position` of `parameter`'s template constraint.
    When:    _admitted.
    Expects: qualifier: the qualifier stating the parameter. parameter: its name. position: the
             alternative's index.
    Returns: the conjunction; None when there are not that many alternatives.
    Mutates: nothing.
    Fails:   returns None past the last alternative.
    Errors:  never.
    """
    from compiler.analyze.template_qualifier_diagnostics import _constraint_for

    constraint = _constraint_for(qualifier, parameter)
    alternatives = list(getattr(constraint, "alternatives", None) or [])
    return alternatives[position] if position < len(alternatives) else None


def _admitted(qualifier, parameter: str, position: int, tables) -> "frozenset | None":
    """Does:    lists the primitives alternative `position` of `parameter`'s constraint admits.
    When:    _admits_only_primitives and _primitives_answer.
    Expects: qualifier: the qualifier stating the parameter. parameter: its name. position: the
             alternative's index. tables: the symbol tables.
    Returns: the frozenset from qualifier_licence.admitted_primitives; None when the alternative
             does not exist or admits a type that is not a primitive.
    Mutates: nothing.
    Fails:   returns None for a missing or non-primitive alternative.
    Errors:  never.
    """
    from compiler.analyze.qualifier_licence import _Alternative, admitted_primitives

    conjunction = _alternative(qualifier, parameter, position)
    if conjunction is None:
        return None
    return admitted_primitives(
        _Alternative(
            tuple((a.qualified_name, frozenset(a.except_members or ())) for a in conjunction.atoms)
        ),
        tables,
    )


def _admits_only_primitives(entry, parameter, qualifier, position, tables) -> bool:
    """Does:    tells whether alternative `position` of the constraint admits primitives and nothing
             else.
    When:    _type_parameter_callee, for an alternative no atom answers.
    Expects: entry: unused. parameter: the type parameter's name. qualifier: the qualifier stating
             it. position: the alternative's index. tables: the symbol tables.
    Returns: True when _admitted gives a non-empty set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    admitted = _admitted(qualifier, parameter, position, tables)
    return admitted is not None and len(admitted) > 0


def _primitives_answer(key, entry, parameter, qualifier, position, tables) -> bool:
    """Does:    tells whether every primitive alternative `position` admits satisfies the interface
             `key` names, by the qualifier's own intrinsic rule (`_type_satisfies_atom`).
    When:    _type_parameter_callee, before accepting a declaration over primitive-only
             alternatives.
    Expects: key: a callee-index owner key. entry: unused. parameter: the type parameter's name.
             qualifier: the qualifier stating it. position: the alternative's index. tables: the
             symbol tables.
    Returns: True when every admitted primitive satisfies it; False when the interface is not a
             primitive value interface or nothing is admitted.
    Mutates: nothing.
    Fails:   returns False when it cannot answer.
    Errors:  never.
    """
    from compiler.analyze.template_qualifier_diagnostics import (
        _PRIMITIVE_VALUE_INTERFACES,
        _type_satisfies_atom,
    )
    from compiler.common.ast_nodes import ConstraintAtom, TypeRef

    name = key[0] if isinstance(key, tuple) else key
    if name not in _PRIMITIVE_VALUE_INTERFACES:
        return False
    admitted = _admitted(qualifier, parameter, position, tables)
    if not admitted:
        return False
    atom = ConstraintAtom(name=name)
    return all(_type_satisfies_atom(TypeRef(p), atom, tables) for p in admitted)


def _super_owner(entry):
    """Does:    finds the callee-index key of the enclosing class's EXTENDS parent: what `SUPER`
             names.
    When:    record_call_resolutions, for a `SUPER->m(args)` call.
    Expects: entry: the call's node index entry.
    Returns: keyed as a receiver of that type is (`receiver_type_key`): the bare name, or `(name,
             module)` when the edge is written qualified; an instance ref is its own key. None
             outside a class that has a parent.
    Mutates: nothing.
    Fails:   returns None when there is no enclosing class or it has no parent.
    Errors:  never.
    """
    from compiler.common.supertype_edges import class_parent_ref

    for declaration in reversed(entry.declaration_chain):
        if type(declaration).__name__ == "ClassDecl":
            ref = class_parent_ref(declaration)
            if ref is None:
                return None
            namespace = getattr(ref, "namespace", None)
            if namespace and getattr(ref, "origin", None) is None:
                return (ref.name, namespace)
            return ref.name
    return None


def lambda_arity_agreed(method, parameter_name: str) -> int | None:
    """Does:    finds the number of arguments every invocation of the LAMBDA parameter
             `parameter_name` passes in `method`'s body.
    When:    record_call_resolutions, before vouching CALL_ARITY_MATCHES for a lambda call.
    Expects: method: the enclosing method or INIT, or None. parameter_name: the parameter's name.
    Returns: the agreed count; None when there is no invocation or two of them disagree.
    Mutates: nothing.
    Fails:   returns None when nothing is agreed: with two counts no literal could satisfy both, so
             nothing is proven.
    Errors:  never.

    It is the arity a lambda literal passed to the method is checked against at its call (E7027).
    """
    from compiler.analyze.support import _iter_method_calls

    counts = {
        len(getattr(mc, "args", None) or [])
        for mc in _iter_method_calls(getattr(method, "body", None) or [])
        if type(getattr(mc, "obj", None)).__name__ == "SelfRef"
        and getattr(mc, "method", None) == parameter_name
    }
    return counts.pop() if len(counts) == 1 else None


def _enclosing_method(entry):
    """Does:    finds the nearest enclosing method or constructor of an indexed node: the
             declaration whose parameters a bare call can name.
    When:    record_call_resolutions, for a call that may name a LAMBDA parameter.
    Expects: entry: a node index entry.
    Returns: the innermost declaration on the chain that has `params`; None when there is none.
    Mutates: nothing.
    Fails:   returns None outside a method.
    Errors:  never.
    """
    for declaration in reversed(entry.declaration_chain):
        if hasattr(declaration, "params"):
            return declaration
    return None


def array_receiver_owner(receiver_type, index):
    """Does:    finds the class an array receiver's call is a call of: a 1-D array of any form IS
             `NativeArray[elem]`, an N-D one `NativeNdArray[elem]`.
    When:    record_call_resolutions, for an ARRAY_RECEIVER.
    Expects: receiver_type: the receiver's ResolvedType (a REFERENCE is unwrapped), or None. index:
             the callee index.
    Returns: `(head, "ENVZN")` when the index holds that key, so a local class of the same name
             never answers for the kernel's; the bare head otherwise; None for a type that is not an
             array.
    Mutates: nothing.
    Fails:   returns None for None or a non-array type.
    Errors:  never.

    A fixed `T[N]` is viewed as its runtime form, as build_ir views it.
    """
    from compiler.common.resolved_type import TypeKind

    t = receiver_type
    if t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.args[0]
    if t is None:
        return None
    if t.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY):
        head = "NativeArray"
    elif t.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY):
        head = "NativeNdArray"
    else:
        return None
    return (head, "ENVZN") if (head, "ENVZN") in index else head


def static_call_owner(obj, universe: "TypeUniverse") -> "TypeId | None":
    """Does:    finds the owner of a call made on a singleton or namespace BY NAME (`Math.abs(x)`,
             `Json::Codec.parse(s)`).
    When:    record_call_resolutions, for every ordinary call.
    Expects: obj: the call's receiver node, or None. universe: the run's TypeUniverse.
    Returns: the TypeId, with the qualifier as written, so `Json::Codec` keeps its module; None for
             a call on a value.
    Mutates: nothing.
    Fails:   returns None when the receiver is not a VarRef naming a singleton or namespace.
    Errors:  never.

    Probed by the bare name, returned with the qualifier.
    """
    if type(obj).__name__ != "VarRef":
        return None
    bare = universe.type_id(obj.name)
    if not (universe.is_singleton(bare) or universe.is_namespace(bare)):
        return None
    return universe.type_id(obj.name, obj.qualifier)


def _declaring_owner(owner, decl, tables, hierarchy, universe) -> "TypeId | None":
    """Does:    finds the class or interface that declares `decl`: the receiver's own type, else the
             first ancestor whose declaration holds it (the member is inherited).
    When:    record_call_resolutions, for a resolved call and a SUPER call.
    Expects: owner: the receiver's callee-index key. decl: the resolved method declaration. tables:
             the symbol tables. hierarchy: the type hierarchy. universe: the run's TypeUniverse.
    Returns: the declaring type's TypeId; None when no type on the chain holds it.
    Mutates: nothing.
    Fails:   returns None when the declaration is not found on the chain.
    Errors:  never.

    By identity: the index hands back the declaration object itself.
    """
    chain = [owner] + list(hierarchy.class_ancestors(owner) or ())
    for key in chain:
        declaration = tables.lookup_class(key) or tables.lookup_interface(key)
        if declaration is None:
            continue
        if any(method is decl for method in (getattr(declaration, "methods", None) or ())):
            name, module = key if isinstance(key, tuple) else (key, None)
            return universe.type_id(name, module)
    return None
