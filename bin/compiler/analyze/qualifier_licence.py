# compiler/analyze/qualifier_licence.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""What a template's qualifier licenses its generic body to do with a type parameter.

A generic body is proven at its definition
from its qualifier. An operation on `T` is legal there when every alternative of
T's qualifier licenses it, so a type that satisfies the qualifier can never fail
inside the body (I.K.ix(b): the qualifier is "the only thing a downstream developer
needs to read to know whether a candidate type fits").

The licence is not a second operator table. An alternative is expanded into the
concrete types it admits, and the operation is licensed when the ordinary rule
admits it for every one of them (`operator_proofs.binary_proof`). An alternative
that admits a class or interface type (an interface atom, `CLASS`, `BLITTABLE`, a
class name) licenses no operator, because what it admits is open.

A compile-time `WHEN T IMPLEMENTS X` / `WHEN T IS X` narrows T inside its arms: the
taken arm adds `X` to every alternative (T satisfies both), and the ELSE arm drops
the alternatives every type of which satisfies `X` — only the ones that can lack it
reach there. When `X` is a group of primitives (`Inoperative`) or a primitive, the
ELSE arm also excepts its members from every alternative, since none of them can
reach there. Dropping fewer than could be dropped is the pessimistic direction.

`opaque` is move-only (I.D.v (c)): `clone()` is its only copy, so an alternative that
admits it licenses no DUPLICATE.
"""

from __future__ import annotations

from compiler.common import primitives
from compiler.common.resolved_type import TypeKind

_PRIMITIVE = "PRIMITIVE"


class _Alternative:
    """One AND-conjunction: its atoms as (name, except-names) pairs."""

    __slots__ = ("atoms",)

    def __init__(self, atoms):
        """Does:    builds one AND-conjunction of a qualifier from its atoms.
        When:    alternatives_at and plus here; call_resolutions._admitted.
        Expects: atoms: an iterable of (name, except-names) pairs.
        Returns: nothing.
        Mutates: self.atoms, set to the atoms as a tuple.
        Fails:   never.
        Errors:  never.
        """
        self.atoms = tuple(atoms)

    def names(self) -> frozenset:
        """Does:    lists the names of this alternative's atoms.
        When:    alternatives_at, for an ELSE arm; admitted_primitives, licenses_copy.
        Expects: nothing.
        Returns: the atom names as a frozenset.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return frozenset(name for name, _ in self.atoms)

    def plus(self, name: str) -> "_Alternative":
        # `WHEN T IS PRIMITIVE` holds for the primitives the test admits
        # (`when_primitive_candidates`: no `opaque`), not every primitive.
        """Does:    gives this alternative with one more atom, `name`, as the taken arm of a
                 compile-time WHEN adds it.
        When:    alternatives_at, inside a `WHEN T IMPLEMENTS X` / `WHEN T IS X` arm.
        Expects: name: the tested atom's qualified name.
        Returns: a new _Alternative. `WHEN T IS PRIMITIVE` holds for the primitives the test
                 admits (`when_primitive_candidates`: no `opaque`), not every primitive, so a
                 PRIMITIVE atom excepts the rest.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        excepted = _NOT_WHEN_PRIMITIVE() if name == _PRIMITIVE else frozenset()
        return _Alternative((*self.atoms, (name, excepted)))

    def without(self, members: frozenset) -> _Alternative:
        """Does:    gives this alternative with `members` excepted from every atom, as the ELSE
                 arm of a `WHEN T IS X` over a primitive group or primitive does.
        When:    alternatives_at, inside the ELSE arm of such a WHEN.
        Expects: members: the canonical primitive names the tested atom admits.
        Returns: a new _Alternative; admitted_primitives subtracts an atom's excepted names.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _Alternative((name, excepted | members) for name, excepted in self.atoms)


def _NOT_WHEN_PRIMITIVE() -> frozenset:
    """Does:    lists the active primitives a `WHEN T IS PRIMITIVE` test does not admit.
    When:    _Alternative.plus, for a PRIMITIVE atom.
    Expects: nothing.
    Returns: their names as a frozenset (`opaque` among them).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    candidates = set(primitives.when_primitive_candidates())
    return frozenset(
        p.name for p in primitives.all_active() if primitives.lower(p.name) not in candidates
    )


def alternatives_at(index, entry, name: str, symbols=None) -> "list[_Alternative] | None":
    """Does:    gives T's qualifier alternatives at `entry`, narrowed by every enclosing
             compile-time `WHEN` on T: the taken arm adds the tested atom to every alternative,
             the ELSE arm drops the alternatives that already name it and, when the tested
             atom is a primitive or a group of primitives (`WHEN T IS Inoperative`), excepts
             its members from the rest.
    When:    _expansion, licenses_binary and licenses_copy.
    Expects: index: the node index. entry: the node's index entry. name: the type parameter.
             symbols: the SymbolTables, for a kernel group's members, or None (then only a
             baked group or a primitive name narrows an ELSE arm that way).
    Returns: the list of _Alternative; None when `name` is no type parameter in scope there,
             or its template states no constraint for it. A negated WHEN narrows nothing.
    Mutates: nothing.
    Fails:   returns None for an unconstrained or unknown parameter.
    Errors:  never.
    """
    from compiler.analyze.template_qualifier_diagnostics import _scope_constraints

    constraint = _scope_constraints(entry).get(name)
    if constraint is None:
        return None
    alternatives = [
        _Alternative(
            (atom.qualified_name, frozenset(atom.except_members or ()))
            for atom in (conjunction.atoms or [])
        )
        for conjunction in (constraint.alternatives or [])
    ]
    child = entry
    for ancestor in index.ancestors(entry):  # innermost first
        node = ancestor.node
        if (
            type(node).__name__ == "WhenImplementsStmt"
            and node.type_param_name == name
            and not node.negated
        ):
            tested = node.qualified_interface_name
            if child.field_name == "if_body":
                alternatives = [a.plus(tested) for a in alternatives]
            elif child.field_name == "else_body":
                alternatives = [a for a in alternatives if tested not in a.names()]
                members = _tested_primitives(tested, symbols)
                if members:
                    alternatives = [a.without(members) for a in alternatives]
        child = ancestor
    return alternatives


def _tested_primitives(tested: str, symbols) -> frozenset | None:
    """Does:    lists the primitives a `WHEN T IS <tested>` holds for, when that is all it holds
             for: a primitive's own name, or a group whose every member is a primitive.
    When:    alternatives_at, narrowing an ELSE arm.
    Expects: tested: the tested atom's qualified name. symbols: the SymbolTables, or None.
    Returns: the canonical names as a frozenset; None for PRIMITIVE itself (whose test leaves
             `opaque` and the C-ABI types out, so they still reach the ELSE arm), any other
             category, an interface, a class, or a group with a member that is not a primitive.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  none of its own; an error from group_members propagates.
    """
    if tested == _PRIMITIVE:
        return None
    if primitives.is_primitive(tested):
        canonical = primitives.canonical(tested)
        return frozenset({canonical}) if canonical else None
    return _group_primitives(tested, symbols)


def _group_primitives(name: str, symbols) -> "frozenset | None":
    """Does:    lists a GROUP's transitive members when every one is a primitive.
    When:    admitted_primitives, for an atom that is not PRIMITIVE or a primitive name.
    Expects: name: the atom's name. symbols: the SymbolTables, or None.
    Returns: the canonical primitive names as a frozenset, from the baked group table or the
             program's groups; None when the name is no group or a member is not a primitive.
    Mutates: nothing.
    Fails:   returns None in those cases.
    Errors:  never.
    """
    if name in primitives.BAKED_GROUP_MEMBERS:
        members = frozenset(primitives.BAKED_GROUP_MEMBERS[name])
    elif symbols is not None and name in (getattr(symbols, "groups", None) or {}):
        from compiler.analyze.group_diagnostics import group_members

        members = frozenset(group_members(symbols, name))
    else:
        return None
    canonical = {primitives.canonical(m) for m in members}
    if None in canonical:
        return None
    return frozenset(canonical)


def admitted_primitives(alternative: _Alternative, symbols) -> "frozenset | None":
    """Does:    gives the primitive names `alternative` admits. The primitive atoms intersect;
             another atom only narrows them further, so keeping their intersection is the
             pessimistic answer.
    When:    _expansion, licenses_binary, licenses_copy; call_resolutions._admitted.
    Expects: alternative: an _Alternative. symbols: the SymbolTables, or None.
    Returns: the frozenset of names; empty when a CLASS or VALUE CLASS atom stands beside a
             primitive atom (neither admits a primitive, so `(Cloneable AND CLASS)` inside
             `WHEN T IS PRIMITIVE` admits nothing at all); None when no atom admits primitives, so the
             alternative admits a type that is not a primitive.
    Mutates: nothing.
    Fails:   returns None for an open alternative.
    Errors:  none of its own; an error from group_members propagates.
    """
    sets = []
    for name, excepted in alternative.atoms:
        if name == _PRIMITIVE:
            sets.append(
                frozenset(p.name for p in primitives.all_active() if p.name not in excepted)
            )
        elif primitives.is_primitive(name):
            # Excepted names apply here too: the ELSE arm of `WHEN T IS opaque` leaves
            # an `opaque` alternative nothing.
            sets.append(frozenset({primitives.canonical(name) or name}) - excepted)
        else:
            members = _group_primitives(name, symbols)
            if members is not None:
                sets.append(members - excepted)
    if not sets:
        return None
    if alternative.names() & {"CLASS", "VALUE CLASS"}:
        # CLASS admits no primitive, so with a primitive atom beside it the
        # alternative admits nothing at all (`(Cloneable AND CLASS)` inside
        # `WHEN T IS PRIMITIVE`), not every primitive the other atoms allow.
        # VALUE CLASS neither: it never holds for a primitive's backing class, so
        # the taken arm of `WHEN T IS VALUE CLASS` admits no `opaque`.
        return frozenset()
    out = sets[0]
    for s in sets[1:]:
        out &= s
    return out


def type_parameter_of(resolved) -> "str | None":
    """Does:    names the type parameter a resolved operand is, or borrows through a REFERENCE.
    When:    licenses_slot, expands_to_plain_primitives, licenses_binary, licenses_copy.
    Expects: resolved: a ResolvedType, or None.
    Returns: the type parameter's name; None for None or any other type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is None:
        return None
    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        resolved = resolved.args[0]
    if resolved.kind is TypeKind.TYPE_PARAM and resolved.decl is not None:
        return resolved.decl.name
    return None


def _expansion(program, context, entry, param) -> "list | None":
    """Does:    lists the concrete types T may be at `entry`: the primitives every narrowed
             alternative admits.
    When:    licenses_slot and expands_to_plain_primitives.
    Expects: program: the analyzed Program. context: the pass context, carrying node_index
             and type_universe. entry: the node's index entry. param: the type parameter.
    Returns: the resolved primitive types, sorted by name; None when an alternative admits an
             open type or T states no constraint.
    Mutates: nothing.
    Fails:   returns None in those cases.
    Errors:  none of its own; an error from resolve_typeref propagates.
    """
    alternatives = alternatives_at(
        context.node_index, entry, param, getattr(program, "symbols", None)
    )
    if alternatives is None:
        return None
    admitted: set = set()
    for alternative in alternatives:
        names = admitted_primitives(alternative, getattr(program, "symbols", None))
        if names is None:
            return None
        admitted |= names
    return [_primitive_type(n, context.type_universe) for n in sorted(admitted)]


_HANDLES = frozenset({"HANDLE", "MUTEX", "CONDVAR"})


def licenses_slot(program, context, entry, value, slot, value_node=None) -> "bool | None":
    """Does:    judges whether a value of `value`'s type is ADMITTED into a slot of `slot`'s type
             at `entry` when either is a type parameter: every concrete type the narrowed
             qualifier admits for it must be, under the ordinary slot rule.
    When:    prove_licensed_generics, for a declaration or assignment in a generic body.
    Expects: program: the analyzed Program. context: the pass context. entry: the statement's
             index entry. value, slot: the resolved types. value_node: the value expression,
             passed to the slot rule when the value is no type parameter, or None.
    Returns: True or False; None when neither side is a type parameter, or both are the same
             one (the ordinary rule's own case).
    Mutates: nothing.
    Fails:   returns False when a side's parameter has no closed expansion.
    Errors:  none of its own; an error from slot_verdict propagates.
    """
    from compiler.analyze.resolve_names import _scope_of
    from compiler.analyze.support import SlotVerdict, slot_verdict

    vp, sp = type_parameter_of(value), type_parameter_of(slot)
    if not (vp or sp) or vp == sp:
        return None
    values = [value] if vp is None else _expansion(program, context, entry, vp)
    slots = [slot] if sp is None else _expansion(program, context, entry, sp)
    if values is None or slots is None:
        return False
    scope = _scope_of(entry)
    return all(
        slot_verdict(v, t, None, scope, expr=value_node if vp is None else None)
        is SlotVerdict.ADMITTED
        for v in values
        for t in slots
    )


def expands_to_plain_primitives(program, context, entry, resolved) -> bool:
    """Does:    tests whether a type parameter's every admitted type here is a primitive and not
             an UNSAFE handle (HANDLE, MUTEX, CONDVAR), so a value `=` copies it (I.J(d)).
    When:    prove_licensed_generics, for VALUE_FORM_FITS.
    Expects: program: the analyzed Program. context: the pass context. entry: the statement's
             index entry. resolved: the operand's resolved type, or None.
    Returns: True then; False for no type parameter, no closed expansion or an empty one.
    Mutates: nothing.
    Fails:   returns False in those cases.
    Errors:  none of its own; an error from _expansion propagates.
    """
    param = type_parameter_of(resolved)
    expansion = _expansion(program, context, entry, param) if param else None
    if not expansion:
        return False
    return all(t.decl is not None and t.decl.name not in _HANDLES for t in expansion)


def _primitive_type(name: str, universe):
    """Does:    resolves a primitive's name to its ResolvedType, non-strictly.
    When:    _expansion and licenses_binary's expansions.
    Expects: name: a canonical primitive name. universe: the TypeUniverse.
    Returns: the resolved type.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from resolve_typeref propagates.
    """
    from compiler.analyze.resolve_names import resolve_typeref
    from compiler.common.ast_nodes import TypeRef

    return resolve_typeref(TypeRef(name), universe, strict=False)


def licenses_binary(
    program, context, entry, op: str, left, right, left_node=None, right_node=None
) -> "bool | None":
    """Does:    judges whether T's qualifier licenses `left op right` at `entry`, an operator
             with a type-parameter operand, by asking the ordinary rule
             (`operator_proofs.binary_proof`) about every expansion.
    When:    prove_licensed_generics and diagnose_unlicensed_generics.
    Expects: program: the analyzed Program, carrying symbols and callee_index. context: the
             pass context, carrying node_index and type_universe. entry: the BinaryExpr's
             index entry. op: the operator. left, right: the operands' resolved types.
             left_node, right_node: the operand expressions, or None.
    Returns: True when every pair is defined and compatible; False when one is not, or an
             alternative admits an open type; None when neither operand is a type parameter
             with a stated constraint (nothing for the qualifier to decide).
    Mutates: nothing.
    Fails:   returns None or False as above.
    Errors:  none of its own; an error from plan_binary or binary_proof propagates.

    The same parameter on both sides is the same concrete type in every instance, so it is
    expanded once; two different parameters are expanded independently. Each pair is planned
    as an instance's operator is: a value-class primitive (`number`, `complex`, `decimal128`)
    compares through its kernel class's method, which is declared, so the method arm stands as
    recorded.
    """
    from compiler.analyze.operator_proofs import binary_proof

    params = [type_parameter_of(left), type_parameter_of(right)]
    if not any(params):
        return None
    index, symbols = context.node_index, getattr(program, "symbols", None)
    choices: dict = {}
    for param in {p for p in params if p}:
        alternatives = alternatives_at(index, entry, param, symbols)
        if alternatives is None:
            return None
        admitted: set = set()
        for alternative in alternatives:
            names = admitted_primitives(alternative, symbols)
            if names is None:
                return False  # the alternative admits an open type
            admitted |= names
        choices[param] = sorted(admitted)
    universe = context.type_universe

    def expansions(param, fixed):
        """Does:    lists the operand types one side of the operator stands for.
        When:    licenses_binary, building the operand pairs.
        Expects: param: that side's type parameter, or None. fixed: that side's own type.
        Returns: [fixed] when the side is no type parameter; otherwise the resolved primitives
                 chosen for it.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
        return [fixed] if param is None else [_primitive_type(n, universe) for n in choices[param]]

    pairs = []
    if params[0] and params[0] == params[1]:
        pairs = [(t, t) for t in expansions(params[0], None)]
    else:
        pairs = [
            (lt, rt) for lt in expansions(params[0], left) for rt in expansions(params[1], right)
        ]
    from compiler.analyze.operator_plans import _declares_in, plan_binary
    from compiler.common.type_reading import head_namespace
    from compiler.analyze.support import home_of

    callee_index = getattr(program, "callee_index", None)
    for lt, rt in pairs:
        # Planned as an instance's operator is: a value-class primitive (`number`,
        # `complex`, `decimal128`) compares through its kernel class's method, which
        # is declared, so the method arm stands as recorded.
        plan = plan_binary(
            op, lt, rt, _declares_in(callee_index, head_namespace(lt, home_of(program)))
        )
        defined, compatible, _equality = binary_proof(
            op,
            lt,
            rt,
            plan,
            plan is not None,
            left_node if params[0] is None else None,
            right_node if params[1] is None else None,
        )
        if not (defined and compatible):
            return False
    return True


def licenses_copy(program, context, entry, resolved) -> "bool | None":
    """Does:    judges whether T's qualifier licenses `DUPLICATE` of a T value at `entry`: every
             alternative admits only primitives, none of them move-only, or names BLITTABLE,
             VALUE CLASS or ARRAY (a copy by value or element-wise), or names `Cloneable` or
             an interface or class that is or reaches it.
    When:    prove_licensed_generics and diagnose_unlicensed_generics.
    Expects: program: the analyzed Program, carrying symbols. context: the pass context.
             entry: the DuplicateExpr's index entry. resolved: the value's resolved type.
    Returns: True or False; None when the operand is no constrained type parameter.
    Mutates: nothing.
    Fails:   returns None in that case.
    Errors:  none of its own; an error from build_type_hierarchy propagates.

    An array copies element-wise (NativeArray's copying INIT): defined for every array, where
    a class element that is not Cloneable is a CloneError (I.M.ii), never a byte copy.

    `opaque` is move-only (I.D.v (c)): `clone()` is its only copy, so an alternative that
    still admits it here, after the qualifier's EXCEPT and the enclosing WHEN arms, licenses
    no DUPLICATE (a concrete one is E3055).
    """
    param = type_parameter_of(resolved)
    if param is None:
        return None
    symbols = getattr(program, "symbols", None)
    alternatives = alternatives_at(context.node_index, entry, param, symbols)
    if alternatives is None:
        return None
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    hierarchy = build_type_hierarchy(symbols) if symbols is not None else None
    for alternative in alternatives:
        admitted = admitted_primitives(alternative, symbols)
        if admitted is not None:
            if any(primitives.is_move_only(n) for n in admitted):
                return False  # `opaque`: move-only, clone() its only copy
            continue
        # An array copies element-wise (NativeArray's copying INIT): defined for
        # every array, where a class element that is not Cloneable is a CloneError
        # (I.M.ii), never a byte copy.
        if alternative.names() & {"BLITTABLE", "VALUE CLASS", "ARRAY"}:
            continue  # a blittable type or a value class is copied by value
        if not any(_reaches_cloneable(name, hierarchy) for name in alternative.names()):
            return False
    return True


def _reaches_cloneable(name: str, hierarchy) -> bool:
    """Does:    tests whether an atom is `Cloneable` or an interface or class that reaches it.
    When:    licenses_copy.
    Expects: name: the atom's name. hierarchy: the type hierarchy, or None.
    Returns: True for `Cloneable` or a type Cloneable is a base of; False otherwise, and for
             any other name when there is no hierarchy.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if name == "Cloneable":
        return True
    if hierarchy is None:
        return False
    from compiler.analyze.templates.substitute import _is_base_of

    return _is_base_of(hierarchy, "Cloneable", name)


def prove_licensed_generics(program, context) -> None:
    """Does:    vouches, in a generic body, the slot, value-form, operator and copy claims T's
             qualifier licenses.
    When:    the analyzer pipeline's generic_licence_proofs pass (pipeline_definition).
    Expects: program: the analyzed Program, carrying symbols and its verdict_ledger. context:
             the pass context, carrying node_index and type_universe.
    Returns: nothing.
    Mutates: the program's verdict ledger: ASSIGNMENT_TYPES_COMPATIBLE and VALUE_FORM_FITS
             on declarations and assignments, BINARY_OPERATOR_DEFINED, OPERANDS_COMPATIBLE
             and EQUALITY_DEFINED on operators, DUPLICATE_SOURCE_CLONEABLE on a DUPLICATE,
             each only where still owed.
    Fails:   does nothing with no ledger open; a licence of False or None proves nothing.
    Errors:  none of its own; an error from a callee propagates.

    The ordinary rules leave these claims unproven: a type parameter is no operand category
    and no copy kind. The definition-site refusal of a False licence is not built yet.
    """
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import proven_type, vouch

    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return

    def owes(node, claim) -> bool:
        """Does:    tests whether `claim` is still outstanding on `node` in the ledger.
        When:    prove_licensed_generics, before each vouch.
        Expects: node: an AST node. claim: an Obligation.
        Returns: True when the node has a ledger entry and the claim is outstanding.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return ledger.has_entry(node) and claim.name in ledger.entry_of(node).outstanding

    from compiler.analyze.pipe_caller_diagnostics import _binding_type
    from compiler.analyze.resolve_names import _scope_of

    for entry in context.node_index.nodes_of_kind(("VarDecl", "AssignStmt")):
        node = entry.node
        if not any(getattr(d, "type_params", None) for d in entry.declaration_chain):
            continue
        value_node = node.init if entry.kind == "VarDecl" else node.expr
        claims = [
            c for c in (owed.ASSIGNMENT_TYPES_COMPATIBLE, owed.VALUE_FORM_FITS) if owes(node, c)
        ]
        if value_node is None or not claims:
            continue
        value = proven_type(program, value_node)
        slot = _binding_type(program, node, frozenset(_scope_of(entry)))
        if value is None or slot is None:
            continue
        if licenses_slot(program, context, entry, value, slot, value_node) is not True:
            continue
        if owes(node, owed.ASSIGNMENT_TYPES_COMPATIBLE):
            vouch(program, node, owed.ASSIGNMENT_TYPES_COMPATIBLE, "qualifier_licence")
        if (
            owes(node, owed.VALUE_FORM_FITS)
            and node.op == "="
            and all(
                expands_to_plain_primitives(program, context, entry, t)
                or (
                    t.kind is TypeKind.PRIMITIVE
                    and t.decl is not None
                    and t.decl.name not in _HANDLES
                )
                for t in (value, slot)
            )
        ):
            vouch(program, node, owed.VALUE_FORM_FITS, "qualifier_licence")
    for entry in context.node_index.nodes_of_kind(("BinaryExpr", "DuplicateExpr")):
        if not any(getattr(d, "type_params", None) for d in entry.declaration_chain):
            continue
        node = entry.node
        if entry.kind == "BinaryExpr":
            claims = [
                c
                for c in (
                    owed.BINARY_OPERATOR_DEFINED,
                    owed.OPERANDS_COMPATIBLE,
                    owed.EQUALITY_DEFINED,
                )
                if owes(node, c)
            ]
            if (
                claims
                and licenses_binary(
                    program,
                    context,
                    entry,
                    node.op,
                    proven_type(program, node.left),
                    proven_type(program, node.right),
                    node.left,
                    node.right,
                )
                is True
            ):
                for claim in claims:
                    vouch(program, node, claim, "qualifier_licence")
        elif (
            owes(node, owed.DUPLICATE_SOURCE_CLONEABLE)
            and licenses_copy(program, context, entry, proven_type(program, node.value)) is True
        ):
            vouch(program, node, owed.DUPLICATE_SOURCE_CLONEABLE, "qualifier_licence")


def diagnose_unlicensed_generics(program, context) -> None:
    """Does:    refuses, at the DEFINITION, an operator on T or a DUPLICATE of T that some type
             T's qualifier admits does not support.
    When:    the analyzer pipeline's template_body_licence pass (pipeline_definition).
    Expects: program: the analyzed Program. context: the pass context, carrying node_index
             and type_universe.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine active; a licence of True or None is no refusal.
    Errors:  E2178 for each refused operator or DUPLICATE, reported with stop_compilation on,
             so the build fails.

    The refusal belongs where the author can see it, not only when an instance of that type
    is finally built (or never, for a template its own build never instantiates). The
    judgement is the licence's: each alternative, narrowed by the enclosing compile-time WHEN
    arms, is expanded into the types it admits, and the ordinary rule is asked about each one.
    A DUPLICATE of T that may still be `opaque` there is refused too (I.D.v (c): move-only,
    `clone()` its only copy); the concrete DUPLICATE of an opaque is E3055, in
    clone_diagnostics. A slot is not judged here: admitting a class is no refusal of a T-to-T binding, and that
    answer is None/False alike in licenses_slot.
    """
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.common import ces

    if not ces._ces:
        return
    for entry in context.node_index.nodes_of_kind(("BinaryExpr", "DuplicateExpr")):
        if not any(getattr(d, "type_params", None) for d in entry.declaration_chain):
            continue
        node = entry.node
        if entry.kind == "BinaryExpr":
            if (
                licenses_binary(
                    program,
                    context,
                    entry,
                    node.op,
                    proven_type(program, node.left),
                    proven_type(program, node.right),
                    node.left,
                    node.right,
                )
                is not False
            ):
                continue
            detail = (
                f"`{node.op}` is not defined for every type this template's qualifier "
                f"admits for its type parameter"
            )
        else:
            if (
                licenses_copy(program, context, entry, proven_type(program, node.value))
                is not False
            ):
                continue
            detail = (
                "DUPLICATE needs every type the qualifier admits to be copyable: "
                "Cloneable, a VALUE CLASS, or BLITTABLE; `opaque` is move-only, so "
                "except it or copy it with ->clone() under `WHEN T IS Inoperative`"
            )
        ces._ces.report_error(
            2178,
            entry.source_file or "",
            getattr(node, "line", 0) or 0,
            getattr(node, "col", 0) or 0,
            at=node,
            detail=detail,
        )
