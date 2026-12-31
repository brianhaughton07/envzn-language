# compiler/analyze/acceptance/obligations.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The obligations each kind of AST node must prove before it is accepted.

Under the pessimistic verdict model (decision D6 of the compiler stage
restructure), a node is presumed defective. It is accepted only when a rule has
DISCHARGED every obligation its kind declares here, and a rule discharges one
only from a positive branch: "the target resolves and is writable, so
ASSIGNMENT_TARGET_RESOLVED is proven".

A kind that declares nothing owes `UNDECLARED_KIND`, which no rule may
discharge. So adding a node kind to the grammar without declaring what it must
prove leaves every program that uses it unaccepted — the safe default, and the
point of the model.

The obligations are declared family by family — assignments, calls and FOR-IN
loops first — next to the rules that discharge them. Nothing fails a build on
an outstanding obligation yet: the ledger is a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from compiler.common.ast_node_index import IndexedNode


# Applicability is asked of the INDEXED node, not the bare
# node: the index entry carries the node's parent and its enclosing declarations,
# so an obligation owed only in a context ("inside a CONCURRENT body", "a
# REFERENCE local") says so here. Asked of the bare node, such an obligation was
# owed by every node of its kind, and its rule had to discharge the
# not-applicable case on each of them. A context check must never excuse a node
# the owning rule rejects: `tests/test_obligation_applicability.py` holds each
# one to the rule's own rejected cases.


def always_applies(indexed_node: IndexedNode) -> bool:
    """Does:    the default applicability: the obligation is owed by every node of its kind.
    When:    obligations_for, for every Obligation declared without `applies_to_node`, and for the
             plain-assignment copies of ASSIGNMENT_VALUE_TYPED and ASSIGNMENT_TYPES_COMPATIBLE;
             tests.
    Expects: indexed_node: the index entry of any node; unread.
    Returns: True.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return True


# A qualifier part is judged by what its own declaration is. On a
# declaration that is still GENERIC (it has type parameters), it owes the definition
# claims, which the definition rule judges there. On an INSTANCE (SUBSTITUTE cleared
# its type parameters) it is a copy, and owes that the instance's arguments satisfy
# it — which SUBSTITUTE's admission judges. The two checks are complements, so every
# qualifier part owes one or the other: none opens with nothing to prove.


def _qualifier_declaration(indexed_node: IndexedNode):
    """Does:    finds the declaration whose qualifier this node is part of: the nearest one.
    When:    on_a_generic_declaration.
    Expects: indexed_node: the index entry of a qualifier part.
    Returns: the last declaration on the node's chain; None when the chain is empty.
    Mutates: nothing.
    Fails:   returns None for a node outside any declaration.
    Errors:  never.
    """
    chain = indexed_node.declaration_chain
    return chain[-1] if chain else None


def on_a_generic_declaration(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether the qualifier's declaration still has type parameters to judge it
             against.
    When:    obligations_for, through the `applies_to_node` of PARAMS_MATCH_CLASS,
             CONSTRAINT_RESOLVES, ATOM_RESOLVES and CONJUNCTS_PROVEN; on_an_instance.
    Expects: indexed_node: the index entry of a qualifier part (Qualifier, TypeConstraint,
             ConstraintConjunction, ConstraintAtom).
    Returns: True when the nearest declaration has type parameters: a GENERIC declaration, which
             owes the definition claims.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(getattr(_qualifier_declaration(indexed_node), "type_params", None))


def on_an_instance(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether SUBSTITUTE cleared the qualifier declaration's type parameters: the
             complement of on_a_generic_declaration.
    When:    obligations_for, through the `applies_to_node` of QUALIFIER_ADMITS_INSTANCE.
    Expects: indexed_node: the index entry of a qualifier part.
    Returns: True on an INSTANCE, a copy, which owes that the instance's arguments satisfy the
             qualifier (SUBSTITUTE's admission judges it).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not on_a_generic_declaration(indexed_node)


def an_imported_binding(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a BIND is a dependency's, rebuilt from its sealed `.evir` so this
             module's template instances can call it (driver/foreign_resolution.foreign_decl_of).
    When:    obligations_for, through the `applies_to_node` of BINDING_FROM_SEALED_DEPENDENCY;
             a_modules_own_binding.
    Expects: indexed_node: the index entry of a ForeignDecl.
    Returns: True when the node's `resolved_from` starts with `evir:`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return str(getattr(indexed_node.node, "resolved_from", "") or "").startswith("evir:")


def a_modules_own_binding(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a BIND is one this module declares, judged here: the complement of
             an_imported_binding.
    When:    obligations_for, through the `applies_to_node` of BIND_SIGNATURE_CROSSES,
             ELEMENT_FACTS_KERNEL_ONLY, C_DECLARATION_AGREES and BIND_STRUCTS_COMPLETE.
    Expects: indexed_node: the index entry of a ForeignDecl.
    Returns: True unless the bind was rebuilt from a dependency's `.evir`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not an_imported_binding(indexed_node)


# Pairs of checks that together apply to every node (the ledger's "never open with
# nothing to prove" holds for a kind whose claims split across such a pair).
COMPLEMENTARY_CHECKS = (
    (on_a_generic_declaration, on_an_instance),
    (a_modules_own_binding, an_imported_binding),
)


def has_initializer(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a declaration is written with an initial value (`int32 count = 0`).
    When:    obligations_for, through the `applies_to_node` of the VarDecl claims about an assigned
             value: ASSIGNMENT_VALUE_TYPED, ASSIGNMENT_TYPES_COMPATIBLE, DECLARED_BINDING_FORM,
             VALUE_FORM_FITS, MOVE_NOT_FROM_REFERENCE and MOVE_NOT_FROM_REFERENCE_FIELD.
    Expects: indexed_node: the index entry of a VarDecl.
    Returns: True when `init` is not None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A declaration without one (`int32 count`) assigns nothing, so the obligations about an assigned
    value do not apply to it.
    """
    return indexed_node.node.init is not None


def names_a_value(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a name is owed NAME_TYPED: every name but the `FOREIGN` sentinel of
             `FOREIGN::bind(…)`.
    When:    obligations_for, through the `applies_to_node` of NAME_TYPED on a VarRef.
    Expects: indexed_node: the index entry of a VarRef.
    Returns: False only for a VarRef named FOREIGN in the `obj` field of a MethodCallExpr.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A call's receiver spelled FOREIGN names the bind table, not a value with a type. Nothing rejects
    the sentinel, so no rule is excused by this.
    """
    parent = indexed_node.parent
    return not (
        indexed_node.node.name == "FOREIGN"
        and type(parent).__name__ == "MethodCallExpr"
        and indexed_node.field_name == "obj"
    )


_CONCURRENT_BODIES = frozenset({"ConcurrentStmt", "ParallelStmt"})


def inside_concurrent_body(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a node sits inside a CONCURRENT or PARALLEL body, which confines what
             a body may reach.
    When:    obligations_for, through the `applies_to_node` of CONCURRENT_NO_OUTER_BORROW and
             CONCURRENT_NO_INSTANCE_CALL; object_shape_proofs, judging SELF_IN_INSTANCE_CONTEXT.
    Expects: indexed_node: the index entry of any node.
    Returns: True inside such a body, and for an entry made outside an index, whose ancestry cannot
             be read (the pessimistic answer).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    inside = indexed_node.has_ancestor_of_kind(_CONCURRENT_BODIES)
    return True if inside is None else inside


def inside_task_body(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a node sits inside a PARALLEL body, where it is a task's use.
    When:    obligations_for, through the `applies_to_node` of CAPTURE_OUTLIVES_TASK.
    Expects: indexed_node: the index entry of any node.
    Returns: True inside such a body, and for an entry made outside an index, whose ancestry cannot
             be read (the pessimistic answer).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    inside = indexed_node.has_ancestor_of_kind(frozenset({"ParallelStmt"}))
    return True if inside is None else inside


def is_format_call(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a call is a `->format(…)` call.
    When:    obligations_for, through the `applies_to_node` of FORMAT_CALL_WELLFORMED.
    Expects: indexed_node: the index entry of a MethodCallExpr.
    Returns: True when the method is `format`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return indexed_node.node.method == "format"


def declares_format_argument(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a declaration declares a `FormatArgument`.
    When:    obligations_for, through the `applies_to_node` of FORMAT_ARGUMENT_CONFINED.
    Expects: indexed_node: the index entry of a VarDecl.
    Returns: True when the declared type's name is FormatArgument.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(indexed_node.node.type, "name", None) == "FormatArgument"


@dataclass(frozen=True)
class Obligation:
    """One property a node must be proven to have.

    `name` is the obligation's identity in the ledger and in every report.
    `meaning` is one sentence stating what proving it shows. `owning_family` is
    the construct family (`pass_registry.PASS_FAMILIES`) whose rules must
    discharge it; a located error for an unproven node names it, so the reader
    knows which rules failed to vouch for the code. `applies_to_node` narrows an
    obligation to the nodes of its kind it concerns; it is asked of the node's
    index entry, so it can read where the node sits as well as the node.
    """

    name: str
    meaning: str
    owning_family: str
    applies_to_node: Callable[[IndexedNode], bool] = always_applies


# The obligation owed by a node whose kind declares none. It belongs to no
# family because no rule may discharge it (the ledger refuses), so such a node
# can never be accepted until its kind declares what it must prove.
UNDECLARED_KIND = Obligation(
    name="UNDECLARED_KIND",
    meaning="The node's kind declares what a node of that kind must prove.",
    owning_family="",
)


# ── Assignment: a value stored into a named place ─────────────────────────────
# Owed by a plain assignment and by a declaration that has an initializer.
# The target obligations are owed by every declaration, with or without one.

# Backstops E2051 (assignment to an undeclared name): in experiment E10 the
# ledger caught both E2051 cases with every specific rule switched off.
ASSIGNMENT_TARGET_RESOLVED = Obligation(
    name="ASSIGNMENT_TARGET_RESOLVED",
    meaning="The name assigned to is a variable, parameter or field in scope.",
    owning_family="types-expressions",
)
# E10's largest predicate gap: a chained target (`record.field = value`) has no
# node that carries the target's type, so proving this needs that fact first.
ASSIGNMENT_TARGET_TYPED = Obligation(
    name="ASSIGNMENT_TARGET_TYPED",
    meaning="The place assigned to has a resolved type.",
    owning_family="types-expressions",
)
# "Typed" means typed as something: the unknown type proves nothing, which is
# the rule E10 found a prototype breaking (an entry existed, holding `?`).
ASSIGNMENT_VALUE_TYPED = Obligation(
    name="ASSIGNMENT_VALUE_TYPED",
    meaning="The value assigned has a resolved type, never the unknown type.",
    owning_family="types-expressions",
    applies_to_node=has_initializer,
)
# Backstops E2002 (a value of the wrong type). Must read the real conversion
# table: a numeric-to-numeric shortcut would "prove" a narrowing it never checked.
ASSIGNMENT_TYPES_COMPATIBLE = Obligation(
    name="ASSIGNMENT_TYPES_COMPATIBLE",
    meaning="The conversion table allows the value's type to be stored in the target's type.",
    owning_family="types-expressions",
    applies_to_node=has_initializer,
)

# A plain assignment always has a value, so its value obligations apply to
# every one: the same obligations, without the declaration's initializer test.
# The ledger matches obligations by name, so both forms are one obligation.
_ASSIGNMENT_STATEMENT_OBLIGATIONS = (
    ASSIGNMENT_TARGET_RESOLVED,
    ASSIGNMENT_TARGET_TYPED,
    replace(ASSIGNMENT_VALUE_TYPED, applies_to_node=always_applies),
    replace(ASSIGNMENT_TYPES_COMPATIBLE, applies_to_node=always_applies),
)

# ── Call: a method invoked on a receiver ──────────────────────────────────────

# Backstops E6065 (no such method) and E2066 (a method an array does not have).
# An ambiguous call — two inherited candidates — is not resolved either.
CALL_CALLEE_RESOLVED = Obligation(
    name="CALL_CALLEE_RESOLVED",
    meaning="The call names exactly one method the receiver's type declares or inherits.",
    owning_family="types-expressions",
)
# Backstops E7018 (wrong argument count), against the overload the call chose.
CALL_ARITY_MATCHES = Obligation(
    name="CALL_ARITY_MATCHES",
    meaning="The call passes as many arguments as the chosen method takes.",
    owning_family="types-expressions",
)
# Each argument is proven typed here; whether it converts to its parameter's
# type belongs to the argument-coercion rules, not to this obligation.
CALL_ARGUMENTS_TYPED = Obligation(
    name="CALL_ARGUMENTS_TYPED",
    meaning="Every argument has a resolved type, never the unknown type.",
    owning_family="types-expressions",
)
# The call's own entry in the expression types, so a caller using the result
# reads a proven type rather than a guess.
CALL_RESULT_TYPED = Obligation(
    name="CALL_RESULT_TYPED",
    meaning="The value the call produces has a resolved type, never the unknown type.",
    owning_family="types-expressions",
)

# ── Loop over a collection: FOR-IN ───────────────────────────────────────────

# A loop over a value of unknown type cannot be shown to be a loop over anything.
LOOP_ITERABLE_TYPED = Obligation(
    name="LOOP_ITERABLE_TYPED",
    meaning="The collection the loop walks has a resolved type.",
    owning_family="control-flow",
)
# Backstops E5013 (FOR-IN over a non-array) and E5009 (over a class with no
# iterator). An iterator can arrive through IMPLEMENTS as well as EXTENDS.
LOOP_ITERABLE_IS_ITERABLE = Obligation(
    name="LOOP_ITERABLE_IS_ITERABLE",
    meaning="The collection's type is an array or a class that provides an iterator.",
    owning_family="control-flow",
)
# The loop variable is a new binding, so this is usually immediate; it is still
# owed, so that no part of the loop is accepted without a rule saying so.
LOOP_VARIABLE_BOUND = Obligation(
    name="LOOP_VARIABLE_BOUND",
    meaning="The loop variable is bound to the collection's element type.",
    owning_family="control-flow",
)

_LOOP_OBLIGATIONS = (LOOP_ITERABLE_TYPED, LOOP_ITERABLE_IS_ITERABLE, LOOP_VARIABLE_BOUND)


# ══ The families, one at a time, as each family's rules learn to discharge them ══


def is_singleton_class(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a class is a SINGLETON.
    When:    obligations_for, through the `applies_to_node` of SINGLETON_SHAPE on a ClassDecl.
    Expects: indexed_node: the index entry of a ClassDecl.
    Returns: True for a SINGLETON.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(node.is_singleton)


def is_namespace_class(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a class is a NAMESPACE.
    When:    obligations_for, through the `applies_to_node` of NAMESPACE_SHAPE on a ClassDecl.
    Expects: indexed_node: the index entry of a ClassDecl.
    Returns: True for a NAMESPACE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(node.is_namespace)


def is_hidden_class(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a class is HIDDEN.
    When:    obligations_for, through the `applies_to_node` of HIDDEN_SHAPE on a ClassDecl.
    Expects: indexed_node: the index entry of a ClassDecl.
    Returns: True for a HIDDEN class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(node.is_hidden)


# ── family: object-oriented ───────────────────────────────────────────────────────

# explicit.  Backstops E6093.
NAME_IS_VALUE = Obligation(
    name="NAME_IS_VALUE",
    meaning="A type name is not read as a value (it is a receiver of a static call or a CREATE target).",
    owning_family="object-oriented",
)

# explicit.  Backstops E1131.
TYPE_NOT_HIDDEN = Obligation(
    name="TYPE_NOT_HIDDEN",
    meaning="A HIDDEN class is named only as a CREATE target.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6076,E6084,E2024,E6086.
FIELD_RESOLVED = Obligation(
    name="FIELD_RESOLVED",
    meaning="The field exists on the receiver's static type.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6009,E6095,E6034.
FIELD_VISIBLE = Obligation(
    name="FIELD_VISIBLE",
    meaning="PRIVATE/PROTECTED/INTERNAL visibility admits this access.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1109.
NAMESPACE_SEPARATOR = Obligation(
    name="NAMESPACE_SEPARATOR",
    meaning="NAMESPACE members are reached with `.`, never `::`.",
    owning_family="object-oriented",
)

# implicit.  Backstops E4101.
SELF_IN_INSTANCE_CONTEXT = Obligation(
    name="SELF_IN_INSTANCE_CONTEXT",
    meaning="SELF appears inside an instance method/INIT of a class (not a NAMESPACE, SINGLETON static, or CONCURRENT body).",
    owning_family="object-oriented",
)

# explicit.  Backstops E6088,E6096,E6034.
CALL_VISIBLE = Obligation(
    name="CALL_VISIBLE",
    meaning="PRIVATE/PROTECTED/INTERNAL visibility admits this call.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6093.
CALL_RECEIVER_IS_VALUE = Obligation(
    name="CALL_RECEIVER_IS_VALUE",
    meaning="A class name is not used as an instance receiver.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1106,E1124.
CALL_ARROW_FORM = Obligation(
    name="CALL_ARROW_FORM",
    meaning="Instance methods use `->`, NAMESPACE methods use `.`.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6029,E6070,E2140,E4104,E6079,E4103.
CREATE_TARGET_RESOLVED = Obligation(
    name="CREATE_TARGET_RESOLVED",
    meaning="The CREATE target is a concrete constructible class: not abstract, interface, SINGLETON, NAMESPACE, Identity or Future.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1133.
VALUE_CLASS_NOT_BEHIND_INTERFACE = Obligation(
    name="VALUE_CLASS_NOT_BEHIND_INTERFACE",
    meaning="A VALUE CLASS is not created into an interface-typed slot.",
    owning_family="object-oriented",
)

# implicit.
DUPLICATE_SOURCE_CLONEABLE = Obligation(
    name="DUPLICATE_SOURCE_CLONEABLE",
    meaning="The duplicated value's type is Cloneable or a value type.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6084,E6009,E6095,E6034,E6085.
TARGET_FIELD_EXISTS = Obligation(
    name="TARGET_FIELD_EXISTS",
    meaning="A chained target names an existing, visible field.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6084,E6009,E6095.
FIELD_EXISTS_AND_VISIBLE = Obligation(
    name="FIELD_EXISTS_AND_VISIBLE",
    meaning="SELF.field names an existing field this class may write.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1098.
MODIFY_CONTEXT = Obligation(
    name="MODIFY_CONTEXT",
    meaning="Fields are modified only from MODIFY methods or INIT.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6111.
UNION_ARM_NOT_LIVE = Obligation(
    name="UNION_ARM_NOT_LIVE",
    meaning="An owning UNION arm is not overwritten while live.",
    owning_family="object-oriented",
)


def reads_a_union_arm(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a field access reads an arm of a tagged UNION: `x.<f>.<a>`, where
             some class of the program declares a field <f> of a UNION whose arms carry WHEN and
             one of them is <a>.
    When:    obligations_for, through the `applies_to_node` of UNION_ARM_READ_PROVEN on a
             FieldAccess.
    Expects: indexed_node: the index entry of a FieldAccess.
    Returns: True for such a read; False when the program declares no tagged UNION, or the access
             is not two fields deep.
    Mutates: nothing.
    Fails:   never. A UNION with no WHEN on any arm owes nothing.
    Errors:  never.
    """
    node = indexed_node.node
    holder = node.obj
    if type(holder).__name__ != "FieldAccess":
        return False
    chain = indexed_node.declaration_chain
    program = chain[0] if chain and type(chain[0]).__name__ == "Program" else None
    if program is None:
        return False
    arms = {
        u.name: {f.name for f in u.fields}
        for u in (getattr(program, "unions", None) or ())
        if any(getattr(f, "union_tag", None) for f in u.fields)
    }
    if not any(node.field in names for names in arms.values()):
        return False
    for declared_class in getattr(program, "classes", None) or ():
        for declared in getattr(declared_class, "fields", None) or ():
            union_name = getattr(declared.type, "name", None)
            if declared.name == holder.field and node.field in arms.get(union_name, ()):
                return True
    return False


# explicit.  Backstops E6119.
UNION_ARM_READ_PROVEN = Obligation(
    name="UNION_ARM_READ_PROVEN",
    meaning="A UNION arm is read only where its tag is proven to name it.",
    owning_family="object-oriented",
    applies_to_node=reads_a_union_arm,
)

# explicit.  Backstops E6098.
SUPER_INIT_RESOLVED = Obligation(
    name="SUPER_INIT_RESOLVED",
    meaning="SUPER arguments pick exactly one parent INIT.",
    owning_family="object-oriented",
)

# explicit.  Backstops E4028.
VALUE_TYPES_FINITE = Obligation(
    name="VALUE_TYPES_FINITE",
    meaning="No value type contains itself.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6089 (cross_module_diagnostics, the class-name walk).
BASE_NOT_PRIMITIVE = Obligation(
    name="BASE_NOT_PRIMITIVE",
    meaning="No EXTENDS or IMPLEMENTS edge names a primitive.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6060 (cxx_restriction_diagnostics).
BASE_NOT_CXX = Obligation(
    name="BASE_NOT_CXX",
    meaning="Outside the kernel, no EXTENDS or IMPLEMENTS edge names a `_cxx*` type (the kernel has unrestricted access).",
    owning_family="object-oriented",
)

# explicit.  Backstops E6092 (oop_diagnostics._check_parametric_type_args).
SUPERTYPE_ARGS_WRITTEN = Obligation(
    name="SUPERTYPE_ARGS_WRITTEN",
    meaning="A parametric supertype is named with its type arguments.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1102 (singleton_diagnostics).
SINGLETON_NOT_INHERITED = Obligation(
    name="SINGLETON_NOT_INHERITED",
    meaning="A SINGLETON neither inherits nor is inherited.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1132 (value_class_diagnostics).
VALUE_CLASS_NOT_INHERITED = Obligation(
    name="VALUE_CLASS_NOT_INHERITED",
    meaning="A VALUE CLASS neither inherits nor is inherited.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6075 (oop_diagnostics._check_abstract_not_generic).
ABSTRACT_NOT_GENERIC = Obligation(
    name="ABSTRACT_NOT_GENERIC",
    meaning="An ABSTRACT CLASS is not a generic template.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6007 (oop_diagnostics._check_extends_final).
EXTENDS_NOT_FINAL = Obligation(
    name="EXTENDS_NOT_FINAL",
    meaning="No class EXTENDS a FINAL CLASS.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6020,E7010 (oop_diagnostics._check_implements_completeness).
INTERFACE_METHODS_IMPLEMENTED = Obligation(
    name="INTERFACE_METHODS_IMPLEMENTED",
    meaning="Every method of every implemented interface is provided, with a compatible signature.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6006 (oop_diagnostics._check_abstract_methods_implemented).
ABSTRACT_METHODS_IMPLEMENTED = Obligation(
    name="ABSTRACT_METHODS_IMPLEMENTED",
    meaning="A concrete class implements every inherited ABSTRACT METHOD.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6073 (oop_diagnostics._check_abstract_class_has_abstract_method).
ABSTRACT_CLASS_HAS_ABSTRACT_METHOD = Obligation(
    name="ABSTRACT_CLASS_HAS_ABSTRACT_METHOD",
    meaning="An ABSTRACT CLASS declares at least one ABSTRACT METHOD.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6097 (oop_diagnostics._check_param_modes_match).
SLOT_PARAM_MODES_MATCH = Obligation(
    name="SLOT_PARAM_MODES_MATCH",
    meaning="Each method filling a slot takes its parameters in the slot's modes.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1024,E6026.
FIELDS_UNIQUE = Obligation(
    name="FIELDS_UNIQUE",
    meaning="No field is declared twice.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1100,E1101,E1103,E1099.
SINGLETON_SHAPE = Obligation(
    name="SINGLETON_SHAPE",
    meaning="A SINGLETON declares no data field, no MODIFY method, no INIT.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1107,E1108.
NAMESPACE_SHAPE = Obligation(
    name="NAMESPACE_SHAPE",
    meaning="A NAMESPACE declares only CONSTANT fields and no MODIFY method.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1130.
HIDDEN_SHAPE = Obligation(
    name="HIDDEN_SHAPE",
    meaning="A HIDDEN class IMPLEMENTS or EXTENDS an abstract.",
    owning_family="object-oriented",
)

# explicit.  Backstops E2068,E2039,E2038 (receiver_diagnostics, the Cloneable declaration walk).
CLONE_DECLARATION_CONSISTENT = Obligation(
    name="CLONE_DECLARATION_CONSISTENT",
    meaning="clone() and IMPLEMENTS Cloneable agree, a Cloneable subclass declares its own clone(), and no inherited interface is redeclared.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6066,E6056,E6057,E3027,E3028,E7029 (clone_diagnostics._validate_auto_clones).
AUTO_CLONE_VALID = Obligation(
    name="AUTO_CLONE_VALID",
    meaning="An AUTO clone() is legal: Cloneable, a zero-argument INIT, every owning field Cloneable, no REFERENCE or FOREIGN_TYPE field, no RETURNS.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1112 (E1113, "no class-typed data fields", is withdrawn —
# see iterator_diagnostics). Rule-side applicability: iterator classes.
ITERATOR_SHAPE = Obligation(
    name="ITERATOR_SHAPE",
    meaning="An iterator class is never held as a field.",
    owning_family="object-oriented",
)

# explicit.  Backstops E7007,E7008 (method_sig_diagnostics._check_override_signature).
OVERRIDE_SIGNATURE_MATCHES = Obligation(
    name="OVERRIDE_SIGNATURE_MATCHES",
    meaning="An OVERRIDE matches the parent's parameter types and its return type (covariant return allowed).",
    owning_family="object-oriented",
)

# explicit.  Backstops E6094 (oop_diagnostics._check_modify_mode_matches).
SLOT_MODIFY_MATCHES = Obligation(
    name="SLOT_MODIFY_MATCHES",
    meaning="A method filling a parent or interface slot carries that slot's MODIFY mode.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6099,E6105 (oop_diagnostics._check_access_matches).
SLOT_ACCESS_KEPT = Obligation(
    name="SLOT_ACCESS_KEPT",
    meaning="A method filling a slot does not narrow its access: an interface's is public, a parent's is kept or widened.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6022 (oop_diagnostics._check_override_keyword_hygiene).
OVERRIDE_KEYWORD_FITS = Obligation(
    name="OVERRIDE_KEYWORD_FITS",
    meaning="OVERRIDE does not mark the fulfilment of an abstract or interface method.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6074.
ABSTRACT_PLACEMENT = Obligation(
    name="ABSTRACT_PLACEMENT",
    meaning="An ABSTRACT METHOD is only in an ABSTRACT CLASS.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1098.
MODIFY_CONTRACT = Obligation(
    name="MODIFY_CONTRACT",
    meaning="A non-MODIFY method modifies no data field.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6098,E6011.
SUPER_CALLED_WHEN_REQUIRED = Obligation(
    name="SUPER_CALLED_WHEN_REQUIRED",
    meaning="A subclass INIT calls a resolving SUPER INIT.",
    owning_family="object-oriented",
)

# explicit.  Backstops E1112,E8024,E2054,E6003,E1134,E2064.
FIELD_TYPE_LEGAL = Obligation(
    name="FIELD_TYPE_LEGAL",
    meaning="The type resolves and is legal for a field (no iterator class, no FormatArgument, no `_cxx` copy, struct-field rules).",
    owning_family="object-oriented",
)

# explicit.  Backstops E1020.
FIELD_NAME_FRESH = Obligation(
    name="FIELD_NAME_FRESH",
    meaning="The name is not reserved (leading _).",
    owning_family="object-oriented",
)

# explicit.  Backstops E6035,E6092.
EXTENDS_INTERFACES_ONLY = Obligation(
    name="EXTENDS_INTERFACES_ONLY",
    meaning="An INTERFACE EXTENDS only INTERFACEs, with arguments when parametric.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6003,E6030.
STRUCT_FIELDS_PLAIN = Obligation(
    name="STRUCT_FIELDS_PLAIN",
    meaning="STRUCT fields are primitives or String, without visibility modifiers.",
    owning_family="object-oriented",
)

# implicit.
ENUM_WELLFORMED = Obligation(
    name="ENUM_WELLFORMED",
    meaning="Case names are unique and not reserved.",
    owning_family="object-oriented",
)

# explicit.  Backstops E6110,E6062.
UNION_ARMS_HOLDABLE = Obligation(
    name="UNION_ARMS_HOLDABLE",
    meaning="Every UNION arm can be held by a union (no reference arm).",
    owning_family="object-oriented",
)

# implicit.
INTERFACE_SIGNATURE_LEGAL = Obligation(
    name="INTERFACE_SIGNATURE_LEGAL",
    meaning="An interface method signature's types resolve and are legal.",
    owning_family="object-oriented",
)


def binds_by_reference(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a binding is written with `=@`.
    When:    obligations_for, through the `applies_to_node` of the =@ source claims
             REBIND_SOURCE_NOT_A_VALUE, REBIND_SOURCE_NOT_A_REFERENCE and REBIND_SOURCE_OUTLIVES, on
             a VarDecl and an AssignStmt.
    Expects: indexed_node: the index entry of a VarDecl or AssignStmt.
    Returns: True when its operator is `=@`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(node.op == "=@")


def is_shared_class(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a class is SHARED.
    When:    obligations_for, through the `applies_to_node` of SHARED_SHAPE on a ClassDecl.
    Expects: indexed_node: the index entry of a ClassDecl.
    Returns: True for a SHARED class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(node.is_shared)


def returns_from_a_reference_method(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a RETURN sits in a method that returns a REFERENCE.
    When:    obligations_for, through the `applies_to_node` of REFERENCE_RETURN_OUTLIVES on a
             ReturnStmt.
    Expects: indexed_node: the index entry of a ReturnStmt.
    Returns: True when the nearest declaration returns a REFERENCE or a MUTABLE REFERENCE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        getattr(indexed_node.nearest_declaration, "returns_is_reference", False)
        or getattr(indexed_node.nearest_declaration, "returns_is_mutable_reference", False)
    )


# ── family: references-ownership ──────────────────────────────────────────────────

# explicit.  Backstops E3010,E3024.
NAME_NOT_MOVED = Obligation(
    name="NAME_NOT_MOVED",
    meaning="On every path to this read the variable still holds its value (not moved, not possibly moved).",
    owning_family="references-ownership",
)

# explicit.  Backstops E3047,E3044. Rule-side applicability: the variable is a view.
VIEW_SOURCE_LIVE = Obligation(
    name="VIEW_SOURCE_LIVE",
    meaning="A view read here still has its source (the source was not moved away).",
    owning_family="references-ownership",
)

# explicit.  Backstops E5024. Rule-side applicability: a REFERENCE local.
REFERENCE_BOUND_BEFORE_READ = Obligation(
    name="REFERENCE_BOUND_BEFORE_READ",
    meaning="A REFERENCE local is bound with =@ before it is read.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2080. Rule-side applicability: class-typed receiver.
RECEIVER_NOT_EMPTY = Obligation(
    name="RECEIVER_NOT_EMPTY",
    meaning="The receiver is provably non-EMPTY here.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3026.
FIELD_NOT_MOVED_OUT = Obligation(
    name="FIELD_NOT_MOVED_OUT",
    meaning="An always-present field is not read while moved out.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3038,E6067,E6055,E3021,E2169,E2080.
CALL_ARGUMENT_MODES = Obligation(
    name="CALL_ARGUMENT_MODES",
    meaning="Each argument satisfies its parameter mode: a borrow never fills an owning parameter; a MUTABLE REFERENCE is bound from a mutable place; no place passed to two MUTABLE REFERENCE params; no temporary stored as REFERENCE; EMPTY not given to a REFERENCE.",
    owning_family="references-ownership",
)

# explicit.  Backstops E6071 (param_mutation_diagnostics.diagnose_readonly_ref_mutation).
RECEIVER_NOT_READ_ONLY = Obligation(
    name="RECEIVER_NOT_READ_ONLY",
    meaning="A MODIFY method is not called through a read-only REFERENCE.",
    owning_family="references-ownership",
)

# explicit.  Backstops E6048 (reference_checker, the rule-3 mutation check).
RECEIVER_NOT_BORROWED = Obligation(
    name="RECEIVER_NOT_BORROWED",
    meaning="A MODIFY method is not called on a source a live REFERENCE holds.",
    owning_family="references-ownership",
)

# explicit.  Backstops E5003 (analyzer._check_locked).
RECEIVER_NOT_LOCKED = Obligation(
    name="RECEIVER_NOT_LOCKED",
    meaning="A MODIFY method is not called on a source an iterator or view holds locked.",
    owning_family="references-ownership",
)

# explicit.  Backstops E1098 (cross_module_diagnostics._check_modify_contract).
SELF_MODIFY_IN_MODIFY = Obligation(
    name="SELF_MODIFY_IN_MODIFY",
    meaning="A call that modifies SELF is made from an INIT or a MODIFY method.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2080. Rule-side applicability: class-typed receiver.
CALL_RECEIVER_NOT_EMPTY = Obligation(
    name="CALL_RECEIVER_NOT_EMPTY",
    meaning="The receiver is provably non-EMPTY.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3043.
SUBSCRIPT_NOT_REMOVAL = Obligation(
    name="SUBSCRIPT_NOT_REMOVAL",
    meaning="A subscript is not passed where the parameter removes (moves) the element.",
    owning_family="references-ownership",
)

# explicit.  Backstops E1111 (a REFERENCE declaration) and E6038 (`=@` declaring an
# owned local), both judged by the parser (`stmt_simple`), which stamps the
# declaration it checked (`VarDecl.binding_form_checked`).
DECLARED_BINDING_FORM = Obligation(
    name="DECLARED_BINDING_FORM",
    meaning="A declaration binds with `=@` exactly when it declares a REFERENCE.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2020, E3023 (expr_diagnostics._check_assignment_op_form).
VALUE_FORM_FITS = Obligation(
    name="VALUE_FORM_FITS",
    meaning="`=` binds only a value — a primitive, a value class, a String literal or EMPTY; an owning object is bound with `:=`.",
    owning_family="references-ownership",
)

# explicit.  Backstops E6040 (move_rhs_diagnostics).
MOVE_NOT_FROM_REFERENCE = Obligation(
    name="MOVE_NOT_FROM_REFERENCE",
    meaning="`:=` moves nothing out of a REFERENCE, nor out of an element its array still owns.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3025 (move_analysis._reject_disallowed_move_rhs).
MOVE_NOT_FROM_REFERENCE_FIELD = Obligation(
    name="MOVE_NOT_FROM_REFERENCE_FIELD",
    meaning="`:=` moves nothing out of a REFERENCE field.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2075 (rebind_source_diagnostics). I.F.iv(c.ii).
REBIND_SOURCE_NOT_A_VALUE = Obligation(
    name="REBIND_SOURCE_NOT_A_VALUE",
    meaning="An `=@` source is not a literal or a computed primitive: it names something a reference can observe.",
    owning_family="references-ownership",
)

# explicit.  Backstops E6054 (reference_checker._check_no_ref_chain).
REBIND_SOURCE_NOT_A_REFERENCE = Obligation(
    name="REBIND_SOURCE_NOT_A_REFERENCE",
    meaning="An `=@` source is not itself a REFERENCE binding (no reference-to-reference chain).",
    owning_family="references-ownership",
)

# explicit.  Backstops E6046 (reference_checker._check_rebind_scope).
REBIND_SOURCE_OUTLIVES = Obligation(
    name="REBIND_SOURCE_OUTLIVES",
    meaning="An `=@` source lives at least as long as the reference bound to it.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3039.
LOCAL_HANDLE_MODE_STABLE = Obligation(
    name="LOCAL_HANDLE_MODE_STABLE",
    meaning="A local handle does not flip reference mode.",
    owning_family="references-ownership",
)

# explicit.  Backstops E1111 (reference_op_diagnostics), E1120.
REFERENCE_TARGET_REBOUND = Obligation(
    name="REFERENCE_TARGET_REBOUND",
    meaning="A REFERENCE target is re-bound with `=@`, never written with `=` or `:=`.",
    owning_family="references-ownership",
)

# explicit.  Backstops E5003.
TARGET_NOT_LOCKED = Obligation(
    name="TARGET_NOT_LOCKED",
    meaning="The target is not locked by a live borrow.",
    owning_family="references-ownership",
)

# explicit.  Backstops E6048.
TARGET_NOT_BORROWED_SOURCE = Obligation(
    name="TARGET_NOT_BORROWED_SOURCE",
    meaning="The target is not a source currently borrowed by a REFERENCE.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3032,E3034. Rule-side applicability: reference fields.
SMR_REFERENT_NOT_SELF = Obligation(
    name="SMR_REFERENT_NOT_SELF",
    meaning="A SHARED MUTABLE REFERENCE field does not bind a SELF-reachable referent; an escaping reference is not put in value storage.",
    owning_family="references-ownership",
)

# explicit.  Backstops E5003.
TARGETS_NOT_LOCKED = Obligation(
    name="TARGETS_NOT_LOCKED",
    meaning="No target is locked by a live borrow.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2080.
RETURN_NOT_EMPTY_HANDLE = Obligation(
    name="RETURN_NOT_EMPTY_HANDLE",
    meaning="A returned handle is provably non-EMPTY where the slot requires it.",
    owning_family="references-ownership",
)

# explicit.  Backstops E6046,E6049.
REFERENCE_RETURN_OUTLIVES = Obligation(
    name="REFERENCE_RETURN_OUTLIVES",
    meaning="A returned REFERENCE refers to something that outlives the call (elision unambiguous).",
    owning_family="references-ownership",
)

# explicit.  Backstops E3026.
NO_FIELD_LEFT_MOVED = Obligation(
    name="NO_FIELD_LEFT_MOVED",
    meaning="No owned field is left moved-out at a PANIC a RECOVER could observe.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3033.
OWNERSHIP_ACYCLIC = Obligation(
    name="OWNERSHIP_ACYCLIC",
    meaning="No strong reference closes an ownership cycle.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2115,E2116,E3049.
SHARED_SHAPE = Obligation(
    name="SHARED_SHAPE",
    meaning="A SHARED class IMPLEMENTS Shareable, keeps data fields PRIVATE, and needs no 16-aligned layout.",
    owning_family="references-ownership",
)

# explicit.  Backstops E1121,E2076.
REFERENCE_FIELDS_BOUND = Obligation(
    name="REFERENCE_FIELDS_BOUND",
    meaning="Every REFERENCE field is bound with =@ in every INIT.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2079.
CLASS_FIELDS_INITIALIZED = Obligation(
    name="CLASS_FIELDS_INITIALIZED",
    meaning="Every class-typed field is assigned in INIT.",
    owning_family="references-ownership",
)

# explicit.  Backstops E3026.
FIELDS_RESTORED_AT_EXIT = Obligation(
    name="FIELDS_RESTORED_AT_EXIT",
    meaning="No owned field is left moved out at method exit.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2079,E1121,E3026.
FIELDS_INITIALIZED = Obligation(
    name="FIELDS_INITIALIZED",
    meaning="Every class-typed and REFERENCE field is set; no owned field left moved out.",
    owning_family="references-ownership",
)

# explicit.  Backstops E2117,E3048.
SHARED_REFERENCE_TARGET = Obligation(
    name="SHARED_REFERENCE_TARGET",
    meaning="A SHARED MUTABLE REFERENCE field refers to a SHARED CLASS.",
    owning_family="references-ownership",
)

# explicit.  Backstops E1143,E2100.
PARAM_MODE_LEGAL = Obligation(
    name="PARAM_MODE_LEGAL",
    meaning="The mode is legal for the type (REFERENCE applies; LOAD only on FOREIGN BIND).",
    owning_family="references-ownership",
)


def overwrites_an_unsafe_handle_field(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a SELF write stores a value into a field of its class declared
             `UNSAFE.HANDLE`, inside a METHOD.
    When:    obligations_for, through the `applies_to_node` of HANDLE_FIELD_RELEASED on a
             SelfAssignStmt.
    Expects: indexed_node: the index entry of a SelfAssignStmt.
    Returns: True for a chain-free write of anything but EMPTY whose nearest declaration is a
             MethodDecl, into a field the nearest enclosing ClassDecl declares as `UNSAFE.HANDLE`.
    Mutates: nothing.
    Fails:   never. A write in INIT, CLEANUP, a CONVERSIONS operator or a LAMBDA body, a write of
             EMPTY, and a write to an inherited field are not owed.
    Errors:  never.
    """
    node = indexed_node.node
    if node.chain or type(node.expr).__name__ == "NoneLit":
        return False
    if type(indexed_node.nearest_declaration).__name__ != "MethodDecl":
        return False
    owner = next(
        (d for d in reversed(indexed_node.declaration_chain) if type(d).__name__ == "ClassDecl"),
        None,
    )
    if owner is None:
        return False
    for declared in getattr(owner, "fields", None) or ():
        if declared.name == node.field:
            written = declared.type
            return written.name == "HANDLE" and "UNSAFE" in (written.runtime_adjectives or ())
    return False


# explicit.  Backstops E3053.
HANDLE_FIELD_RELEASED = Obligation(
    name="HANDLE_FIELD_RELEASED",
    meaning="An UNSAFE handle field is released or tested before it is overwritten.",
    owning_family="references-ownership",
    applies_to_node=overwrites_an_unsafe_handle_field,
)


# ── family: control-flow ──────────────────────────────────────────────────────────

# explicit.  Backstops E2149.
CONDITION_IS_BOOLEAN = Obligation(
    name="CONDITION_IS_BOOLEAN",
    meaning="The condition has type boolean.",
    owning_family="control-flow",
)

# explicit.  Backstops E4014,E2144.
BOUNDS_ARE_INTEGERS = Obligation(
    name="BOUNDS_ARE_INTEGERS",
    meaning="FOR bounds are whole numbers; the counter is an integer.",
    owning_family="control-flow",
)

# explicit.  Backstops E2149,E2144.
PARTS_WELLFORMED = Obligation(
    name="PARTS_WELLFORMED",
    meaning="Init/condition/step are typed; the condition is boolean; the counter is an integer.",
    owning_family="control-flow",
)

# explicit.  Backstops E4032.
LOOP_INDEX_READONLY = Obligation(
    name="LOOP_INDEX_READONLY",
    meaning="The LOOP index is not written.",
    owning_family="control-flow",
)

# explicit.  Backstops E4115.
LOOP_COUNTER_SPANS_BOUND = Obligation(
    name="LOOP_COUNTER_SPANS_BOUND",
    meaning="A loop counter can reach every value of the bound it is compared with.",
    owning_family="control-flow",
)

# implicit.
COUNT_IS_INTEGER = Obligation(
    name="COUNT_IS_INTEGER",
    meaning="The repeat count is an integer.",
    owning_family="control-flow",
)

# implicit.
INSIDE_LOOP = Obligation(
    name="INSIDE_LOOP",
    meaning="BREAK is inside a loop (or names a live label).",
    owning_family="control-flow",
)

# explicit.  Backstops E4035,E4023,E4036,E4037.
LABEL_NAMES_LOOP = Obligation(
    name="LABEL_NAMES_LOOP",
    meaning="CONTINUE is inside a loop and its label names a live loop.",
    owning_family="control-flow",
)

# explicit.  Backstops E4038,E4039.
LABEL_WELLFORMED = Obligation(
    name="LABEL_WELLFORMED",
    meaning="A labelled block's label is unique in the class.",
    owning_family="control-flow",
)

# explicit.  Backstops E4020,E4012.
SUBJECT_IS_VALUE = Obligation(
    name="SUBJECT_IS_VALUE",
    meaning="The MATCH target produces a value.",
    owning_family="control-flow",
)

# explicit.  Backstops E4013.
WHEN_UNIQUE = Obligation(
    name="WHEN_UNIQUE",
    meaning="No duplicate WHEN pattern.",
    owning_family="control-flow",
)

# explicit. Rule-side applicability: STATUS subject.
STATUS_EXHAUSTIVE = Obligation(
    name="STATUS_EXHAUSTIVE",
    meaning="A match on STATUS covers every value.",
    owning_family="control-flow",
)

# implicit.
PATTERN_TYPED = Obligation(
    name="PATTERN_TYPED",
    meaning="The WHEN pattern resolves, with the subject's type.",
    owning_family="control-flow",
)

# explicit.  Backstops E2103,E4027,E4016.
RECOVER_TYPE_IS_ERROR = Obligation(
    name="RECOVER_TYPE_IS_ERROR",
    meaning="The RECOVER type resolves and extends Error, and is not the base Error.",
    owning_family="control-flow",
)

# implicit.
MESSAGE_TYPED = Obligation(
    name="MESSAGE_TYPED",
    meaning="The message is a String.",
    owning_family="control-flow",
)

# explicit.  Backstops E4001.
NO_UNREACHABLE_CODE = Obligation(
    name="NO_UNREACHABLE_CODE",
    meaning="No statement follows RETURN/PANIC/UNREACHABLE!/BREAK/CONTINUE.",
    owning_family="control-flow",
)

# derived.
IF_CHAIN_PROVEN = Obligation(
    name="IF_CHAIN_PROVEN",
    meaning="Every clause of the IF chain is proven.",
    owning_family="control-flow",
)

# implicit.
TRY_HAS_HANDLER = Obligation(
    name="TRY_HAS_HANDLER",
    meaning="The TRY has at least one RECOVER or FINALLY clause.",
    owning_family="control-flow",
)


# ── family: arrays-collections ────────────────────────────────────────────────────

# explicit.  Backstops E2042,E2043,E2044,E2045,E2148,E1135,E2123,E2124.
TYPE_SHAPE_LEGAL = Obligation(
    name="TYPE_SHAPE_LEGAL",
    meaning="Array shape is legal: fixed bound is an int literal/integer CONSTANT, positive, ≤ 32768; T[N+] in 4..65536; N-D axes all-sized or all-empty; no chained T[N][M].",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2040,E2041,E2171,E2083,E1112,E2143,E2054. Rule-side applicability: declaration positions.
TYPE_PLACEMENT_LEGAL = Obligation(
    name="TYPE_PLACEMENT_LEGAL",
    meaning="The type is legal in this position: no fixed array as parameter/return/template argument; no boolean collection element; no iterator class as field; C-ABI types only in FOREIGN declarations; `_cxx` types not copied/stored.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E6085.
RECEIVER_NOT_ARRAY_MEMBER = Obligation(
    name="RECEIVER_NOT_ARRAY_MEMBER",
    meaning="The receiver is not an array (arrays have no assignable member).",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2036.
SET_CLASS_ELEMENTS_CLONEABLE = Obligation(
    name="SET_CLASS_ELEMENTS_CLONEABLE",
    meaning="Class-element set algebra has Cloneable elements.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E5026. Rule-side applicability: array ->equals.
ARRAY_EQUALS_EQUATABLE = Obligation(
    name="ARRAY_EQUALS_EQUATABLE",
    meaning="->equals() on arrays has Equatable elements.",
    owning_family="arrays-collections",
)

# implicit.  Backstops E2056.
SUBSCRIPT_TARGET_INDEXABLE = Obligation(
    name="SUBSCRIPT_TARGET_INDEXABLE",
    meaning="The receiver is an array or indexable collection.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E5018.
INDEX_NOT_NEGATIVE = Obligation(
    name="INDEX_NOT_NEGATIVE",
    meaning="A literal index on a sequence is not negative.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2122.
AXIS_COUNT_MATCHES = Obligation(
    name="AXIS_COUNT_MATCHES",
    meaning="An N-D subscript gives one index per axis.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2022,E2002.
ELEMENTS_UNIFORM = Obligation(
    name="ELEMENTS_UNIFORM",
    meaning="Every element shares one type (and primitive-ness).",
    owning_family="arrays-collections",
)

# implicit. Rule-side applicability: kernel only.
INTRINSIC_IN_KERNEL = Obligation(
    name="INTRINSIC_IN_KERNEL",
    meaning="_ev_get/set/takeArrAt appears only in the kernel, with an integer index.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2046. Rule-side applicability: fixed array.
FIXED_ARRAY_NOT_WHOLE_ASSIGNED = Obligation(
    name="FIXED_ARRAY_NOT_WHOLE_ASSIGNED",
    meaning="A fixed-size array is whole-assigned only with =@ into a REFERENCE T[N].",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2144.
TARGET_INDEXABLE = Obligation(
    name="TARGET_INDEXABLE",
    meaning="The target is a writable array/collection; the index is an integer.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2048,E5025 (E2049 is retired: a cell `:=` is a move).
CELL_OPERATOR_FITS = Obligation(
    name="CELL_OPERATOR_FITS",
    meaning="Cell-level =@ is not used on an owning fixed array; cell-level := on a class fixed array has Cloneable elements; object-array relocation uses :=.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2172.
FIXED_ARRAY_NOT_RESIZED = Obligation(
    name="FIXED_ARRAY_NOT_RESIZED",
    meaning="A fixed-size array does not grow or shrink.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2037. Rule-side applicability: used as key.
DICTIONARY_KEY_HASHABLE = Obligation(
    name="DICTIONARY_KEY_HASHABLE",
    meaning="A class used as a Dictionary key IMPLEMENTS Hashable + Equatable.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2044,E2045,E2123.
DIM_POSITIVE = Obligation(
    name="DIM_POSITIVE",
    meaning="The dimension is a positive literal within limits.",
    owning_family="arrays-collections",
)

# explicit.  Backstops E2042,E2043.
DIM_IS_INTEGER_CONSTANT = Obligation(
    name="DIM_IS_INTEGER_CONSTANT",
    meaning="The dimension names an integer CONSTANT.",
    owning_family="arrays-collections",
)

# implicit.
ND_ITERABLE_IS_NDARRAY = Obligation(
    name="ND_ITERABLE_IS_NDARRAY",
    meaning="The loop walks an N-D array, with one loop variable per axis.",
    owning_family="arrays-collections",
)


def has_opaque_receiver(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a call is made on an opaque receiver.
    When:    nothing: no obligation names it, though its docstring has said it was for
             MethodCallExpr.OPAQUE_CALL_LEGAL.
    Expects: indexed_node: the index entry of a MethodCallExpr.
    Returns: True when the receiver is an OpaqueReceiver or the call carries `opaque_type_arg`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(type(node.obj).__name__ == "OpaqueReceiver" or node.opaque_type_arg is not None)


def is_foreign_call(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a call is a `FOREIGN::` call.
    When:    obligations_for, through the `applies_to_node` of FOREIGN_CALL_BOUND on a
             MethodCallExpr.
    Expects: indexed_node: the index entry of a MethodCallExpr.
    Returns: True when the receiver is a VarRef named FOREIGN.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(type(node.obj).__name__ == "VarRef" and node.obj.name == "FOREIGN")


# ── family: foreign ───────────────────────────────────────────────────────────────

# explicit.  Backstops E3036. Rule-side applicability: FOREIGN_TYPE field.
FOREIGN_FIELD_IN_UNSAFE = Obligation(
    name="FOREIGN_FIELD_IN_UNSAFE",
    meaning="A FOREIGN_TYPE field is accessed only inside UNSAFE.",
    owning_family="foreign",
)

# explicit.  Backstops E2109,E2138,E3042.
FOREIGN_CALL_BOUND = Obligation(
    name="FOREIGN_CALL_BOUND",
    meaning="A FOREIGN:: call names a BIND declared in this file, with matching arity, in a module that allows foreign.",
    owning_family="foreign",
)

# explicit.  Backstops E2078,E2104,E2072,E3050.
OPAQUE_CALL_LEGAL = Obligation(
    name="OPAQUE_CALL_LEGAL",
    meaning="opaque[T]-> calls name wrap/unwrap; no other method on an opaque value; C-handle opaque only in UNSAFE.",
    owning_family="foreign",
)

# explicit.  Backstops E2102. Rule-side applicability: LOAD parameter.
LOAD_ARG_WRITABLE = Obligation(
    name="LOAD_ARG_WRITABLE",
    meaning="A LOAD argument is a writable target.",
    owning_family="foreign",
)

# explicit.  Backstops E2070,E2071,E2072.
OPAQUE_TYPE_ARG = Obligation(
    name="OPAQUE_TYPE_ARG",
    meaning="opaque[T] names a parametric handle type and is followed by ->wrap/->unwrap.",
    owning_family="foreign",
)

# explicit.  Backstops E3041.
RAW_FOREIGN_FORBIDDEN = Obligation(
    name="RAW_FOREIGN_FORBIDDEN",
    meaning="An inline FOREIGN { } block is not permitted outside the kernel.",
    owning_family="foreign",
)

# explicit.  Backstops E2054. Rule-side applicability: _cxx types.
CXX_TYPE_NOT_COPIED = Obligation(
    name="CXX_TYPE_NOT_COPIED",
    meaning="A `_cxx*` value is not copied, moved or stored.",
    owning_family="foreign",
)

# implicit.
UNSAFE_IN_METHOD = Obligation(
    name="UNSAFE_IN_METHOD",
    meaning="An UNSAFE block sits inside a method body.",
    owning_family="foreign",
)

# explicit.  Backstops E3042.
FOREIGN_ALLOWED = Obligation(
    name="FOREIGN_ALLOWED",
    meaning="FOREIGN BIND appears only in a module whose manifest allows foreign.",
    owning_family="foreign",
)

# explicit.  Backstops E2097.
FOREIGN_REDECLARATIONS_AGREE = Obligation(
    name="FOREIGN_REDECLARATIONS_AGREE",
    meaning="A FOREIGN BIND name redeclared across files keeps one signature.",
    owning_family="foreign",
)

# explicit.  Backstops E6063.
NOT_FOREIGN_TYPE_KEYWORD = Obligation(
    name="NOT_FOREIGN_TYPE_KEYWORD",
    meaning="The deprecated FOREIGN_TYPE keyword is not used.",
    owning_family="foreign",
)

# One claim per rule. This one is
# validate_foreign_bind_decls's; E2174 and the catalog comparison (E2163 and its
# family) have claims of their own below, and E2098 has no fire site (dead).
# explicit.  Backstops E2090,E2091,E2092,E2093,E2094,E2101,E2154,E2159,E2160
# (foreign_bind_diagnostics.validate_foreign_bind_decls).
BIND_SIGNATURE_CROSSES = Obligation(
    name="BIND_SIGNATURE_CROSSES",
    meaning="Parameter and return types can cross the C boundary (blittable value arrays, ByteBuffer parameter-only, owned-return shapes, SETS_ERRNO pipe, LOAD shapes, array bounds knowable).",
    owning_family="foreign",
    applies_to_node=a_modules_own_binding,
)

# explicit.  Backstops E2174 (foreign_bind_diagnostics.validate_element_facts_kernel_only).
ELEMENT_FACTS_KERNEL_ONLY = Obligation(
    name="ELEMENT_FACTS_KERNEL_ONLY",
    meaning="`ELEMENT OF T` appears in a BIND only in the kernel.",
    owning_family="foreign",
    applies_to_node=a_modules_own_binding,
)

# explicit.  Backstops E2161-E2167 (foreign_bind_diagnostics.check_against_c_catalog).
C_DECLARATION_AGREES = Obligation(
    name="C_DECLARATION_AGREES",
    meaning="The binding agrees with the C declaration its module's catalog records: arity, scalar widths and signs, pointers.",
    owning_family="foreign",
    applies_to_node=a_modules_own_binding,
)

# explicit.  Backstops E9042 (driver/sidecars: a `.evir` whose seals do not verify is
# fatal before any binding is read from it). Owed by a dependency's BIND imported for
# this module's template instances, in place of the four definition claims, which the
# dependency's own build proved (the instance-copy rule, applied to bindings).
BINDING_FROM_SEALED_DEPENDENCY = Obligation(
    name="BINDING_FROM_SEALED_DEPENDENCY",
    meaning="An imported BIND was read from a dependency's verified `.evir`, whose build judged it.",
    owning_family="foreign",
    applies_to_node=an_imported_binding,
)

# explicit.  Backstops E2096.
BIND_STRUCTS_COMPLETE = Obligation(
    name="BIND_STRUCTS_COMPLETE",
    meaning="A FOREIGN BIND STRUCT has all boundary-typed fields.",
    owning_family="foreign",
    applies_to_node=a_modules_own_binding,
)

# explicit.  Backstops E2095.
BINDS_ONE_C_INTEGER = Obligation(
    name="BINDS_ONE_C_INTEGER",
    meaning="A FOREIGN BIND CONSTANT binds one C integer.",
    owning_family="foreign",
)

# explicit.  Backstops E3037,E3050.
HANDLE_CONFINED = Obligation(
    name="HANDLE_CONFINED",
    meaning="A foreign handle type is confined (not stored outside UNSAFE contexts).",
    owning_family="foreign",
)


# Its one use is CALL_RESULT_USED below, which applies to no node kind while I.M (b.ii)
# stands.
def in_statement_position(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a call stands as a statement on its own.
    When:    for CALL_RESULT_USED, which applies to no node kind while I.M (b.ii) stands.
    Expects: indexed_node: the index entry of a MethodCallExpr.
    Returns: True when the parent is an ExprStmt.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(type(indexed_node.parent).__name__ == "ExprStmt")


def returns_from_a_pipe_method(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a RETURN sits in a pipe-returning method.
    When:    obligations_for, through the `applies_to_node` of PIPE_RETURN_WELLFORMED on a
             ReturnStmt.
    Expects: indexed_node: the index entry of a ReturnStmt.
    Returns: True when the nearest declaration's `return_is_pipe` is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(getattr(indexed_node.nearest_declaration, "return_is_pipe", False))


# ── family: returns ───────────────────────────────────────────────────────────────

# explicit.  Backstops E2029,E7021. Also carries the half of EXPRESSION_HAS_EFFECT
# that I.M (b.ii) reserves; both return when it is enforced.
# Deliberately inert: Constitution I.M (b.ii) does not require a non-void result to be
# consumed, so OBLIGATIONS_BY_KIND applies this to no node kind. It is kept for the day that
# rule is enforced.
CALL_RESULT_USED = Obligation(
    name="CALL_RESULT_USED",
    meaning="A non-void result is bound, or explicitly discarded with $?.",
    owning_family="returns",
)

# explicit.  Backstops E6064,E6078.
CALL_PIPE_CONSUMED = Obligation(
    name="CALL_PIPE_CONSUMED",
    meaning="A pipe/fallible result is consumed by IF-pipe (not used as a plain value, not multi-assigned).",
    owning_family="returns",
)

# implicit.
STATUS_OPERAND = Obligation(
    name="STATUS_OPERAND",
    meaning="The operand is a STATUS-producing expression.",
    owning_family="returns",
)

# explicit.  Backstops E6053,E6109.
PIPE_RESULT_IN_IF_PIPE = Obligation(
    name="PIPE_RESULT_IN_IF_PIPE",
    meaning="$= / $! appear only inside an IF-pipe, and $= is bound before it is used.",
    owning_family="returns",
)

# explicit.  Backstops E6061.
PIPE_SUCCESS_READ_ONCE = Obligation(
    name="PIPE_SUCCESS_READ_ONCE",
    meaning="The pipe success value is read once.",
    owning_family="returns",
)

# explicit.  Backstops E2073,E6078.
SHAPE_MATCHES_CALL = Obligation(
    name="SHAPE_MATCHES_CALL",
    meaning="It binds as many names as the call returns, from a non-pipe-XOR call.",
    owning_family="returns",
)

# explicit.  Backstops E3030,E3031.
OPERATOR_MATCHES_REFERENCE = Obligation(
    name="OPERATOR_MATCHES_REFERENCE",
    meaning="=@ iff the method returns REFERENCEs.",
    owning_family="returns",
)

# explicit.  Backstops E2053.
RETURN_SHAPE_MATCHES = Obligation(
    name="RETURN_SHAPE_MATCHES",
    meaning="The values returned match the RETURNS clause in count (none for a void method).",
    owning_family="returns",
)

# implicit.  Backstops E2017,E2175,E2176,E2182.
RETURN_VALUE_CONVERTS = Obligation(
    name="RETURN_VALUE_CONVERTS",
    meaning="The returned value converts to the RETURNS type (or is STATUS for a STATUS method).",
    owning_family="returns",
)

# explicit.  Backstops E6051,E6052,E7025.
PIPE_RETURN_WELLFORMED = Obligation(
    name="PIPE_RETURN_WELLFORMED",
    meaning="A pipe RETURN populates exactly one side fully, by a slot name.",
    owning_family="returns",
)

# explicit.  Backstops E1032 (the grammar admits no other expression statement).
# The enforced half of this claim is here;
# the reserved half — a non-void result bound or discarded with `$?` (E2029/E7021,
# Constitution I.M (b.ii)) — is CALL_RESULT_USED's, retired with it until enforced.
EXPRESSION_HAS_EFFECT = Obligation(
    name="EXPRESSION_HAS_EFFECT",
    meaning="The statement does something: a call, or an increment or decrement.",
    owning_family="returns",
)

# explicit.  Backstops E1119,E2081,E2082.
RETURNS_ON_EVERY_PATH = Obligation(
    name="RETURNS_ON_EVERY_PATH",
    meaning="A non-void method returns on every path; named slots are populated on every success path.",
    owning_family="returns",
)

# explicit.  Backstops E6050,E6079 (pipe_return_diagnostics._check_signature).
RETURN_SLOTS_ORDERED = Obligation(
    name="RETURN_SLOTS_ORDERED",
    meaning="STATUS is a pipe's final slot and never a comma member.",
    owning_family="returns",
)

# explicit.  Backstops E6049 (reference_checker._check_lifetime_elision_sig).
LIFETIME_ELISION_CLEAR = Obligation(
    name="LIFETIME_ELISION_CLEAR",
    meaning="A REFERENCE return elides to one source: at most one REFERENCE parameter.",
    owning_family="returns",
)

# explicit.  Backstops E3029 (multi_return_diagnostics._validate_multi_return_homogeneity).
RETURN_REFERENCE_AGREES = Obligation(
    name="RETURN_REFERENCE_AGREES",
    meaning="The class-typed positions of a RETURNS list agree on REFERENCE-ness.",
    owning_family="returns",
)

# explicit.  Backstops E2170 (oop_diagnostics._check_operator_operand_reference).
OPERATOR_OPERAND_BY_REFERENCE = Obligation(
    name="OPERATOR_OPERAND_BY_REFERENCE",
    meaning="A handle class's operator method takes an owning operand as REFERENCE.",
    owning_family="returns",
)

# explicit.  Backstops E4018.
STATUS_CHECKED = Obligation(
    name="STATUS_CHECKED",
    meaning="Every STATUS assigned in the body is checked.",
    owning_family="returns",
)


def has_literal_initializer(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a declaration's initializer is a literal.
    When:    obligations_for, through the `applies_to_node` of INIT_LITERAL_FORM on a VarDecl.
    Expects: indexed_node: the index entry of a VarDecl.
    Returns: True when the initializer is an IntLit, FloatLit, StringLit, CharLit, BinaryLit,
             BoolLit or ComplexLit.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool(type(node.init).__name__ in _LITERAL_KINDS)


_LITERAL_KINDS = frozenset(
    {"IntLit", "FloatLit", "StringLit", "CharLit", "BinaryLit", "BoolLit", "ComplexLit"}
)


def is_unsafe_qualified(indexed_node: IndexedNode) -> bool:
    """Does:    tells whether a type is written with the UNSAFE adjective.
    When:    obligations_for, through the `applies_to_node` of UNSAFE_ADJECTIVE_KNOWN on a TypeRef.
    Expects: indexed_node: the index entry of a TypeRef.
    Returns: True when `runtime_adjectives` holds UNSAFE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    node = indexed_node.node
    return bool("UNSAFE" in (node.runtime_adjectives or ()))


# ── family: primitives ────────────────────────────────────────────────────────────

# explicit.  Backstops E2173.
NOT_BACKING_CLASS = Obligation(
    name="NOT_BACKING_CLASS",
    meaning="The name is not a primitive's backing class.",
    owning_family="primitives",
)

# explicit.  Backstops E2142.
UNSAFE_ADJECTIVE_KNOWN = Obligation(
    name="UNSAFE_ADJECTIVE_KNOWN",
    meaning="An UNSAFE adjective names a known unsafe primitive.",
    owning_family="primitives",
)

# explicit.  Backstops E1027,E2147,E8006.
LITERAL_FITS_SLOT = Obligation(
    name="LITERAL_FITS_SLOT",
    meaning="The literal's value fits the type it adopts (integer range, octet 0x00..0xFF, finite float magnitude).",
    owning_family="primitives",
)

# explicit.  Backstops E2136. Rule-side applicability: octet slot.
OCTET_WRITTEN_IN_HEX = Obligation(
    name="OCTET_WRITTEN_IN_HEX",
    meaning="A non-zero literal in an octet slot is written in hex or binary.",
    owning_family="primitives",
)

# explicit.  Backstops E2120.
COMPLEX_PARENTHESIZED = Obligation(
    name="COMPLEX_PARENTHESIZED",
    meaning="A two-part complex literal is parenthesized.",
    owning_family="primitives",
)

# explicit.  Backstops E2151.
CHAR_FITS_WIDTH = Obligation(
    name="CHAR_FITS_WIDTH",
    meaning="The code point fits the declared char width.",
    owning_family="primitives",
)

# explicit.  Backstops E8016. Rule-side applicability: char slot.
SINGLE_CHAR_NOT_FOR_CHAR = Obligation(
    name="SINGLE_CHAR_NOT_FOR_CHAR",
    meaning="A one-character string is not used where a char is expected.",
    owning_family="primitives",
)

# explicit.  Backstops E2130,E2131,E2137.
SHIFT_COUNT_LEGAL = Obligation(
    name="SHIFT_COUNT_LEGAL",
    meaning="A shift count is in range for the operand width; an octet's count is uint8; a bare literal is not shifted at int32 width by surprise.",
    owning_family="primitives",
)

# explicit.  Backstops E2144.
INDEX_IS_INTEGER = Obligation(
    name="INDEX_IS_INTEGER",
    meaning="Every index is an integer (not an octet, char, boolean, float or number).",
    owning_family="primitives",
)

# explicit.  Backstops E8016,E2136,E2145,E2183.
INIT_LITERAL_FORM = Obligation(
    name="INIT_LITERAL_FORM",
    meaning="Literal initializers fit their declared primitive (char vs string, binary vs number, octet literal).",
    owning_family="primitives",
)

# implicit. Rule-side applicability: kernel only.
SIGNATURE_ONLY_IN_KERNEL = Obligation(
    name="SIGNATURE_ONLY_IN_KERNEL",
    meaning="A signature-only PRIMITIVE appears only in the kernel.",
    owning_family="primitives",
)

# explicit.  Backstops E2032,E2033.
INCREMENT_TARGET_LEGAL = Obligation(
    name="INCREMENT_TARGET_LEGAL",
    meaning="++/-- apply to a numeric primitive lvalue.",
    owning_family="primitives",
)


# ── family: module ────────────────────────────────────────────────────────────────

# explicit.  Backstops E4090,E4095. Rule-side applicability: kernel-namespace names.
NOT_RETIRED_NAME = Obligation(
    name="NOT_RETIRED_NAME",
    meaning="The name is not a retired kernel name (DeliveryMode, Thread …).",
    owning_family="module",
)

# explicit.  Backstops E6059,E2173. Rule-side applicability: non-kernel module.
TYPE_NOT_KERNEL_INTERNAL = Obligation(
    name="TYPE_NOT_KERNEL_INTERNAL",
    meaning="A `_cxx*` type is named only by the kernel; a backing class is never named.",
    owning_family="module",
)

# explicit.  Backstops E4090.
TYPE_NOT_RETIRED = Obligation(
    name="TYPE_NOT_RETIRED",
    meaning="The type is not a retired kernel class (Thread …).",
    owning_family="module",
)

# explicit.  Backstops E4090,E4095.
NOT_RETIRED_METHOD = Obligation(
    name="NOT_RETIRED_METHOD",
    meaning="The method is not a retired kernel method.",
    owning_family="module",
)

# explicit.  Backstops E9025, E9049 (module_structure_diagnostics.check_source_file_structure).
# The parser's file-kind half is FILE_LAYOUT_LEGAL.
FILE_DECLARES_A_TYPE = Obligation(
    name="FILE_DECLARES_A_TYPE",
    meaning="Every file declares a MODULE line and at least one type.",
    owning_family="module",
)

# explicit.  Backstops E9003, E9004, E9007, E9008, E9031 (the parser, fatal).
FILE_LAYOUT_LEGAL = Obligation(
    name="FILE_LAYOUT_LEGAL",
    meaning="Each declaration sits in the file its kind belongs in.",
    owning_family="module",
)

# explicit.  Backstops E9050.
MODULE_NAME_MATCHES = Obligation(
    name="MODULE_NAME_MATCHES",
    meaning="MODULE matches the manifest name.",
    owning_family="module",
)

# explicit.  Backstops E9010 (module_structure_diagnostics.check_module_source_set).
# Its kernel-shadow half is NO_KERNEL_SHADOW.
TYPE_NAMES_UNIQUE = Obligation(
    name="TYPE_NAMES_UNIQUE",
    meaning="No type name is declared twice in the module.",
    owning_family="module",
)

# explicit.  Backstops E9040 (cross_module_diagnostics._validate_namespaces).
NO_KERNEL_SHADOW = Obligation(
    name="NO_KERNEL_SHADOW",
    meaning="No module type shadows a kernel name.",
    owning_family="module",
)

# explicit.  Backstops E2108 (module_structure_diagnostics._resolve_aliases_per_file).
ALIASES_UNAMBIGUOUS = Obligation(
    name="ALIASES_UNAMBIGUOUS",
    meaning="No ALIAS short name collides with a local type or another alias.",
    owning_family="module",
)

# explicit.  Backstops E2107 (cross_module_diagnostics._validate_namespaces).
ALIAS_TARGETS_EXIST = Obligation(
    name="ALIAS_TARGETS_EXIST",
    meaning="Every ALIAS names a qualified type or function that exists.",
    owning_family="module",
)

# explicit.  Backstops E9032, E9033 (driver/manifests.load_entrypoint_manifest). The
# manifest is the only authority: E9015 / E9016 / E9046, which counted
# `start` methods, are retired. The entry class's shape is ENTRY_CLASS_SHAPE.
ENTRY_POINT_VALID = Obligation(
    name="ENTRY_POINT_VALID",
    meaning="An executable's manifest names its entry class; a library's names none.",
    owning_family="module",
)

# explicit.  Backstops E9036, E9037, E9069 (entry_point_diagnostics._validate_entry_class).
ENTRY_CLASS_SHAPE = Obligation(
    name="ENTRY_CLASS_SHAPE",
    meaning="The entry class exists, IMPLEMENTS TaskStarter and declares no INIT.",
    owning_family="module",
)

# explicit.  Backstops E9070,E9071. Rule-side applicability: entrypoint with options.
ENTRY_OPTIONS_AGREE = Obligation(
    name="ENTRY_OPTIONS_AGREE",
    meaning="Entry-point options and the options class agree; option fields are blittable or String.",
    owning_family="module",
)

# explicit.  Backstops E9026.
DEPENDENCIES_DECLARED_AND_USED = Obligation(
    name="DEPENDENCIES_DECLARED_AND_USED",
    meaning="Every module a type is used from is declared in dependencies.json (an unused declared one is a warning, owed by no claim).",
    owning_family="module",
)

# explicit.  Backstops E2107,E2108.
ALIAS_RESOLVES = Obligation(
    name="ALIAS_RESOLVES",
    meaning="The ALIAS names an existing qualified type or function and collides with nothing local.",
    owning_family="module",
)


# ── family: generics-groups ───────────────────────────────────────────────────────

# explicit.  Backstops E6092,E2070.
TYPE_ARGS_COMPLETE = Obligation(
    name="TYPE_ARGS_COMPLETE",
    meaning="A parametric type is written with its type arguments, the right number of them.",
    owning_family="generics-groups",
)

# explicit.  Backstops E2114, and E2146 for a class's own type variable forwarded
# into a field or IMPLEMENTS edge.
TYPE_ARGS_SATISFY_QUALIFIER = Obligation(
    name="TYPE_ARGS_SATISFY_QUALIFIER",
    meaning="Every type argument satisfies the template's TEMPLATE: GIVEN qualifier.",
    owning_family="generics-groups",
)

# explicit.  Backstops E2155.
TEMPLATE_NOT_EXPANSIVE = Obligation(
    name="TEMPLATE_NOT_EXPANSIVE",
    meaning="A template does not name itself with a constructed argument.",
    owning_family="generics-groups",
)

# explicit.  Backstops E2129,E2133,E2114.
CALL_TYPE_ARGS = Obligation(
    name="CALL_TYPE_ARGS",
    meaning="Explicit type arguments: given only to generic methods, right count, satisfying the qualifier.",
    owning_family="generics-groups",
)

# explicit.  Backstops E1096,E1097,E1104,E1105,E4031.
PREDICATE_WELLFORMED = Obligation(
    name="PREDICATE_WELLFORMED",
    meaning="WHEN T IS/IMPLEMENTS names a parameterised class, a real INTERFACE or local GROUP, matching the type's kind.",
    owning_family="generics-groups",
)

# explicit.  Backstops E6082.
GROUPS_ACYCLIC = Obligation(
    name="GROUPS_ACYCLIC",
    meaning="No GROUP contains itself.",
    owning_family="generics-groups",
)

# explicit.  Backstops E2110,E2111.
TEMPLATE_QUALIFIED = Obligation(
    name="TEMPLATE_QUALIFIED",
    meaning="A templated class carries its TEMPLATE: GIVEN qualifier, with matching parameters.",
    owning_family="generics-groups",
)

# explicit.  Backstops E6080,E6081,E6083.
GROUP_MEMBERS_CLASSIFIABLE = Obligation(
    name="GROUP_MEMBERS_CLASSIFIABLE",
    meaning="Every GROUP member names a known classifiable type; a GROUP is never used as a value type.",
    owning_family="generics-groups",
)

# explicit.  Backstops E2114 (a qualifier refusal SUBSTITUTE records; run 2 reports
# it). Owed by a qualifier part on an instance, in place of the definition claims.
QUALIFIER_ADMITS_INSTANCE = Obligation(
    name="QUALIFIER_ADMITS_INSTANCE",
    meaning="Inside a template instance, the instance's type arguments satisfy this qualifier.",
    owning_family="generics-groups",
    applies_to_node=on_an_instance,
)

# explicit.  Backstops E2111.
PARAMS_MATCH_CLASS = Obligation(
    name="PARAMS_MATCH_CLASS",
    meaning="The qualifier lists exactly the class's type parameters.",
    owning_family="generics-groups",
    applies_to_node=on_a_generic_declaration,
)

# explicit.  Backstops E2111,E2112,E2113.
CONSTRAINT_RESOLVES = Obligation(
    name="CONSTRAINT_RESOLVES",
    meaning="The constraint names a GROUP, PRIMITIVE, interface or class; EXCEPT follows only GROUP or PRIMITIVE and names members.",
    owning_family="generics-groups",
    applies_to_node=on_a_generic_declaration,
)

# explicit.  Backstops E2111,E2158,E3037.
ATOM_RESOLVES = Obligation(
    name="ATOM_RESOLVES",
    meaning="The atom names a known group/interface/class/primitive; FOREIGN_TYPE atom is kernel-only.",
    owning_family="generics-groups",
    applies_to_node=on_a_generic_declaration,
)

# derived.
CONJUNCTS_PROVEN = Obligation(
    name="CONJUNCTS_PROVEN",
    meaning="Derived: every conjunct's atom is proven.",
    owning_family="generics-groups",
    applies_to_node=on_a_generic_declaration,
)


# DEAD-CANDIDATE 2026-12-03 — no caller: its one use was ATOMIC_ARG_LOCK_FREE, retired
# below with parametric Atomic[T]. Remove after a clean full run:
# def names_atomic(indexed_node: IndexedNode) -> bool:
#     """Does:    tells whether a type names Atomic or _cxxatomic.
#     When:    no caller: OBLIGATIONS_BY_KIND applies ATOMIC_ARG_LOCK_FREE to no node kind.
#     Expects: indexed_node: the index entry of a TypeRef.
#     Returns: True for those two names.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     node = indexed_node.node
#     return bool(node.name in ("Atomic", "_cxxatomic"))


# ── family: concurrency ───────────────────────────────────────────────────────────

# explicit.  Backstops E4100. Rule-side applicability: inside CONCURRENT.
CONCURRENT_NO_OUTER_BORROW = Obligation(
    name="CONCURRENT_NO_OUTER_BORROW",
    meaning="Inside a CONCURRENT/PARALLEL body the name is a body local, never a borrowed outer variable.",
    owning_family="concurrency",
)

# explicit.  Backstops E4116. Rule-side applicability: inside a PARALLEL body. A task
# registers with its innermost CONCURRENT (I.L.ii(b)); a name of a block inside that scope
# which encloses the task ends at its brace while the task still runs (design §4.2, §7).
CAPTURE_OUTLIVES_TASK = Obligation(
    name="CAPTURE_OUTLIVES_TASK",
    meaning="A name a task uses lives until the task joins.",
    owning_family="concurrency",
)

# DEAD-CANDIDATE 2026-12-03 — parametric Atomic[T] / _cxxatomic[T] is retired and
# OBLIGATIONS_BY_KIND lists this for no node kind. Remove after a clean full run:
# # explicit.  Backstops E2050,E2059.
# ATOMIC_ARG_LOCK_FREE = Obligation(
#     name="ATOMIC_ARG_LOCK_FREE",
#     meaning="Atomic[T] / _cxxatomic[T] has a lock-free primitive T.",
#     owning_family="concurrency",
# )

# explicit.  Backstops E4110. Rule-side applicability: a Mutex receiver, or a SELF
# field its class guards (mutex_data_access_diagnostics._guarded_fields) read in a
# METHOD. concurrency_proofs discharges every other field read; the mutex data-access
# pass discharges a guarded field's read inside SYNCHRONIZED.
MUTEX_DATA_IN_SYNCHRONIZED = Obligation(
    name="MUTEX_DATA_IN_SYNCHRONIZED",
    meaning="Data a lock guards (Mutex[T].data, or a field its class touches under "
    "SYNCHRONIZED) is read only inside SYNCHRONIZED.",
    owning_family="concurrency",
)

# explicit.  Backstops E4102. Rule-side applicability: inside CONCURRENT.
# Dormant: VOLATILE is reserved for future use (Constitution I.J (c.i)) and the parser
# rejects it on a field, so no node kind carries this. It pairs with the dormant E4102 check
# in concurrent_scope_diagnostics.
CONCURRENT_NO_VOLATILE_READ = Obligation(
    name="CONCURRENT_NO_VOLATILE_READ",
    meaning="A CONCURRENT body does not read enclosing VOLATILE fields.",
    owning_family="concurrency",
)

# explicit.  Backstops E4101. Rule-side applicability: inside CONCURRENT.
CONCURRENT_NO_INSTANCE_CALL = Obligation(
    name="CONCURRENT_NO_INSTANCE_CALL",
    meaning="A CONCURRENT body does not call an instance method on SELF.",
    owning_family="concurrency",
)

# explicit.  Backstops E2058. Rule-side applicability: _cxxcondvar receiver.
CXXCONDVAR_WAIT_MUTEX = Obligation(
    name="CXXCONDVAR_WAIT_MUTEX",
    meaning="_cxxcondvar.wait/waitFor gets a _cxxmutex.",
    owning_family="concurrency",
)

# explicit.  Backstops E4100,E4101.
BODY_CONFINED = Obligation(
    name="BODY_CONFINED",
    meaning="The body borrows no outer variable and calls no instance method; advisory DETACHED / cancellation.",
    owning_family="concurrency",
)

# explicit.  Backstops E4105.
INSIDE_CONCURRENT = Obligation(
    name="INSIDE_CONCURRENT",
    meaning="PARALLEL is inside CONCURRENT.",
    owning_family="concurrency",
)

# explicit.  Backstops E4111 (mutex_data_access_diagnostics.diagnose_synchronized_subjects).
SUBJECT_IS_MUTEX = Obligation(
    name="SUBJECT_IS_MUTEX",
    meaning="The SYNCHRONIZED subject is a lock: the kernel Lock or a Mutex[T].",
    owning_family="concurrency",
)


# ── family: style ─────────────────────────────────────────────────────────────────

# implicit.
SNAPSHOT_IN_METHOD = Obligation(
    name="SNAPSHOT_IN_METHOD",
    meaning="SNAPSHOT sits inside a method body.",
    owning_family="style",
)

# implicit.
STACKTRACE_IN_METHOD = Obligation(
    name="STACKTRACE_IN_METHOD",
    meaning="STACKTRACE sits inside a method body.",
    owning_family="style",
)


# Every node kind and the obligations it owes, in report order. Per-node applicability is
# applied with dataclasses.replace(…, applies_to_node=…), as obligations.py already does.


# ── family: serde ─────────────────────────────────────────────────────────────────

# explicit.  Backstops E6100,E6101,E6102,E6103,E6104,E6105,E6106,E6107.
SERIALIZABLE_SHAPE = Obligation(
    name="SERIALIZABLE_SHAPE",
    meaning="A serializable class's fields are serializable (no opaque, interface, REFERENCE; Dictionary keys text-representable; Array codec); reconstructed classes declare RESTORE; DERIVED fields have a RESTORE.",
    owning_family="serde",
)


# ── family: types-expressions ─────────────────────────────────────────────────────

# explicit.  Backstops E2051.
NAME_RESOLVED = Obligation(
    name="NAME_RESOLVED",
    meaning="The name binds to a local, parameter, field, constant or type in scope.",
    owning_family="types-expressions",
)

# implicit.
NAME_TYPED = Obligation(
    name="NAME_TYPED",
    meaning="The reference has a resolved type, never the unknown type.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2103,E9026,E2157,E2156.
TYPE_RESOLVED = Obligation(
    name="TYPE_RESOLVED",
    meaning="The written type names exactly one type in scope (local, dependency, kernel, alias).",
    owning_family="types-expressions",
)

# implicit.
LITERAL_TYPED = Obligation(
    name="LITERAL_TYPED",
    meaning="The literal has a resolved type: its own, or the slot type it adopts.",
    owning_family="types-expressions",
)

# explicit.  Backstops E5006,E2169.
EMPTY_SLOT_IS_HANDLE = Obligation(
    name="EMPTY_SLOT_IS_HANDLE",
    meaning="EMPTY is given only to an object-handle slot, never to a REFERENCE, primitive, String or ByteBuffer.",
    owning_family="types-expressions",
)

# implicit.
FIELD_TYPED = Obligation(
    name="FIELD_TYPED",
    meaning="The access has a resolved type.",
    owning_family="types-expressions",
)

# implicit.
SELF_TYPED = Obligation(
    name="SELF_TYPED",
    meaning="SELF has the enclosing class type.",
    owning_family="types-expressions",
)

# implicit.
OPERANDS_TYPED = Obligation(
    name="OPERANDS_TYPED",
    meaning="Both operands have resolved types.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2019,E2031,E2034,E2084,E2118,E2134,E2150,E2152,E2060,E2061,E2121,E2153,E2135.
BINARY_OPERATOR_DEFINED = Obligation(
    name="BINARY_OPERATOR_DEFINED",
    meaning="The operator is defined for the operand types: numeric for arithmetic/^, integer for bitwise/shift/wrap, Set for set algebra, ordering not on complex/boolean, no boolean/char arithmetic, value-class arith ops, class OPERATOR declared.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2025,E2035,E2125,E2132,E2119.
OPERANDS_COMPATIBLE = Obligation(
    name="OPERANDS_COMPATIBLE",
    meaning="The operands combine under the conversion table (comparison types compatible; set element types equal; decimal partners legal; N-D shapes equal).",
    owning_family="types-expressions",
)

# explicit.  Backstops E2069,E2168,E8013.
EQUALITY_DEFINED = Obligation(
    name="EQUALITY_DEFINED",
    meaning="==/!= is defined for the operands: not on classes (V1), arrays, or String references.",
    owning_family="types-expressions",
)

# implicit.
RESULT_TYPED = Obligation(
    name="RESULT_TYPED",
    meaning="The expression has a resolved result type, never the unknown type.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2085,E2149,E2152,E2150,E2153.
UNARY_OPERATOR_DEFINED = Obligation(
    name="UNARY_OPERATOR_DEFINED",
    meaning="The operator is defined for the operand: `!` factorial on integers, NOT on booleans, no +/- on boolean or char, `#` on integer/char/binary.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2021,E2007,E2145,E2139,E5015,E10096.
CALL_ARGUMENTS_CONVERT = Obligation(
    name="CALL_ARGUMENTS_CONVERT",
    meaning="Each argument converts to its parameter's type (kind match, narrowing, octet/number crossings, generic arg type, append element).",
    owning_family="types-expressions",
)

# explicit.  Backstops E8005,E8011,E8017,E8020,E8022,E8023.
FORMAT_CALL_WELLFORMED = Obligation(
    name="FORMAT_CALL_WELLFORMED",
    meaning="format(): placeholders $1..$9 match arguments, spec letters fit argument types, ≤9 args, Formattable args.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2062. Rule-side applicability: print builtins.
PRINT_ARITY = Obligation(
    name="PRINT_ARITY",
    meaning="A print builtin gets its expected argument count.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2057.
CREATE_INIT_RESOLVED = Obligation(
    name="CREATE_INIT_RESOLVED",
    meaning="The arguments pick exactly one INIT.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2074.
CREATE_ARGS_CONVERT = Obligation(
    name="CREATE_ARGS_CONVERT",
    meaning="Each argument converts to the INIT parameter (no narrowing).",
    owning_family="types-expressions",
)

# explicit.  Backstops E6079.
CREATE_TYPED = Obligation(
    name="CREATE_TYPED",
    meaning="The CREATE has a resolved type (the shortcut infers a concrete type).",
    owning_family="types-expressions",
)

# implicit.
SUBSCRIPT_TYPED = Obligation(
    name="SUBSCRIPT_TYPED",
    meaning="The element read has a resolved type.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2086,E2106.
CONVERSION_EXISTS = Obligation(
    name="CONVERSION_EXISTS",
    meaning="A conversion operator exists for the source/target pair.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2087,E2105.
CONVERSION_FORM_MATCHES = Obligation(
    name="CONVERSION_FORM_MATCHES",
    meaning="INTO is used for lossless, AS for lossy conversions.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2141.
IDENTITY_SUBJECT_LEGAL = Obligation(
    name="IDENTITY_SUBJECT_LEGAL",
    meaning="The IDENTITY subject is a value or a type.",
    owning_family="types-expressions",
)

# explicit.  Backstops E6041,E6042,E6043,E6044,E6045,E6068.
IS_VALID_ON_HANDLE = Obligation(
    name="IS_VALID_ON_HANDLE",
    meaning="IS VALID applies only to an object handle (not REFERENCE, primitive, STATUS, enum, STRUCT, String).",
    owning_family="types-expressions",
)

# implicit.
LAYOUT_SUBJECT_RESOLVED = Obligation(
    name="LAYOUT_SUBJECT_RESOLVED",
    meaning="The subject names a type with a layout.",
    owning_family="types-expressions",
)

# explicit.  Backstops E7033.
LAMBDA_PARAMS_PLAIN = Obligation(
    name="LAMBDA_PARAMS_PLAIN",
    meaning="LAMBDA parameters are plain (no modes).",
    owning_family="types-expressions",
)

# explicit.  Backstops E7032,E7027,E7028,E7030.
LAMBDA_RESULT_ACCEPTED = Obligation(
    name="LAMBDA_RESULT_ACCEPTED",
    meaning="The lambda produces a type the receiver accepts.",
    owning_family="types-expressions",
)

# explicit.  Backstops E3011,E3012,E7015,E1020.
NAME_FRESH = Obligation(
    name="NAME_FRESH",
    meaning="The name is new in this scope chain: shadows no local, parameter or field; not reserved (leading _).",
    owning_family="types-expressions",
)

# explicit.  Backstops E2126. Rule-side applicability: interface → concrete.
RECOVERY_NOT_PROVABLY_WRONG = Obligation(
    name="RECOVERY_NOT_PROVABLY_WRONG",
    meaning="A concrete-type recovery is not one flow proves wrong.",
    owning_family="types-expressions",
)

# explicit.  Backstops E8024.
FORMAT_ARGUMENT_CONFINED = Obligation(
    name="FORMAT_ARGUMENT_CONFINED",
    meaning="A FormatArgument local does not outlive its format call.",
    owning_family="types-expressions",
)

# explicit.  Backstops E8014.
STRING_NOT_MUTATED = Obligation(
    name="STRING_NOT_MUTATED",
    meaning="A String is not modified in place.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2002,E2007,E2176.
VALUE_CONVERTS = Obligation(
    name="VALUE_CONVERTS",
    meaning="The value converts to the target's type under the conversion table.",
    owning_family="types-expressions",
)

# explicit.  Backstops E3011,E3012.
NAMES_FRESH = Obligation(
    name="NAMES_FRESH",
    meaning="Each new name shadows no field or local.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2088,E2089.
CONVERSIONS_COHERENT = Obligation(
    name="CONVERSIONS_COHERENT",
    meaning="Each conversion pair is declared once, by an owner of source or target.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2040,E2054,E2143,E7031,E2128.
PARAM_TYPE_LEGAL = Obligation(
    name="PARAM_TYPE_LEGAL",
    meaning="The type resolves and is legal for a parameter (no fixed array, no `_cxx` copy, C-ABI only on FOREIGN).",
    owning_family="types-expressions",
)

# explicit.  Backstops E7011,E1020.
PARAM_NAME_FRESH = Obligation(
    name="PARAM_NAME_FRESH",
    meaning="The name shadows no field and is not reserved.",
    owning_family="types-expressions",
)

# explicit.  Backstops E2088,E2089.
CONVERSION_DECLARABLE = Obligation(
    name="CONVERSION_DECLARABLE",
    meaning="The conversion is declared once, by an owner of source or target.",
    owning_family="types-expressions",
)


# Every node kind that declares its obligations, by AST class name. A kind
# absent from this table owes `UNDECLARED_KIND` instead. The order within each
# tuple is the order a report lists outstanding obligations in.
OBLIGATIONS_BY_KIND: dict[str, tuple[Obligation, ...]] = {
    "VarRef": (
        NAME_RESOLVED,
        replace(NAME_TYPED, applies_to_node=names_a_value),
        NAME_IS_VALUE,
        NAME_NOT_MOVED,
        VIEW_SOURCE_LIVE,
        REFERENCE_BOUND_BEFORE_READ,
        NOT_BACKING_CLASS,
        NOT_RETIRED_NAME,
        replace(CONCURRENT_NO_OUTER_BORROW, applies_to_node=inside_concurrent_body),
        replace(CAPTURE_OUTLIVES_TASK, applies_to_node=inside_task_body),
    ),
    "TypeRef": (
        TYPE_RESOLVED,
        TYPE_NOT_HIDDEN,
        TYPE_SHAPE_LEGAL,
        TYPE_PLACEMENT_LEGAL,
        replace(UNSAFE_ADJECTIVE_KNOWN, applies_to_node=is_unsafe_qualified),
        TYPE_NOT_KERNEL_INTERNAL,
        TYPE_NOT_RETIRED,
        TYPE_ARGS_COMPLETE,
        TYPE_ARGS_SATISFY_QUALIFIER,
        TEMPLATE_NOT_EXPANSIVE,
    ),
    "MethodCallExpr": (
        CALL_CALLEE_RESOLVED,
        CALL_ARITY_MATCHES,
        CALL_ARGUMENTS_TYPED,
        CALL_RESULT_TYPED,
        CALL_ARGUMENTS_CONVERT,
        replace(FORMAT_CALL_WELLFORMED, applies_to_node=is_format_call),
        PRINT_ARITY,
        CALL_VISIBLE,
        CALL_RECEIVER_IS_VALUE,
        CALL_ARROW_FORM,
        CALL_ARGUMENT_MODES,
        RECEIVER_NOT_READ_ONLY,
        RECEIVER_NOT_BORROWED,
        RECEIVER_NOT_LOCKED,
        SELF_MODIFY_IN_MODIFY,
        CALL_RECEIVER_NOT_EMPTY,
        SUBSCRIPT_NOT_REMOVAL,
        ARRAY_EQUALS_EQUATABLE,
        replace(FOREIGN_CALL_BOUND, applies_to_node=is_foreign_call),
        OPAQUE_CALL_LEGAL,
        LOAD_ARG_WRITABLE,
        CALL_PIPE_CONSUMED,
        NOT_RETIRED_METHOD,
        CALL_TYPE_ARGS,
        replace(CONCURRENT_NO_INSTANCE_CALL, applies_to_node=inside_concurrent_body),
        CXXCONDVAR_WAIT_MUTEX,
    ),
    "IntLit": (LITERAL_TYPED, LITERAL_FITS_SLOT, OCTET_WRITTEN_IN_HEX),
    "VarDecl": (
        ASSIGNMENT_TARGET_RESOLVED,
        ASSIGNMENT_TARGET_TYPED,
        ASSIGNMENT_VALUE_TYPED,
        ASSIGNMENT_TYPES_COMPATIBLE,
        NAME_FRESH,
        RECOVERY_NOT_PROVABLY_WRONG,
        replace(FORMAT_ARGUMENT_CONFINED, applies_to_node=declares_format_argument),
        replace(DECLARED_BINDING_FORM, applies_to_node=has_initializer),
        replace(VALUE_FORM_FITS, applies_to_node=has_initializer),
        replace(MOVE_NOT_FROM_REFERENCE, applies_to_node=has_initializer),
        replace(MOVE_NOT_FROM_REFERENCE_FIELD, applies_to_node=has_initializer),
        replace(REBIND_SOURCE_NOT_A_VALUE, applies_to_node=binds_by_reference),
        replace(REBIND_SOURCE_NOT_A_REFERENCE, applies_to_node=binds_by_reference),
        replace(REBIND_SOURCE_OUTLIVES, applies_to_node=binds_by_reference),
        LOCAL_HANDLE_MODE_STABLE,
        FIXED_ARRAY_NOT_WHOLE_ASSIGNED,
        CXX_TYPE_NOT_COPIED,
        replace(INIT_LITERAL_FORM, applies_to_node=has_literal_initializer),
    ),
    "FieldAccess": (
        FIELD_TYPED,
        FIELD_RESOLVED,
        FIELD_VISIBLE,
        NAMESPACE_SEPARATOR,
        RECEIVER_NOT_EMPTY,
        FIELD_NOT_MOVED_OUT,
        UNION_ARM_READ_PROVEN,
        RECEIVER_NOT_ARRAY_MEMBER,
        FOREIGN_FIELD_IN_UNSAFE,
        MUTEX_DATA_IN_SYNCHRONIZED,
        replace(CAPTURE_OUTLIVES_TASK, applies_to_node=inside_task_body),
    ),
    "SelfRef": (SELF_TYPED, SELF_IN_INSTANCE_CONTEXT),
    "BinaryExpr": (
        OPERANDS_TYPED,
        BINARY_OPERATOR_DEFINED,
        OPERANDS_COMPATIBLE,
        EQUALITY_DEFINED,
        RESULT_TYPED,
        SET_CLASS_ELEMENTS_CLONEABLE,
        SHIFT_COUNT_LEGAL,
    ),
    "StringLit": (LITERAL_TYPED, SINGLE_CHAR_NOT_FOR_CHAR),
    "Param": (PARAM_TYPE_LEGAL, PARAM_NAME_FRESH, PARAM_MODE_LEGAL),
    "CreateExpr": (
        CREATE_INIT_RESOLVED,
        CREATE_ARGS_CONVERT,
        CREATE_TYPED,
        CREATE_TARGET_RESOLVED,
        VALUE_CLASS_NOT_BEHIND_INTERFACE,
    ),
    "AssignStmt": _ASSIGNMENT_STATEMENT_OBLIGATIONS
    + (TARGET_FIELD_EXISTS,)
    + (
        REFERENCE_TARGET_REBOUND,
        VALUE_FORM_FITS,
        MOVE_NOT_FROM_REFERENCE,
        MOVE_NOT_FROM_REFERENCE_FIELD,
        TARGET_NOT_LOCKED,
        TARGET_NOT_BORROWED_SOURCE,
        replace(REBIND_SOURCE_NOT_A_VALUE, applies_to_node=binds_by_reference),
        replace(REBIND_SOURCE_NOT_A_REFERENCE, applies_to_node=binds_by_reference),
        replace(REBIND_SOURCE_OUTLIVES, applies_to_node=binds_by_reference),
    )
    + (FIXED_ARRAY_NOT_WHOLE_ASSIGNED,)
    + (CXX_TYPE_NOT_COPIED,),
    "IndexExpr": (
        SUBSCRIPT_TYPED,
        SUBSCRIPT_TARGET_INDEXABLE,
        INDEX_NOT_NEGATIVE,
        INDEX_IS_INTEGER,
    ),
    "BoolLit": (LITERAL_TYPED,),
    "SelfAssignStmt": (
        VALUE_CONVERTS,
        FIELD_EXISTS_AND_VISIBLE,
        MODIFY_CONTEXT,
        UNION_ARM_NOT_LIVE,
        REFERENCE_TARGET_REBOUND,
        VALUE_FORM_FITS,
        MOVE_NOT_FROM_REFERENCE,
        MOVE_NOT_FROM_REFERENCE_FIELD,
        SMR_REFERENT_NOT_SELF,
        FIXED_ARRAY_NOT_WHOLE_ASSIGNED,
        HANDLE_FIELD_RELEASED,
    ),
    "StatusLit": (LITERAL_TYPED,),
    # E8014 guards an element write (`s[i] = x`); a plain assignment rebinds a
    # String and never modifies one, so the claim is the element write's (the
    # draft placed it on AssignStmt).
    "IndexedAssignStmt": (
        VALUE_CONVERTS,
        STRING_NOT_MUTATED,
        TARGET_INDEXABLE,
        CELL_OPERATOR_FITS,
        FIXED_ARRAY_NOT_RESIZED,
    ),
    "PipeResultExpr": (RESULT_TYPED, PIPE_RESULT_IN_IF_PIPE, PIPE_SUCCESS_READ_ONCE),
    "BinaryLit": (LITERAL_TYPED, LITERAL_FITS_SLOT),
    "UnaryExpr": (UNARY_OPERATOR_DEFINED, RESULT_TYPED, INCREMENT_TARGET_LEGAL),
    "LayoutOfExpr": (LAYOUT_SUBJECT_RESOLVED,),
    "ConvertExpr": (CONVERSION_EXISTS, CONVERSION_FORM_MATCHES, RESULT_TYPED),
    "FloatLit": (LITERAL_TYPED, LITERAL_FITS_SLOT),
    "DuplicateExpr": (RESULT_TYPED, DUPLICATE_SOURCE_CLONEABLE),
    "IdentityExpr": (IDENTITY_SUBJECT_LEGAL, RESULT_TYPED),
    "IsValidExpr": (IS_VALID_ON_HANDLE,),
    "CharLit": (LITERAL_TYPED, CHAR_FITS_WIDTH),
    "ConversionOp": (CONVERSION_DECLARABLE,),
    "MultiAssignStmt": (
        NAMES_FRESH,
        TARGETS_NOT_LOCKED,
        SHAPE_MATCHES_CALL,
        OPERATOR_MATCHES_REFERENCE,
    ),
    "MultiIndexExpr": (SUBSCRIPT_TYPED, AXIS_COUNT_MATCHES, INDEX_IS_INTEGER),
    "NoneLit": (EMPTY_SLOT_IS_HANDLE,),
    "ArrayLit": (RESULT_TYPED, ELEMENTS_UNIFORM),
    "ComplexLit": (LITERAL_TYPED, COMPLEX_PARENTHESIZED),
    # `CREATE()` with nothing in it parses as EmptyLit: an allocation, owing what
    # `CREATE(n)` owes. It has no type of its own to owe, so
    # LITERAL_TYPED is not among them; its type is the slot's.
    "EmptyLit": (CREATE_INIT_RESOLVED, CREATE_ARGS_CONVERT, CREATE_TYPED),
    "Program": (
        CONVERSIONS_COHERENT,
        VALUE_TYPES_FINITE,
        OWNERSHIP_ACYCLIC,
        FOREIGN_ALLOWED,
        FOREIGN_REDECLARATIONS_AGREE,
        FILE_DECLARES_A_TYPE,
        FILE_LAYOUT_LEGAL,
        MODULE_NAME_MATCHES,
        TYPE_NAMES_UNIQUE,
        NO_KERNEL_SHADOW,
        ALIASES_UNAMBIGUOUS,
        ALIAS_TARGETS_EXIST,
        ENTRY_POINT_VALID,
        ENTRY_CLASS_SHAPE,
        ENTRY_OPTIONS_AGREE,
        DEPENDENCIES_DECLARED_AND_USED,
        GROUPS_ACYCLIC,
    ),
    "LambdaExpr": (LAMBDA_PARAMS_PLAIN, LAMBDA_RESULT_ACCEPTED),
    # Owed until the control-flow family takes them over.
    "ForInStmt": _LOOP_OBLIGATIONS + (LOOP_INDEX_READONLY,),
    # ── object-oriented ──
    "MethodDecl": (
        OVERRIDE_SIGNATURE_MATCHES,
        SLOT_MODIFY_MATCHES,
        SLOT_ACCESS_KEPT,
        OVERRIDE_KEYWORD_FITS,
        ABSTRACT_PLACEMENT,
        MODIFY_CONTRACT,
        FIELDS_RESTORED_AT_EXIT,
        NO_UNREACHABLE_CODE,
        RETURNS_ON_EVERY_PATH,
        RETURN_SLOTS_ORDERED,
        LIFETIME_ELISION_CLEAR,
        RETURN_REFERENCE_AGREES,
        OPERATOR_OPERAND_BY_REFERENCE,
        STATUS_CHECKED,
    ),
    "FieldDecl": (
        FIELD_TYPE_LEGAL,
        FIELD_NAME_FRESH,
        SHARED_REFERENCE_TARGET,
        NOT_FOREIGN_TYPE_KEYWORD,
    ),
    "InitDecl": (SUPER_CALLED_WHEN_REQUIRED, FIELDS_INITIALIZED),
    "ClassDecl": (
        BASE_NOT_PRIMITIVE,
        BASE_NOT_CXX,
        SUPERTYPE_ARGS_WRITTEN,
        SINGLETON_NOT_INHERITED,
        VALUE_CLASS_NOT_INHERITED,
        ABSTRACT_NOT_GENERIC,
        EXTENDS_NOT_FINAL,
        INTERFACE_METHODS_IMPLEMENTED,
        ABSTRACT_METHODS_IMPLEMENTED,
        ABSTRACT_CLASS_HAS_ABSTRACT_METHOD,
        SLOT_PARAM_MODES_MATCH,
        FIELDS_UNIQUE,
        replace(SINGLETON_SHAPE, applies_to_node=is_singleton_class),
        replace(NAMESPACE_SHAPE, applies_to_node=is_namespace_class),
        replace(HIDDEN_SHAPE, applies_to_node=is_hidden_class),
        CLONE_DECLARATION_CONSISTENT,
        AUTO_CLONE_VALID,
        ITERATOR_SHAPE,
        replace(SHARED_SHAPE, applies_to_node=is_shared_class),
        REFERENCE_FIELDS_BOUND,
        CLASS_FIELDS_INITIALIZED,
        DICTIONARY_KEY_HASHABLE,
        TEMPLATE_QUALIFIED,
        SERIALIZABLE_SHAPE,
    ),
    "MethodSig": (INTERFACE_SIGNATURE_LEGAL,),
    "InterfaceDecl": (EXTENDS_INTERFACES_ONLY,),
    "EnumDecl": (ENUM_WELLFORMED,),
    "SuperInitStmt": (SUPER_INIT_RESOLVED,),
    "StructDecl": (STRUCT_FIELDS_PLAIN,),
    "UnionDecl": (UNION_ARMS_HOLDABLE,),
    # ── references-ownership ──
    "ReturnStmt": (
        RETURN_NOT_EMPTY_HANDLE,
        replace(REFERENCE_RETURN_OUTLIVES, applies_to_node=returns_from_a_reference_method),
        RETURN_SHAPE_MATCHES,
        RETURN_VALUE_CONVERTS,
        replace(PIPE_RETURN_WELLFORMED, applies_to_node=returns_from_a_pipe_method),
    ),
    "PanicStmt": (NO_FIELD_LEFT_MOVED, MESSAGE_TYPED),
    # ── control-flow ──
    "IfClause": (CONDITION_IS_BOOLEAN,),
    "IfStmt": (IF_CHAIN_PROVEN,),
    "WhileStmt": (CONDITION_IS_BOOLEAN, LOOP_COUNTER_SPANS_BOUND),
    "ForStmt": (BOUNDS_ARE_INTEGERS,),
    "BreakStmt": (INSIDE_LOOP,),
    "AssertStmt": (CONDITION_IS_BOOLEAN,),
    "WhenValueClause": (PATTERN_TYPED,),
    "CStyleForStmt": (PARTS_WELLFORMED, LOOP_COUNTER_SPANS_BOUND),
    "UnreachableStmt": (MESSAGE_TYPED,),
    "ValueMatchStmt": (
        SUBJECT_IS_VALUE,
        WHEN_UNIQUE,
        STATUS_EXHAUSTIVE,
    ),
    "RepeatStmt": (COUNT_IS_INTEGER,),
    "BlockStmt": (LABEL_WELLFORMED,),
    "DoWhileStmt": (CONDITION_IS_BOOLEAN, LOOP_COUNTER_SPANS_BOUND),
    "RecoverClause": (RECOVER_TYPE_IS_ERROR,),
    "UntilStmt": (CONDITION_IS_BOOLEAN,),
    "TryStmt": (TRY_HAS_HANDLER,),
    "ContStmt": (LABEL_NAMES_LOOP,),
    "MatchStmt": (
        SUBJECT_IS_VALUE,
        WHEN_UNIQUE,
    ),
    "WhenClause": (PATTERN_TYPED,),
    # ── arrays-collections ──
    "IntDim": (DIM_POSITIVE,),
    "NdForEachStmt": (ND_ITERABLE_IS_NDARRAY,),
    "ConstDim": (DIM_IS_INTEGER_CONSTANT,),
    "ArrayCellExpr": (INTRINSIC_IN_KERNEL,),
    # ── foreign ──
    "ForeignDecl": (
        BIND_SIGNATURE_CROSSES,
        ELEMENT_FACTS_KERNEL_ONLY,
        C_DECLARATION_AGREES,
        BIND_STRUCTS_COMPLETE,
        BINDING_FROM_SEALED_DEPENDENCY,
    ),
    "UnsafeStmt": (UNSAFE_IN_METHOD,),
    "ForeignConstantDecl": (BINDS_ONE_C_INTEGER,),
    "ForeignTypeBindDecl": (HANDLE_CONFINED,),
    "OpaqueReceiver": (OPAQUE_TYPE_ARG,),
    "ForeignBlockExpr": (RAW_FOREIGN_FORBIDDEN,),
    "ForeignBlockStmt": (RAW_FOREIGN_FORBIDDEN,),
    # ── returns ──
    "ExprStmt": (EXPRESSION_HAS_EFFECT,),
    "IsStatusExpr": (STATUS_OPERAND,),
    "MultiReturnStmt": (RETURN_SHAPE_MATCHES,),
    # ── primitives ──
    "PrimitiveDecl": (SIGNATURE_ONLY_IN_KERNEL,),
    # ── module ──
    "AliasDecl": (ALIAS_RESOLVES,),
    # ── generics-groups ──
    "ConstraintAtom": (ATOM_RESOLVES, QUALIFIER_ADMITS_INSTANCE),
    "ConstraintConjunction": (CONJUNCTS_PROVEN, QUALIFIER_ADMITS_INSTANCE),
    "TypeConstraint": (CONSTRAINT_RESOLVES, QUALIFIER_ADMITS_INSTANCE),
    "Qualifier": (PARAMS_MATCH_CLASS, QUALIFIER_ADMITS_INSTANCE),
    "WhenImplementsStmt": (PREDICATE_WELLFORMED,),
    "GroupDecl": (GROUP_MEMBERS_CLASSIFIABLE,),
    # ── concurrency ──
    "SynchronizedStmt": (SUBJECT_IS_MUTEX,),
    "ConcurrentStmt": (BODY_CONFINED,),
    "ParallelStmt": (INSIDE_CONCURRENT,),
    # ── style ──
    "SnapshotStmt": (SNAPSHOT_IN_METHOD,),
    "StacktraceStmt": (STACKTRACE_IN_METHOD,),
}


def obligations_for(indexed_node: IndexedNode) -> tuple[Obligation, ...]:
    """Does:    lists the obligations an indexed node owes, in report order.
    When:    VerdictLedger.open_entry, once per node.
    Expects: indexed_node: a node index entry, its `kind` the node's class name.
    Returns: the declared obligations of the node's kind whose `applies_to_node` holds;
             `(UNDECLARED_KIND,)` for a kind that declares nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an applicability check's exception propagates.

    Every declared kind has at least one obligation that always applies, so the answer is never
    empty and no node is accepted by owing nothing.
    """
    declared = OBLIGATIONS_BY_KIND.get(indexed_node.kind)
    # The kind never said what it must prove, so nothing can prove it.
    if declared is None:
        return (UNDECLARED_KIND,)
    return tuple(obligation for obligation in declared if obligation.applies_to_node(indexed_node))
