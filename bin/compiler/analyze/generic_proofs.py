# compiler/analyze/generic_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Generics and groups, proven where there are none (Phase 9 of 11, step 4,
generics-groups).

Every claim in this family is about type arguments, type parameters or GROUPs,
so each holds vacuously where those are absent: a type written with no arguments
whose declaration takes none (a primitive, an enum, a plain class or interface), a
call that writes none owes nothing about them, a class with no type
parameters needs no qualifier, a program with no GROUP has no cycle among them.
Where arguments, parameters or groups do appear, the claims are the template and
constraint rules' and stay owed here.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch, written_type
from compiler.common.resolved_type import TypeKind

_RULE = "generic_proofs"


def prove_generics_absent(program, context) -> None:
    """Vouch for every generics claim a node without generics makes true."""
    node_index = context.node_index
    tables = getattr(program, "symbols", None)
    admitted = getattr(program, "template_arguments_admitted", None) or set()
    # STRUCT-typed declarations the structs table does not hold: a UNION (typed as a
    # STRUCT, never parametric — UnionDecl has no type parameters) and a STRUCT
    # nested in a class. Name -> its type parameters.
    unions: dict = {
        e.node.name: list(getattr(e.node, "type_params", None) or [])
        for e in node_index.nodes_of_kind(("StructDecl", "UnionDecl"))
    }
    for dep in (context.dep_programs or {}).values():
        for u in getattr(dep, "unions", None) or []:
            unions.setdefault(u.name, [])
    for entry in node_index.nodes_of_kind("TypeRef"):
        written = entry.node
        if getattr(written, "nid", None) in admitted:
            # A template use written as another's argument, which RETARGET found
            # instantiated: the qualifier admitted it, or it would have no instance.
            vouch(program, written, owed.TYPE_ARGS_SATISFY_QUALIFIER, _RULE)
        elif not written.params:
            # No argument written, none to satisfy a qualifier (whether the template
            # wanted some is TYPE_ARGS_COMPLETE's claim, not this one's).
            vouch(program, written, owed.TYPE_ARGS_SATISFY_QUALIFIER, _RULE)
        if written.name == "?" and not written.params:
            # The parser's sentinel where no type is written (`prodHi, $? = f()`
            # assigns existing names; stmt_simple). No type, so no argument to
            # complete and no template named.
            vouch(program, written, owed.TYPE_ARGS_COMPLETE, _RULE)
            vouch(program, written, owed.TEMPLATE_NOT_EXPANSIVE, _RULE)
            continue
        resolved = written_type(program, entry)
        if resolved is None:
            continue
        if not written.params and _takes_no_arguments(resolved, tables, unions):
            vouch(program, written, owed.TYPE_ARGS_COMPLETE, _RULE)
            vouch(program, written, owed.TEMPLATE_NOT_EXPANSIVE, _RULE)
            continue
        # `HashBucket[K, V, uint64][]`: the arguments are the element's, so the
        # count is the element template's.
        element = resolved
        while element.kind in (_ARRAYS | {TypeKind.REFERENCE, TypeKind.OPTIONAL}) and element.args:
            element = element.args[0]
        declaration = _declaration_of(element, tables)
        parameters = list(getattr(declaration, "type_params", None) or [])
        if written.params and parameters and len(parameters) == len(written.params):
            vouch(program, written, owed.TYPE_ARGS_COMPLETE, _RULE)
        if not _names_its_own_template(entry):
            vouch(program, written, owed.TEMPLATE_NOT_EXPANSIVE, _RULE)
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        if not call.type_args and (
            call.opaque_type_arg is None or type(call.obj).__name__ != "OpaqueReceiver"
        ):
            # An `opaque[T]->` call routed to an instance of its backing PRIMITIVE's
            # generic (templates/methods): the instance was made, so T met the
            # generic's qualifier; one the qualifier refused goes back to its
            # OpaqueReceiver as written.
            vouch(program, call, owed.CALL_TYPE_ARGS, _RULE)
    for entry in node_index.nodes_of_kind("ClassDecl"):
        if not entry.node.type_params:
            vouch(program, entry.node, owed.TEMPLATE_QUALIFIED, _RULE)
    if not node_index.nodes_of_kind("GroupDecl"):
        vouch(program, program, owed.GROUPS_ACYCLIC, _RULE)


_ARRAYS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    }
)
# Kinds that never take type arguments.
_PLAIN_KINDS = frozenset(
    {
        TypeKind.PRIMITIVE,
        TypeKind.TYPE_PARAM,
        TypeKind.ENUM,
        TypeKind.STATUS,
        TypeKind.VOID,
        TypeKind.FOREIGN_OPAQUE,
        TypeKind.FOREIGN_CONCRETE,
    }
)


def _takes_no_arguments(resolved, tables, unions=None) -> bool:
    """A primitive, a type parameter, an array of such, or a class / interface /
    enum / struct whose declaration has no type parameters — a type written
    correctly with none."""
    if resolved.kind in _PLAIN_KINDS:
        return True
    if resolved.kind is TypeKind.LAMBDA:
        # A LAMBDA type is written with no type arguments; its parameter and return
        # types are TypeRefs of their own, judged where they are written.
        return True
    if resolved.kind in (TypeKind.REFERENCE, TypeKind.OPTIONAL):
        # `REFERENCE T` and `T?` take what T takes.
        return bool(resolved.args) and _takes_no_arguments(resolved.args[0], tables, unions)
    if resolved.kind is TypeKind.STRUCT:
        if tables is None or resolved.decl is None:
            return False
        declaration = tables.declaration("structs", resolved.decl.name, resolved.decl.module)
        if declaration is None:
            return (
                resolved.decl.name in (unions or {})
                and not unions[resolved.decl.name]
                and not resolved.args
            )
        return not getattr(declaration, "type_params", None)
    if resolved.kind in _ARRAYS:
        return bool(resolved.args) and all(
            _takes_no_arguments(a, tables, unions) for a in resolved.args
        )
    if resolved.args:
        return False
    declaration = _declaration_of(resolved, tables)
    return declaration is not None and not getattr(declaration, "type_params", None)


def _declaration_of(resolved, tables):
    """The class or interface a resolved type names, or None."""
    if tables is None or resolved.decl is None:
        return None
    key = (resolved.decl.name, resolved.decl.module)
    if resolved.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS):
        return tables.lookup_class(key)
    if resolved.kind is TypeKind.INTERFACE:
        return tables.lookup_interface(key)
    return None


def _names_its_own_template(entry) -> bool:
    """The TypeRef sits inside the template declaration it names (where a
    constructed self-argument would be expansive)."""
    name = entry.node.name
    return any(
        getattr(d, "name", None) == name and getattr(d, "type_params", None)
        for d in entry.declaration_chain
        if type(d).__name__ in ("ClassDecl", "InterfaceDecl")
    )


def prove_instance_qualifiers(program, context) -> None:
    """QUALIFIER_ADMITS_INSTANCE, read from SUBSTITUTE's admission: a qualifier part
    on an instance whose arguments the template's qualifier admitted
    (`qualifier_admitted`, stamped where `_qualifier_admits` passed)."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    for entry in context.node_index.nodes_of_kind(
        ("Qualifier", "TypeConstraint", "ConstraintConjunction", "ConstraintAtom")
    ):
        chain = entry.declaration_chain
        declaration = chain[-1] if chain else None
        if getattr(declaration, "qualifier_admitted", False) and ledger.entry_of(entry.node).owes(
            owed.QUALIFIER_ADMITS_INSTANCE.name
        ):
            vouch(program, entry.node, owed.QUALIFIER_ADMITS_INSTANCE, _RULE)


def prove_conjunctions(program, context) -> None:
    """CONJUNCTS_PROVEN, derived: every atom of the conjunction owes nothing more.
    Runs after the qualifier rules have judged every atom."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    for entry in context.node_index.nodes_of_kind("ConstraintConjunction"):
        atoms = list(entry.node.atoms or [])
        if not ledger.entry_of(entry.node).owes(owed.CONJUNCTS_PROVEN.name):
            continue  # a copy on an instance owes the admission claim
        if atoms and all(ledger.has_entry(a) and not ledger.entry_of(a).outstanding for a in atoms):
            vouch(program, entry.node, owed.CONJUNCTS_PROVEN, _RULE)
