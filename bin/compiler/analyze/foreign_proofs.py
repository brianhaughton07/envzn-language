# compiler/analyze/foreign_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The C boundary, proven (Phase 9 of 11, step 4, foreign).

A `FOREIGN::name(args)` call is bound when this file declares a BIND of that name
taking that many arguments. The other boundary claims are about things ordinary
code never touches, so they hold vacuously where none appears: a LOAD argument
outside a FOREIGN call (LOAD exists only on a BIND), a `_cxx*` value, an opaque
receiver, a field of a foreign handle type. Each vouches only where the absence
is read off a proven type; anything else stays owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import (
    is_proven,
    names_a_type,
    proven_type,
    vouch,
    written_type,
)
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind

_RULE = "foreign_proofs"


def _name(resolved) -> str:
    """Does:    reads the declaration name of a resolved type, looking through a REFERENCE.
    When:    prove_foreign and its `plain` helper, testing for `opaque`, `_cxx*` and foreign
             handle types.
    Expects: resolved: a ResolvedType, or None.
    Returns: the name of the type's declaration; "" for None or a type with no declaration.
    Mutates: nothing.
    Fails:   returns "" when no name can be read.
    Errors:  never.
    """
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        resolved = resolved.args[0]
    return getattr(getattr(resolved, "decl", None), "name", "") or ""


def prove_foreign(program, context) -> None:
    """Does:    vouches for every bound FOREIGN call and every C-boundary claim ordinary code
             makes vacuous: LOAD arguments, the opaque surface, `_cxx*` copies, foreign
             field reads, the FOREIGN_TYPE keyword, BIND verdicts, UNSAFE placement and
             FOREIGN CONSTANT integers.
    When:    the analyzer pipeline's foreign_proofs pass (pipeline_definition), after the
             verdict ledger opens; also tests/test_foreign_proofs.py.
    Expects: program: the analyzed Program, carrying foreigns, symbols, expression types and
             its verdict_ledger. context: the pass context, carrying node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   leaves a claim owed wherever its absence is not read off a proven type: an
             unbound FOREIGN call or one of the wrong arity, an unproven receiver, a `_cxx*`
             name at any depth, a BIND the catalog or boundary check did not stamp.
    Errors:  none of its own; an error from a callee propagates.

    Claims by node. A `FOREIGN::name(args)` call: FOREIGN_CALL_BOUND when this file declares
    a BIND of that name and arity, LOAD_ARG_WRITABLE when every LOAD argument is a local, a
    field or an element, and OPAQUE_CALL_LEGAL (the sentinel is no opaque). Any other call:
    LOAD_ARG_WRITABLE (LOAD exists only on a BIND) and OPAQUE_CALL_LEGAL for the opaque
    surface (I.D.v (b), I.I.viii (c.i)): a routed `opaque[T]->` call passed E2104 and over a C
    handle is legal only inside UNSAFE (E3050); on an `opaque` value `loaded()` and `clone()`
    are the whole surface (E2078); SUPER and a plain proven receiver are never opaque. A
    VarDecl or AssignStmt whose written type names no `_cxx*`: CXX_TYPE_NOT_COPIED (E2054).
    A FieldAccess on anything but a FOREIGN_TYPE handle: FOREIGN_FIELD_IN_UNSAFE (E3036). A
    FieldDecl with no foreign C++ type: NOT_FOREIGN_TYPE_KEYWORD (E6063's condition). A
    ForeignDecl: C_DECLARATION_AGREES, BIND_SIGNATURE_CROSSES and BIND_STRUCTS_COMPLETE from
    the verdicts the earlier catalog and boundary passes stamped (E2096), BIND_STRUCTS_COMPLETE
    too when no slot is a STRUCT, and BINDING_FROM_SEALED_DEPENDENCY (an imported BIND exists
    only because SidecarIndex.open verified the dependency's seals, E9042), each only where
    owed. An UNSAFE inside a method, an INIT or a CLEANUP body: UNSAFE_IN_METHOD. A FOREIGN
    CONSTANT of a C integer type: BINDS_ONE_C_INTEGER. A program with no BIND:
    FOREIGN_ALLOWED.
    """
    node_index = context.node_index
    binds = {fd.name: fd for fd in (getattr(program, "foreigns", None) or [])}
    foreign_types = getattr(getattr(program, "symbols", None), "foreign_type_names", set()) or set()

    def plain(resolved) -> bool:
        """Does:    tests whether a type is proven and is neither `_cxx*`, `opaque`, nor a foreign
                 handle type: OPAQUE_CALL_LEGAL's predicate, not E3036's.
        When:    prove_foreign, on an ordinary call's receiver.
        Expects: resolved: a ResolvedType, or None.
        Returns: True for such a plain proven type; False otherwise, None included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        name = _name(resolved)
        return (
            is_proven(resolved)
            and not name.startswith("_cxx")
            and name != "opaque"
            and name not in foreign_types
        )

    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        receiver = call.obj
        is_foreign = type(receiver).__name__ == "VarRef" and receiver.name == "FOREIGN"
        if is_foreign:
            bind = binds.get(call.method)
            if bind is not None and len(bind.params) == len(call.args or []):
                vouch(program, call, owed.FOREIGN_CALL_BOUND, _RULE)
                # A LOAD parameter's argument is a writable place: a local or a field.
                if all(
                    not getattr(p, "is_load", False)
                    or type(a).__name__ in ("VarRef", "FieldAccess", "IndexExpr")
                    for p, a in zip(bind.params, call.args or [])
                ):
                    vouch(program, call, owed.LOAD_ARG_WRITABLE, _RULE)
            vouch(program, call, owed.OPAQUE_CALL_LEGAL, _RULE)  # the sentinel is no opaque
            continue
        vouch(program, call, owed.LOAD_ARG_WRITABLE, _RULE)  # LOAD exists only on a BIND
        # The opaque surface (I.D.v (b), I.I.viii (c.i)). A routed `opaque[T]->` call
        # passed E2104 (the developer's `wrap` / `unwrap`, or the compiler's marked
        # `peek`); over a C handle it is legal only inside UNSAFE (E3050). On an
        # `opaque` value, `loaded()` and `clone()` are the whole surface (E2078).
        routed = getattr(call, "opaque_type_arg", None)
        if routed is not None:
            if getattr(routed, "name", None) not in foreign_types or entry.has_ancestor_of_kind(
                frozenset({"UnsafeStmt"})
            ):
                vouch(program, call, owed.OPAQUE_CALL_LEGAL, _RULE)
            continue
        if (
            receiver is not None
            and _name(proven_type(program, receiver)) == "opaque"
            and call.method in ("loaded", "clone")
        ):
            vouch(program, call, owed.OPAQUE_CALL_LEGAL, _RULE)
            continue
        # `SUPER->m()` calls the parent class's method: SUPER is never an opaque value.
        if (
            type(receiver).__name__ != "OpaqueReceiver"
            and call.opaque_type_arg is None
            and (
                receiver is None
                or (type(receiver).__name__ == "VarRef" and receiver.name == "__super__")
                or plain(proven_type(program, receiver))
            )
        ):
            vouch(program, call, owed.OPAQUE_CALL_LEGAL, _RULE)
    # E2054 reads the WRITTEN type: a declaration whose type names no `_cxx*`, at
    # any depth, and an assignment whose bound target's does not.
    from compiler.common.primitives import CXX_RESERVED_TYPES as _CXX_RESERVED_TYPES

    def names_no_cxx(written) -> bool:
        """Does:    tests whether a written type names no reserved `_cxx*` type, at any depth of its
                 type arguments.
        When:    prove_foreign, for each VarDecl's type and each assignment's bound target.
        Expects: written: a TypeRef, or None.
        Returns: True when neither it nor any type argument is in CXX_RESERVED_TYPES; False for
                 None.
        Mutates: nothing.
        Fails:   returns False for None, so nothing is vouched for an unknown type.
        Errors:  never.
        """
        if written is None:
            return False
        return written.name not in _CXX_RESERVED_TYPES and all(
            names_no_cxx(p) for p in (getattr(written, "params", None) or ())
        )

    for entry in node_index.nodes_of_kind("VarDecl"):
        if names_no_cxx(entry.node.type):
            vouch(program, entry.node, owed.CXX_TYPE_NOT_COPIED, _RULE)
    bound = getattr(getattr(program, "symbols", None), "bound_assign_targets", None) or {}
    for entry in node_index.nodes_of_kind("AssignStmt"):
        assignment = entry.node
        written = (
            bound.get(assignment.nid)
            if not assignment.chain
            else (
                getattr(getattr(program, "symbols", None), "chained_target_types", None) or {}
            ).get(assignment.nid)
        )
        if names_no_cxx(written):
            vouch(program, assignment, owed.CXX_TYPE_NOT_COPIED, _RULE)
    # E3036 refuses one thing: a field read on a FOREIGN_TYPE handle outside UNSAFE.
    # A receiver of any other proven type, `opaque` and `_cxx*` included, owes it
    # nothing (`plain` above is OPAQUE_CALL_LEGAL's predicate, not this rule's).
    for entry in node_index.nodes_of_kind("FieldAccess"):
        receiver_entry = node_index.entry_of(entry.node.obj)
        named = names_a_type(program, receiver_entry) if receiver_entry is not None else None
        receiver = proven_type(program, entry.node.obj)
        if (is_proven(receiver) and _name(receiver) not in foreign_types) or (
            named is not None and named.kind.name != "FOREIGN_CONCRETE"
        ):
            vouch(program, entry.node, owed.FOREIGN_FIELD_IN_UNSAFE, _RULE)
    for entry in node_index.nodes_of_kind("FieldDecl"):
        if getattr(entry.node, "foreign_cpp_type", None) is None:  # E6063's condition
            vouch(program, entry.node, owed.NOT_FOREIGN_TYPE_KEYWORD, _RULE)
    ledger = getattr(program, "verdict_ledger", None)  # where `vouch` reads it

    def vouch_owed(node, claim) -> None:
        """Does:    vouches `claim` for `node` only where the ledger says it is owed. A dependency's
                 imported BIND owes only BINDING_FROM_SEALED_DEPENDENCY; the definition claims are
                 vouched where they are owed.
        When:    prove_foreign, for the ForeignDecl claims.
        Expects: node: a ForeignDecl. claim: an Obligation.
        Returns: nothing.
        Mutates: the verdict ledger, through vouch.
        Fails:   does nothing with no ledger, no entry for the node, or the claim not owed.
        Errors:  never.
        """
        if ledger is not None and ledger.has_entry(node) and ledger.entry_of(node).owes(claim.name):
            vouch(program, node, claim, _RULE)

    # The catalog comparison ran before the ledger opened and recorded its verdict.
    for entry in node_index.nodes_of_kind("ForeignDecl"):
        if getattr(entry.node, "c_catalog_agrees", False):
            vouch_owed(entry.node, owed.C_DECLARATION_AGREES)
        if getattr(entry.node, "boundary_checked", False):
            vouch_owed(entry.node, owed.BIND_SIGNATURE_CROSSES)
            # The same pass judged every STRUCT slot (E2096, `_classify_fail`) before
            # it stamped the binding; a kernel STRUCT a module lends was judged where
            # the kernel declares it.
            vouch_owed(entry.node, owed.BIND_STRUCTS_COMPLETE)
        # An imported BIND exists only because SidecarIndex.open verified the
        # dependency's seals (E9042 is fatal otherwise), and that build judged it.
        vouch_owed(entry.node, owed.BINDING_FROM_SEALED_DEPENDENCY)
    # E2096 judges a BIND's STRUCT-typed boundary slots; a BIND with none has none.
    for entry in node_index.nodes_of_kind("ForeignDecl"):
        bind = entry.node
        slots = [p.type for p in (bind.params or [])] + [getattr(bind, "return_type", None)]

        def resolved(slot):
            """Does:    resolves one written slot type of a BIND.
            When:    prove_foreign, testing a BIND's parameter and return slots for a STRUCT.
            Expects: slot: a TypeRef in the BIND's signature.
            Returns: its resolution through written_type; None when the index has no entry for it or
                     it does not resolve whole.
            Mutates: nothing.
            Fails:   returns None, which _a_struct counts as a STRUCT, so the claim stays owed.
            Errors:  never.
            """
            slot_entry = node_index.entry_of(slot)
            return written_type(program, slot_entry) if slot_entry is not None else None

        if all(slot is None or not _a_struct(resolved(slot)) for slot in slots):
            vouch_owed(bind, owed.BIND_STRUCTS_COMPLETE)
    # A CLEANUP body is a class's `cleanup` statement list: an executable body like a
    # method's, and where the kernel releases its C storage.
    for entry in node_index.nodes_of_kind("UnsafeStmt"):
        if (
            any(type(d).__name__ in ("MethodDecl", "InitDecl") for d in entry.declaration_chain)
            or entry.declaration_field == "cleanup"
        ):
            vouch(program, entry.node, owed.UNSAFE_IN_METHOD, _RULE)
    for entry in node_index.nodes_of_kind("ForeignConstantDecl"):
        primitive = primitives.get(
            primitives.canonical(entry.node.type.name) or entry.node.type.name
        )
        if primitive is not None and primitive.kind in ("signed_int", "unsigned_int"):
            vouch(program, entry.node, owed.BINDS_ONE_C_INTEGER, _RULE)
    if not binds:
        vouch(program, program, owed.FOREIGN_ALLOWED, _RULE)


def _a_struct(resolved) -> bool:
    """Does:    tests whether a resolved slot type may be a STRUCT, looking through a REFERENCE.
    When:    prove_foreign, deciding BIND_STRUCTS_COMPLETE for a BIND with no STRUCT slot.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for a STRUCT and for None (an unresolved slot counts, fail-closed).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        resolved = resolved.args[0]
    return resolved is None or resolved.kind.name == "STRUCT"
