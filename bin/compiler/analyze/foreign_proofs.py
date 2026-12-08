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
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        resolved = resolved.args[0]
    return getattr(getattr(resolved, "decl", None), "name", "") or ""


def prove_foreign(program, context) -> None:
    """Vouch for every bound FOREIGN call and every boundary claim ordinary code
    makes vacuous."""
    node_index = context.node_index
    binds = {fd.name: fd for fd in (getattr(program, "foreigns", None) or [])}
    foreign_types = getattr(getattr(program, "symbols", None), "foreign_type_names", set()) or set()

    def plain(resolved) -> bool:
        """A proven type that is neither `_cxx*`, opaque, nor a foreign handle."""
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
        """A dependency's imported BIND owes only BINDING_FROM_SEALED_DEPENDENCY; the
        definition claims are vouched where they are owed."""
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
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        resolved = resolved.args[0]
    return resolved is None or resolved.kind.name == "STRUCT"
