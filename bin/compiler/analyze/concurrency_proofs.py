# compiler/analyze/concurrency_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Concurrency claims, proven (Phase 9 of 11, step 4, concurrency).

The confinement claims — no borrowed outer name, no instance call — are owed only
inside a CONCURRENT or PARALLEL body (`inside_concurrent_body`, which reads the
node's ancestry), and inside one they are the confinement rule's. This module
proves what the structure itself shows: a PARALLEL that sits inside a CONCURRENT,
and a condition-variable claim on any method that is not `wait`/`waitFor`.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch

_RULE = "concurrency_proofs"
_WAITS = frozenset({"wait", "waitFor"})
_CONCURRENT = frozenset({"ConcurrentStmt"})


def prove_concurrency(program, context) -> None:
    """Does:    vouches the concurrency claims the structure alone proves: a PARALLEL inside a
             CONCURRENT, a field read that is neither a Mutex's `data` nor a guarded field, and a
             method call that is not `wait`/`waitFor`.
    When:    the analyzer pipeline's concurrency_proofs pass (pipeline_definition), once the verdict
             ledger is open; tests/test_concurrency_proofs.py.
    Expects: program: the analyzed Program, carrying its verdict ledger and proven types. context:
             the analysis context, whose node_index lists the ParallelStmt, FieldAccess and
             MethodCallExpr nodes.
    Returns: nothing.
    Mutates: the program's verdict ledger: INSIDE_CONCURRENT, MUTEX_DATA_IN_SYNCHRONIZED and
             CXXCONDVAR_WAIT_MUTEX are discharged on the nodes that meet them.
    Fails:   does nothing when no ledger is open. A `data` read whose receiver is unproven, has no
             declaration, or is a Mutex (seen through one REFERENCE) stays owed, as does a METHOD's
             read of a field its class guards (mutex_data_access_diagnostics._guarded_fields) and
             every `wait`/`waitFor` call.
    Errors:  never.
    """
    node_index = context.node_index
    for entry in node_index.nodes_of_kind("ParallelStmt"):
        if entry.has_ancestor_of_kind(_CONCURRENT):
            vouch(program, entry.node, owed.INSIDE_CONCURRENT, _RULE)
    # Mutex[T].data and a guarded field read in a METHOD are the guarded reads: any
    # other field read is not one. A guarded field's read is left for the mutex
    # data-access pass, which proves it only inside SYNCHRONIZED.
    from compiler.analyze.acceptance.proof import is_proven, proven_type
    from compiler.analyze.mutex_data_access_diagnostics import _guarded_fields
    from compiler.common.ast_nodes import ClassDecl, MethodDecl, SelfRef

    guarded_by_class: list[tuple[object, frozenset[str]]] = []
    for entry in node_index.nodes_of_kind("FieldAccess"):
        chain = entry.declaration_chain
        if (
            isinstance(entry.node.obj, SelfRef)
            and len(chain) >= 2
            and isinstance(chain[-1], MethodDecl)
            and isinstance(chain[-2], ClassDecl)
        ):
            cls = chain[-2]
            guarded = next((g for owner, g in guarded_by_class if owner is cls), None)
            if guarded is None:
                guarded = _guarded_fields(cls)
                guarded_by_class.append((cls, guarded))
            if entry.node.field in guarded:
                continue
        receiver = proven_type(program, entry.node.obj)
        if receiver is not None and receiver.kind.name == "REFERENCE" and receiver.args:
            receiver = receiver.args[0]
        mutex = (
            receiver is None
            or not is_proven(receiver)
            or receiver.decl is None
            or receiver.decl.name == "Mutex"
        )
        if entry.node.field != "data" or not mutex:
            vouch(program, entry.node, owed.MUTEX_DATA_IN_SYNCHRONIZED, _RULE)
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        if entry.node.method not in _WAITS:
            vouch(program, entry.node, owed.CXXCONDVAR_WAIT_MUTEX, _RULE)
