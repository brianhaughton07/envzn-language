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
    """Vouch for every PARALLEL inside a CONCURRENT, every call that is not a wait,
    and every field read that is not a Mutex's `data`."""
    node_index = context.node_index
    for entry in node_index.nodes_of_kind("ParallelStmt"):
        if entry.has_ancestor_of_kind(_CONCURRENT):
            vouch(program, entry.node, owed.INSIDE_CONCURRENT, _RULE)
    # Mutex[T].data is the one guarded field: any other field read is not it.
    from compiler.analyze.acceptance.proof import is_proven, proven_type

    for entry in node_index.nodes_of_kind("FieldAccess"):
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
