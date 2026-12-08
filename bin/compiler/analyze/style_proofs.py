# compiler/analyze/style_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Diagnostic statements, proven placed (Phase 9 of 11, step 4, style).

A SNAPSHOT or STACKTRACE belongs inside a method body; the statement's own
declaration chain says whether it is.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch

_RULE = "style_proofs"
_BODIES = ("MethodDecl", "InitDecl")


def prove_style(program, context) -> None:
    """Vouch for every SNAPSHOT and STACKTRACE that sits inside a method body."""
    for kind, claim in (
        ("SnapshotStmt", owed.SNAPSHOT_IN_METHOD),
        ("StacktraceStmt", owed.STACKTRACE_IN_METHOD),
    ):
        for entry in context.node_index.nodes_of_kind(kind):
            if any(type(d).__name__ in _BODIES for d in entry.declaration_chain):
                vouch(program, entry.node, claim, _RULE)
