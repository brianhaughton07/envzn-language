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
    """Does:    vouches for every SNAPSHOT and STACKTRACE statement that sits inside a method or
             INIT body (SNAPSHOT_IN_METHOD, STACKTRACE_IN_METHOD).
    When:    the analyzer pipeline's style_proofs pass (pipeline_definition), once the verdict
             ledger is open; also tests/test_style_proofs.py.
    Expects: program: the analyzed Program. context: the pass context, carrying node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   leaves the claim owed for a statement with no MethodDecl or InitDecl in its
             declaration chain; vouches nothing when no ledger is open.
    Errors:  never.
    """
    for kind, claim in (
        ("SnapshotStmt", owed.SNAPSHOT_IN_METHOD),
        ("StacktraceStmt", owed.STACKTRACE_IN_METHOD),
    ):
        for entry in context.node_index.nodes_of_kind(kind):
            if any(type(d).__name__ in _BODIES for d in entry.declaration_chain):
                vouch(program, entry.node, claim, _RULE)
