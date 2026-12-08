# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/match_chain_diagnostics.py — long IF/ELSE-IF chain lint
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.match_chain_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire W10069 on an IF with a long ELSE-IF chain (>= _ELIF_THRESHOLD ELSE-IF
#   clauses), advising the condition-role MATCH form that §I.H offers as the
#   readable replacement for IF/ELSE-IF cascades. A lint-only advisory.
#
#   Threshold-based and conservative: only the canonical `ELSE IF` form is
#   counted (the parser stores it in `elif_clauses`); it never inspects the
#   conditions, so it applies to any long cascade, not just same-subject ones
#   (condition-role MATCH handles arbitrary `WHEN <bool>:` arms).
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.match_chain_diagnostics — fire W10069 on a long IF/ELSE-IF
chain, advising a condition-role MATCH. Lint-only advisory."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.control_flow_scope import body_owner, index_for, owner_class

_W_MATCH_CHAIN = 10069
# Minimum ELSE-IF clauses for the nudge: IF + 3 ELSE-IF = a 4-way cascade. Kept
# conservative so short, readable chains are not nagged.
_ELIF_THRESHOLD = 3


def diagnose_match_chain(program: "object", src: str = "", index=None) -> None:
    """Fire W10069 on every IF whose ELSE-IF chain reaches the threshold, in
    every executable body (METHODs, INITs, CONVERSIONS operators, CLEANUP).

    Two run contexts (analyzer convention): a real compile routes each finding
    through `ces._ces.report_warning`; the pass-unit harness runs with
    `ces._ces is None` and RAISES a `ValueError` naming the fired codes.

    Phase 7 of 11, step 3: the IFs come from the node index."""
    source = src or getattr(program, "source_file", "") or ""
    index = index_for(program, index, source)
    findings: list = []
    for entry in index.nodes_of_kind("IfStmt"):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        stmt = entry.node
        if len(getattr(stmt, "elif_clauses", None) or []) >= _ELIF_THRESHOLD:
            c_src = getattr(owner_class(index, owner), "source_file", "") or source
            f = getattr(stmt, "source_file", "") or c_src
            findings.append((f, getattr(stmt, "line", 0)))

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join(f"W{_W_MATCH_CHAIN}" for _ in findings)
        raise ValueError(f"match-chain [{codes}]")
    for f, line in findings:
        ces._ces.report_warning(_W_MATCH_CHAIN, f, line, 0)


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walker this pass used before
# the node index (compiler stage restructure, Phase 7 of 11, step 3). Replaced,
# not merely unused: the pass now reads its statements from `ctx.node_index`
# (common/ast_node_index) scoped by `analyze/control_flow_scope`. Kept, commented
# out, until a clean full-suite run — then removed on Brian's call
# (comment-out-before-delete).
#
#     def _bodies(cls):
#         init = getattr(cls, "init", None)
#         if init is not None:
#             yield getattr(init, "body", None) or []
#         for ei in getattr(cls, "extra_inits", None) or []:
#             yield getattr(ei, "body", None) or []
#         for m in getattr(cls, "methods", None) or []:
#             yield getattr(m, "body", None) or []
