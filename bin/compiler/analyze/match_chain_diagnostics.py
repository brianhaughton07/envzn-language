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
    """Does:    warns W10069 on every IF whose ELSE-IF chain reaches the threshold, advising a
             condition-role MATCH.
    When:    the `match_chain` lint pass, only under `envzn lint` (pipeline_definition);
             tests/test_lint_detectors.py.
    Expects: program: the analyzed Program. src: its source file, or "". index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no IF has _ELIF_THRESHOLD or more ELSE-IF clauses; skips an IF
             outside an executable body.
    Errors:  W10069 per finding, a warning. With no CES engine (the pass-unit harness), a
             ValueError naming every fired code.

    Every executable body is covered: METHODs, INITs, CONVERSIONS operators, CLEANUP. Phase 7
    of 11, step 3: the IFs come from the node index.
    """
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
