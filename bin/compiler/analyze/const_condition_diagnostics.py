# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/const_condition_diagnostics.py — constant IF condition lint
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.const_condition_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire W10068 on an IF / ELSE-IF whose condition is a literal boolean
#   (`IF TRUE` → the ELSE is dead; `IF FALSE` → the body is dead). A lint-only
#   advisory.
#
#   Deliberately NARROW (literal TRUE/FALSE only — no constant folding, which
#   would risk false positives) and IF-only: constant LOOP conditions are a
#   legal idiom (event loops) carried by the separate W10019, and code 4021
#   was retired precisely to keep constant-condition loops non-error. Tautology
#   EXPRESSIONS (`5 > 0`) are out of scope (the inert W10006 reserves that).
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.const_condition_diagnostics — fire W10068 on a literal
boolean IF / ELSE-IF condition. Lint-only advisory."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.control_flow_scope import body_owner, index_for, owner_class

_W_CONST_IF = 10068


def _is_bool_lit(expr) -> bool:
    """True when `expr` is a literal boolean (`TRUE`/`FALSE`) — the only
    constant form flagged (no folding of comparisons / arithmetic)."""
    return expr is not None and type(expr).__name__ == "BoolLit"


def diagnose_const_condition(program: "object", src: str = "", index=None) -> None:
    """Fire W10068 on every IF / ELSE-IF with a literal boolean condition, in
    every executable body (METHODs, INITs, CONVERSIONS operators, CLEANUP).

    Two run contexts (analyzer convention): a real compile routes each finding
    through `ces._ces.report_warning`; the pass-unit harness runs with
    `ces._ces is None` and RAISES a `ValueError` naming the fired codes.

    Phase 7 of 11, step 3: the IFs come from the node index. Each finding keeps
    its own statement: every warning used to be reported `at=` whichever IF the
    collecting loop had seen LAST, so the caret pointed at the wrong code."""
    source = src or getattr(program, "source_file", "") or ""
    index = index_for(program, index, source)
    findings: list = []
    for entry in index.nodes_of_kind("IfStmt"):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        stmt = entry.node
        c_src = getattr(owner_class(index, owner), "source_file", "") or source
        line = getattr(stmt, "line", 0)
        f = getattr(stmt, "source_file", "") or c_src
        if _is_bool_lit(getattr(stmt.if_clause, "cond", None)):
            findings.append((f, line, stmt))
        for ec in getattr(stmt, "elif_clauses", None) or []:
            if _is_bool_lit(getattr(ec, "cond", None)):
                findings.append((f, line, stmt))

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join(f"W{_W_CONST_IF}" for _ in findings)
        raise ValueError(f"const-condition [{codes}]")
    for f, line, stmt in findings:
        ces._ces.report_warning(_W_CONST_IF, f, line, 0, at=stmt)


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
