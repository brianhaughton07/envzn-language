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
    """Does:    tests whether an expression is a literal boolean, `TRUE` or `FALSE`.
    When:    diagnose_const_condition, on each IF and ELSE-IF condition.
    Expects: expr: a condition expression, or None.
    Returns: True for a BoolLit; False for anything else, None included. It is the only constant
             form flagged: comparisons and arithmetic are never folded.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return expr is not None and type(expr).__name__ == "BoolLit"


def diagnose_const_condition(program: "object", src: str = "", index=None) -> None:
    """Does:    warns on every IF / ELSE-IF whose condition is a literal boolean, in every
             executable body (METHODs, INITs, CONVERSIONS operators, CLEANUP).
    When:    the analyzer pipeline's lint stage (pipeline_definition, with ctx.node_index);
             tests/test_lint_detectors.py.
    Expects: program: the analyzed Program. src: the source path, or "" to use the program's. index:
             the node index, or None to build one through index_for.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no literal-boolean condition is found.
    Errors:  W10068 for each IF whose IF or ELSE-IF condition is a literal; a warning. With no CES
             engine (the pass-unit harness) it raises one ValueError naming every fired code.

    Phase 7 of 11, step 3: the IFs come from the node index. Each finding keeps its own statement:
    every warning used to be reported `at=` whichever IF the collecting loop had seen LAST, so the
    caret pointed at the wrong code.
    """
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
