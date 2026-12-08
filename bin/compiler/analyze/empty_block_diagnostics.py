# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/empty_block_diagnostics.py — empty-block lint detector
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.empty_block_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The flagship `envzn lint` advisory detector (linter-design.md §5 Tier A
#   #1). Flags an empty `{ }` body on every block-bearing control-flow
#   construct — the motivating smell being `IF (c) { … } ELSE { }` whose ELSE
#   does nothing. A per-construct W-code (W10060–W10066) so each can be tuned
#   or suppressed independently from the manifest `lint` block.
#
#   LINT-ONLY: wired into `build_pipeline(lint=True)` and never into a normal
#   build, so it has zero effect on emit / golden. Per the phase-responsibility
#   contract this rule lives in the analyzer (it supersedes the parser's old
#   ad-hoc "empty anonymous block" print).
#
# ── Codes ────────────────────────────────────────────────────────────────────
#   W10060  empty IF / ELSE-IF / THEN body            (I.H)
#   W10061  empty ELSE body                           (I.H)
#   W10062  empty loop body                           (I.H)
#   W10063  empty MATCH arm (WHEN / DEFAULT / EMPTY)  (I.H)
#   W10064  empty RECOVER body                        (I.M)
#   W10065  empty FINALLY body                        (I.M)
#   W10066  empty anonymous { } block                 (I.H)
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.empty_block_diagnostics — fire W10060–W10066 on empty
control-flow block bodies. The flagship `envzn lint` advisory detector."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for, owned
# DEAD-CANDIDATE 2026-10-10 — the walk it fed is the index read now:
# from compiler.analyze.support import _iter_method_stmts_in_order

# Per-construct W-codes (linter-design.md §5 Tier A #1).
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_W_IF      = 10060   # empty IF / ELSE-IF / THEN body
_W_ELSE    = 10061   # empty ELSE
_W_LOOP    = 10062   # empty loop body
_W_MATCH   = 10063   # empty MATCH arm (WHEN / DEFAULT / EMPTY)
_W_RECOVER = 10064   # empty RECOVER
_W_FINALLY = 10065   # empty FINALLY
_W_ANON    = 10066   # empty anonymous { } block
_W_METHOD  = 10067   # empty method body (supersedes the retired parser W10001)
# fmt: on

# Every loop node carries a `.body`; an empty one is a no-op loop.
_LOOP_TYPES = frozenset(
    {
        "WhileStmt",
        "UntilStmt",
        "ForStmt",
        "ForInStmt",
        "ForEachStmt",
        "LoopIterStmt",
        "DoWhileStmt",
        "RepeatStmt",
        "CStyleForStmt",
        "NdForEachStmt",  # the N-D FOR was missing (Phase 7 of 11, step 16)
    }
)


def _is_empty(body) -> bool:
    """True when `body` is an explicitly-present-but-empty block (`[]`). A
    `None` body means the clause is ABSENT (no ELSE / no FINALLY), not empty —
    those never fire."""
    return isinstance(body, list) and len(body) == 0


def _check_stmt(stmt, findings: list, fallback_src: str) -> None:
    """Append (code, file, line) for each empty block this statement owns
    directly. Nested statements are visited separately by the walker, so this
    inspects only `stmt`'s own immediate bodies. The file is taken from the
    node's own `source_file` (set per-node by the parser) so a multi-file
    module merge still points each finding at the right file."""
    t = type(stmt).__name__
    line = getattr(stmt, "line", 0)
    f = getattr(stmt, "source_file", "") or fallback_src

    if t == "IfStmt":
        if _is_empty(getattr(stmt.if_clause, "body", None)):
            findings.append((_W_IF, f, line))
        for ec in getattr(stmt, "elif_clauses", None) or []:
            if _is_empty(getattr(ec, "body", None)):
                findings.append((_W_IF, f, line))
        # else_body is `list | None`: [] = empty ELSE present; None = no ELSE.
        if getattr(stmt, "else_body", None) == []:
            findings.append((_W_ELSE, f, line))

    elif t in _LOOP_TYPES:
        if _is_empty(getattr(stmt, "body", None)):
            findings.append((_W_LOOP, f, line))

    elif t in ("MatchStmt", "ValueMatchStmt"):
        for wc in getattr(stmt, "when_clauses", None) or []:
            if _is_empty(getattr(wc, "body", None)):
                findings.append((_W_MATCH, f, line))
        # none_body (MATCH WHEN EMPTY) / default_body (DEFAULT): [] = empty arm.
        if getattr(stmt, "none_body", None) == []:
            findings.append((_W_MATCH, f, line))
        if getattr(stmt, "default_body", None) == []:
            findings.append((_W_MATCH, f, line))

    elif t == "TryStmt":
        for cc in getattr(stmt, "catch_clauses", None) or []:
            if _is_empty(getattr(cc, "body", None)):
                findings.append((_W_RECOVER, f, line))
        if getattr(stmt, "finally_body", None) == []:
            findings.append((_W_FINALLY, f, line))

    elif t == "BlockStmt":
        if _is_empty(getattr(stmt, "body", None)):
            findings.append((_W_ANON, f, line))


def _method_bodies(cls) -> list:
    """Every executable body on a class: INIT(s) + methods. (Empty method /
    INIT bodies are legitimate stubs and are NOT flagged — only the inner
    control-flow constructs are.)"""
    bodies = []
    init = getattr(cls, "init", None)
    if init is not None:
        bodies.append(getattr(init, "body", None) or [])
    for ei in getattr(cls, "extra_inits", None) or []:
        bodies.append(getattr(ei, "body", None) or [])
    for m in getattr(cls, "methods", None) or []:
        bodies.append(getattr(m, "body", None) or [])
    return bodies


def diagnose_empty_blocks(program: "object", src: str = "", index=None) -> None:
    """Fire W10060–W10066 on every empty control-flow block body in the module.

    Two run contexts (the analyzer convention): a real compile routes each
    finding through `ces._ces.report_warning`; the pass-unit harness runs with
    `ces._ces is None` and the contract is to RAISE a `ValueError` naming the
    fired `W####` codes."""
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []
    for c in getattr(program, "classes", None) or []:
        c_src = getattr(c, "source_file", "") or source
        # Empty METHOD body → W10067 (supersedes the retired parser W10001).
        # NOT fired for ABSTRACT methods (no impl by design) or AUTO methods
        # (compiler-generated body), nor for INIT (an empty constructor is
        # legitimate). A None body is a bodyless declaration, not an empty {}.
        for m in getattr(c, "methods", None) or []:
            if getattr(m, "is_abstract", False) or getattr(m, "is_auto", False):
                continue
            mbody = getattr(m, "body", None)
            if isinstance(mbody, list) and len(mbody) == 0:
                m_src = getattr(m, "source_file", "") or c_src
                findings.append((_W_METHOD, m_src, getattr(m, "line", 0)))
        # DEAD-CANDIDATE 2026-10-10 — the INIT-and-METHOD statement walk, replaced below.
        # for body in _method_bodies(c):
        #     for stmt in _iter_method_stmts_in_order(body):
        #         _check_stmt(stmt, findings, c_src)
    # Every block-bearing statement in every executable body — CONVERSIONS
    # operators, CLEANUP and lambda bodies included, which the INIT-and-METHOD
    # walk above never reached (Phase 7 of 11, step 16).
    index = index_for(program, index, source)
    for entry, _owner, c in owned(
        index,
        ("IfStmt", "MatchStmt", "ValueMatchStmt", "TryStmt", "BlockStmt")
        + tuple(sorted(_LOOP_TYPES)),
    ):
        _check_stmt(entry.node, findings, getattr(c, "source_file", "") or source)

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join(f"W{code}" for code, _f, _ln in findings)
        raise ValueError(f"empty-block [{codes}]")
    # Real compile (lint mode): report every finding. report_warning does not
    # raise in build mode; in lint mode it may raise LintBudgetExceeded at the
    # --max-issues cap — let that propagate to the driver's lint gate.
    for code, f, line in findings:
        ces._ces.report_warning(code, f, line, 0)
