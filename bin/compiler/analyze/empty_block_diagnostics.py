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
#   The flagship `envzn lint` advisory detector. Flags an empty `{ }` body on
#   every block-bearing control-flow construct — the motivating smell being `IF
#   (c) { … } ELSE { }` whose ELSE does nothing. A per-construct W-code
#   (W10060–W10067) so each can be tuned or suppressed independently from the
#   manifest `lint` block.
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
#   W10067  empty method body                         (I.H)
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.empty_block_diagnostics — fire W10060–W10067 on empty
control-flow block and method bodies. The flagship `envzn lint` advisory detector."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for, owned

# Per-construct W-codes.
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
        "NdForEachStmt",  # the N-D FOR was missing
    }
)


def _is_empty(body) -> bool:
    """Does:    tests whether a body is a block that is present but empty (`[]`).
    When:    _check_stmt, for each clause body it inspects.
    Expects: body: a statement list, or None for an absent clause (no ELSE, no FINALLY).
    Returns: True only for an empty list; False for None, so an absent clause never fires.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(body, list) and len(body) == 0


def _check_stmt(stmt, findings: list, fallback_src: str) -> None:
    """Does:    records each empty block that one statement owns directly.
    When:    diagnose_empty_blocks, for every block-bearing statement the node index holds.
    Expects: stmt: an IF, loop, MATCH, TRY or anonymous block statement. findings: the list to
             append to. fallback_src: the file to use when the node carries none.
    Returns: nothing.
    Mutates: findings, one (code, file, line) per empty block: W10060 IF / ELSE-IF body,
             W10061 ELSE, W10062 loop body, W10063 MATCH arm, W10064 RECOVER, W10065
             FINALLY, W10066 anonymous block.
    Fails:   appends nothing for any other statement kind, or when no body is empty.
    Errors:  never.

    Nested statements are visited separately, so this inspects only `stmt`'s own immediate
    bodies. The file is taken from the node's own `source_file` (set per node by the parser),
    so a multi-file module merge still points each finding at the right file.
    """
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


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: diagnose_empty_blocks reads
# the node index instead. Remove after a clean full run:
# def _method_bodies(cls) -> list:
#     """Does:    lists every executable body on a class: the INIT, extra INITs, then methods.
#     When:    no caller.
#     Expects: cls: a ClassDecl.
#     Returns: a list of statement lists; a missing body appears as [].
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     bodies = []
#     init = getattr(cls, "init", None)
#     if init is not None:
#         bodies.append(getattr(init, "body", None) or [])
#     for ei in getattr(cls, "extra_inits", None) or []:
#         bodies.append(getattr(ei, "body", None) or [])
#     for m in getattr(cls, "methods", None) or []:
#         bodies.append(getattr(m, "body", None) or [])
#     return bodies


def diagnose_empty_blocks(program: "object", src: str = "", index=None) -> None:
    """Does:    warns on every empty method body (W10067) and every empty control-flow block
             (W10060-W10066) in the module.
    When:    the `empty_block` lint pass, only under `envzn lint` (pipeline_definition);
             tests/test_lint_detectors.py, tests/test_style_family_reach.py.
    Expects: program: the analyzed Program. src: its source file, or "". index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when nothing is empty. An ABSTRACT or AUTO method, an INIT, and a
             bodyless declaration are never flagged.
    Errors:  each finding as a warning; at the --max-issues cap report_warning may raise
             LintBudgetExceeded, which propagates to the driver's lint gate. With no CES
             engine (the pass-unit harness), a ValueError naming every fired code.

    The block walk covers every executable body, CONVERSIONS operators, CLEANUP and lambda
    bodies included, which the old INIT-and-METHOD walk never reached.
    """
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
    # Every block-bearing statement in every executable body — CONVERSIONS
    # operators, CLEANUP and lambda bodies included.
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
