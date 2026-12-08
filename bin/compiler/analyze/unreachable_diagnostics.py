# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/unreachable_diagnostics.py — unreachable-code detector
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.unreachable_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire E4001 on a statement that can never execute because the statement
#   directly before it in the same block unconditionally diverges — a RETURN,
#   THROW/PANIC, UNREACHABLE!, BREAK, or CONTINUE. A genuine logic bug, so it is
#   a build-blocking ERROR (not advisory) — like Rust/Swift.
#
#   CORE pass (runs in every build), superseding the old parser-fired W10003
#   warning that covered only dead code after RETURN. Conservative by design:
#   it fires ONLY on a direct terminator statement followed by more code in the
#   same block — no compound branch analysis (an IF whose every arm returns is
#   NOT treated as a terminator here), because a false positive on an error
#   wrongly breaks a build. `definite_return_diagnostics` owns the dual concern
#   (a non-void method that can fall through, E1119).
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.unreachable_diagnostics — fire E4001 on code that follows
an unconditional terminator (RETURN/THROW/UNREACHABLE!/BREAK/CONTINUE)."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.control_flow_scope import body_owner, index_for

# Statement nodes that unconditionally leave the current block: control never
# reaches the statement after one of these. (Compound forms like an IF whose
# arms all return are intentionally excluded — see the conservative-scope note.)
_TERMINATORS = frozenset(
    {
        "ReturnStmt",
        "PanicStmt",
        "RaiseStmt",
        "MultiReturnStmt",
        "UnreachableStmt",
        "BreakStmt",
        "ContStmt",
    }
)


def _first_terminator(block) -> int:
    """Position of the first terminator in a statement list, or -1."""
    for i, s in enumerate(block):
        if type(s).__name__ in _TERMINATORS:
            return i
    return -1


def _is_live(index, entry, owner) -> bool:
    """True when nothing on the path from `entry` up to its body `owner` follows
    a terminator in its own list — so `entry` itself can run, and dead code
    nested inside dead code is reported once, at the outermost dead statement."""
    current = entry
    while current is not None and current.node is not owner:
        if current.container is not None and current.position is not None:
            first = _first_terminator(current.container)
            if 0 <= first < current.position:
                return False
        current = index.entry_of(current.parent) if current.parent is not None else None
    return current is not None


def diagnose_unreachable(program: "object", src: str = "", index=None) -> None:
    """Fire E4001 on every statement that directly follows an unconditional
    terminator in its block — in every executable body (METHODs, INITs,
    CONVERSIONS operators, CLEANUP), every block within it, at any depth.

    Two run contexts (the analyzer convention): a real compile routes each
    offender through `ces._ces.report_error` (stop_compilation default, caught
    per-offender so the whole program's offenders surface); the pass-unit
    harness runs with `ces._ces is None` and RAISES a `ValueError` naming the
    fired codes.

    Phase 7 of 11, step 3: the terminators come from the node index, so a block
    the old walker's field list did not name (an IF's THEN arm, a MATCH arm, a
    CONVERSIONS operator body, a CLEANUP block) is checked like any other."""
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []
    index = index_for(program, index, source)
    for entry in index.nodes_of_kind(_TERMINATORS):
        owner = body_owner(index, entry)
        if owner is None or entry.container is None or entry.position is None:
            continue
        if not _is_live(index, entry, owner):
            continue
        block = entry.container
        if _first_terminator(block) != entry.position or entry.position + 1 >= len(block):
            continue
        dead = block[entry.position + 1]
        f = getattr(dead, "source_file", "") or entry.source_file or source
        findings.append((f, getattr(dead, "line", getattr(entry.node, "line", 0))))

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join("E4001" for _ in findings)
        raise ValueError(f"unreachable [{codes}]")
    from compiler.common.ces import RecoverableError

    for f, line in findings:
        try:
            ces._ces.report_error(4001, f, line, 0)
        except RecoverableError:
            continue


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walker this pass used before
# the node index (compiler stage restructure, Phase 7 of 11, step 3). Replaced,
# not merely unused: the pass now reads its statements from `ctx.node_index`
# (common/ast_node_index) scoped by `analyze/control_flow_scope`. Kept, commented
# out, until a clean full-suite run — then removed on Brian's call
# (comment-out-before-delete).
#
#     def _sub_blocks(stmt):
#         """Yield each immediate child block (a list of statements) owned by `stmt`."""
#         for attr in ("body", "else_body", "finally_body", "none_body",
#                      "default_body", "if_body"):
#             sub = getattr(stmt, attr, None)
#             if isinstance(sub, list):
#                 yield sub
#         ic = getattr(stmt, "if_clause", None)
#         if ic is not None and isinstance(getattr(ic, "body", None), list):
#             yield ic.body
#         for coll in ("elif_clauses", "when_clauses", "catch_clauses"):
#             for clause in getattr(stmt, coll, None) or []:
#                 if isinstance(getattr(clause, "body", None), list):
#                     yield clause.body
#
#     def _walk_block(stmts, findings: list, fallback_src: str) -> None:
#         """Recurse reachable statements; report the first statement that follows a
#         direct terminator in this block, then stop (the rest of the block is dead)."""
#         for i, s in enumerate(stmts):
#             for sub in _sub_blocks(s):
#                 _walk_block(sub, findings, fallback_src)
#             if type(s).__name__ in _TERMINATORS:
#                 if i + 1 < len(stmts):
#                     dead = stmts[i + 1]
#                     f = getattr(dead, "source_file", "") or fallback_src
#                     findings.append((f, getattr(dead, "line",
#                                                 getattr(s, "line", 0))))
#                 return  # everything after a terminator is unreachable
#
#     def _bodies(cls):
#         """Every executable body on a class: INIT(s) + methods."""
#         init = getattr(cls, "init", None)
#         if init is not None:
#             yield getattr(init, "body", None) or []
#         for ei in getattr(cls, "extra_inits", None) or []:
#             yield getattr(ei, "body", None) or []
#         for m in getattr(cls, "methods", None) or []:
#             yield getattr(m, "body", None) or []
