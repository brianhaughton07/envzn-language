# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_block_diagnostics.py — inline FOREIGN { } removal gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_block_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   An inline `FOREIGN { <raw C++> }` block is the one native passthrough that
#   bypasses the `allows_foreign` opt-in — any `.ev` in any module could inject
#   arbitrary C++ (or machine code) with no manifest flag and no diagnostic.
#   #35 removes it: native code is reached through `FOREIGN BIND` against a
#   separately-compiled shim (SQLite / the kernel Process migration are the
#   worked examples). This pass makes an inline block a hard error — E3041 —
#   in EVERY module, kernel included (the kernel's last block, Process.ev,
#   migrated to FOREIGN BIND first). No `allows_foreign` / module exemption.
#
#   Lives in analyze/ (not the emitter) so it fires under both backends — the
#   accidental clang syntax-gate vanishes at the LLVM cutover, making this the
#   sole gate. Phase-separated; rejects before EvIR/emit run.
#
#   Both AST forms are caught: the statement form (`ForeignBlockStmt`, a bare
#   statement in a body) and the expression form (`ForeignBlockExpr`, nested in
#   any expression position). The block body is never inspected — its mere
#   presence is the error.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry (called from `analyze/pipeline_definition.build_pipeline()`)
#       diagnose_foreign_blocks(program, src="")
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.foreign_block_diagnostics — inline FOREIGN { } is removed.

Fires E3041 on any inline `FOREIGN { }` block (statement or expression form),
in any module. Native code is reached through `FOREIGN BIND` + a shim, never a
raw-C++ block. DESIGN_QUEUE #35.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import index_for
from compiler.common import ces
# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: AssignStmt, BinaryExpr, BlockStmt, ConcurrentStmt, CreateExpr, ExprStmt, FieldAccess, ForeignBlockExpr, ForeignBlockStmt, ForInStmt, IfStmt, IndexExpr, MatchStmt, MethodCallExpr, ParallelStmt, ReturnStmt, SelfAssignStmt, SynchronizedStmt, TryStmt, UnaryExpr, UnsafeStmt, VarDecl, WhenImplementsStmt, WhileStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

_CODE = 3041


def diagnose_foreign_blocks(program: "Program", src: str = "", index=None) -> None:
    """Fire E3041 on an inline `FOREIGN { }` block, statement or expression,
    ANYWHERE in the program. Universal — no module or `allows_foreign`
    exemption; inline blocks are removed everywhere.

    Order-free, so it reads the node index (Phase 7 of 11, step 14): every
    `ForeignBlockStmt` / `ForeignBlockExpr` the program holds. The walk this
    replaces started from METHODs, INITs and CLEANUP — never a CONVERSIONS
    operator — and descended through fields no node has (`MatchStmt.subject`,
    `WhenImplementsStmt.then_body`, `TryStmt.try_body` / `.catches`), skipping
    every loop but WHILE and FOR-IN, VALUE MATCH arms and a lambda's body. Every
    finding names its own file."""
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind(("ForeignBlockStmt", "ForeignBlockExpr")):
        _fire(getattr(entry.node, "line", 0), entry.source_file or src, at=entry.node)


# DEAD-CANDIDATE 2026-10-09 — the class-by-class walk replaced above (Phase 7 of
# 11, step 14); `_walk_stmts`, `_walk_stmt` and `_walk_expr` below are its only users.
# def diagnose_foreign_blocks(program: "Program", src: str = "") -> None:
#     """Walk every method / INIT / CLEANUP (and NAMESPACE free-function) body;
#     fire E3041 on an inline `FOREIGN { }` block. Universal — no module or
#     `allows_foreign` exemption; inline blocks are removed everywhere."""
#     for c in (getattr(program, "classes", None) or []):
#         for m in (getattr(c, "methods", None) or []):
#             _walk_stmts(getattr(m, "body", None) or [], src)
#         primary_init = getattr(c, "init", None)
#         if primary_init is not None:
#             _walk_stmts(getattr(primary_init, "body", None) or [], src)
#         for i in (getattr(c, "extra_inits", None) or []):
#             _walk_stmts(getattr(i, "body", None) or [], src)
#         _walk_stmts(getattr(c, "cleanup", None) or [], src)
#     # NAMESPACE / free-function hosts, if the program surfaces them separately.
#     for fn in (getattr(program, "functions", None) or []):
#         _walk_stmts(getattr(fn, "body", None) or [], src)


def _fire(line: int, src: str, at=None) -> None:
    if ces._ces:
        ces._ces.report_fatal(_CODE, src, line, at=at)
    else:
        raise ValueError(
            f"line {line}: inline FOREIGN {{ }} block is not permitted — reach "
            f"native code through FOREIGN BIND against a shim. See E3041."
        )


# DEAD-CANDIDATE 2026-10-09 — the walk the index read replaced (Phase 7 of 11, step 14).
# def _walk_stmts(stmts, src) -> None:
#     for s in (stmts or []):
#         _walk_stmt(s, src)
#
#
# def _walk_stmt(stmt, src) -> None:
#     if stmt is None:
#         return
#     if isinstance(stmt, ForeignBlockStmt):
#         _fire(getattr(stmt, "line", 0), src, at=stmt)
#         return
#     if isinstance(stmt, VarDecl):
#         _walk_expr(getattr(stmt, "init", None), src)
#         return
#     if isinstance(stmt, (AssignStmt, SelfAssignStmt)):
#         _walk_expr(getattr(stmt, "expr", None), src)
#         return
#     if isinstance(stmt, ExprStmt):
#         _walk_expr(getattr(stmt, "expr", None), src)
#         return
#     if isinstance(stmt, ReturnStmt):
#         _walk_expr(getattr(stmt, "expr", None), src)
#         return
#     if isinstance(stmt, IfStmt):
#         ic = getattr(stmt, "if_clause", None)
#         if ic is not None:
#             _walk_expr(getattr(ic, "cond", None), src)
#             _walk_stmts(getattr(ic, "body", None) or [], src)
#         for ec in (getattr(stmt, "elif_clauses", None) or []):
#             _walk_expr(getattr(ec, "cond", None), src)
#             _walk_stmts(getattr(ec, "body", None) or [], src)
#         _walk_stmts(getattr(stmt, "else_body", None) or [], src)
#         return
#     if isinstance(stmt, WhileStmt):
#         _walk_expr(getattr(stmt, "cond", None), src)
#         _walk_stmts(getattr(stmt, "body", None) or [], src)
#         return
#     if isinstance(stmt, ForInStmt):
#         _walk_expr(getattr(stmt, "iterable", None), src)
#         _walk_expr(getattr(stmt, "to_expr", None), src)
#         _walk_expr(getattr(stmt, "from_expr", None), src)
#         _walk_stmts(getattr(stmt, "body", None) or [], src)
#         return
#     if isinstance(stmt, MatchStmt):
#         _walk_expr(getattr(stmt, "subject", None), src)
#         for arm in (getattr(stmt, "when_clauses", None) or []):
#             _walk_stmts(getattr(arm, "body", None) or [], src)
#         return
#     if isinstance(stmt, WhenImplementsStmt):
#         _walk_stmts(getattr(stmt, "then_body", None) or [], src)
#         _walk_stmts(getattr(stmt, "else_body", None) or [], src)
#         return
#     if isinstance(stmt, TryStmt):
#         _walk_stmts(getattr(stmt, "try_body", None) or [], src)
#         for cl in (getattr(stmt, "catches", None) or []):
#             _walk_stmts(getattr(cl, "body", None) or [], src)
#         _walk_stmts(getattr(stmt, "finally_body", None) or [], src)
#         return
#     if isinstance(stmt, (UnsafeStmt, SynchronizedStmt, BlockStmt,
#                          ConcurrentStmt, ParallelStmt)):
#         _walk_stmts(getattr(stmt, "body", None) or [], src)
#         return
#
#
# def _walk_expr(expr, src) -> None:
#     if expr is None:
#         return
#     if isinstance(expr, ForeignBlockExpr):
#         _fire(getattr(expr, "line", 0), src, at=expr)
#         return
#     if isinstance(expr, FieldAccess):
#         _walk_expr(getattr(expr, "obj", None), src)
#         return
#     if isinstance(expr, MethodCallExpr):
#         _walk_expr(getattr(expr, "obj", None), src)
#         for a in (getattr(expr, "args", None) or []):
#             _walk_expr(a, src)
#         return
#     if isinstance(expr, IndexExpr):
#         _walk_expr(getattr(expr, "obj", None), src)
#         _walk_expr(getattr(expr, "index", None), src)
#         return
#     if isinstance(expr, BinaryExpr):
#         _walk_expr(getattr(expr, "left", None), src)
#         _walk_expr(getattr(expr, "right", None), src)
#         return
#     if isinstance(expr, UnaryExpr):
#         _walk_expr(getattr(expr, "expr", None), src)
#         return
#     if isinstance(expr, CreateExpr):
#         for a in (getattr(expr, "args", None) or []):
#             _walk_expr(a, src)
#         return
