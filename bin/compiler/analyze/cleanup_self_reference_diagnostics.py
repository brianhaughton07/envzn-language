# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cleanup_self_reference_diagnostics.py — CLEANUP-scope REFERENCE read
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.cleanup_self_reference_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Reject reads of SELF's REFERENCE fields inside CLEANUP blocks. By
#   the Path-1A destructor ordering (ENVZN_CONSTITUTION.md §Memory
#   Model > CLEANUP), `_ev_unique` flips its control block's `alive`
#   flag to false *before* CLEANUP runs, so any read through a
#   `_ev_weak<SELF>` inside CLEANUP always observes EMPTY — the read is
#   dead code by construction.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `diagnose_cleanup_self_reference(program)` is the single public
#   entry. For each class with a CLEANUP body, it builds the set of
#   REFERENCE-typed field names on that class and walks every expression
#   in the CLEANUP block. The first `FieldAccess(SelfRef, X)` where X is
#   in the REFERENCE-field set fires E2076 fatal.
#
#   The walk visits the common expression-bearing statement attributes
#   (`expr`, `cond`, `iterable`, `rhs`, …) and recurses through every
#   compound-statement body (`then_body`, `else_body`, MATCH arms, TRY
#   handlers, …). Sub-expression recursion covers MethodCallExpr args,
#   FieldAccess chains, IndexExpr, BinaryExpr / UnaryExpr, CreateExpr
#   args, and IsValidExpr targets — wide enough to catch the read no
#   matter how it's wrapped.
#
#   Diagnostics route through `ces._ces.report_fatal(2076, ...)` when
#   CES is live; pass-unit tests see the ValueError instead. The error
#   message names the offending field and explains the dead-code shape.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       diagnose_cleanup_self_reference(program)
#   ─ Helpers
#       _walk_stmts(stmts, ref_fields, source_file, class_name)
#       _walk_stmt(stmt, …)                  — dispatch over stmt attrs
#       _walk_expr(expr, …)                  — fires E2076; recurses children
# ─────────────────────────────────────────────────────────────────────────────
"""CLEANUP-scope self-REFERENCE rejection (E2076).

Phase 2.8 of the Path-1A memory-model rework. The constitution
(§Memory Model > CLEANUP) specifies the destructor ordering:

  1. `_ev_unique` flips its control block's `alive` flag to false
     (with release ordering).
  2. The developer-defined `CLEANUP` block runs.
  3. Member fields are destructed in reverse declaration order.

Consequence: any read through a `_ev_weak<SELF>` inside CLEANUP always
observes EMPTY, because the alive flag has already flipped before
CLEANUP began. Reading SELF's REFERENCE fields inside CLEANUP is dead
code by construction.

The analyzer rejects this pattern at compile time. The error message
points the dev at the dead-code shape; the EMPTY arm is the only path
that ever executes, so the read serves no purpose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ces import file_of
from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common.ast_nodes import SelfRef
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walker below:
# FieldAccess, MethodCallExpr, IndexExpr, BinaryExpr, UnaryExpr, CreateExpr, IsValidExpr

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_cleanup_self_reference(program: "Program", index=None) -> None:
    """For each class with a CLEANUP block, check every expression in the
    block and fire E2076 on any mention of a `REFERENCE`-typed field of SELF —
    the read always observes EMPTY post-CLEANUP-entry.

    Every `.field` read in a CLEANUP body, off the shared node index (Phase 7
    step 5). The walk this replaces named its block fields and missed IF, MATCH,
    VALUE MATCH and RECOVER arms, and most expression kinds (a lambda, a format
    argument, an INTO conversion)."""
    source_file = getattr(program, "source_file", "")
    ref_fields_by_class: dict = {}
    for c in program.classes:
        ref_fields_by_class[c.name] = {
            f.name for f in (c.fields or []) if getattr(f, "is_reference", False)
        }
    for entry, owner, c in owned(index_for(program, index, source_file), "FieldAccess"):
        if owner is not c:
            continue  # not a CLEANUP body
        expr = entry.node
        if not (
            isinstance(expr.obj, SelfRef) and expr.field in ref_fields_by_class.get(c.name, ())
        ):
            continue
        line = getattr(expr, "line", 0) or 0
        if ces._ces:
            ces._ces.report_fatal(
                2076,
                file_of(expr) or entry.source_file or source_file,
                line,
                getattr(expr, "col", 0) or 0,
                at=expr,
            )
        raise ValueError(
            f"line {line}: CLEANUP body of `{c.name}` reads "
            f"REFERENCE field `{expr.field}` — that read always observes "
            f"EMPTY because the alive flag has already flipped. See "
            f"E2076."
        )


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled CLEANUP walker E2076 used before the node
# index (Phase 7 step 5). Replaced by `control_flow_scope.owned`; remove after a clean
# full-suite run.
# def diagnose_cleanup_self_reference(program: "Program") -> None:
#     """For each class with a CLEANUP block, walk every expression in
#     the block and fire E2076 on any mention of a `REFERENCE`-typed
#     field of SELF — the read always observes EMPTY post-CLEANUP-entry.
#     """
#     source_file = getattr(program, "source_file", "")
#     for c in program.classes:
#         cleanup = getattr(c, "cleanup", None)
#         if not cleanup:
#             continue
#         ref_field_names = {
#             f.name for f in (c.fields or [])
#             if getattr(f, "is_reference", False)
#         }
#         if not ref_field_names:
#             continue
#         _walk_stmts(cleanup, ref_field_names, source_file, c.name)
#
#
# def _walk_stmts(stmts, ref_fields, source_file, class_name) -> None:
#     """Dispatch each statement in the list to `_walk_stmt`."""
#     for s in stmts:
#         _walk_stmt(s, ref_fields, source_file, class_name)
#
#
# def _walk_stmt(stmt, ref_fields, source_file, class_name) -> None:
#     """Visit every expression-bearing attribute and every nested block on
#     `stmt`, recursing into sub-expressions and sub-blocks."""
#     for attr in ("expr", "init", "cond", "from_expr", "to_expr", "step",
#                  "iterable", "rhs", "scrutinee", "message"):
#         e = getattr(stmt, attr, None)
#         if e is not None and not isinstance(e, list):
#             _walk_expr(e, ref_fields, source_file, class_name,
#                         getattr(stmt, "line", 0))
#     for attr in ("args", "values", "exprs"):
#         items = getattr(stmt, attr, None)
#         if items:
#             for e in items:
#                 _walk_expr(e, ref_fields, source_file, class_name,
#                             getattr(stmt, "line", 0))
#     for attr in ("body", "then_body", "else_body", "stmts", "cases",
#                  "arms", "block", "finally_body"):
#         items = getattr(stmt, attr, None)
#         if isinstance(items, list):
#             _walk_stmts(items, ref_fields, source_file, class_name)
#
#
# def _walk_expr(expr, ref_fields, source_file, class_name, stmt_line) -> None:
#     if expr is None:
#         return
#     # Direct check: FieldAccess(SelfRef, X) where X is REFERENCE field.
#     if (isinstance(expr, FieldAccess)
#             and isinstance(expr.obj, SelfRef)
#             and expr.field in ref_fields):
#         line = getattr(expr, "line", 0) or stmt_line
#         if ces._ces:
#             # `expr` is the `.field` read whose referent is already EMPTY.
#             ces._ces.report_fatal(2076, file_of(expr) or source_file, line,
#                                   getattr(expr, "col", 0) or 0, at=expr)
#         raise ValueError(
#             f"line {line}: CLEANUP body of `{class_name}` reads "
#             f"REFERENCE field `{expr.field}` — that read always observes "
#             f"EMPTY because the alive flag has already flipped. See "
#             f"E2076."
#         )
#     # Recurse into sub-expressions.
#     if isinstance(expr, MethodCallExpr):
#         _walk_expr(expr.obj, ref_fields, source_file, class_name, stmt_line)
#         for a in (expr.args or []):
#             _walk_expr(a, ref_fields, source_file, class_name, stmt_line)
#     elif isinstance(expr, FieldAccess):
#         _walk_expr(expr.obj, ref_fields, source_file, class_name, stmt_line)
#     elif isinstance(expr, IndexExpr):
#         _walk_expr(expr.obj, ref_fields, source_file, class_name, stmt_line)
#         _walk_expr(expr.index, ref_fields, source_file, class_name, stmt_line)
#     elif isinstance(expr, BinaryExpr):
#         _walk_expr(expr.left, ref_fields, source_file, class_name, stmt_line)
#         _walk_expr(expr.right, ref_fields, source_file, class_name, stmt_line)
#     elif isinstance(expr, UnaryExpr):
#         _walk_expr(expr.expr, ref_fields, source_file, class_name, stmt_line)
#     elif isinstance(expr, CreateExpr):
#         for a in (expr.args or []):
#             _walk_expr(a, ref_fields, source_file, class_name, stmt_line)
#     elif isinstance(expr, IsValidExpr):
#         _walk_expr(expr.expr, ref_fields, source_file, class_name, stmt_line)
