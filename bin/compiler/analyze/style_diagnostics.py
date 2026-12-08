# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/style_diagnostics.py — syntax-only style warnings
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.style_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   CES gate cohort C10b — style warnings that need only AST shape
#   (no usage-scan, no CFG, no STATUS-flow). Each fires as a warning
#   in production via `_ces.report_warning`, or as a single
#   `ValueError` batch in test mode so `bin/tests/harness.py` can
#   extract codes via `_CODE_RE`.
#
# ── Codes wired ──────────────────────────────────────────────────────────────
#   W10006  Boolean expression has statically-known value (literal
#           AND / OR over two BoolLit operands — `TRUE AND FALSE`
#           etc.). Narrow: only fires on BoolLit ⊕ BoolLit; richer
#           constant-fold (`5 > 0`) is deferred — that needs
#           `expr_typing` reasoning on numeric literals.
#   W10010  Deprecated method called. Fires at every MethodCallExpr
#           whose target method (resolved via the receiver's class
#           in `program.symbols.classes`) has `is_deprecated`
#           set to a non-None deprecation message.
#   W10044  Inheritance chain ≥ 4 levels deep. Walks EXTENDS chain
#           via `program.symbols.classes` with a visited-set; fires
#           on the deepest class.
# ─────────────────────────────────────────────────────────────────────────────
"""Syntax-only style warnings (C10b)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common import ces
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.common.ast_nodes import BinaryExpr, BoolLit, MethodCallExpr
# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: UnaryExpr, FieldAccess, IndexExpr, ArrayLit, CreateExpr

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


_PENDING_WARNINGS: list[str] = []

# Source path of the class currently being walked — set per-class in
# `diagnose_style` so `_fire_warning` can give every warning a real
# `file:line` (warnings used to emit with an empty file). Module-level,
# matching the existing `_PENDING_WARNINGS` test-accumulation pattern.
_CURRENT_SRC: str = ""


def diagnose_style(program: "Program", index=None) -> None:
    """Public entry for cohort C10b style warnings. Same test-mode
    accumulation pattern as `usage_scan_diagnostics`."""
    global _CURRENT_SRC
    _PENDING_WARNINGS.clear()
    tables = getattr(program, "symbols", None)
    classes_by_name = tables.classes if tables else {}
    h = (tables.hierarchy or build_type_hierarchy(tables)) if tables else None  # Phase 2b
    prog_src = getattr(program, "source_file", "") or ""
    from compiler.common.ces import RecoverableError

    for c in program.classes:
        # An instance is checked in full (Brian, 2026-10-15, superseding §6.4's
        # 2026-09-14 skip); CES reports a finding once per place, so a template
        # line every instance shares is reported once. A synthesized archetype
        # (§6.7) is a stand-in, not code: its findings are the archetype round's.
        if c.is_archetype:
            continue
        # Per-class source so module-mode warnings point at the actual .ev
        # file (the merged program.source_file is empty in module builds).
        _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
        try:
            _check_inheritance_depth(c, h)
        except RecoverableError:
            pass
    # DEAD-CANDIDATE 2026-10-10 — the per-class INIT / METHOD walk replaced below.
    #     all_inits = []
    #     if c.init is not None:
    #         all_inits.append(c.init)
    #     all_inits.extend(getattr(c, "extra_inits", []) or [])
    #     for ii in all_inits:
    #         try:
    #             _walk_for_style(ii.body, classes_by_name)
    #         except RecoverableError:
    #             pass
    #     for m in c.methods:
    #         try:
    #             _walk_for_style(m.body, classes_by_name)
    #         except RecoverableError:
    #             pass
    # W10006 / W10010 are per-node checks with no order and no scope to carry, so
    # they read every BinaryExpr and MethodCallExpr off the node index, in every
    # executable body, lambdas included (Phase 7 of 11, step 16). The walk this
    # replaces read METHOD and INIT bodies only, through a hand-kept list of
    # statement fields and expression shapes: an operator, CLEANUP, a lambda, a
    # WHEN IMPLEMENTS arm, a SYNCHRONIZED mutex and every expression it did not
    # list (a conversion's operand, a format argument nested in one) went unseen.
    index = index_for(program, index, prog_src)
    for entry, _owner, c in owned(index, ("BinaryExpr", "MethodCallExpr")):
        if getattr(c, "is_archetype", False):  # §6.7 stand-in; instances are checked
            continue
        _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
        try:
            if entry.kind == "BinaryExpr":
                _check_boolean_tautology(entry.node)
            else:
                _check_deprecated_method(entry.node, classes_by_name)
        except RecoverableError:
            pass
    if _PENDING_WARNINGS:
        raise ValueError(" / ".join(_PENDING_WARNINGS))


# ── W10044 — deep inheritance ────────────────────────────────────────


def _check_inheritance_depth(c: "ClassDecl", h) -> None:
    """W10044: fire when the EXTENDS chain length is ≥ 4 (the class
    itself counts as depth 1; an ancestor walk that adds 3 more is
    depth 4). Cross-module / unresolved ancestors halt the walk (they
    are the tail of `class_ancestors`); depth measured against what's
    locally known. Phase 2b: chain length via the owned hierarchy."""
    if h is None:
        return
    depth = 1 + len(h.class_ancestors(c.name))
    if depth >= 4:
        _fire_warning(
            10044,
            f"[W10044] Class `{c.name}` inheritance chain is "
            f"4+ levels deep — deep hierarchies are hard "
            f"to reason about; consider composition.",
            getattr(c, "line", 0) or 0,
        )


# ── W10006 / W10010 — expression-level checks ────────────────────────

# DEAD-CANDIDATE 2026-10-10 — superseded by the index read in `diagnose_style`.
# def _walk_for_style(stmts: list, classes_by_name: dict) -> None:
#     """Walk every statement body, recurse into nested blocks, and
#     fire expression-level style warnings on visited expression
#     subtrees."""
#     for s in stmts:
#         for attr in ("expr", "init", "cond", "from_expr", "to_expr",
#                      "step", "iterable", "rhs", "scrutinee", "message"):
#             e = getattr(s, attr, None)
#             if e is not None and not isinstance(e, list):
#                 _walk_style_expr(e, classes_by_name)
#         for attr in ("args", "values", "exprs"):
#             items = getattr(s, attr, None)
#             if items:
#                 for e in items:
#                     _walk_style_expr(e, classes_by_name)
#         # Nested blocks.
#         for attr in ("body", "else_body", "none_body", "finally_body"):
#             block = getattr(s, attr, None)
#             if isinstance(block, list):
#                 _walk_for_style(block, classes_by_name)
#         if_clause = getattr(s, "if_clause", None)
#         if if_clause is not None:
#             inner = getattr(if_clause, "body", None)
#             if isinstance(inner, list):
#                 _walk_for_style(inner, classes_by_name)
#             cond = getattr(if_clause, "cond", None)
#             if cond is not None:
#                 _walk_style_expr(cond, classes_by_name)
#         for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#             clauses = getattr(s, attr, None)
#             if clauses:
#                 for cl in clauses:
#                     inner = getattr(cl, "body", None)
#                     if isinstance(inner, list):
#                         _walk_for_style(inner, classes_by_name)
#                     cond = getattr(cl, "cond", None)
#                     if cond is not None:
#                         _walk_style_expr(cond, classes_by_name)
#
#
# def _walk_style_expr(expr, classes_by_name: dict) -> None:
#     if expr is None:
#         return
#     if isinstance(expr, BinaryExpr):
#         _check_boolean_tautology(expr)
#         _walk_style_expr(expr.left, classes_by_name)
#         _walk_style_expr(expr.right, classes_by_name)
#         return
#     if isinstance(expr, UnaryExpr):
#         _walk_style_expr(expr.expr, classes_by_name)
#         return
#     if isinstance(expr, MethodCallExpr):
#         _check_deprecated_method(expr, classes_by_name)
#         _walk_style_expr(expr.obj, classes_by_name)
#         for a in (expr.args or []):
#             _walk_style_expr(a, classes_by_name)
#         return
#     if isinstance(expr, FieldAccess):
#         _walk_style_expr(expr.obj, classes_by_name)
#         return
#     if isinstance(expr, IndexExpr):
#         _walk_style_expr(expr.obj, classes_by_name)
#         _walk_style_expr(expr.index, classes_by_name)
#         return
#     if isinstance(expr, CreateExpr):
#         for a in (expr.args or []):
#             _walk_style_expr(a, classes_by_name)
#         return
#     if isinstance(expr, ArrayLit):
#         for e in (expr.elements or []):
#             _walk_style_expr(e, classes_by_name)
#         return


def _check_boolean_tautology(e: BinaryExpr) -> None:
    """W10006: fire on BinaryExpr where the op is logical AND/OR
    and both operands are BoolLit — the result is statically known.
    Conservative: doesn't try to constant-fold richer expressions
    (`5 > 0`, `x AND x` etc.). Those need expr_typing reasoning."""
    if e.op not in {"AND", "OR", "&&", "||"}:
        return
    if not isinstance(e.left, BoolLit) or not isinstance(e.right, BoolLit):
        return
    _fire_warning(
        10006,
        f"[W10006] Boolean expression `{e.left.value} {e.op} "
        f"{e.right.value}` has a statically-known value.",
        getattr(e, "line", 0) or 0,
    )


def _check_deprecated_method(call: MethodCallExpr, classes_by_name: dict) -> None:
    """W10010: fire when a MethodCallExpr targets a method whose
    enclosing class declares it `DEPRECATED`. The receiver-class
    resolution is conservative — only `VarRef` / `FieldAccess`
    receivers whose static class can be guessed from the symbol
    table are checked. Cross-module receivers / generic receivers
    pass through silently.

    The fast path here only verifies the method name AGAINST the
    deprecated set across all known classes — i.e. if any class
    declares a deprecated method of this name, the call is flagged.
    This trades some precision for simplicity; the resulting false-
    positive rate is acceptable for a warning."""
    if not call.method:
        return
    # Collect deprecated method names across all known classes.
    for cls in classes_by_name.values():
        for m in getattr(cls, "methods", []) or []:
            if m.name != call.method:
                continue
            dep = getattr(m, "is_deprecated", None)
            if dep is None:
                continue
            _fire_warning(
                10010,
                f"[W10010] Method `{call.method}` is deprecated"
                + (f": {dep}" if isinstance(dep, str) else "")
                + ".",
                getattr(call, "line", 0) or 0,
            )
            return


# ── Dual-dispatch helper ─────────────────────────────────────────────


def _fire_warning(code: int, message: str, line: int) -> None:
    """Same convention as `usage_scan_diagnostics._fire_warning`:
    production routes through `_ces.report_warning`; test mode
    accumulates into `_PENDING_WARNINGS` for a single batched
    `ValueError` at the end of `diagnose_style`."""
    if ces._ces:
        ces._ces.report_warning(code, _CURRENT_SRC, line, 0)
    else:
        _PENDING_WARNINGS.append(message)
