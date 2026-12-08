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

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


_PENDING_WARNINGS: list[str] = []

# Source path of the class currently being walked — set per-class in
# `diagnose_style` so `_fire_warning` can give every warning a real
# `file:line` (warnings used to emit with an empty file). Module-level,
# matching the existing `_PENDING_WARNINGS` test-accumulation pattern.
_CURRENT_SRC: str = ""


def diagnose_style(program: "Program", index=None) -> None:
    """Does:    runs the cohort C10b syntax-only style warnings: inheritance depth (W10044) per
             class, constant boolean operands (W10006) and calls to a DEPRECATED method (W10010) in
             every executable body, lambdas included.
    When:    the analyzer pipeline's style pass (pipeline_definition). Same test-mode accumulation
             pattern as `usage_scan_diagnostics`.
    Expects: program: the analyzed Program, with its symbol tables. index: the shared node index, or
             None to build one.
    Returns: nothing.
    Mutates: clears and then fills _PENDING_WARNINGS (test mode only); sets _CURRENT_SRC to each
             class's source file so every warning names its real file.
    Fails:   skips a synthesized archetype class, a stand-in whose findings are the archetype
             round's; an instance is checked in full. Without symbol tables only
             W10006 can fire. A RecoverableError from one check is caught and the walk goes on.
    Errors:  W10044, W10006, W10010, each a warning. With no CES engine (test mode), one ValueError
             joining every pending warning message, at the end.
    """
    global _CURRENT_SRC
    _PENDING_WARNINGS.clear()
    tables = getattr(program, "symbols", None)
    classes_by_name = tables.classes if tables else {}
    h = (tables.hierarchy or build_type_hierarchy(tables)) if tables else None
    prog_src = getattr(program, "source_file", "") or ""
    from compiler.common.ces import RecoverableError

    for c in program.classes:
        # An instance is checked in full; CES reports a finding once per place, so a template
        # line every instance shares is reported once. A synthesized archetype
        # is a stand-in, not code: its findings are the archetype round's.
        if c.is_archetype:
            continue
        # Per-class source so module-mode warnings point at the actual .ev
        # file (the merged program.source_file is empty in module builds).
        _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
        try:
            _check_inheritance_depth(c, h)
        except RecoverableError:
            pass
    # W10006 / W10010 are per-node checks with no order and no scope to carry, so
    # they read every BinaryExpr and MethodCallExpr off the node index, in every
    # executable body, lambdas included.
    index = index_for(program, index, prog_src)
    for entry, _owner, c in owned(index, ("BinaryExpr", "MethodCallExpr")):
        if getattr(c, "is_archetype", False):  # an archetype stand-in; instances are checked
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
    """Does:    warns, W10044, when a class's EXTENDS chain is 4 or more levels deep (the class
             itself counts as depth 1).
    When:    diagnose_style, once per class.
    Expects: c: the ClassDecl. h: the owned type hierarchy, or None.
    Returns: nothing.
    Mutates: _PENDING_WARNINGS in test mode (through _fire_warning).
    Fails:   does nothing when `h` is None. Cross-module or unresolved ancestors halt the walk (they
             are the tail of `class_ancestors`), so the depth counts only what is locally known.
    Errors:  W10044, a warning.
    """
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


def _check_boolean_tautology(e: BinaryExpr) -> None:
    """Does:    warns, W10006, when a logical AND/OR (`AND`, `OR`, `&&`, `||`) has two boolean
             literals as operands: its value is statically known.
    When:    diagnose_style, on every BinaryExpr in an executable body.
    Expects: e: the BinaryExpr.
    Returns: nothing.
    Mutates: _PENDING_WARNINGS in test mode (through _fire_warning).
    Fails:   does nothing for any other operator or operand. Conservative: it does not constant-fold
             richer expressions (`5 > 0`, `x AND x`); those need expr_typing reasoning.
    Errors:  W10006, a warning.
    """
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
    """Does:    warns, W10010, when a method call's name matches a method that any known class
             declares `DEPRECATED`, quoting the deprecation message when it has one.
    When:    diagnose_style, on every MethodCallExpr in an executable body.
    Expects: call: the MethodCallExpr. classes_by_name: the symbol tables' classes by name.
    Returns: nothing.
    Mutates: _PENDING_WARNINGS in test mode (through _fire_warning).
    Fails:   does nothing for a call with no method name, or one no class declares deprecated; warns
             at most once per call.
    Errors:  W10010, a warning.

    The receiver is not resolved: if any known class declares a deprecated method of
    this name, the call is flagged. This trades some precision for simplicity; the
    resulting false-positive rate is acceptable for a warning.
    """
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
    """Does:    reports a style warning, or holds its message when no CES engine is active.
    When:    the three _check_* functions. Same convention as
             `usage_scan_diagnostics._fire_warning`.
    Expects: code: the warning number. message: the text kept in test mode. line: its line; the file
             is _CURRENT_SRC.
    Returns: nothing.
    Mutates: appends `message` to _PENDING_WARNINGS when there is no engine, for the single batched
             ValueError at the end of `diagnose_style`.
    Fails:   never.
    Errors:  W<code> through the engine, a warning; the engine's own SystemExit when the user
             answers N or X to it propagates.
    """
    if ces._ces:
        ces._ces.report_warning(code, _CURRENT_SRC, line, 0)
    else:
        _PENDING_WARNINGS.append(message)
