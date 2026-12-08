# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/opaque_method_call_diagnostics.py — opaque-receiver method-call gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.opaque_method_call_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   V1 Part G — `opaque` is a type-erased opaque payload. Only two methods
#   are defined on a value of type `opaque`: `loaded()` and `clone()` (with the
#   statics `wrap` / `unwrap`, four in all, I.D.v (b)). Every other method call
#   on an opaque receiver — a local, parameter, field, `opaque[]` element or
#   call result — is rejected (E2078): the dev must `opaque[T]->unwrap(d)` the
#   value into a local or field of the concrete T before calling further methods.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body, threading a `dyn_locals` set
#   of names known to hold an opaque value. The set is seeded from any
#   method/INIT params declared `opaque`, augmented as `VarDecl` statements
#   bind further opaque locals, and consulted at every MethodCallExpr.
#
#   When a method call's receiver is a `VarRef` whose name is in
#   `dyn_locals`, or any receiver whose analyzed type is `opaque`, and the
#   called method isn't in the allow-list (`_ALLOWED_METHODS = {"loaded",
#   "clone"}`), the pass fires E2078 and aborts. Static template-call-site forms
#   (`opaque[T]->wrap` / `opaque[T]->unwrap`) are handled separately by
#   E2070 / E2071 / E2072 and do not appear as opaque-receiver calls here.
#
#   Per-branch local sets are copied at IF / WHILE / FOR / MATCH /
#   WHEN-IMPLEMENTS boundaries so bindings don't leak across siblings.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_opaque_method_calls(program)        — public entry
#   _seed_opaque_params(method)                  — collect opaque-typed params
#   _is_opaque_type(typeref)                     — bare `opaque` predicate
#   _walk_stmts(stmts, source_file, dyn_locals)  — recursive statement walker
#   _walk_stmt(stmt, source_file, dyn_locals)    — per-statement dispatch
#   _walk_expr(expr, source_file, dyn_locals)    — recursive expression walker
#   _receiver_is_opaque(expr, dyn_locals)        — opaque-VarRef predicate
#   _expr_line(expr)                             — line lookup with fallback
# ─────────────────────────────────────────────────────────────────────────────
"""Dynamic-receiver method-call diagnostic (E2078).

V1 Part G — `opaque` is a type-erased opaque payload. The only
operations defined on a `opaque` value are:

  - `->loaded()`   → boolean
  - `->clone()` → opaque  (a deep copy through the cloner captured at wrap)

Plus the static template-call-site form `opaque[T]->wrap(value)` /
`opaque[T]->unwrap(d)` (handled separately by E2070/E2071/E2072).

Any other method call on a value typed `opaque` is rejected with
E2078 — the dev must `unwrap` to the concrete T first, then call
methods on the recovered T.

The pass walks every method / INIT / CLEANUP body, tracking locals
declared `opaque` (or aliased to opaque via `:=` / `=`), and fires
on `<var>-><method>(...)` where method is not in the allow-list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.resolve_names import (
    ensure_expression_types_resolved,
    head_name,
    is_array_like,
)
from compiler.analyze.control_flow_scope import body_owner, index_for, owned, owner_params
from compiler.common.ast_node_index import group_by_node
from compiler.common.ast_nodes import VarRef, OpaqueReceiver
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walkers below:
# FieldAccess, MethodCallExpr, IndexExpr, BinaryExpr, UnaryExpr, CreateExpr, VarDecl,
# AssignStmt, IfStmt, WhileStmt, ForInStmt, ReturnStmt, MatchStmt, ExprStmt, BlockStmt,
# WhenImplementsStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


_ALLOWED_METHODS = frozenset({"loaded", "clone"})
# V1 Part G — the only static operations on `opaque[T]` (receiver is the
# synthetic OpaqueReceiver node). Any other static op (Bug #186) is rejected
# with E2104 here, before it reaches the emitter's defensive raise.
_STATIC_OPAQUE_OPS = frozenset({"wrap", "unwrap"})


def diagnose_opaque_method_calls(program: "Program", index=None) -> None:
    """Reject method calls on `opaque`-typed receivers when the method is not
    one of the three allowed forms (E2078), and static `opaque[T]->m()` calls
    other than wrap / unwrap (E2104).

    Every call in the program, off the shared node index (Phase 7 step 5). The
    walk this replaces read seven fields no node has (`IfStmt.then_body` /
    `condition`, `AssignStmt.value` / `target`, `ReturnStmt.values`,
    `MatchStmt.subject`, `WhenImplementsStmt.then_body`) and `BlockStmt.stmts`
    (it is `body`), so it saw local initialisers and expression statements and
    little else; INIT parameters were never seeded; every report named the
    program's first file."""
    src = getattr(program, "source_file", "") or ""
    index = index_for(program, index, src)
    # Each receiver's resolved type (Phase 8 of 11, step 9).
    resolved_types = ensure_expression_types_resolved(program, index)
    # Grouped by owner IDENTITY: an AST node is an unhashable dataclass.
    opaque_locals = group_by_node(
        [
            (owner, entry.node.name)
            for entry, owner, _c in owned(index, "VarDecl")
            if _is_opaque_type(getattr(entry.node, "type", None))
        ],
        key=lambda row: row[0],
    )
    for entry in index.nodes_of_kind("MethodCallExpr"):
        owner = body_owner(index, entry)
        names = set(_seed_opaque_params(owner)) if owner is not None else set()
        for key, rows in opaque_locals:
            if key is owner:
                names |= {name for _o, name in rows}
        _check_call(entry.node, entry.source_file or src, names, resolved_types)


def _seed_opaque_params(method) -> set[str]:
    """Method/INIT parameters typed `opaque` count as opaque locals."""
    out: set[str] = set()
    params = owner_params(method) if method is not None else []
    for p in params:
        ptype = getattr(p, "type", None)
        if ptype is not None and _is_opaque_type(ptype):
            out.add(p.name)
    return out


def _is_opaque_type(typeref) -> bool:
    """True iff `typeref` is the bare `opaque` primitive (not array)."""
    if typeref is None:
        return False
    name = getattr(typeref, "name", None)
    is_array = getattr(typeref, "is_array", False)
    return name == "opaque" and not is_array


def _check_call(
    expr, source_file: str, dyn_locals: set[str], resolved_types: "dict | None" = None
) -> None:
    """E2104 on a static `opaque[T]->m()` other than wrap / unwrap; E2078 on a
    call through any `opaque` receiver — a local or parameter, a field, an
    `opaque[]` element, a call's result — outside the allow-list."""
    if isinstance(expr.obj, OpaqueReceiver):
        method = getattr(expr, "method", "")
        if method not in _STATIC_OPAQUE_OPS:
            line = getattr(expr, "line", 0) or _expr_line(expr.obj)
            T = getattr(expr.obj, "type_arg", None)
            tname = getattr(T, "name", "T") if T is not None else "T"
            if ces._ces:
                ces._ces.report_fatal(2104, source_file, line, 0)
            raise ValueError(
                f"line {line}: static `opaque[{tname}]->{method}` is not "
                f"a valid operation — only `wrap` / `unwrap` are static "
                f"operations on opaque[T]. See E2104."
            )
        return
    if _receiver_is_opaque(expr.obj, dyn_locals, resolved_types):
        method = getattr(expr, "method", "")
        if method not in _ALLOWED_METHODS:
            line = getattr(expr, "line", 0) or _expr_line(expr.obj)
            if ces._ces:
                ces._ces.report_fatal(
                    2078,
                    source_file,
                    line,
                    getattr(expr, "col", 0) or 0,
                    at=expr,
                    detail=f"`{method}()` is not an opaque method; the value inside "
                    f"must be taken out first",
                )
            raise ValueError(
                f"line {line}: method `{method}()` called on a "
                f"`opaque` value — payload is opaque. Unwrap with "
                f"`opaque[T]->unwrap(d)` first. See E2078."
            )


def _receiver_is_opaque(expr, dyn_locals: set[str], resolved_types=None) -> bool:
    """True iff `expr` is an `opaque`: a known opaque-typed local or parameter by
    name, or any receiver whose analyzed type is `opaque` — a field
    (`.held->m()`), an `opaque[]` element (`shelf[0]->m()`), a call's result.
    The name check alone saw only the first, and the rest reached clang.
    `resolved_types` is the program's `expr_resolved_types` (Phase 8 step 9)."""
    if isinstance(expr, VarRef) and expr.name in dyn_locals:
        return True
    if not resolved_types:
        return False
    resolved = resolved_types.get(getattr(expr, "nid", None))
    return head_name(resolved) == "opaque" and not is_array_like(resolved)


def _expr_line(expr) -> int:
    """Walk receiver chain to find a non-zero `line` attribute (up to 8 hops)."""
    seen = 0
    cur = expr
    while cur is not None and seen < 8:
        ln = getattr(cur, "line", 0)
        if ln:
            return ln
        cur = getattr(cur, "obj", None)
        seen += 1
    return 0


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walkers E2078 / E2104 used before the node
# index (Phase 7 step 5). Replaced by `nodes_of_kind("MethodCallExpr")`; remove after a
# clean full-suite run.
# def diagnose_opaque_method_calls(program: "Program") -> None:
#     """Walk every method body and reject method calls on `opaque`-typed
#     receivers when the method is not one of the three allowed forms."""
#     source_file = getattr(program, "source_file", "")
#     for c in program.classes:
#         all_inits = []
#         if c.init is not None:
#             all_inits.append(c.init)
#         all_inits.extend(getattr(c, "extra_inits", []) or [])
#         for ii in all_inits:
#             _walk_stmts(ii.body, source_file, set())
#         for m in c.methods:
#             _walk_stmts(m.body, source_file, _seed_opaque_params(m))
#         cleanup = getattr(c, "cleanup", None)
#         if cleanup is not None:
#             body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
#             _walk_stmts(body or [], source_file, set())
#
# def _walk_stmts(stmts, source_file: str, dyn_locals: set[str]) -> None:
#     """Recurse through a list of statements, threading the opaque-local set."""
#     if not stmts:
#         return
#     # Scoping: vars declared in this block don't leak out, but we treat
#     # the body linearly (good enough — Envzn has block scope but no
#     # name shadowing of a different type for the same name in V1).
#     for s in stmts:
#         _walk_stmt(s, source_file, dyn_locals)
#
#
# def _walk_stmt(stmt, source_file: str, dyn_locals: set[str]) -> None:
#     """Update `dyn_locals` for VarDecl bindings, visit embedded expressions,
#     and recurse into nested statement blocks."""
#     if stmt is None:
#         return
#     if isinstance(stmt, VarDecl):
#         if _is_opaque_type(getattr(stmt, "type", None)):
#             dyn_locals.add(stmt.name)
#         # Walk initializer expression.
#         init = getattr(stmt, "init", None)
#         if init is not None:
#             _walk_expr(init, source_file, dyn_locals)
#         return
#     if isinstance(stmt, AssignStmt):
#         _walk_expr(getattr(stmt, "value", None), source_file, dyn_locals)
#         lhs = getattr(stmt, "target", None) or getattr(stmt, "lhs", None)
#         if lhs is not None:
#             _walk_expr(lhs, source_file, dyn_locals)
#         return
#     if isinstance(stmt, ExprStmt):
#         _walk_expr(stmt.expr, source_file, dyn_locals)
#         return
#     if isinstance(stmt, WhenImplementsStmt):
#         # WHEN T IMPLEMENTS I { ... } ELSE { ... } — both branches walked
#         # with fresh local-set copies; the guard itself doesn't add bindings.
#         _walk_stmts(getattr(stmt, "then_body", None) or [], source_file,
#                      set(dyn_locals))
#         _walk_stmts(getattr(stmt, "else_body", None) or [], source_file,
#                      set(dyn_locals))
#         return
#     if isinstance(stmt, ReturnStmt):
#         for e in (getattr(stmt, "values", None) or []):
#             _walk_expr(e, source_file, dyn_locals)
#         return
#     if isinstance(stmt, IfStmt):
#         _walk_expr(getattr(stmt, "condition", None), source_file, dyn_locals)
#         _walk_stmts(getattr(stmt, "then_body", None) or [], source_file,
#                      set(dyn_locals))
#         _walk_stmts(getattr(stmt, "else_body", None) or [], source_file,
#                      set(dyn_locals))
#         return
#     if isinstance(stmt, WhileStmt):
#         _walk_expr(getattr(stmt, "condition", None), source_file, dyn_locals)
#         _walk_stmts(getattr(stmt, "body", None) or [], source_file,
#                      set(dyn_locals))
#         return
#     if isinstance(stmt, ForInStmt):
#         _walk_expr(getattr(stmt, "iterable", None), source_file, dyn_locals)
#         _walk_stmts(getattr(stmt, "body", None) or [], source_file,
#                      set(dyn_locals))
#         return
#     if isinstance(stmt, MatchStmt):
#         _walk_expr(getattr(stmt, "subject", None), source_file, dyn_locals)
#         for arm in (getattr(stmt, "when_clauses", None) or []):
#             _walk_stmts(getattr(arm, "body", None) or [], source_file,
#                          set(dyn_locals))
#         return
#     if isinstance(stmt, BlockStmt):
#         _walk_stmts(getattr(stmt, "stmts", None) or [], source_file,
#                      set(dyn_locals))
#         return
#     # Other statement shapes (THROW, BREAK, CONTINUE, FOREIGN, etc.) —
#     # recurse into any obvious sub-expression fields without failing.
#     for attr in ("expr", "value", "condition"):
#         e = getattr(stmt, attr, None)
#         if e is not None:
#             _walk_expr(e, source_file, dyn_locals)
#
#
# def _walk_expr(expr, source_file: str, dyn_locals: set[str]) -> None:
#     """Recurse through `expr` firing E2078 at each opaque-receiver call."""
#     if expr is None:
#         return
#     if isinstance(expr, MethodCallExpr):
#         # Bug #186 — static `opaque[T]->op`. The receiver is the synthetic
#         # OpaqueReceiver node; only `wrap` / `unwrap` are valid static ops.
#         # Reject anything else here (E2104) so it never reaches the
#         # emitter's defensive raise (emit/emitter.py).
#         if isinstance(expr.obj, OpaqueReceiver):
#             method = getattr(expr, "method", "")
#             if method not in _STATIC_OPAQUE_OPS:
#                 line = getattr(expr, "line", 0) or _expr_line(expr.obj)
#                 T = getattr(expr.obj, "type_arg", None)
#                 tname = getattr(T, "name", "T") if T is not None else "T"
#                 if ces._ces:
#                     ces._ces.report_fatal(2104, source_file, line, 0)
#                 raise ValueError(
#                     f"line {line}: static `opaque[{tname}]->{method}` is not "
#                     f"a valid operation — only `wrap` / `unwrap` are static "
#                     f"operations on opaque[T]. See E2104."
#                 )
#             for a in (expr.args or []):
#                 _walk_expr(a, source_file, dyn_locals)
#             return
#         # Receiver typed opaque? Today the cheapest detector is VarRef
#         # to a name in `dyn_locals`. Future enhancement: thread the
#         # expr_types side table once it's reliably populated.
#         if _receiver_is_opaque(expr.obj, dyn_locals):
#             method = getattr(expr, "method", "")
#             if method not in _ALLOWED_METHODS:
#                 line = getattr(expr, "line", 0) or _expr_line(expr.obj)
#                 if ces._ces:
#                     ces._ces.report_fatal(2078, source_file, line, 0)
#                 raise ValueError(
#                     f"line {line}: method `{method}()` called on a "
#                     f"`opaque` value — payload is opaque. Unwrap with "
#                     f"`opaque[T]->unwrap(d)` first. See E2078."
#                 )
#         _walk_expr(expr.obj, source_file, dyn_locals)
#         for a in (expr.args or []):
#             _walk_expr(a, source_file, dyn_locals)
#         return
#     if isinstance(expr, FieldAccess):
#         _walk_expr(expr.obj, source_file, dyn_locals)
#         return
#     if isinstance(expr, IndexExpr):
#         _walk_expr(expr.obj, source_file, dyn_locals)
#         _walk_expr(expr.index, source_file, dyn_locals)
#         return
#     if isinstance(expr, BinaryExpr):
#         _walk_expr(expr.left, source_file, dyn_locals)
#         _walk_expr(expr.right, source_file, dyn_locals)
#         return
#     if isinstance(expr, UnaryExpr):
#         _walk_expr(expr.expr, source_file, dyn_locals)
#         return
#     if isinstance(expr, CreateExpr):
#         for a in (expr.args or []):
#             _walk_expr(a, source_file, dyn_locals)
#         return
