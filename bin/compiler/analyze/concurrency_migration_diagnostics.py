# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/concurrency_migration_diagnostics.py — V1 Part H migration gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.concurrency_migration_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   V1 Part H — the structured-concurrency surface rebuild retires the
#   pre-rebuild `Thread` / `ThreadSwitchboard` / `ThreadInbox` /
#   `send_message` / `currentThread` / `DeliveryMode` shape and replaces
#   it with `CONCURRENT { … }` / `Task` / `Channel[T]` / `MessageBroker[T]` /
#   `currentTask`. This pass fires E4090–E4099 diagnostics whenever a
#   user module touches a retired identifier, naming the replacement
#   construct in the message so the migration site is unambiguous.
#
#   Spec: ENVZN_CONSTITUTION.md §12 + §28.6 + Appendix
#         "Retired by V1 concurrency rebuild".
#
# ── Gate ─────────────────────────────────────────────────────────────────────
#   The ENVZN kernel module itself still uses the retired surface
#   during the H.1–H.3 phasing (those kernel files archive in H.3 / H.4).
#   This pass skips when `module_name == "ENVZN"` so the kernel build
#   stays clean while user-module compilation enforces the migration.
#
# ── Detected shapes ──────────────────────────────────────────────────────────
#   E4090  CreateExpr / VarDecl typed `Thread`           → CONCURRENT { … }
#   E4091  VarRef / MethodCall receiver `ThreadSwitchboard`
#                                                        → MessageBroker[T]
#   E4092  VarDecl / CreateExpr typed `ThreadInbox`      → Channel[T] +
#                                                          scope-bound sub
#   E4093  MethodCallExpr method == "send_message"       → Channel.send /
#                                                          MessageBroker.publish
#   E4094  VarRef name == "currentThread"                → currentTask
#   E4095  FieldAccess `DeliveryMode.POINT_TO_POINT` or
#          `DeliveryMode.BROADCAST` or VarRef "DeliveryMode"
#                                                        → type-keyed dispatch:
#                                                          Channel = ptp,
#                                                          MessageBroker  = broadcast
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body in `program.classes`,
#   inspecting VarDecl / CreateExpr / MethodCallExpr / FieldAccess /
#   VarRef nodes against the retirement table. Reuses the per-branch
#   statement walker pattern from `opaque_method_call_diagnostics.py`.
#   Each detection raises ValueError after reporting via CES; the driver
#   collects diagnostics in a non-fatal sweep.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   _validate_no_retired_concurrency(program, module_name, src)
#   _walk_stmts(stmts, src)
#   _walk_stmt(stmt, src)
#   _walk_expr(expr, src)
#   _check_type_retirement(typeref, src, line)
#   _check_class_retirement(class_name, src, line)
# ─────────────────────────────────────────────────────────────────────────────
"""Migration-diagnostic pass for the V1 Part H concurrency rebuild.

When a consumer module references a retired pre-rebuild identifier
(`Thread`, `ThreadSwitchboard`, `ThreadInbox`, `send_message`,
`currentThread`, `DeliveryMode.POINT_TO_POINT` / `.BROADCAST`), the
pass raises a clear "retired in V1 Part H; use X instead" diagnostic
that names the new construct. The ENVZN kernel module is skipped —
its own retirement happens at the file level in H.3 / H.4.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.templates import uses as template_uses
from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common.ast_nodes import VarRef
# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: AssignStmt, BinaryExpr, BlockStmt, CreateExpr, ExprStmt, FieldAccess, ForInStmt, IfStmt, IndexExpr, MethodCallExpr, ReturnStmt, SynchronizedStmt, ConcurrentStmt, TryStmt, UnaryExpr, VarDecl, WhenImplementsStmt, WhileStmt, MatchStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Retired class names → (diagnostic code, replacement guidance).
_RETIRED_CLASSES: dict[str, tuple[int, str]] = {
    "Thread": (
        4090,
        "`Thread` is retired by V1 Part H. Wrap the body in a "
        "`CONCURRENT { … }` block — the runtime spawns a `Task` per body. "
        "See ENVZN_CONSTITUTION.md §12.",
    ),
    "ThreadSwitchboard": (
        4091,
        "`ThreadSwitchboard` is retired by V1 Part H. Use `MessageBroker[T]` "
        "(one per typed message) — subscriptions are scope-bound to a "
        "`CONCURRENT` block and the broker hot path is lock-free. "
        "See ENVZN_CONSTITUTION.md §12.",
    ),
    "ThreadInbox": (
        4092,
        "`ThreadInbox` is retired by V1 Part H. A typed receive endpoint "
        "is a `Channel[T]` for point-to-point or a `MessageBroker[T].subscribe(…)` "
        "for broadcast — both scope-bound. "
        "See ENVZN_CONSTITUTION.md §12.",
    ),
}


# Retired method names → (diagnostic code, replacement guidance).
_RETIRED_METHODS: dict[str, tuple[int, str]] = {
    "send_message": (
        4093,
        "`->send_message(value, mode)` is retired by V1 Part H. For "
        "point-to-point delivery use `Channel.send(value)`; for "
        "broadcast use `MessageBroker.publish(value)`. The mode parameter is "
        "gone — type-keyed dispatch replaces it. "
        "See ENVZN_CONSTITUTION.md §12.",
    ),
}


# Retired bare identifiers → (diagnostic code, replacement guidance).
_RETIRED_IDENTS: dict[str, tuple[int, str]] = {
    "currentThread": (
        4094,
        "`currentThread` is retired by V1 Part H. The compiler-injected "
        "reference to the executing task is now `currentTask`, with the "
        "same operations (`sleep`, `isCancelled`, name read). "
        "See ENVZN_CONSTITUTION.md §12.",
    ),
    "DeliveryMode": (
        4095,
        "`DeliveryMode` is retired by V1 Part H. Type-keyed dispatch "
        "replaces the enum: `Channel[T]` is point-to-point and "
        "`MessageBroker[T]` is broadcast. The `POINT_TO_POINT` / `BROADCAST` "
        "cases are gone. See ENVZN_CONSTITUTION.md §12.",
    ),
}


def _validate_no_retired_concurrency(
    program: "Program", module_name: str, src: str = "", index=None
) -> None:
    """Fire an E4090–E4095 diagnostic at every reference to the retired
    pre-rebuild concurrency surface inside an executable body. Skipped for
    the ENVZN kernel module — those files retire at the file level in
    H.3 / H.4.

    Order-free, so it reads the node index (Phase 7 of 11, step 13): every
    VarDecl, CREATE, call, field access and name inside a METHOD, INIT, extra
    INIT, CONVERSIONS operator or CLEANUP body, including a lambda's. The walk
    this replaces started from METHODs, INITs and CLEANUP and descended
    through fields no node has (`AssignStmt.value`, `ReturnStmt.values`,
    `MatchStmt.subject`, `WhenImplementsStmt.then_body`, `TryStmt.try_body`,
    `BlockStmt.stmts`), so a retired name in an assignment, a RETURN, a MATCH
    subject, a RECOVER arm, any loop but WHILE and FOR-IN, or an operator
    passed silently into a build that then failed on the missing class."""
    if module_name == "ENVZN":
        return
    # D-a: a kernel template's instance is the kernel's code wherever it is analyzed.
    view = template_uses.without_home(program, "ENVZN")
    if view is not program:
        program, index = view, None
    index = index_for(program, index, src)
    for entry, _owner, cls in owned(
        index, ("VarDecl", "CreateExpr", "MethodCallExpr", "FieldAccess", "VarRef")
    ):
        node = entry.node
        file = getattr(cls, "source_file", "") or src
        if entry.kind == "VarDecl":
            # Type-name retirement: `Thread t := …`, `ThreadInbox box := …`.
            _check_type_retirement(getattr(node, "type", None), file, getattr(node, "line", 0))
        elif entry.kind == "CreateExpr":
            # The retired classes are the KERNEL's: `CREATE ENVZN::Thread()` is
            # retired exactly like `CREATE Thread()` (the qualifier is stored
            # apart, Phase 8 step 4); another module's own `Thread` is not.
            if getattr(node, "class_namespace", None) in (None, "ENVZN"):
                _check_class_retirement(node.class_name or "", file, getattr(node, "line", 0))
        elif entry.kind == "MethodCallExpr":
            method = getattr(node, "method", "") or ""
            if method in _RETIRED_METHODS:
                _fire_retired(
                    _RETIRED_METHODS[method], file, getattr(node, "line", 0) or _expr_line(node.obj)
                )
        elif entry.kind == "FieldAccess":
            # `DeliveryMode.POINT_TO_POINT` / `.BROADCAST` — the enum access.
            obj = node.obj
            if isinstance(obj, VarRef) and obj.name == "DeliveryMode":
                _fire_retired(
                    _RETIRED_IDENTS["DeliveryMode"],
                    file,
                    getattr(node, "line", 0) or _expr_line(obj),
                )
        elif node.name in _RETIRED_IDENTS:
            _fire_retired(_RETIRED_IDENTS[node.name], file, getattr(node, "line", 0) or 0)
        elif node.name in _RETIRED_CLASSES:
            # A bare `ThreadSwitchboard` or `ThreadInbox` IDENT (used as a
            # receiver in `ThreadSwitchboard->registerThread(…)`) carries the
            # class name; route through the class-name check.
            _check_class_retirement(node.name, file, getattr(node, "line", 0))


# DEAD-CANDIDATE 2026-10-09 — the class-by-class walk replaced above (Phase 7 of
# 11, step 13): the entry, `_walk_stmts`, `_walk_stmt` and `_walk_expr`.
# def _validate_no_retired_concurrency(program: "Program", module_name: str,
#                                       src: str = "") -> None:
#     """Walk every method / INIT / CLEANUP body in `program` and fire an
#     E4090–E4095 diagnostic at every reference to the retired pre-rebuild
#     concurrency surface. Skipped for the ENVZN kernel module — those
#     files retire at the file level in H.3 / H.4."""
#     if module_name == "ENVZN":
#         return
#     for c in program.classes:
#         for m in (getattr(c, "methods", None) or []):
#             _walk_stmts(getattr(m, "body", None) or [], src)
#         # Single INIT + extra_inits — the analyzer iterates both per §11.5.
#         primary_init = getattr(c, "init", None)
#         if primary_init is not None:
#             _walk_stmts(getattr(primary_init, "body", None) or [], src)
#         for i in (getattr(c, "extra_inits", None) or []):
#             _walk_stmts(getattr(i, "body", None) or [], src)
#         # `cleanup` is a list of Stmt directly, not a wrapped block.
#         _walk_stmts(getattr(c, "cleanup", None) or [], src)
#
#
# def _walk_stmts(stmts, src: str) -> None:
#     if not stmts:
#         return
#     for s in stmts:
#         _walk_stmt(s, src)
#
#
# def _walk_stmt(stmt, src: str) -> None:
#     if stmt is None:
#         return
#     if isinstance(stmt, VarDecl):
#         # Type-name retirement: `Thread t := …`, `ThreadInbox box := …`.
#         t = getattr(stmt, "type", None)
#         if t is not None:
#             _check_type_retirement(t, src, getattr(stmt, "line", 0))
#         init = getattr(stmt, "init", None)
#         if init is not None:
#             _walk_expr(init, src)
#         return
#     if isinstance(stmt, AssignStmt):
#         _walk_expr(getattr(stmt, "value", None), src)
#         lhs = getattr(stmt, "target", None) or getattr(stmt, "lhs", None)
#         if lhs is not None:
#             _walk_expr(lhs, src)
#         return
#     if isinstance(stmt, ExprStmt):
#         _walk_expr(stmt.expr, src)
#         return
#     if isinstance(stmt, ReturnStmt):
#         for e in (getattr(stmt, "values", None) or []):
#             _walk_expr(e, src)
#         return
#     if isinstance(stmt, IfStmt):
#         # IfStmt is `if_clause: IfClause(cond, body)` + elif_clauses
#         # (list[IfClause]) + else_body. Walk each arm.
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
#     if isinstance(stmt, SynchronizedStmt):
#         _walk_expr(getattr(stmt, "mutex_expr", None), src)
#         _walk_stmts(getattr(stmt, "body", None) or [], src)
#         return
#     if isinstance(stmt, ConcurrentStmt):
#         _walk_stmts(getattr(stmt, "body", None) or [], src)
#         return
#     if isinstance(stmt, BlockStmt):
#         _walk_stmts(getattr(stmt, "stmts", None) or [], src)
#         return
#     # Other statement shapes — recurse into sub-expressions if present.
#     for attr in ("expr", "value", "condition"):
#         e = getattr(stmt, attr, None)
#         if e is not None:
#             _walk_expr(e, src)
#
#
# def _walk_expr(expr, src: str) -> None:
#     if expr is None:
#         return
#     if isinstance(expr, CreateExpr):
#         _check_class_retirement(getattr(expr, "class_name", "") or "", src,
#                                  getattr(expr, "line", 0))
#         for a in (expr.args or []):
#             _walk_expr(a, src)
#         return
#     if isinstance(expr, MethodCallExpr):
#         method = getattr(expr, "method", "") or ""
#         if method in _RETIRED_METHODS:
#             code, msg = _RETIRED_METHODS[method]
#             line = getattr(expr, "line", 0) or _expr_line(expr.obj)
#             if ces._ces:
#                 ces._ces.report_fatal(code, src, line, 0)
#             raise ValueError(f"line {line}: {msg} (E{code})")
#         _walk_expr(expr.obj, src)
#         for a in (expr.args or []):
#             _walk_expr(a, src)
#         return
#     if isinstance(expr, FieldAccess):
#         # `DeliveryMode.POINT_TO_POINT` / `.BROADCAST` — the enum access.
#         obj = expr.obj
#         if isinstance(obj, VarRef) and obj.name == "DeliveryMode":
#             code, msg = _RETIRED_IDENTS["DeliveryMode"]
#             line = getattr(expr, "line", 0) or _expr_line(obj)
#             if ces._ces:
#                 ces._ces.report_fatal(code, src, line, 0)
#             raise ValueError(f"line {line}: {msg} (E{code})")
#         _walk_expr(obj, src)
#         return
#     if isinstance(expr, VarRef):
#         if expr.name in _RETIRED_IDENTS:
#             code, msg = _RETIRED_IDENTS[expr.name]
#             line = getattr(expr, "line", 0) or 0
#             if ces._ces:
#                 ces._ces.report_fatal(code, src, line, 0)
#             raise ValueError(f"line {line}: {msg} (E{code})")
#         # A bare `ThreadSwitchboard` or `ThreadInbox` IDENT (used as a
#         # receiver in `ThreadSwitchboard->registerThread(…)`) carries the
#         # class name; route through the class-name check.
#         if expr.name in _RETIRED_CLASSES:
#             _check_class_retirement(expr.name, src, getattr(expr, "line", 0))
#         return
#     if isinstance(expr, IndexExpr):
#         _walk_expr(expr.obj, src)
#         _walk_expr(expr.index, src)
#         return
#     if isinstance(expr, BinaryExpr):
#         _walk_expr(expr.left, src)
#         _walk_expr(expr.right, src)
#         return
#     if isinstance(expr, UnaryExpr):
#         _walk_expr(expr.expr, src)
#         return


def _check_type_retirement(typeref, src: str, line: int) -> None:
    """Fire if `typeref.name` is a retired concurrency class."""
    if typeref is None:
        return
    name = getattr(typeref, "name", None)
    if not name:
        return
    _check_class_retirement(name, src, line)


def _check_class_retirement(class_name: str, src: str, line: int) -> None:
    if class_name in _RETIRED_CLASSES:
        _fire_retired(_RETIRED_CLASSES[class_name], src, line)


def _fire_retired(entry: "tuple[int, str]", src: str, line: int) -> None:
    """Report one retired-surface use. The ONE place this family reports: the
    code comes from the retirement tables (E4090–E4095), so it is a variable —
    and a variable code is a site CHECK B cannot validate, so there is one."""
    code, msg = entry
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0)
    raise ValueError(f"line {line}: {msg} (E{code})")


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
