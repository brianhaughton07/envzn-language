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
#   Spec: ENVZN_CONSTITUTION.md I.L + Appendix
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
#   _check_type_retirement(typeref, src, line)
#   _check_class_retirement(class_name, src, line)
#   _fire_retired(entry, src, line)
#   _expr_line(expr)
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

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Retired class names → (diagnostic code, replacement guidance).
_RETIRED_CLASSES: dict[str, tuple[int, str]] = {
    "Thread": (
        4090,
        "`Thread` is retired by V1 Part H. Wrap the body in a "
        "`CONCURRENT { … }` block — the runtime spawns a `Task` per body. "
        "See ENVZN_CONSTITUTION.md §I.L.",
    ),
    "ThreadSwitchboard": (
        4091,
        "`ThreadSwitchboard` is retired by V1 Part H. Use `MessageBroker[T]` "
        "(one per typed message) — subscriptions are scope-bound to a "
        "`CONCURRENT` block and the broker hot path is lock-free. "
        "See ENVZN_CONSTITUTION.md §I.L.",
    ),
    "ThreadInbox": (
        4092,
        "`ThreadInbox` is retired by V1 Part H. A typed receive endpoint "
        "is a `Channel[T]` for point-to-point or a `MessageBroker[T].subscribe(…)` "
        "for broadcast — both scope-bound. "
        "See ENVZN_CONSTITUTION.md §I.L.",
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
        "See ENVZN_CONSTITUTION.md §I.L.",
    ),
}


# Retired bare identifiers → (diagnostic code, replacement guidance).
_RETIRED_IDENTS: dict[str, tuple[int, str]] = {
    "currentThread": (
        4094,
        "`currentThread` is retired by V1 Part H. The compiler-injected "
        "reference to the executing task is now `currentTask`, with the "
        "same operations (`sleep`, `isCancelled`, name read). "
        "See ENVZN_CONSTITUTION.md §I.L.",
    ),
    "DeliveryMode": (
        4095,
        "`DeliveryMode` is retired by V1 Part H. Type-keyed dispatch "
        "replaces the enum: `Channel[T]` is point-to-point and "
        "`MessageBroker[T]` is broadcast. The `POINT_TO_POINT` / `BROADCAST` "
        "cases are gone. See ENVZN_CONSTITUTION.md §I.L.",
    ),
}


def _validate_no_retired_concurrency(
    program: "Program", module_name: str, src: str = "", index=None
) -> None:
    """Does:    rejects any reference to the retired pre-rebuild concurrency surface (V1 Part
             H) inside an executable body, naming the construct that replaces it.
    When:    the analyzer pipeline's concurrency-migration pass (pipeline_definition); also
             test_passes and test_concurrency_family_reach.
    Expects: program: the analyzed Program. module_name: the module being built. src: the
             fallback source file. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for the ENVZN kernel module, whose files retire at the file level in
             H.3 / H.4, nor for a kernel template's instance analyzed elsewhere (D-a: it is
             the kernel's code). A CREATE of another module's own `Thread` is not judged.
    Errors:  through _fire_retired, fatal, so the build fails: E4090 / E4091 / E4092 for a
             VarDecl type, a CREATE, or a bare name of a retired class; E4093 for a
             `send_message` call; E4094 for `currentThread`; E4095 for `DeliveryMode` or its
             field access. The file is the enclosing class's.

    Order-free, so it reads the node index (Phase 7 of 11, step 13): every VarDecl, CREATE,
    call, field access and name inside a METHOD, INIT, extra INIT, CONVERSIONS operator or
    CLEANUP body, including a lambda's. The walk this replaced started from METHODs, INITs
    and CLEANUP and descended through fields no node has (`AssignStmt.value`,
    `ReturnStmt.values`, `MatchStmt.subject`, `WhenImplementsStmt.then_body`,
    `TryStmt.try_body`, `BlockStmt.stmts`), so a retired name in an assignment, a RETURN, a
    MATCH subject, a RECOVER arm, any loop but WHILE and FOR-IN, or an operator passed
    silently into a build that then failed on the missing class. `CREATE ENVZN::Thread()` is
    retired exactly like `CREATE Thread()`: the qualifier is stored apart (Phase 8 step 4).
    """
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


def _check_type_retirement(typeref, src: str, line: int) -> None:
    """Does:    rejects a declared type that names a retired concurrency class.
    When:    _validate_no_retired_concurrency, for each VarDecl's type.
    Expects: typeref: the TypeRef, or None. src: the source file. line: the declaration's line.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for None, a nameless TypeRef, or a name that is not retired.
    Errors:  E4090 / E4091 / E4092 through _check_class_retirement; fatal, so the build fails.
    """
    if typeref is None:
        return
    name = getattr(typeref, "name", None)
    if not name:
        return
    _check_class_retirement(name, src, line)


def _check_class_retirement(class_name: str, src: str, line: int) -> None:
    """Does:    rejects a class name that is a retired concurrency class.
    When:    _validate_no_retired_concurrency, for a CREATE and a bare name;
             _check_type_retirement.
    Expects: class_name: the class name. src: the source file. line: the use's line.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a name not in the retirement table.
    Errors:  E4090 (`Thread`), E4091 (`ThreadSwitchboard`) or E4092 (`ThreadInbox`) through
             _fire_retired; fatal, so the build fails.
    """
    if class_name in _RETIRED_CLASSES:
        _fire_retired(_RETIRED_CLASSES[class_name], src, line)


def _fire_retired(entry: "tuple[int, str]", src: str, line: int) -> None:
    """Does:    reports one use of the retired surface.
    When:    _validate_no_retired_concurrency and _check_class_retirement: the one place this
             family reports.
    Expects: entry: a (code, message) pair from the retirement tables. src: the source file.
             line: the use's line.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> (E4090-E4095), fatal, so the build fails. With no CES engine, a
             ValueError carrying the message and the code.

    The code comes from the retirement tables, so it is a variable — and a variable code is a
    site CHECK B cannot validate, so there is one.
    """
    code, msg = entry
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0)
    raise ValueError(f"line {line}: {msg} (E{code})")


def _expr_line(expr) -> int:
    """Does:    finds a line number by walking a receiver chain through `.obj`.
    When:    _validate_no_retired_concurrency, when a call or field access carries no line.
    Expects: expr: an expression, or None.
    Returns: the first non-zero `line` within 8 hops; 0 when none is found.
    Mutates: nothing.
    Fails:   returns 0 as above.
    Errors:  never.
    """
    seen = 0
    cur = expr
    while cur is not None and seen < 8:
        ln = getattr(cur, "line", 0)
        if ln:
            return ln
        cur = getattr(cur, "obj", None)
        seen += 1
    return 0
