# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/mutex_data_access_diagnostics.py — Mutex[T].data access gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.mutex_data_access_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   `Mutex[T]` (user-facing parametric mutex, Mutex.ev) bundles a Lock with
#   typed data. The "data inside the lock" model is the load-bearing safety
#   property: `mutex.data` is reachable ONLY inside a `SYNCHRONIZED(mutex)
#   { … }` block — bare `.data` access outside any SYNCHRONIZED block is a
#   compile-time error (E4110). This pass enforces that rule.
#
#   V1 first cut intentionally simplifies: "inside ANY SYNCHRONIZED block"
#   is the check, not "inside SYNCHRONIZED on THIS specific mutex". The
#   stronger same-mutex check is a refinement (V2) that would require
#   identity matching across SYNCHRONIZED receiver expressions. The simpler
#   check still catches the bug pattern that motivates Mutex[T] — "I
#   forgot to take any lock at all" — by construction.
#
# ── Hardcoded class name + field name ────────────────────────────────────────
#   The rule keys off the type name `Mutex` and the field name `data`.
#   That's intentional and parallel to the existing R6 / R7 rules
#   (concurrent_scope_diagnostics.py) that name `Task` and `Future`.
#   When the language gains field-level qualifiers (e.g. an `@GuardedBy`
#   marker), this rule can generalise to "any field with a guard qualifier";
#   the hardcoded name pair is the V1 stand-in.
# ─────────────────────────────────────────────────────────────────────────────
"""Mutex[T].data access gate — fires E4110 when `mutex.data` is read or
written outside any enclosing `SYNCHRONIZED { … }` block."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.templates import uses as template_uses
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    expression_children,
    statement_expressions,
    index_for,
    owner_params,
    statement_blocks,
)
from compiler.common.ast_nodes import (
    ConcurrentStmt,
    FieldAccess,
    LambdaExpr,
    ParallelStmt,
    SelfRef,
    SynchronizedStmt,
    VarDecl,
    VarRef,
)
# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: AssignStmt, BlockStmt, ExprStmt, ForInStmt, IfStmt, MatchStmt, ReturnStmt, TryStmt, WhenImplementsStmt, WhileStmt, MethodCallExpr, BinaryExpr, UnaryExpr, IndexExpr, CreateExpr

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_mutex_data_access(program: "Program", src: str = "", index=None) -> None:
    """Walk every executable body and check every `.data` access against the
    enclosing-SYNCHRONIZED requirement when the receiver is `Mutex[T]`-typed.
    Tracks local variable types via VarDecl walking and class field types via
    the program's class table.

    Scope is `control_flow_scope.executable_bodies` — METHOD, INIT, extra INIT,
    CONVERSIONS operator and CLEANUP (Phase 7 of 11, step 13); operators were
    never walked. Every finding names its own class's file."""
    field_types = _build_field_type_index(program)
    index = index_for(program, index, src)
    for owner, c, body in executable_bodies(index):
        local_types: dict[str, object] = {}
        for p in owner_params(owner):
            ptype = getattr(p, "type", None)
            if ptype is not None:
                local_types[p.name] = ptype
        _walk_stmts(
            body,
            getattr(c, "source_file", "") or src,
            c,
            field_types,
            local_types,
            in_synchronized=False,
        )


# DEAD-CANDIDATE 2026-10-09 — the class-by-class entry replaced above (Phase 7 of
# 11, step 13); `_walk_method` below is its only user.
# def diagnose_mutex_data_access(program: "Program", src: str = "") -> None:
#     """Walk every method / INIT / CLEANUP body and check every `.data`
#     access against the enclosing-SYNCHRONIZED requirement when the
#     receiver is `Mutex[T]`-typed. Tracks local variable types via
#     VarDecl walking and class field types via the program's class
#     table."""
#     field_types = _build_field_type_index(program)
#     for c in program.classes:
#         for m in (getattr(c, "methods", None) or []):
#             _walk_method(c, m, field_types, src)
#         primary_init = getattr(c, "init", None)
#         if primary_init is not None:
#             _walk_method(c, primary_init, field_types, src)
#         for i in (getattr(c, "extra_inits", None) or []):
#             _walk_method(c, i, field_types, src)
#         cleanup_body = getattr(c, "cleanup", None) or []
#         if cleanup_body:
#             # CLEANUP has no method object — synthesize an empty params
#             # list so the walker shape stays uniform.
#             class _Synthetic:
#                 params: list = []
#                 body = cleanup_body
#             _walk_method(c, _Synthetic(), field_types, src)


def _build_field_type_index(program) -> dict:
    """class_name → {field_name → TypeRef}. Used by the walker to
    resolve SelfRef-rooted `.field` accesses against the receiver class."""
    idx: dict[str, dict[str, object]] = {}
    for c in program.classes:
        idx[c.name] = {}
        for f in getattr(c, "fields", None) or []:
            ftype = getattr(f, "type", None)
            if ftype is not None:
                idx[c.name][f.name] = ftype
    return idx


# DEAD-CANDIDATE 2026-10-09 — superseded by the executable_bodies entry above.
# def _walk_method(c, m, field_types: dict, src: str) -> None:
#     """Walk one method's body. Locals are tracked via VarDecl; method
#     params seed the local-type map at entry."""
#     local_types: dict[str, object] = {}
#     for p in (getattr(m, "params", None) or []):
#         ptype = getattr(p, "type", None)
#         if ptype is not None:
#             local_types[p.name] = ptype
#     _walk_stmts(getattr(m, "body", None) or [], src, c, field_types,
#                 local_types, in_synchronized=False)


def _walk_stmts(
    stmts, src: str, c, field_types: dict, local_types: dict, in_synchronized: bool
) -> None:
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, src, c, field_types, local_types, in_synchronized)


def _walk_stmt(
    stmt, src: str, c, field_types: dict, local_types: dict, in_synchronized: bool
) -> None:
    if stmt is None:
        return
    if isinstance(stmt, SynchronizedStmt):
        # Enter the lock — body sees in_synchronized=True. The mutex_expr
        # itself is a normal expression (no .data access check needed
        # at this point — it's the lock-target syntax position).
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            src,
            c,
            field_types,
            local_types,
            in_synchronized=True,
        )
        return
    if isinstance(stmt, VarDecl):
        # Track the local's type so later FieldAccess lookups can
        # resolve `local.data` against the receiver class.
        vtype = getattr(stmt, "type", None)
        if vtype is not None:
            local_types[stmt.name] = vtype
        init = getattr(stmt, "init", None)
        if init is not None:
            _walk_expr(init, src, c, field_types, local_types, in_synchronized)
        return
    if isinstance(stmt, (ConcurrentStmt, ParallelStmt)):
        # Crossing a PARALLEL boundary resets in_synchronized to False —
        # the spawned task is a new OS thread and inherits NO locks
        # from the caller. The body of a PARALLEL must take its own
        # SYNCHRONIZED before touching a Mutex[T]'s data.
        is_parallel = isinstance(stmt, ParallelStmt)
        inner_synchronized = False if is_parallel else in_synchronized
        _walk_stmts(
            getattr(stmt, "body", None) or [], src, c, field_types, local_types, inner_synchronized
        )
        return
    # Every other statement: its expressions and its blocks, derived from its
    # fields (Phase 7 of 11, step 13). The per-kind branches this replaces read
    # fields no node has — `AssignStmt.value` / `.target`, `ReturnStmt.values`,
    # `MatchStmt.subject`, `WhenImplementsStmt.then_body`, `TryStmt.try_body` /
    # `.catches`, `BlockStmt.stmts` — and had no fallback, so `RETURN (m.data)`,
    # `x = m.data`, `.f = m.data`, a MATCH NONE body, RECOVER arms, every loop but
    # WHILE and FOR-IN, VALUE MATCH and UNSAFE bodies were never checked. A lock is
    # lexical: every one of these bodies runs while the enclosing SYNCHRONIZED
    # holds it.
    for e in statement_expressions(stmt):
        _walk_expr(e, src, c, field_types, local_types, in_synchronized)
    for block in statement_blocks(stmt):
        _walk_stmts(block, src, c, field_types, local_types, in_synchronized)
    # DEAD-CANDIDATE 2026-10-09 — the per-kind branches replaced above.
    # if isinstance(stmt, AssignStmt):
    #     _walk_expr(getattr(stmt, "value", None), src, c, field_types,
    #                local_types, in_synchronized)
    #     lhs = getattr(stmt, "target", None) or getattr(stmt, "lhs", None)
    #     if lhs is not None:
    #         _walk_expr(lhs, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(stmt, ExprStmt):
    #     _walk_expr(stmt.expr, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(stmt, ReturnStmt):
    #     for e in (getattr(stmt, "values", None) or []):
    #         _walk_expr(e, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(stmt, IfStmt):
    #     ic = getattr(stmt, "if_clause", None)
    #     if ic is not None:
    #         _walk_expr(getattr(ic, "cond", None), src, c, field_types,
    #                    local_types, in_synchronized)
    #         _walk_stmts(getattr(ic, "body", None) or [], src, c, field_types,
    #                     local_types, in_synchronized)
    #     for ec in (getattr(stmt, "elif_clauses", None) or []):
    #         _walk_expr(getattr(ec, "cond", None), src, c, field_types,
    #                    local_types, in_synchronized)
    #         _walk_stmts(getattr(ec, "body", None) or [], src, c, field_types,
    #                     local_types, in_synchronized)
    #     _walk_stmts(getattr(stmt, "else_body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     return
    # if isinstance(stmt, WhileStmt):
    #     _walk_expr(getattr(stmt, "cond", None), src, c, field_types,
    #                local_types, in_synchronized)
    #     _walk_stmts(getattr(stmt, "body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     return
    # if isinstance(stmt, ForInStmt):
    #     _walk_expr(getattr(stmt, "iterable", None), src, c, field_types,
    #                local_types, in_synchronized)
    #     _walk_stmts(getattr(stmt, "body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     return
    # if isinstance(stmt, MatchStmt):
    #     _walk_expr(getattr(stmt, "subject", None), src, c, field_types,
    #                local_types, in_synchronized)
    #     for arm in (getattr(stmt, "when_clauses", None) or []):
    #         _walk_stmts(getattr(arm, "body", None) or [], src, c, field_types,
    #                     local_types, in_synchronized)
    #     return
    # if isinstance(stmt, WhenImplementsStmt):
    #     _walk_stmts(getattr(stmt, "then_body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     _walk_stmts(getattr(stmt, "else_body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     return
    # if isinstance(stmt, TryStmt):
    #     _walk_stmts(getattr(stmt, "try_body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     for cl in (getattr(stmt, "catches", None) or []):
    #         _walk_stmts(getattr(cl, "body", None) or [], src, c, field_types,
    #                     local_types, in_synchronized)
    #     _walk_stmts(getattr(stmt, "finally_body", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     return
    # if isinstance(stmt, BlockStmt):
    #     _walk_stmts(getattr(stmt, "stmts", None) or [], src, c, field_types,
    #                 local_types, in_synchronized)
    #     return


def _walk_expr(
    expr, src: str, c, field_types: dict, local_types: dict, in_synchronized: bool
) -> None:
    """Recurse through expression shapes and check `.data` accesses
    against Mutex[T] receivers."""
    if expr is None:
        return
    if isinstance(expr, FieldAccess):
        # The check itself — `<receiver>.data` where receiver is
        # `Mutex[T]`-typed and we're not inside any SYNCHRONIZED block.
        if expr.field == "data" and not in_synchronized:
            recv_type = _resolve_type(expr.obj, c, field_types, local_types)
            if recv_type is not None and template_uses.head(recv_type) == "Mutex":  # M2
                line = getattr(expr, "line", 0)
                if ces._ces:
                    ces._ces.report_fatal(4110, src, line, 0, at=expr)
    # Every sub-expression, derived from the node's fields (Phase 7 of 11, step
    # 13): the shapes listed here before skipped a lambda's expression body, a
    # conversion's operand, an array literal's elements and every other kind. A
    # LAMBDA's statement body runs when the lambda is called, which may be after
    # the lock is released, so it is walked as holding no lock — like PARALLEL.
    for e in expression_children(expr):
        _walk_expr(e, src, c, field_types, local_types, in_synchronized)
    if isinstance(expr, LambdaExpr) and isinstance(getattr(expr, "body", None), list):
        _walk_stmts(expr.body, src, c, field_types, dict(local_types), in_synchronized=False)
    # DEAD-CANDIDATE 2026-10-09 — the per-shape descent replaced above.
    #     _walk_expr(expr.obj, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(expr, MethodCallExpr):
    #     _walk_expr(expr.obj, src, c, field_types, local_types, in_synchronized)
    #     for a in (expr.args or []):
    #         _walk_expr(a, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(expr, IndexExpr):
    #     _walk_expr(expr.obj, src, c, field_types, local_types, in_synchronized)
    #     _walk_expr(expr.index, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(expr, BinaryExpr):
    #     _walk_expr(expr.left, src, c, field_types, local_types, in_synchronized)
    #     _walk_expr(expr.right, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(expr, UnaryExpr):
    #     _walk_expr(expr.expr, src, c, field_types, local_types, in_synchronized)
    #     return
    # if isinstance(expr, CreateExpr):
    #     for a in (expr.args or []):
    #         _walk_expr(a, src, c, field_types, local_types, in_synchronized)
    #     return


def _resolve_type(expr, c, field_types: dict, local_types: dict):
    """Resolve the type of a receiver expression. Handles VarRef (look
    up the local-types map populated by VarDecl walking) and SelfRef-
    rooted single-segment FieldAccess (look up against the enclosing
    class). Anything else returns None — the check is conservative;
    unresolved receivers don't fire E4110."""
    if isinstance(expr, VarRef):
        return local_types.get(expr.name)
    if isinstance(expr, SelfRef):
        return None  # bare SELF is banned (E1085); shouldn't reach here
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        if c is not None:
            return field_types.get(c.name, {}).get(expr.field)
    return None


def _is_lock(resolved) -> bool:
    """The kernel's `Lock`, or an instance of its `Mutex[T]` (named `ENVZN:Mutex[...]`
    in the module that uses it): the two classes whose `native` mutex the SYNCHRONIZED
    lowering acquires (kernel/src/Mutex.ev)."""
    decl = resolved.decl
    if decl is None or resolved.kind.name != "CLASS":
        return False
    if decl.module == "ENVZN" and (
        decl.name == "Lock" or decl.name == "Mutex" or decl.name.startswith("Mutex[")
    ):
        return True
    return decl.name.startswith("ENVZN:Mutex[")


def diagnose_synchronized_subjects(program: "Program", src: str = "", index=None) -> None:
    """E4111: a SYNCHRONIZED subject must be a lock (I.L.v (c)). Any other value has
    nothing to acquire, and the C++ lowering would read a `native` it does not have.
    A subject whose type is not proven is left for the census: neither refused nor
    vouched. The positive branch (Phase 9 of 11, step 4) vouches SUBJECT_IS_MUTEX."""
    from compiler.analyze.acceptance.obligations import SUBJECT_IS_MUTEX
    from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch

    index = index_for(program, index, src)
    ledger = getattr(program, "verdict_ledger", None)
    for entry in index.nodes_of_kind("SynchronizedStmt"):
        subject = entry.node.mutex_expr
        resolved = proven_type(program, subject)
        if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
            resolved = resolved.args[0]
        if not is_proven(resolved):
            continue
        if not _is_lock(resolved):
            name = resolved.decl.name if resolved.decl is not None else resolved.kind.name.lower()
            ces.active().report_fatal(
                4111,
                entry.source_file or src,
                getattr(entry.node, "line", 0),
                0,
                at=subject,
                detail=f"the subject is `{name}`, which holds no lock",
            )
            continue
        if ledger is not None and ledger.has_entry(entry.node):
            vouch(program, entry.node, SUBJECT_IS_MUTEX, "synchronized_subjects")
