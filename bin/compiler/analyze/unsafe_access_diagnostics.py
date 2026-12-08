# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/unsafe_access_diagnostics.py — UNSAFE-block access gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.unsafe_access_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A FOREIGN_TYPE handle (`FOREIGN_TYPE BIND (struct addrinfo) AddrInfo
#   { ... }`) lowers to a raw C-struct pointer. Reading a field through it
#   (`res.ai_family` → `(res)->ai_family`) is a memory-unsafe operation: the
#   pointer's validity and the referent's lifetime are not tracked by the
#   compiler. This pass requires every such field access to sit lexically
#   inside an `UNSAFE { ... }` block — a bare access outside one is E3036.
#
#   Mirrors `mutex_data_access_diagnostics.py`'s SYNCHRONIZED-context gate:
#   an `in_unsafe` flag is threaded through the statement walk, set True
#   inside an `UnsafeStmt` body and reset across a CONCURRENT / PARALLEL
#   task boundary (a spawned task does not inherit the lexical UNSAFE scope).
#   The check is conservative — an unresolved receiver does not fire.
# ─────────────────────────────────────────────────────────────────────────────
"""FOREIGN_TYPE-handle field-access gate — fires E3036 when a field of a
FOREIGN_TYPE handle is read or written outside any enclosing `UNSAFE { … }`
block."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces, primitives
from compiler.common.resolved_type import KERNEL_MODULE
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
    OpaqueReceiver,
    ParallelStmt,
    SelfRef,
    UnsafeStmt,
    VarDecl,
    VarRef,
)
# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: AssignStmt, BlockStmt, ExprStmt, ForInStmt, IfStmt, MatchStmt, ReturnStmt, SelfAssignStmt, SynchronizedStmt, TryStmt, WhenImplementsStmt, WhileStmt, MethodCallExpr, BinaryExpr, UnaryExpr, IndexExpr, CreateExpr

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_unsafe_access(program: "Program", src: str = "", index=None) -> None:
    """Walk every method / INIT / CLEANUP body; fire E3036 on a field access
    whose receiver is a FOREIGN_TYPE typed-handle type when the access is not
    lexically inside an `UNSAFE { … }` block. Local variable types come from
    VarDecl walking; class field types from the program's class table."""
    handle_names = frozenset(
        tb.name
        for tb in getattr(program, "foreign_type_binds", [])
        if getattr(tb, "kind", None) == "concrete"
    )
    if not handle_names:
        _vouch_confined(program)
        return  # no typed handles → nothing to gate
    # Confinement (E3037): a typed handle may not be a class field, a method
    # parameter, or a return type — it is confined to UNSAFE-block locals so a
    # raw C pointer cannot escape into long-lived storage or across a method
    # boundary. FOREIGN BIND signatures (program.foreigns) are exempt — that
    # is the whole point of the boundary; only regular Envzn methods/fields
    # are checked. (UNSAFE.MUTEX / CONDVAR are out of scope — the kernel's
    # concurrency primitives legitimately hold them as fields.)
    index = index_for(program, index, src)
    _check_confinement(program, handle_names, src, index)
    field_types = _build_field_type_index(program)
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP; operators were never walked (Phase 7 of 11, step 13). Every
    # finding names its own class's file.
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
            handle_names,
            local_types,
            in_unsafe=False,
        )
    _vouch_confined(program)
    # DEAD-CANDIDATE 2026-10-09 — the class-by-class loop replaced above.
    # for c in program.classes:
    #     for m in (getattr(c, "methods", None) or []):
    #         _walk_method(c, m, field_types, handle_names, src)
    #     primary_init = getattr(c, "init", None)
    #     if primary_init is not None:
    #         _walk_method(c, primary_init, field_types, handle_names, src)
    #     for i in (getattr(c, "extra_inits", None) or []):
    #         _walk_method(c, i, field_types, handle_names, src)
    #     cleanup_body = getattr(c, "cleanup", None) or []
    #     if cleanup_body:
    #         class _Synthetic:
    #             params: list = []
    #             body = cleanup_body
    #         _walk_method(c, _Synthetic(), field_types, handle_names, src)


def _vouch_confined(program) -> None:
    """The positive branch (Phase 9 of 11, step 4): E3037 and E3050 are fatal, so a
    pass that returns has found every typed handle confined to UNSAFE-block locals
    and the `opaque` boundary. An untyped (`void *`) FOREIGN_TYPE is confined by no
    rule, and owes it vacuously."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import HANDLE_CONFINED
    from compiler.analyze.acceptance.proof import vouch

    for tb in getattr(program, "foreign_type_binds", None) or []:
        if ledger.has_entry(tb) and ledger.entry_of(tb).owes(HANDLE_CONFINED.name):
            vouch(program, tb, HANDLE_CONFINED, "unsafe_access")


def _is_opaque_backing(chain) -> bool:
    """The member belongs to `opaque`'s backing PRIMITIVE, or to a module's host
    of its generic instances (`template_id` = `ENVZN:Opaque`). Those members ARE
    the confinement boundary — `wrap[H]` takes the handle in, `unwrap[H]` / `peek[H]`
    hand it back inside the caller's UNSAFE block (I.I.viii (c.i)) — so a handle
    in their signatures escapes nothing."""
    backing = primitives.backing_class("opaque")
    for d in chain or ():
        if type(d).__name__ != "ClassDecl":
            continue
        if getattr(d, "is_primitive", False) and getattr(d, "name", None) == backing:
            return True
        if getattr(d, "template_id", None) == f"{KERNEL_MODULE}:{backing}":
            return True
    return False


def _check_confinement(program, handle_names: frozenset, src: str, index=None) -> None:
    """Fire E3037 where a typed FOREIGN_TYPE handle escapes its UNSAFE-block
    confinement: as a class data field, a regular-method parameter, or a
    method return type. FOREIGN BIND declarations are exempt, and a handle the
    C catalog classifies as a scalar may be a parameter or a return (never a
    field)."""

    def _is_handle(t) -> bool:
        return t is not None and getattr(t, "name", None) in handle_names

    # A FOREIGN_TYPE the C catalog classifies as a SCALAR (`nfds_t`) is a number, not a
    # pointer: nothing dangles, so it may cross a method boundary as a parameter or a return
    # (foreign-scalar-type-design §4.4). It stays out of class fields (D5, V1), so the field
    # check below keeps `_is_handle`.
    scalar_names = frozenset(
        tb.name
        for tb in getattr(program, "foreign_type_binds", None) or []
        if getattr(tb, "category", None) == "scalar"
    )

    def _escapes_by_call(t) -> bool:
        return _is_handle(t) and getattr(t, "name", None) not in scalar_names

    def _fire(line: int, at=None, file: str = "") -> None:
        if ces._ces:
            ces._ces.report_fatal(3037, file or src, line, at=at)
        else:
            raise ValueError(
                f"line {line}: FOREIGN_TYPE handle escapes UNSAFE confinement "
                f"(field / method param / return) — see E3037."
            )

    # Every declaration that can carry a handle across a boundary: a class's
    # fields, and the parameters and returns of every METHOD, INIT, CONVERSIONS
    # operator and INTERFACE signature — read off the node index. Operators and
    # signatures were never checked (Phase 7 of 11, step 13).
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind("ClassDecl"):
        for f in getattr(entry.node, "fields", None) or []:
            if _is_handle(getattr(f, "type", None)):
                _fire(getattr(f, "line", 0), at=f, file=entry.source_file)
    for entry in index.nodes_of_kind(("MethodDecl", "InitDecl", "ConversionOp", "MethodSig")):
        m = entry.node
        if _is_opaque_backing(entry.declaration_chain):
            continue  # the boundary itself: opaque.wrap/unwrap/peek[H]
        for p in owner_params(m):
            if _escapes_by_call(getattr(p, "type", None)):
                _fire(getattr(p, "line", 0) or getattr(m, "line", 0), at=p, file=entry.source_file)
        if _escapes_by_call(getattr(m, "return_type", None)):
            _fire(getattr(m, "line", 0), at=m, file=entry.source_file)
        for er in getattr(m, "extra_returns", None) or []:
            if _escapes_by_call(getattr(er, "type", None)):
                _fire(getattr(m, "line", 0), at=m, file=entry.source_file)
    # DEAD-CANDIDATE 2026-10-09 — the METHOD-and-INIT loop replaced above.
    # for c in program.classes:
    #     for f in (getattr(c, "fields", None) or []):
    #         if _is_handle(getattr(f, "type", None)):
    #             _fire(getattr(f, "line", 0), at=f)
    #     methods = list(getattr(c, "methods", None) or [])
    #     if getattr(c, "init", None) is not None:
    #         methods.append(c.init)
    #     methods.extend(getattr(c, "extra_inits", None) or [])
    #     for m in methods:
    #         for p in (getattr(m, "params", None) or []):
    #             if _is_handle(getattr(p, "type", None)):
    #                 _fire(getattr(p, "line", 0) or getattr(m, "line", 0), at=p)
    #         if _is_handle(getattr(m, "return_type", None)):
    #             _fire(getattr(m, "line", 0), at=m)
    #         for er in (getattr(m, "extra_returns", None) or []):
    #             if _is_handle(getattr(er, "type", None)):
    #                 _fire(getattr(m, "line", 0), at=m)


def _build_field_type_index(program) -> dict:
    """class_name → {field_name → TypeRef}. Resolves SelfRef-rooted
    `.field` receivers of foreign-handle-typed class fields."""
    idx: dict[str, dict[str, object]] = {}
    for c in program.classes:
        idx[c.name] = {}
        for f in getattr(c, "fields", None) or []:
            ftype = getattr(f, "type", None)
            if ftype is not None:
                idx[c.name][f.name] = ftype
    return idx


# DEAD-CANDIDATE 2026-10-09 — superseded by the executable_bodies loop in the entry.
# def _walk_method(c, m, field_types: dict, handle_names: frozenset, src: str) -> None:
#     local_types: dict[str, object] = {}
#     for p in (getattr(m, "params", None) or []):
#         ptype = getattr(p, "type", None)
#         if ptype is not None:
#             local_types[p.name] = ptype
#     _walk_stmts(getattr(m, "body", None) or [], src, c, field_types,
#                 handle_names, local_types, in_unsafe=False)


def _walk_stmts(stmts, src, c, field_types, handle_names, local_types, in_unsafe):
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, src, c, field_types, handle_names, local_types, in_unsafe)


def _walk_stmt(stmt, src, c, field_types, handle_names, local_types, in_unsafe):
    if stmt is None:
        return
    if isinstance(stmt, UnsafeStmt):
        # Enter the UNSAFE block — body sees in_unsafe=True.
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            src,
            c,
            field_types,
            handle_names,
            local_types,
            in_unsafe=True,
        )
        return
    if isinstance(stmt, VarDecl):
        vtype = getattr(stmt, "type", None)
        if vtype is not None:
            local_types[stmt.name] = vtype
        init = getattr(stmt, "init", None)
        if init is not None:
            _walk_expr(init, src, c, field_types, handle_names, local_types, in_unsafe)
        return
    if isinstance(stmt, (ConcurrentStmt, ParallelStmt)):
        # A spawned task is a new thread and does NOT inherit the lexical
        # UNSAFE scope of the enclosing block — reset on a PARALLEL boundary.
        is_parallel = isinstance(stmt, ParallelStmt)
        inner = False if is_parallel else in_unsafe
        _walk_stmts(
            getattr(stmt, "body", None) or [], src, c, field_types, handle_names, local_types, inner
        )
        return
    # Every other statement: its expressions and its blocks, derived from its
    # fields (Phase 7 of 11, step 13). The per-kind branches this replaces walked
    # an IF's condition but none of its arms, MATCH by a `subject` no node has,
    # a WHEN IMPLEMENTS by `then_body`, a TRY by `try_body` / `catches`, and had
    # no fallback — so a handle field read in any arm, any loop but WHILE and
    # FOR-IN, a VALUE MATCH or a multi-assign went unchecked. UNSAFE is lexical:
    # these bodies are inside the enclosing UNSAFE block or outside it with it.
    for e in statement_expressions(stmt):
        _walk_expr(e, src, c, field_types, handle_names, local_types, in_unsafe)
    for block in statement_blocks(stmt):
        _walk_stmts(block, src, c, field_types, handle_names, local_types, in_unsafe)
    # DEAD-CANDIDATE 2026-10-09 — the per-kind branches replaced above.
    # if isinstance(stmt, SynchronizedStmt):
    #     _walk_stmts(getattr(stmt, "body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, (AssignStmt, SelfAssignStmt)):
    #     # AssignStmt: `name = expr` (`.name` is the LHS var string, `.expr`
    #     # the RHS). SelfAssignStmt: `.field <op> expr`. Walk the RHS expr.
    #     _walk_expr(getattr(stmt, "expr", None), src, c, field_types,
    #                handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, ExprStmt):
    #     _walk_expr(stmt.expr, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, ReturnStmt):
    #     _walk_expr(getattr(stmt, "expr", None), src, c, field_types,
    #                handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, IfStmt):
    #     ic = getattr(stmt, "if_clause", None)
    #     if ic is not None:
    #         _walk_expr(getattr(ic, "cond", None), src, c, field_types,
    #                    handle_names, local_types, in_unsafe)
    #         _walk_stmts(getattr(ic, "body", None) or [], src, c, field_types,
    #                     handle_names, local_types, in_unsafe)
    #     for ec in (getattr(stmt, "elif_clauses", None) or []):
    #         _walk_expr(getattr(ec, "cond", None), src, c, field_types,
    #                    handle_names, local_types, in_unsafe)
    #         _walk_stmts(getattr(ec, "body", None) or [], src, c, field_types,
    #                     handle_names, local_types, in_unsafe)
    #     _walk_stmts(getattr(stmt, "else_body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, WhileStmt):
    #     _walk_expr(getattr(stmt, "cond", None), src, c, field_types,
    #                handle_names, local_types, in_unsafe)
    #     _walk_stmts(getattr(stmt, "body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, ForInStmt):
    #     _walk_expr(getattr(stmt, "iterable", None), src, c, field_types,
    #                handle_names, local_types, in_unsafe)
    #     _walk_stmts(getattr(stmt, "body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, MatchStmt):
    #     _walk_expr(getattr(stmt, "subject", None), src, c, field_types,
    #                handle_names, local_types, in_unsafe)
    #     for arm in (getattr(stmt, "when_clauses", None) or []):
    #         _walk_stmts(getattr(arm, "body", None) or [], src, c, field_types,
    #                     handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, WhenImplementsStmt):
    #     _walk_stmts(getattr(stmt, "then_body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     _walk_stmts(getattr(stmt, "else_body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, TryStmt):
    #     _walk_stmts(getattr(stmt, "try_body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     for cl in (getattr(stmt, "catches", None) or []):
    #         _walk_stmts(getattr(cl, "body", None) or [], src, c, field_types,
    #                     handle_names, local_types, in_unsafe)
    #     _walk_stmts(getattr(stmt, "finally_body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(stmt, BlockStmt):
    #     _walk_stmts(getattr(stmt, "body", None) or [], src, c, field_types,
    #                 handle_names, local_types, in_unsafe)
    #     return


def _walk_expr(expr, src, c, field_types, handle_names, local_types, in_unsafe):
    """Recurse through expression shapes; fire E3036 on a field access whose
    receiver resolves to a FOREIGN_TYPE typed-handle type, outside UNSAFE."""
    if expr is None:
        return
    if isinstance(expr, FieldAccess):
        if not in_unsafe:
            recv_type = _resolve_type(expr.obj, c, field_types, local_types)
            if recv_type is not None and getattr(recv_type, "name", None) in handle_names:
                line = getattr(expr, "line", 0)
                if ces._ces:
                    ces._ces.report_fatal(3036, src, line, 0, at=expr)
                else:
                    raise ValueError(
                        f"line {line}: foreign-handle field access outside "
                        f"UNSAFE block — see E3036."
                    )
    # E3050 — `opaque[H]->wrap/unwrap` over a typed FOREIGN_TYPE handle lives
    # where the handle lives: inside UNSAFE (I.D.v (c), I.I.viii (c.i)).
    # Run 2 sees the call ROUTED to its `Opaque.wrap[T]` / `unwrap[T]` instance
    # (analyze/templates/methods.py), which keeps the T as written in
    # `opaque_type_arg`; the receiver is no longer an OpaqueReceiver.
    routed = (
        getattr(expr, "opaque_type_arg", None) if not isinstance(expr, OpaqueReceiver) else None
    )
    if (isinstance(expr, OpaqueReceiver) or routed is not None) and not in_unsafe:
        type_arg = getattr(expr, "type_arg", None) if routed is None else routed
        if getattr(type_arg, "name", None) in handle_names:
            line = getattr(expr, "line", 0)
            if ces._ces:
                ces._ces.report_fatal(
                    3050,
                    src,
                    line,
                    0,
                    at=expr,
                    detail=(
                        f"`{type_arg.name}` is a FOREIGN_TYPE handle; box or "
                        f"unbox it inside the UNSAFE block that holds it"
                    ),
                )
            else:
                raise ValueError(
                    f"line {line}: opaque[...] over a FOREIGN_TYPE handle outside "
                    f"an UNSAFE block — see E3050."
                )
    # Every sub-expression, derived from the node's fields (Phase 7 of 11, step
    # 13). A LAMBDA's statement body runs when it is called, not where it is
    # written, so it is walked outside UNSAFE — like PARALLEL.
    for e in expression_children(expr):
        _walk_expr(e, src, c, field_types, handle_names, local_types, in_unsafe)
    if isinstance(expr, LambdaExpr) and isinstance(getattr(expr, "body", None), list):
        _walk_stmts(
            expr.body, src, c, field_types, handle_names, dict(local_types), in_unsafe=False
        )
    # DEAD-CANDIDATE 2026-10-09 — the per-shape descent replaced above.
    #     _walk_expr(expr.obj, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(expr, MethodCallExpr):
    #     _walk_expr(expr.obj, src, c, field_types, handle_names, local_types, in_unsafe)
    #     for a in (expr.args or []):
    #         _walk_expr(a, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(expr, IndexExpr):
    #     _walk_expr(expr.obj, src, c, field_types, handle_names, local_types, in_unsafe)
    #     _walk_expr(expr.index, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(expr, BinaryExpr):
    #     _walk_expr(expr.left, src, c, field_types, handle_names, local_types, in_unsafe)
    #     _walk_expr(expr.right, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(expr, UnaryExpr):
    #     _walk_expr(expr.expr, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return
    # if isinstance(expr, CreateExpr):
    #     for a in (expr.args or []):
    #         _walk_expr(a, src, c, field_types, handle_names, local_types, in_unsafe)
    #     return


def _resolve_type(expr, c, field_types: dict, local_types: dict):
    """Resolve a receiver expression's type. VarRef → local-types map
    (seeded by VarDecl walking + params); SelfRef-rooted single-segment
    FieldAccess → enclosing class field types. Anything else → None
    (conservative; unresolved receivers don't fire)."""
    if isinstance(expr, VarRef):
        return local_types.get(expr.name)
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        if c is not None:
            return field_types.get(c.name, {}).get(expr.field)
    return None
