# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/concurrent_scope_diagnostics.py — CONCURRENT scope contract gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.concurrent_scope_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   V1 Part H — `CONCURRENT { … }` is a structured scope (§12). Its body
#   executes on the calling thread; each `PARALLEL { … }` statement inside
#   the body spawns a task on a new OS thread. The scope-contract analyzer
#   enforces the rules that make the contract load-bearing:
#
#     R2.  A PARALLEL body may not capture a non-owning local from the
#          enclosing scope. It may reference channels, brokers, futures,
#          compile-time constants, and values it owns outright (moved
#          into the block before construction). [E4100 — ACTIVE]
#     R3.  A PARALLEL body may not call an instance method of the
#          enclosing class (implicit-SELF capture). [E4101 — ACTIVE]
#     R4.  A PARALLEL body may not read a `VOLATILE` field of an
#          enclosing scope (that is shared mutable state). [E4102 — DORMANT:
#          VOLATILE-on-field was retired from the parser 2026-05-13, so no
#          field can carry VOLATILE today; the check stays as a defensive
#          future-proof and currently never fires.]
#     R5.  `PARALLEL { … }` outside any enclosing `CONCURRENT { … }` scope
#          is a structural error. [E4105 — ACTIVE]
#     R6.  `CREATE Task(...)` in user `.ev` source is rejected — Task is
#          kernel-constructed via the CONCURRENT scope guard. [E4103 — ACTIVE]
#     R7.  `CREATE Future[T](...)` in user `.ev` source is rejected — Future
#          is kernel-constructed via `WorkerPool.submit(...)`. [E4104 — ACTIVE]
#     R8.  A tight CPU loop inside a PARALLEL body that ignores cancellation
#          gets a "missing yield point" warning. [W4108 — DEFERRED]
#
#   Deferred to V2 (no analyzer surface in V1): `DETACHED CONCURRENT { … }`
#   was the prior R1 (W4106 review-warning); the parser now rejects
#   `DETACHED CONCURRENT` outright so the analyzer never sees the form. R8
#   (W4108 hot-loop yield warning) stays stubbed — it depends on recognising
#   the channel-op / sleep / `currentTask->isCancelled()` escape hatches and
#   is low-value until cooperative cancellation is wired (V2).
#
# ── Capture analysis (R2/R3/R4) ───────────────────────────────────────────────
#   The walk threads two name sets plus the enclosing class context:
#     • outer_refs   — names of *non-owning* locals (`=@` binds, REFERENCE /
#                      MUTABLE REFERENCE decls, and REFERENCE method params)
#                      declared in the enclosing scope. Accumulated as the
#                      enclosing statements are walked; snapshot on entry to a
#                      PARALLEL body. A reference to one of these inside the
#                      body is a non-owning capture → R2.
#     • body_locals  — names declared *inside* the current PARALLEL body; these
#                      shadow `outer_refs` and are never captures.
#     • volatile_fields / method_names — the enclosing class's VOLATILE fields
#                      (R4) and instance-method names (R3, for a bare
#                      implicit-self call — now an ordinary MethodCallExpr
#                      with a SelfRef receiver, like every other self-call).
#   Owning locals (`=`, `:=`, `CREATE`, value types), channels/brokers/futures,
#   and constants are NOT in outer_refs, so they are permitted captures.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_concurrent_scopes(program)          — public entry
#   _walk_stmts / _walk_stmt / _walk_expr        — the contextual walk
# ─────────────────────────────────────────────────────────────────────────────
"""Structured-concurrency scope-contract diagnostic (R2–R7 active; R8 deferred)."""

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
    LambdaExpr,
    ConcurrentStmt,
    ParallelStmt,
    VarDecl,
    MethodCallExpr,
    FieldAccess,
    CreateExpr,
    VarRef,
    SelfRef,
)
# DEAD-CANDIDATE 2026-10-09 — used only by the retired walk(s) below: AssignStmt, BlockStmt, ExprStmt, ForInStmt, IfStmt, MatchStmt, ReturnStmt, SynchronizedStmt, TryStmt, WhenImplementsStmt, WhileStmt, BinaryExpr, UnaryExpr, IndexExpr

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


class _Ctx:
    """Per-class invariants shared across one class's whole walk."""

    __slots__ = (
        "src",
        "volatile_fields",
        "method_names",
        "program",
        "outer_names",
        "written",
        "uncertain",
    )

    def __init__(
        self, src: str, volatile_fields: "set[str]", method_names: "set[str]", program=None
    ):
        self.src = src
        self.volatile_fields = volatile_fields
        self.method_names = method_names
        self.program = program  # where the verdict ledger is read (positive branches)
        # The enclosing body's own names — parameters and locals declared outside any
        # PARALLEL — each with whether it is a borrow (REFERENCE / MUTABLE REFERENCE).
        self.outer_names: dict[str, bool] = {}
        # Names written inside the outermost CONCURRENT, and names passed to a call
        # whose parameter modes are not known (so a write cannot be ruled out).
        self.written: set[str] = set()
        self.uncertain: set[str] = set()


def _fire(code: int, src: str, line: int, at=None, detail=None) -> None:
    """Route a violation through CES when live (real compile → raises
    RecoverableError / sys.exits), and ALWAYS raise ValueError so the
    pass-unit harness (which runs with `ces._ces = None`) can capture the
    code. The `raise` is dead code in a real compile — report_fatal never
    returns. Mirrors the hidden_class_diagnostics idiom."""
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at, detail=detail)
    raise ValueError(f"line {line}: E{code}")


def _vouch(ctx, node, claim_name: str) -> None:
    """Vouch `claim_name` on `node` where the node owes it (only inside a CONCURRENT
    body, `inside_concurrent_body`)."""
    program = ctx.program
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(owed, claim_name), "concurrent_scopes")


_KERNEL_SYNCHRONIZED = frozenset({"Lock", "Mutex", "Future", "MessageBroker", "Channel"})


def _kernel_head(decl) -> "str | None":
    """`Mutex` for the kernel's `Mutex[T]` however its instance is named (`ENVZN:Mutex[int32]`
    in the module that uses it, `Mutex[int32]` inside the kernel); None for any other."""
    name = decl.name
    if name.startswith("ENVZN:"):
        name = name[len("ENVZN:") :]
    elif decl.module != "ENVZN":
        return None
    return name.split("[", 1)[0]


def _synchronized(program, resolved) -> bool:
    """A type that synchronizes its own state: any SHARED CLASS (a monitor), and the
    kernel's Lock, Mutex[T], Future[T], MessageBroker[T], Channel[T] and Atomic classes."""
    decl = resolved.decl
    if resolved.kind.name != "CLASS" or decl is None:
        return False
    head = _kernel_head(decl)
    if head is not None and (head in _KERNEL_SYNCHRONIZED or head.startswith("Atomic")):
        return True
    from compiler.analyze.resolve_names import run_universe

    try:
        return run_universe(program).is_shared_eligible(decl)
    except Exception:  # a name the universe does not hold: not proven a monitor
        return False


_CHANGED = (
    "`{name}` is changed inside the CONCURRENT (assigned, lent mutably, or a "
    "MODIFY call), so tasks sharing it race; use a Mutex, a Channel or a SHARED CLASS"
)


def _judge_outer_name(expr, ctx, is_outer_ref: bool, line: int) -> None:
    from compiler.analyze.acceptance.proof import is_proven, proven_type

    program = ctx.program
    resolved = proven_type(program, expr) if program is not None else None
    borrowed = is_outer_ref or ctx.outer_names.get(expr.name, False)
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        borrowed, resolved = True, resolved.args[0]
    if not is_proven(resolved):
        if borrowed:
            _fire(4100, ctx.src, line, at=expr)  # the old rule: never a borrow
        return  # unknown: owed, not judged
    if _synchronized(program, resolved):
        _vouch(ctx, expr, "CONCURRENT_NO_OUTER_BORROW")
        return
    name = expr.name
    if borrowed:
        _fire(
            4100,
            ctx.src,
            line,
            at=expr,
            detail=f"`{name}` is a borrow; a task may borrow only a type that synchronizes itself",
        )
    # Shared only for reading (Brian, 2026-11-19): nothing inside the CONCURRENT
    # changes it, so every task reads the same value and none can race.
    if name in ctx.written:
        _fire(4100, ctx.src, line, at=expr, detail=_CHANGED.format(name=name))
    if name not in ctx.uncertain:
        _vouch(ctx, expr, "CONCURRENT_NO_OUTER_BORROW")


def _vouch_body_confined(ctx, stmt) -> None:
    """BODY_CONFINED holds for a CONCURRENT whose every name and call has discharged
    its own confinement claim (E4100 / E4101 passed, and nothing is left unproven)."""
    ledger = getattr(ctx.program, "verdict_ledger", None)
    if ledger is None:
        return
    claims = ("CONCURRENT_NO_OUTER_BORROW", "CONCURRENT_NO_INSTANCE_CALL")

    def confined_expr(e) -> bool:
        if e is None:
            return True
        if ledger.has_entry(e) and any(c in ledger.entry_of(e).outstanding for c in claims):
            return False
        return all(confined_expr(child) for child in expression_children(e))

    def confined(block) -> bool:
        return all(
            all(confined_expr(e) for e in statement_expressions(st))
            and all(confined(inner) for inner in statement_blocks(st))
            for st in block or []
        )

    if confined(getattr(stmt, "body", None) or []):
        _vouch(ctx, stmt, "BODY_CONFINED")


def _judge_self_field(expr, ctx, line: int) -> None:
    from compiler.analyze.acceptance.proof import is_proven, proven_type

    program = ctx.program
    resolved = proven_type(program, expr) if program is not None else None
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        resolved = resolved.args[0]
    if not is_proven(resolved) or _synchronized(program, resolved):
        return
    name = f".{expr.field}"
    if name in ctx.written:
        _fire(4100, ctx.src, line, at=expr, detail=_CHANGED.format(name=name))


def _writes_within(stmts, program) -> "tuple[set[str], set[str]]":
    """The names changed anywhere in `stmts` — an assignment's root, an element or
    field write's root, an argument to a MUTABLE REFERENCE or LOAD parameter, the
    receiver of a MODIFY call — and the names a call that did not resolve reaches
    (as receiver or argument), where a change cannot be ruled out."""
    written: set[str] = set()
    uncertain: set[str] = set()
    records = getattr(program, "call_resolutions", None) or {}

    def root(e) -> "str | None":
        """`x` for `x`, `x.f`, `x[i]`; `.f` for a field of SELF reached the same way."""
        while type(e).__name__ in ("FieldAccess", "IndexExpr", "MultiIndexExpr"):
            if type(e).__name__ == "FieldAccess" and isinstance(getattr(e, "obj", None), SelfRef):
                return f".{e.field}"
            e = getattr(e, "obj", None)
        return e.name if isinstance(e, VarRef) else None

    def expr_walk(e) -> None:
        if e is None:
            return
        if isinstance(e, MethodCallExpr):
            decl = getattr(records.get(getattr(e, "nid", None)), "decl", None)
            # A MODIFY method changes its receiver; a non-MODIFY one cannot (E1098).
            receiver = root(getattr(e, "obj", None))
            if receiver is not None:
                if decl is None:
                    uncertain.add(receiver)
                elif type(decl).__name__ == "MethodDecl" and decl.is_modify:
                    written.add(receiver)
            params = getattr(decl, "params", None)
            for i, a in enumerate(getattr(e, "args", None) or []):
                r = root(a)
                if r is None:
                    continue
                p = params[i] if params is not None and i < len(params) else None
                if p is None:
                    uncertain.add(r)
                elif getattr(p, "is_mutable_reference", False) or getattr(p, "is_load", False):
                    written.add(r)
        for child in expression_children(e):
            expr_walk(child)

    def stmt_walk(block) -> None:
        for st in block or []:
            kind = type(st).__name__
            if kind == "AssignStmt":
                written.add(st.name)
            elif kind == "SelfAssignStmt":
                written.add(f".{st.field}")
            elif kind == "IndexedAssignStmt":
                r = root(getattr(st, "target", None))
                if r is not None:
                    written.add(r)
            for e in statement_expressions(st):
                expr_walk(e)
            for inner in statement_blocks(st):
                stmt_walk(inner)

    stmt_walk(stmts)
    return written, uncertain


def _is_nonowning_decl(stmt) -> bool:
    """A VarDecl is non-owning when it binds a reference (`=@`) or its type
    is REFERENCE / MUTABLE REFERENCE. Owning forms (`=`, `:=`, CREATE, value
    types) own their value outright and are permitted captures."""
    if getattr(stmt, "op", None) == "=@":
        return True
    t = getattr(stmt, "type", None)
    return bool(getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False))


def diagnose_concurrent_scopes(program: "Program", src: str = "", index=None) -> None:
    """Walk every method / INIT / CLEANUP body and enforce the scope
    contract. R5 (PARALLEL outside CONCURRENT), R6/R7 (CREATE Task/Future),
    and R2/R3/R4 (capture / implicit-SELF / VOLATILE inside a PARALLEL body)
    all fire. R8 (hot-loop warning) is deferred.

    `in_concurrent` becomes True once any enclosing CONCURRENT opens a scope;
    `in_parallel` once inside a PARALLEL body (where the capture rules apply).
    Method REFERENCE params seed `outer_refs` so capturing them is caught."""
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP; operators were never walked (Phase 7 of 11, step 13). Every
    # finding names its own class's file.
    index = index_for(program, index, src)
    for owner, c, body in executable_bodies(index):
        volatile_fields = {
            f.name
            for f in (getattr(c, "fields", None) or [])
            if "VOLATILE" in (getattr(f, "modifiers", None) or [])
        }
        method_names = {
            str(_n)
            for m in (getattr(c, "methods", None) or [])
            if (_n := getattr(m, "name", None)) is not None
        }
        ctx = _Ctx(getattr(c, "source_file", "") or src, volatile_fields, method_names, program)
        ctx.outer_names = {
            p.name: bool(
                getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False)
            )
            for p in owner_params(owner)
            if isinstance(getattr(p, "name", None), str)
        }
        outer_refs = {
            p.name
            for p in owner_params(owner)
            if getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False)
        }
        _walk_stmts(
            body,
            ctx,
            in_concurrent=False,
            in_parallel=False,
            outer_refs=outer_refs,
            body_locals=set(),
        )
    # DEAD-CANDIDATE 2026-10-09 — the class-by-class loop replaced above.
    # for c in program.classes:
    #     volatile_fields = {
    #         f.name for f in (getattr(c, "fields", None) or [])
    #         if "VOLATILE" in (getattr(f, "modifiers", None) or [])
    #     }
    #     # Filter inside the comprehension. `discard(None)` removes the VALUE
    #     # but cannot change the set's element TYPE, so the result stayed
    #     # `set[Any | None]` where `_Ctx` wants `set[str]`.
    #     method_names = {
    #         str(_n) for m in (getattr(c, "methods", None) or [])
    #         if (_n := getattr(m, "name", None)) is not None
    #     }
    #     ctx = _Ctx(src, volatile_fields, method_names)
    #
    #     bodies = []
    #     for m in (getattr(c, "methods", None) or []):
    #         bodies.append(m)
    #     primary_init = getattr(c, "init", None)
    #     if primary_init is not None:
    #         bodies.append(primary_init)
    #     for i in (getattr(c, "extra_inits", None) or []):
    #         bodies.append(i)
    #
    #     for m in bodies:
    #         outer_refs = {
    #             p.name for p in (getattr(m, "params", None) or [])
    #             if getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False)
    #         }
    #         _walk_stmts(getattr(m, "body", None) or [], ctx,
    #                     in_concurrent=False, in_parallel=False,
    #                     outer_refs=outer_refs, body_locals=set())
    #     # CLEANUP has no params.
    #     _walk_stmts(getattr(c, "cleanup", None) or [], ctx,
    #                 in_concurrent=False, in_parallel=False,
    #                 outer_refs=set(), body_locals=set())


def _walk_stmts(stmts, ctx, in_concurrent, in_parallel, outer_refs, body_locals) -> None:
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, ctx, in_concurrent, in_parallel, outer_refs, body_locals)


def _walk_stmt(stmt, ctx, in_concurrent, in_parallel, outer_refs, body_locals) -> None:
    if stmt is None:
        return
    src = ctx.src
    line = getattr(stmt, "line", 0) or 0

    if isinstance(stmt, ConcurrentStmt):
        # CONCURRENT opens a structured scope; the body runs on the calling
        # thread. Locals declared before it stay visible inside (outer_refs
        # keeps accumulating); in_parallel is unchanged. The outermost one
        # records what is written anywhere inside it, for the read-only rule.
        if not in_concurrent:
            ctx.written, ctx.uncertain = _writes_within(
                getattr(stmt, "body", None) or [], ctx.program
            )
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            ctx,
            in_concurrent=True,
            in_parallel=in_parallel,
            outer_refs=outer_refs,
            body_locals=body_locals,
        )
        _vouch_body_confined(ctx, stmt)
        return
    if isinstance(stmt, ParallelStmt):
        # R5 — PARALLEL is only legal inside a (transitively) enclosing
        # CONCURRENT: otherwise the task has no scope to register with, no
        # parent to cancel, no guaranteed join point.
        if not in_concurrent:
            _fire(4105, src, line)
        # Enter the task body: capture rules apply. The enclosing non-owning
        # locals (outer_refs as accumulated so far) become the capture set;
        # body-local declarations start fresh.
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            ctx,
            in_concurrent=True,
            in_parallel=True,
            outer_refs=outer_refs,
            body_locals=set(),
        )
        return

    if isinstance(stmt, VarDecl):
        name = getattr(stmt, "name", None)
        if in_parallel:
            if name:
                body_locals.add(name)
        else:
            if name and _is_nonowning_decl(stmt):
                outer_refs.add(name)
            if name:
                ctx.outer_names[name] = _is_nonowning_decl(stmt)
        init = getattr(stmt, "init", None)
        if init is not None:
            _walk_expr(init, ctx, in_parallel, outer_refs, body_locals, line)
        return
    # Every other statement: its expressions and its blocks, derived from its
    # fields (Phase 7 of 11, step 13). The per-kind branches this replaces read
    # fields no node has — `AssignStmt.value` / `.target`, `ReturnStmt.values`,
    # `MatchStmt.subject`, `WhenImplementsStmt.then_body`, `TryStmt.try_body` /
    # `.catches`, `BlockStmt.stmts` — so inside a task body an assignment's
    # value, a MATCH subject, RECOVER arms, a WHEN arm and a bare block were never
    # checked for a capture, and every loop but WHILE and FOR-IN, VALUE MATCH and
    # UNSAFE had their bodies skipped: a PARALLEL inside one escaped R5.
    for e in statement_expressions(stmt):
        _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, line)
    for block in statement_blocks(stmt):
        _walk_stmts(block, ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    # DEAD-CANDIDATE 2026-10-09 — the per-kind branches replaced above.
    # if isinstance(stmt, AssignStmt):
    #     _walk_expr(getattr(stmt, "value", None), ctx, in_parallel, outer_refs, body_locals, line)
    #     lhs = getattr(stmt, "target", None) or getattr(stmt, "lhs", None)
    #     if lhs is not None:
    #         _walk_expr(lhs, ctx, in_parallel, outer_refs, body_locals, line)
    #     return
    # if isinstance(stmt, ExprStmt):
    #     _walk_expr(stmt.expr, ctx, in_parallel, outer_refs, body_locals, line)
    #     return
    # if isinstance(stmt, ReturnStmt):
    #     for e in (getattr(stmt, "values", None) or []):
    #         _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, line)
    #     single = getattr(stmt, "expr", None)
    #     if single is not None:
    #         _walk_expr(single, ctx, in_parallel, outer_refs, body_locals, line)
    #     return
    # if isinstance(stmt, IfStmt):
    #     ic = getattr(stmt, "if_clause", None)
    #     if ic is not None:
    #         _walk_expr(getattr(ic, "cond", None), ctx, in_parallel, outer_refs, body_locals, line)
    #         _walk_stmts(getattr(ic, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     for ec in (getattr(stmt, "elif_clauses", None) or []):
    #         _walk_expr(getattr(ec, "cond", None), ctx, in_parallel, outer_refs, body_locals, line)
    #         _walk_stmts(getattr(ec, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     _walk_stmts(getattr(stmt, "else_body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, WhileStmt):
    #     _walk_expr(getattr(stmt, "cond", None), ctx, in_parallel, outer_refs, body_locals, line)
    #     _walk_stmts(getattr(stmt, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, ForInStmt):
    #     _walk_expr(getattr(stmt, "iterable", None), ctx, in_parallel, outer_refs, body_locals, line)
    #     _walk_stmts(getattr(stmt, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, MatchStmt):
    #     _walk_expr(getattr(stmt, "subject", None), ctx, in_parallel, outer_refs, body_locals, line)
    #     for arm in (getattr(stmt, "when_clauses", None) or []):
    #         _walk_stmts(getattr(arm, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, WhenImplementsStmt):
    #     _walk_stmts(getattr(stmt, "then_body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     _walk_stmts(getattr(stmt, "else_body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, TryStmt):
    #     _walk_stmts(getattr(stmt, "try_body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     for cl in (getattr(stmt, "catches", None) or []):
    #         _walk_stmts(getattr(cl, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     _walk_stmts(getattr(stmt, "finally_body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, SynchronizedStmt):
    #     _walk_expr(getattr(stmt, "mutex_expr", None), ctx, in_parallel, outer_refs, body_locals, line)
    #     _walk_stmts(getattr(stmt, "body", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # if isinstance(stmt, BlockStmt):
    #     _walk_stmts(getattr(stmt, "stmts", None) or [], ctx, in_concurrent, in_parallel, outer_refs, body_locals)
    #     return
    # # Other statements — recurse into obvious sub-expression fields.
    # for attr in ("expr", "value", "condition"):
    #     e = getattr(stmt, attr, None)
    #     if e is not None:
    #         _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, line)


def _walk_expr(expr, ctx, in_parallel, outer_refs, body_locals, line) -> None:
    """Recurse through expressions. Inside a PARALLEL body, fire the capture
    rules R2 (non-owning local), R3 (implicit-SELF method call), R4 (VOLATILE
    field read). R6/R7 (CREATE Task/Future) fire anywhere."""
    if expr is None:
        return
    src = ctx.src
    eline = getattr(expr, "line", 0) or line

    if isinstance(expr, VarRef):
        # R2, widened (Brian, 2026-11-19; I.L (a)): a task body may use an outer
        # name whose type synchronizes itself, or one that nothing inside the
        # CONCURRENT changes (no assignment, no mutable lend, no MODIFY call), so
        # it is only read. Anything else is shared mutable state two tasks race
        # on. A borrow (REFERENCE) is allowed only to a synchronized kind.
        if in_parallel and expr.name not in body_locals and expr.name in ctx.outer_names:
            _judge_outer_name(expr, ctx, expr.name in outer_refs, eline)
        else:
            # A body local, a constant or a type name, or code the calling thread
            # runs: no outer variable is shared with a task.
            _vouch(ctx, expr, "CONCURRENT_NO_OUTER_BORROW")
    elif isinstance(expr, MethodCallExpr):
        # R3 — a call whose receiver is the enclosing instance (`.m()` /
        # `->m()` with an implicit SELF receiver) captures SELF.
        if in_parallel and isinstance(getattr(expr, "obj", None), SelfRef):
            _fire(4101, src, eline)
        else:
            # The positive branch (Phase 9 of 11, step 4): a call on any other
            # receiver, or one outside a task body, captures no instance.
            _vouch(ctx, expr, "CONCURRENT_NO_INSTANCE_CALL")
    elif isinstance(expr, FieldAccess):
        # R4 — reading a VOLATILE field of the enclosing instance is reading
        # shared mutable state from a task body.
        if (
            in_parallel
            and isinstance(getattr(expr, "obj", None), SelfRef)
            and getattr(expr, "field", None) in ctx.volatile_fields
        ):
            _fire(4102, src, eline)
        elif in_parallel and isinstance(getattr(expr, "obj", None), SelfRef):
            # A field of the enclosing instance is an enclosing name too (I.L (a),
            # `n := .sharedCounter`): the same rule as an outer local.
            _judge_self_field(expr, ctx, eline)
    elif isinstance(expr, CreateExpr):
        # R6 / R7 — block direct construction of kernel-managed concurrency
        # handles. Task is built by the CONCURRENT scope guard; Future by
        # `WorkerPool.submit(...)`. The kernel construction paths emit
        # `new ENVZN::Task(...)` / `new ENVZN::Future<T>(...)` directly from
        # C++ and bypass this pass, so there are no kernel false-positives.
        # Task and Future are the KERNEL's: `CREATE ENVZN::Task(...)` is the same
        # construction as `CREATE Task(...)` (the qualifier is stored apart,
        # Phase 8 step 4); another module's own `Task` is not this handle.
        cls_name = expr.class_name if expr.class_namespace in (None, "ENVZN") else None
        cls_name = (
            template_uses.head(cls_name) if cls_name else cls_name
        )  # M2: `CREATE Future[T]` retargeted
        if cls_name == "Task":
            _fire(4103, src, eline)
        elif cls_name == "Future":
            _fire(4104, src, eline)
    # Every sub-expression, derived from the node's fields (Phase 7 of 11, step
    # 13): the shapes listed before skipped a lambda, a conversion's operand, an
    # array literal and every other kind. A LAMBDA's statement body is walked
    # with the task context it is written in — a name it reads inside a PARALLEL
    # body is captured by the task — but it opens no CONCURRENT scope: it runs
    # when called, so a PARALLEL inside it answers to its own enclosing scope.
    for e in expression_children(expr):
        _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, eline)
    if isinstance(expr, LambdaExpr) and isinstance(getattr(expr, "body", None), list):
        # A lambda's parameters are names (`list[str]`), local to its body.
        lambda_locals = set(body_locals) | set(getattr(expr, "params", None) or [])
        _walk_stmts(
            expr.body,
            ctx,
            in_concurrent=False,
            in_parallel=in_parallel,
            outer_refs=outer_refs,
            body_locals=lambda_locals,
        )
    # DEAD-CANDIDATE 2026-10-09 — the per-shape walk replaced above.
    # if isinstance(expr, VarRef):
    #     # R2 — a reference to an enclosing non-owning local that isn't
    #     # shadowed by a body-local declaration is a forbidden capture.
    #     if in_parallel and expr.name in outer_refs and expr.name not in body_locals:
    #         _fire(4100, src, eline)
    #     return
    # if isinstance(expr, MethodCallExpr):
    #     # R3 — a call whose receiver is the enclosing instance (`.m()` /
    #     # `->m()` with an implicit SELF receiver) captures SELF.
    #     if in_parallel and isinstance(getattr(expr, "obj", None), SelfRef):
    #         _fire(4101, src, eline)
    #     _walk_expr(expr.obj, ctx, in_parallel, outer_refs, body_locals, eline)
    #     for a in (expr.args or []):
    #         _walk_expr(a, ctx, in_parallel, outer_refs, body_locals, eline)
    #     return
    # if isinstance(expr, FieldAccess):
    #     # R4 — reading a VOLATILE field of the enclosing instance is reading
    #     # shared mutable state from a task body.
    #     if (in_parallel and isinstance(getattr(expr, "obj", None), SelfRef)
    #             and getattr(expr, "field", None) in ctx.volatile_fields):
    #         _fire(4102, src, eline)
    #     _walk_expr(expr.obj, ctx, in_parallel, outer_refs, body_locals, eline)
    #     return
    # if isinstance(expr, IndexExpr):
    #     _walk_expr(expr.obj, ctx, in_parallel, outer_refs, body_locals, eline)
    #     _walk_expr(expr.index, ctx, in_parallel, outer_refs, body_locals, eline)
    #     return
    # if isinstance(expr, BinaryExpr):
    #     _walk_expr(expr.left, ctx, in_parallel, outer_refs, body_locals, eline)
    #     _walk_expr(expr.right, ctx, in_parallel, outer_refs, body_locals, eline)
    #     return
    # if isinstance(expr, UnaryExpr):
    #     _walk_expr(expr.expr, ctx, in_parallel, outer_refs, body_locals, eline)
    #     return
    # if isinstance(expr, CreateExpr):
    #     # R6 / R7 — block direct construction of kernel-managed concurrency
    #     # handles. Task is built by the CONCURRENT scope guard; Future by
    #     # `WorkerPool.submit(...)`. The kernel construction paths emit
    #     # `new ENVZN::Task(...)` / `new ENVZN::Future<T>(...)` directly from
    #     # C++ and bypass this pass, so there are no kernel false-positives.
    #     cls_name = getattr(expr, "class_name", None) or getattr(expr, "type_name", None)
    #     if cls_name == "Task":
    #         _fire(4103, src, eline)
    #     elif cls_name == "Future":
    #         _fire(4104, src, eline)
    #     for a in (expr.args or []):
    #         _walk_expr(a, ctx, in_parallel, outer_refs, body_locals, eline)
    #     return


# ── E4114: `currentTask` is read, never held (I.L.ii (c)) ─────────────────────
# `currentTask` is the executing task's handle, injected into a PARALLEL body as a
# borrow of the runtime's task (the spawn stub binds `ENVZN::Task&`). Its whole
# surface is three calls; anything that keeps the handle — a declaration, an
# assignment, an argument, a return, a capture — lets it outlive the task it
# names, which is the unstructured lifetime the scope model removes.
_CURRENT_TASK_OPERATIONS = frozenset({"sleep", "isCancelled", "name"})


def diagnose_current_task_uses(program: "Program", src: str = "", index=None) -> None:
    """E4114 on every use of `currentTask` inside a PARALLEL body other than as the
    receiver of `sleep`, `isCancelled` or `name`. Outside a PARALLEL body the name
    does not resolve (E2051). Every site is reported."""
    from compiler.common.ces import RecoverableError, file_of

    if ces._ces is None:
        return
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind("VarRef"):
        node = entry.node
        if node.name != "currentTask":
            continue
        if not any(isinstance(a.node, ParallelStmt) for a in index.ancestors(entry)):
            continue
        parent = entry.parent
        if (
            isinstance(parent, MethodCallExpr)
            and entry.field_name == "obj"
            and parent.method in _CURRENT_TASK_OPERATIONS
        ):
            continue
        try:
            ces._ces.report_error(
                4114,
                file_of(node) or entry.source_file or src,
                getattr(node, "line", 0) or 0,
                getattr(node, "col", 0) or 0,
                at=node,
                detail="call `currentTask->sleep(ms)`, `->isCancelled()` or `->name()` on it; "
                "it cannot be stored, assigned, or passed",
            )
        except RecoverableError:
            pass
