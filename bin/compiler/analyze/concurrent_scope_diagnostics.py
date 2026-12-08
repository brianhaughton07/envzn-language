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
#   V1 Part H — `CONCURRENT { … }` is a structured scope (I.L.i). Its body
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
#          the parser no longer accepts VOLATILE on a field, so no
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
        """Does:    holds what one body's walk shares: its file, the class's VOLATILE fields and
                 method names, the program, and the CONCURRENT write sets.
        When:    diagnose_concurrent_scopes, once per executable body.
        Expects: src: the class's source file. volatile_fields: its VOLATILE field names.
                 method_names: its method names. program: the analyzed Program, or None.
        Returns: nothing.
        Mutates: the new instance's slots; `outer_names` starts empty, as do `written` and
                 `uncertain`.
        Fails:   never.
        Errors:  never.

        `outer_names` maps each name the enclosing body declares outside any PARALLEL to whether
        it is a borrow. `written` holds the names changed inside the outermost CONCURRENT, and
        `uncertain` those passed to a call whose parameter modes are not known.
        """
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
    """Does:    reports one scope-contract violation and ends the pass.
    When:    _walk_stmt (E4105), _walk_expr (E4101, E4102, E4103, E4104), _judge_outer_name
             and _judge_self_field (E4100).
    Expects: code: the error number. src, line: the location. at: the node to span, or None.
             detail: the per-site line, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code>, fatal, so the build fails. A ValueError naming the code always follows,
             which the pass-unit harness (no CES engine) captures.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at, detail=detail)
    raise ValueError(f"line {line}: E{code}")


def _vouch(ctx, node, claim_name: str) -> None:
    """Does:    vouches one concurrency claim on a node that owes it.
    When:    _judge_outer_name, _vouch_body_confined and _walk_expr, on their positive
             branches.
    Expects: ctx: the body's _Ctx. node: the AST node. claim_name: the obligation's name.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing when no ledger is open, or the node does not owe the claim (only a
             node inside a CONCURRENT body does, `inside_concurrent_body`).
    Errors:  never.
    """
    program = ctx.program
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(node) or not ledger.entry_of(node).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(owed, claim_name), "concurrent_scopes")


_KERNEL_SYNCHRONIZED = frozenset({"Lock", "Mutex", "Future", "MessageBroker", "Channel"})


def _kernel_head(decl) -> "str | None":
    """Does:    names a kernel class's template head however its instance is named.
    When:    _synchronized.
    Expects: decl: a class declaration with `name` and `module`.
    Returns: `Mutex` for `ENVZN:Mutex[int32]` (the name in a using module) or `Mutex[int32]`
             inside the kernel; None for a class from any other module.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = decl.name
    if name.startswith("ENVZN:"):
        name = name[len("ENVZN:") :]
    elif decl.module != "ENVZN":
        return None
    return name.split("[", 1)[0]


def _synchronized(program, resolved) -> bool:
    """Does:    tests whether a type synchronizes its own state.
    When:    _judge_outer_name and _judge_self_field.
    Expects: program: the analyzed Program. resolved: the value's ResolvedType.
    Returns: True for any SHARED CLASS (a monitor), and the kernel's Lock, Mutex[T],
             Future[T], MessageBroker[T], Channel[T] and Atomic classes; False for any other
             type or a non-class.
    Mutates: nothing.
    Fails:   returns False when the type universe does not hold the name: not proven a
             monitor.
    Errors:  never.
    """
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
    """Does:    applies R2 (E4100) to a name from the enclosing scope read inside a PARALLEL
             body.
    When:    _walk_expr, for a VarRef that is an outer name and not a body local.
    Expects: expr: the VarRef. ctx: the body's _Ctx. is_outer_ref: whether it is a
             non-owning outer local. line: the fallback line.
    Returns: nothing.
    Mutates: the verdict ledger, CONCURRENT_NO_OUTER_BORROW, when the use is allowed.
    Fails:   an outer owned name of unknown type is owed, not judged.
    Errors:  E4100 through _fire: for a borrow of a type that does not synchronize itself,
             an unproven borrow, or a name changed inside the CONCURRENT.

    R2, widened (I.L (a)): a task may use an outer name whose type
    synchronizes itself, or one nothing inside the CONCURRENT changes (no assignment, no
    mutable lend, no MODIFY call), so every task reads the same value and none can race.
    """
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
    # Shared only for reading: nothing inside the CONCURRENT
    # changes it, so every task reads the same value and none can race.
    if name in ctx.written:
        _fire(4100, ctx.src, line, at=expr, detail=_CHANGED.format(name=name))
    if name not in ctx.uncertain:
        _vouch(ctx, expr, "CONCURRENT_NO_OUTER_BORROW")


def _vouch_body_confined(ctx, stmt) -> None:
    """Does:    vouches BODY_CONFINED for a CONCURRENT whose every name and call has
             discharged its own confinement claim.
    When:    _walk_stmt, after walking a CONCURRENT's body.
    Expects: ctx: the body's _Ctx. stmt: the ConcurrentStmt.
    Returns: nothing.
    Mutates: the verdict ledger.
    Fails:   does nothing when no ledger is open, or when any expression in the body still
             owes CONCURRENT_NO_OUTER_BORROW or CONCURRENT_NO_INSTANCE_CALL.
    Errors:  never.
    """
    ledger = getattr(ctx.program, "verdict_ledger", None)
    if ledger is None:
        return
    claims = ("CONCURRENT_NO_OUTER_BORROW", "CONCURRENT_NO_INSTANCE_CALL")

    def confined_expr(e) -> bool:
        """Does:    tests whether an expression and its children owe no confinement claim.
        When:    confined; itself, recursively.
        Expects: e: an expression, or None.
        Returns: True when none of them still owes either claim; True for None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if e is None:
            return True
        if ledger.has_entry(e) and any(c in ledger.entry_of(e).outstanding for c in claims):
            return False
        return all(confined_expr(child) for child in expression_children(e))

    def confined(block) -> bool:
        """Does:    tests whether every expression in a block and its nested blocks is confined.
        When:    _vouch_body_confined; itself, recursively.
        Expects: block: a statement list, or None.
        Returns: True when confined_expr holds throughout; True for an empty block.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return all(
            all(confined_expr(e) for e in statement_expressions(st))
            and all(confined(inner) for inner in statement_blocks(st))
            for st in block or []
        )

    if confined(getattr(stmt, "body", None) or []):
        _vouch(ctx, stmt, "BODY_CONFINED")


def _judge_self_field(expr, ctx, line: int) -> None:
    """Does:    applies R2 (E4100) to a field of the enclosing instance read inside a PARALLEL
             body (`n := .sharedCounter`, I.L (a)).
    When:    _walk_expr, for a SELF field that is not VOLATILE.
    Expects: expr: the FieldAccess. ctx: the body's _Ctx. line: the fallback line.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a field of unknown type or one that synchronizes itself.
    Errors:  E4100 through _fire, when the field is changed inside the CONCURRENT.
    """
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
    """Does:    finds the names changed anywhere in a block, and those a change cannot be
             ruled out for.
    When:    _walk_stmt, on entering the outermost CONCURRENT.
    Expects: stmts: the CONCURRENT's body. program: the analyzed Program, for its
             `call_resolutions`.
    Returns: `(written, uncertain)`. written: an assignment's root, an element or field
             write's root, an argument to a MUTABLE REFERENCE or LOAD parameter, the
             receiver of a MODIFY call. uncertain: the receiver or arguments of a call that
             did not resolve. A SELF field is spelled `.f`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    written: set[str] = set()
    uncertain: set[str] = set()
    records = getattr(program, "call_resolutions", None) or {}

    def root(e) -> "str | None":
        """Does:    names the variable an expression is reached through.
        When:    expr_walk and stmt_walk.
        Expects: e: an expression, or None.
        Returns: `x` for `x`, `x.f`, `x[i]`; `.f` for a field of SELF reached the same way; None
                 when the root is no VarRef.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        while type(e).__name__ in ("FieldAccess", "IndexExpr", "MultiIndexExpr"):
            if type(e).__name__ == "FieldAccess" and isinstance(getattr(e, "obj", None), SelfRef):
                return f".{e.field}"
            e = getattr(e, "obj", None)
        return e.name if isinstance(e, VarRef) else None

    def expr_walk(e) -> None:
        """Does:    records the names an expression's calls change or may change.
        When:    stmt_walk, for each statement expression; itself, for each child.
        Expects: e: an expression, or None.
        Returns: nothing.
        Mutates: _writes_within's `written` and `uncertain` sets.
        Fails:   never.
        Errors:  never.

        A MODIFY method changes its receiver; a non-MODIFY one cannot (E1098).
        """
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
        """Does:    records the names a block's statements write, then walks their expressions
                 and nested blocks.
        When:    _writes_within; itself, for each nested block.
        Expects: block: a statement list, or None.
        Returns: nothing.
        Mutates: _writes_within's `written` and `uncertain` sets.
        Fails:   never.
        Errors:  never.
        """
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
    """Does:    tests whether a VarDecl binds a borrow.
    When:    _walk_stmt, for a declaration outside a PARALLEL body.
    Expects: stmt: a VarDecl.
    Returns: True for an `=@` bind or a REFERENCE / MUTABLE REFERENCE type; False for an
             owning form (`=`, `:=`, CREATE, a value type), which owns its value outright.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(stmt, "op", None) == "=@":
        return True
    t = getattr(stmt, "type", None)
    return bool(getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False))


def diagnose_concurrent_scopes(program: "Program", src: str = "", index=None) -> None:
    """Does:    enforces the CONCURRENT scope contract in every executable body: R5 (E4105),
             R6 / R7 (E4103 / E4104) and the capture rules R2 / R3 / R4 (E4100 / E4101 /
             E4102); R8 is deferred.
    When:    the analyzer pipeline's `concurrent_scopes` pass (pipeline_definition);
             tests/test_passes.py, tests/test_concurrency_family_reach.py.
    Expects: program: the analyzed Program. src: the fallback file. index: the pipeline's
             node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through the walk's positive branches.
    Fails:   does nothing for a body with no CONCURRENT, PARALLEL or CREATE of Task / Future.
    Errors:  none of its own; the first violation's code propagates, fatal, so the build
             fails.

    Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP;
    none is skipped. Every finding names its own class's
    file. The owner's parameters seed `outer_names`, and its REFERENCE parameters `outer_refs`,
    so capturing them is caught.
    """
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP; none is skipped. Every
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


def _walk_stmts(stmts, ctx, in_concurrent, in_parallel, outer_refs, body_locals) -> None:
    """Does:    walks a statement list under the current scope context.
    When:    diagnose_concurrent_scopes, per body; _walk_stmt, for nested blocks; _walk_expr,
             for a lambda's statement body.
    Expects: stmts: a statement list, or None. ctx: the body's _Ctx. in_concurrent: whether a
             CONCURRENT encloses it. in_parallel: whether a PARALLEL body does. outer_refs:
             the non-owning outer locals. body_locals: the names the PARALLEL body declares.
    Returns: nothing.
    Mutates: outer_refs, body_locals and the _Ctx, through _walk_stmt.
    Fails:   does nothing for an empty or missing list.
    Errors:  none of its own; violations propagate from _walk_stmt.
    """
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, ctx, in_concurrent, in_parallel, outer_refs, body_locals)


def _walk_stmt(stmt, ctx, in_concurrent, in_parallel, outer_refs, body_locals) -> None:
    """Does:    applies the scope contract to one statement and walks into it.
    When:    _walk_stmts.
    Expects: stmt: a statement, or None. ctx, in_concurrent, in_parallel, outer_refs,
             body_locals: as for _walk_stmts.
    Returns: nothing.
    Mutates: a declaration inside a PARALLEL body joins body_locals; one outside joins
             `ctx.outer_names`, and outer_refs when it is a borrow. The outermost CONCURRENT
             sets `ctx.written` and `ctx.uncertain`.
    Fails:   does nothing for None.
    Errors:  E4105 through _fire for a PARALLEL outside any CONCURRENT; the expression rules
             propagate from _walk_expr.

    A CONCURRENT's body runs on the calling thread, so outer names keep accumulating inside
    it; a PARALLEL's body starts its own body_locals. Every other statement is walked through
    its expressions and blocks, derived from its fields, so inside a task body an assignment's
    value, a MATCH subject, RECOVER arms, a WHEN arm, a bare block and every loop body are
    checked for a capture, and a PARALLEL inside any of them answers to R5.
    """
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
    # fields. A per-kind list is easy to get wrong — `AssignStmt.value` /
    # `.target`, `ReturnStmt.values`, `MatchStmt.subject`,
    # `WhenImplementsStmt.then_body`, `TryStmt.try_body` / `.catches`,
    # `BlockStmt.stmts` are fields no node has — and then inside a task body an
    # assignment's value, a MATCH subject, RECOVER arms, a WHEN arm and a bare block
    # go unchecked for a capture, and a loop's body can be skipped, letting a
    # PARALLEL inside it escape R5.
    for e in statement_expressions(stmt):
        _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, line)
    for block in statement_blocks(stmt):
        _walk_stmts(block, ctx, in_concurrent, in_parallel, outer_refs, body_locals)


def _walk_expr(expr, ctx, in_parallel, outer_refs, body_locals, line) -> None:
    """Does:    applies the expression rules: inside a PARALLEL body R2 (an outer name or
             SELF field), R3 (a call on SELF) and R4 (a VOLATILE SELF field); anywhere, R6 /
             R7 (CREATE of the kernel's Task or Future).
    When:    _walk_stmt, for each statement expression; itself, for each child.
    Expects: expr: an expression, or None. ctx, in_parallel, outer_refs, body_locals: as for
             _walk_stmts. line: the fallback line.
    Returns: nothing.
    Mutates: the verdict ledger: CONCURRENT_NO_OUTER_BORROW for a name no task shares,
             CONCURRENT_NO_INSTANCE_CALL for a call that captures no instance.
    Fails:   does nothing for None. Another module's own `Task` or `Future` is not the
             kernel's handle and is not judged.
    Errors:  E4101, E4102, E4103, E4104 through _fire; E4100 from _judge_outer_name and
             _judge_self_field.

    The kernel's construction paths emit `new ENVZN::Task(...)` / `new ENVZN::Future<T>(...)` from
    C++ and bypass this pass, so R6 / R7 have no kernel false positives. Every
    sub-expression is walked, derived from the node's fields. A
    LAMBDA's statement body is walked with the task context it is written in, but opens no
    CONCURRENT scope: it runs when called, so a PARALLEL inside it answers to its own
    enclosing scope. The lambda's parameters are its own locals.
    """
    if expr is None:
        return
    src = ctx.src
    eline = getattr(expr, "line", 0) or line

    if isinstance(expr, VarRef):
        # R2, widened (I.L (a)): a task body may use an outer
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
            # The positive branch: a call on any other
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
        # construction as `CREATE Task(...)` (the qualifier is stored apart);
        # another module's own `Task` is not this handle.
        cls_name = expr.class_name if expr.class_namespace in (None, "ENVZN") else None
        cls_name = (
            template_uses.head(cls_name) if cls_name else cls_name
        )  # a `CREATE Future[T]` is retargeted to its head
        if cls_name == "Task":
            _fire(4103, src, eline)
        elif cls_name == "Future":
            _fire(4104, src, eline)
    # Every sub-expression, derived from the node's fields, so a lambda, a
    # conversion's operand, an array literal and every other kind are reached.
    # A LAMBDA's statement body is walked with the task context it is written
    # in — a name it reads inside a PARALLEL body is captured by the task — but
    # it opens no CONCURRENT scope: it runs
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


# ── E4114: `currentTask` is read, never held (I.L.ii (c)) ─────────────────────
# `currentTask` is the executing task's handle, injected into a PARALLEL body as a
# borrow of the runtime's task (the spawn stub binds `ENVZN::Task&`). Its whole
# surface is three calls; anything that keeps the handle — a declaration, an
# assignment, an argument, a return, a capture — lets it outlive the task it
# names, which is the unstructured lifetime the scope model removes.
_CURRENT_TASK_OPERATIONS = frozenset({"sleep", "isCancelled", "name"})


def diagnose_current_task_uses(program: "Program", src: str = "", index=None) -> None:
    """Does:    reports E4114 on every use of `currentTask` inside a PARALLEL body other than
             as the receiver of `sleep`, `isCancelled` or `name`.
    When:    the analyzer pipeline's `current_task_uses` pass (pipeline_definition).
    Expects: program: the analyzed Program. src: the fallback file. index: the pipeline's
             node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine. Outside a PARALLEL body the name does not
             resolve, which E2051 reports.
    Errors:  E4114 per site; the RecoverableError is caught so every site is reported, and
             SystemExit at the --max-errors cap propagates.
    """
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
