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
#          Widened (I.L.vii(a)): an outer name is shared only if its type
#          synchronizes itself or nothing in the CONCURRENT changes it — and
#          a store, a step (`k++`), a move (`:=` from it, an owning
#          parameter, a Channel send), a MUTABLE REFERENCE bind and a MODIFY
#          call (on SELF: every field) are all changes; a task's own store to
#          an outer name is refused at the store (gh #744, #745).
#     R2b. A PARALLEL body may not use a name declared in a block that is
#          inside its innermost CONCURRENT and encloses it (an IF / ELSE arm,
#          a loop body or counter, a FOR … IN binding, a bare `{ }`, an outer
#          task's body): the block ends before the scope joins the task
#          (I.L.ii(b), gh #743). [E4116 — ACTIVE; judged before E4100]
#     R3.  A PARALLEL body may not call an instance method of the
#          enclosing class (implicit-SELF capture). [E4101 — ACTIVE]
#     R4.  A PARALLEL body may not read a `VOLATILE` field of an
#          enclosing scope (that is shared mutable state). [E4102 — DORMANT:
#          the parser no longer accepts VOLATILE on a field, so no
#          field can carry VOLATILE today; the check stays as a defensive
#          future-proof and currently never fires.]
#     R5.  `PARALLEL { … }` outside any enclosing `CONCURRENT { … }` scope
#          is a structural error. [E4105 — ACTIVE] So is one whose nearest
#          CONCURRENT is outside an enclosing PARALLEL body: that scope is
#          another task's, and this task opened none (gh #750, `nested_task`).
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
    AssignStmt,
    CStyleForStmt,
    MultiAssignStmt,
    LambdaExpr,
    ConcurrentStmt,
    ParallelStmt,
    VarDecl,
    MethodCallExpr,
    FieldAccess,
    CreateExpr,
    VarRef,
    SelfRef,
    SelfAssignStmt,
    UnaryExpr,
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
        "outer_types",
        "self_fields",
        "concurrent_line",
        "scope_is_own",
        "field_types",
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
        it is a borrow, and `outer_types` to its declared TypeRef. `written` maps each name
        changed inside the outermost CONCURRENT to how and where it changed, and `uncertain`
        holds those passed to a call whose parameter modes are not known. `self_fields` are the
        class's field names (a MODIFY call on SELF changes every one), and `concurrent_line`
        the innermost CONCURRENT's line, for E4116's detail. `scope_is_own` says the innermost
        CONCURRENT was opened by the body being walked, not by a task enclosing it (E4105).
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
        self.written: dict[str, str] = {}
        self.uncertain: set[str] = set()
        self.outer_types: dict[str, object] = {}
        self.self_fields: tuple[str, ...] = ()
        self.concurrent_line = 0
        self.scope_is_own = True
        self.field_types: dict[str, object] = {}


def _fire(code: int, src: str, line: int, at=None, detail=None, situation=None) -> None:
    """Does:    reports one scope-contract violation and ends the pass.
    When:    _walk_stmt (E4105), _walk_expr (E4101, E4102, E4103, E4104), _judge_outer_name,
             _judge_outer_store and _judge_self_field (E4100), _judge_dying_name (E4116).
    Expects: code: the error number. src, line: the location. at: the node to span, or None.
             detail: the per-site line, or None. situation: the catalog situation key, or
             None for the code's own message.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code>, fatal, so the build fails. A ValueError naming the code always follows,
             which the pass-unit harness (no CES engine) captures.
    """
    if ces._ces:
        if situation is None:
            ces._ces.report_fatal(code, src, line, at=at, detail=detail)
        else:
            ces._ces.report_fatal(code, src, line, at=at, detail=detail, situation=situation)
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


# DEAD-CANDIDATE 2026-12-22 replaced by _changed_detail, which says WHICH change
# happened (assigned, stepped, moved, lent mutably, a MODIFY call) and where (gh #744/#745):
# _CHANGED = (
#     "`{name}` is changed inside the CONCURRENT (assigned, lent mutably, or a "
#     "MODIFY call), so tasks sharing it race; use a Mutex, a Channel or a SHARED CLASS"
# )


def _changed_detail(name: str, how: str) -> str:
    """Does:    words E4100's detail for a name changed inside the CONCURRENT.
    When:    _judge_outer_name, _judge_self_field and _judge_outer_store.
    Expects: name: the name as written (`k`, `.count`). how: what changed it, as
             _writes_within recorded it (`assigned at line 7`).
    Returns: the detail line.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        f"`{name}` is {how} inside the CONCURRENT, so the tasks sharing it race; "
        "use a Mutex, a Channel or a SHARED CLASS"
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
             an unproven borrow (situation `borrow`, both), or a name changed inside the
             CONCURRENT (the detail says how: assigned, stepped, moved, lent mutably, a
             MODIFY call).

    R2, widened (I.L.vii(a)): a task may use an outer name whose type
    synchronizes itself, or one nothing inside the CONCURRENT changes (no store, no step,
    no move, no mutable lend, no MODIFY call), so every task reads the same value and none
    can race. A use of a name inside the CONCURRENT that dies first is E4116, judged before
    this (_judge_dying_name). A move inside a task is a change like any other, so the read
    that moves it is refused here, at the move.
    """
    from compiler.analyze.acceptance.proof import is_proven, proven_type

    program = ctx.program
    resolved = proven_type(program, expr) if program is not None else None
    borrowed = is_outer_ref or ctx.outer_names.get(expr.name, False)
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        borrowed, resolved = True, resolved.args[0]
    if not is_proven(resolved):
        if borrowed:
            # the old rule: never a borrow
            _fire(4100, ctx.src, line, at=expr, situation="borrow")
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
            situation="borrow",
        )
    # Shared only for reading: nothing inside the CONCURRENT
    # changes it, so every task reads the same value and none can race.
    if name in ctx.written:
        _fire(4100, ctx.src, line, at=expr, detail=_changed_detail(name, ctx.written[name]))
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
        _fire(4100, ctx.src, line, at=expr, detail=_changed_detail(name, ctx.written[name]))


def _judge_outer_store(stmt, name: str, ctx, line: int, how: str = "assigned") -> None:
    """Does:    applies R2 (E4100) to a store a PARALLEL body makes to an enclosing name:
             `k = 5`, `s := "b"`, `r =@ x`, `k++`, an existing name of a multi-assignment,
             or a store through it (`p.x = 5`).
    When:    _judge_stores, for a target inside a task body that is an outer name and not a
             body local.
    Expects: stmt: the storing statement (the span). name: the target. ctx: the body's _Ctx.
             line: the fallback line. how: what the store does to the name ("assigned",
             "stepped", or "written through" for a store into what it holds).
    Returns: nothing.
    Mutates: nothing.
    Fails:   for a store THROUGH the name (`how` "written through"), does nothing when the
             name's declared type is unknown (owed, not judged, as for a read) or synchronizes
             itself (`SYNCHRONIZED m { m.data := … }`).
    Errors:  E4100 through _fire: the store is itself the use (I.L.vii(a), design §4.3a), so a
             task that writes an outer name is refused even when no task reads it; a store
             through a borrow is situation `borrow`. A rebind of the name itself is refused
             WHATEVER its type (Brian, 2026-12-22): a Mutex, a Channel, an Atomic or a SHARED
             CLASS locks its state, not the name that holds it.

    The target of an assignment is a name, not a VarRef, so _judge_outer_name never saw it:
    two tasks storing `k = 5` and `k = 6` raced unrefused (gh #744). A store to a name that
    dies before the task joins is E4116, judged first.
    """
    from compiler.analyze.acceptance.proof import is_proven

    declared = getattr(ctx.program, "resolved_declared_types", None) or {}
    typeref = ctx.outer_types.get(name)
    resolved = declared.get(getattr(typeref, "nid", None)) if typeref is not None else None
    borrowed = ctx.outer_names.get(name, False)
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        borrowed, resolved = True, resolved.args[0]
    if how != "written through":
        _fire_rebind(stmt, name, ctx, line, how, resolved)
    if borrowed:
        _fire(
            4100,
            ctx.src,
            line,
            at=stmt,
            detail=f"`{name}` is a borrow; a task may borrow only a type that synchronizes itself",
            situation="borrow",
        )
    if not is_proven(resolved) or _synchronized(ctx.program, resolved):
        return
    _fire(
        4100,
        ctx.src,
        line,
        at=stmt,
        detail=(
            f"`{name}` is {how} by this task, and a task may not store to a name the "
            "CONCURRENT shares; use a Mutex, a Channel or a SHARED CLASS"
        ),
    )


def _fire_rebind(stmt, name: str, ctx, line: int, how: str, resolved) -> None:
    """Does:    refuses a task's rebind of a name it shares: the name itself, not what it holds.
    When:    _judge_outer_store and _judge_self_store, for a bare store (`=`, `:=`, `=@`) or a
             step of an outer name or a SELF field inside a PARALLEL body.
    Expects: stmt: the storing statement (the span). name: the name (`.f` for a field).
             ctx: the body's _Ctx. line: the fallback line. how: "assigned" or "stepped".
             resolved: the name's ResolvedType, or None when unknown.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E4100 through _fire, fatal. A borrow keeps its own situation, `borrow`.

    Brian's ruling, 2026-12-22 (I.L.vii(a)): a self-synchronizing type locks its state, never
    the variable that holds it. Rebinding `m := CREATE Mutex[int32](5)` writes the variable
    unsynchronized while a sibling reads it, and frees the old Mutex, Channel or monitor while
    a sibling may still hold it (inside a SYNCHRONIZED, or mid-send). Calling its methods
    stays legal.
    """
    from compiler.analyze.acceptance.proof import is_proven

    if ctx.outer_names.get(name, False) or (
        resolved is not None and resolved.kind.name == "REFERENCE"
    ):
        _fire(
            4100,
            ctx.src,
            line,
            at=stmt,
            detail=f"`{name}` is a borrow; a task may borrow only a type that synchronizes itself",
            situation="borrow",
        )
    if is_proven(resolved) and _synchronized(ctx.program, resolved):
        detail = (
            f"`{name}` itself is rebound by this task: its type locks what it holds, not the "
            "name, so the tasks sharing it race on the name, and the old value is freed while "
            f"a sibling may still hold it; call `{name}`'s methods instead"
        )
    else:
        detail = (
            f"`{name}` is {how} by this task, so the name itself is rebound while the tasks "
            "sharing it race on it; use a Mutex, a Channel or a SHARED CLASS"
        )
    _fire(4100, ctx.src, line, at=stmt, detail=detail)


def _judge_self_store(stmt, field: str, chained: bool, ctx, line: int, how: str) -> None:
    """Does:    applies R2 (E4100) to a store a PARALLEL body makes to a SELF field.
    When:    _judge_stores, for a SelfAssignStmt, or a step of `.f`, inside a task body.
    Expects: stmt: the storing statement (the span). field: the field name. chained: the
             store writes through the field (`.m.data := …`), not the field itself. ctx: the
             body's _Ctx. line: the fallback line. how: "assigned" or "stepped".
    Returns: nothing.
    Mutates: nothing.
    Fails:   a store through a field does nothing when the field's type synchronizes itself
             or is unknown.
    Errors:  E4100 through _fire, fatal: a rebind of the field itself whatever its type
             (_fire_rebind), or a store through a field that does not synchronize itself.

    SELF is shared by every task the method spawns, so a field is an enclosing name like any
    outer local (I.L (a)); the store is the use (I.L.vii(a)), refused even when no task reads
    it.
    """
    from compiler.analyze.acceptance.proof import is_proven

    resolved = _field_type(ctx, field)
    name = f".{field}"
    if not chained:
        _fire_rebind(stmt, name, ctx, line, how, resolved)
    if resolved is not None and resolved.kind.name == "REFERENCE" and resolved.args:
        resolved = resolved.args[0]
    if not is_proven(resolved) or _synchronized(ctx.program, resolved):
        return
    _fire(
        4100,
        ctx.src,
        line,
        at=stmt,
        detail=(
            f"`{name}` is written through by this task, and a task may not store to a name "
            "the CONCURRENT shares; use a Mutex, a Channel or a SHARED CLASS"
        ),
    )


def _field_type(ctx, field: str):
    """Does:    resolves the declared type of a field of the class being walked.
    When:    _judge_self_store.
    Expects: ctx: the body's _Ctx; `ctx.field_types` maps field names to TypeRefs.
    Returns: the field's ResolvedType, or None when unknown.
    Mutates: nothing.
    Fails:   returns None for a field the class does not declare or a type never resolved.
    Errors:  never.
    """
    declared = getattr(ctx.program, "resolved_declared_types", None) or {}
    typeref = ctx.field_types.get(field)
    return declared.get(getattr(typeref, "nid", None)) if typeref is not None else None


_STEPS = frozenset({"++post", "++pre", "--post", "--pre"})
_OWNED_KINDS = frozenset({"CLASS", "INTERFACE", "ARRAY", "FIXED_ARRAY", "SSO"})


def _owned_value(program, expr) -> bool:
    """Does:    tests whether an argument is a non-blittable value a plain parameter takes.
    When:    _writes_within, for a bare name passed to an owning parameter.
    Expects: program: the analyzed Program. expr: the argument, a VarRef.
    Returns: True for a class, interface or array value, or a move-only primitive (`opaque`);
             False for a blittable value (an owning parameter copies it) or one whose type is
             unknown.
    Mutates: nothing.
    Fails:   returns False when the type is not proven: not proven a move.
    Errors:  never.
    """
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.common.resolved_type import is_move_only_value

    resolved = proven_type(program, expr) if program is not None else None
    if resolved is None:
        return False
    return resolved.kind.name in _OWNED_KINDS or is_move_only_value(resolved)


def _writes_within(stmts, program, self_fields=()) -> tuple[dict[str, str], set[str]]:
    """Does:    finds the names changed anywhere in a block, each with how and where, and those
             a change cannot be ruled out for.
    When:    _walk_stmt, on entering the outermost CONCURRENT.
    Expects: stmts: the CONCURRENT's body. program: the analyzed Program, for its
             `call_resolutions` and expression types. self_fields: the enclosing class's
             field names.
    Returns: `(written, uncertain)`. written maps a name to the first change seen
             (`assigned at line 7`): a store's target whatever its right-hand side, a step
             (`k++`, which is `k = k + 1`), an element or field write's root, a move (a `:=`
             from a bare name, as move_analysis marked it, or a non-blittable name passed to an
             owning parameter, a Channel `send` included), a MUTABLE REFERENCE bind's source
             or an argument to a MUTABLE REFERENCE or LOAD parameter (lent mutably), the
             receiver of a MODIFY call, and every SELF field for a MODIFY call on SELF.
             uncertain: the receiver or arguments of a call that did not resolve. A SELF field
             is spelled `.f`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A move is read from move_analysis's own verdict (`is_move`, the pass behind E3010) and,
    for an argument, from the parameter's `owns` flag (param_modes, which move_analysis
    consumes too), so the two passes cannot disagree on what moves.
    """
    written: dict[str, str] = {}
    uncertain: set[str] = set()
    records = getattr(program, "call_resolutions", None) or {}

    def note(name: str | None, how: str, node) -> None:
        """Does:    records the first change to `name`, with its line.
        When:    expr_walk and stmt_walk.
        Expects: name: the changed name, or None. how: the change's verb. node: where.
        Returns: nothing.
        Mutates: _writes_within's `written` map.
        Fails:   does nothing for None, or a name already recorded.
        Errors:  never.
        """
        if name is not None and name not in written:
            written[name] = f"{how} at line {getattr(node, 'line', 0) or 0}"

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

    def call_walk(e) -> None:
        """Does:    records what one method call changes: a MODIFY call's receiver (every SELF
                 field when the receiver is SELF), an argument lent mutably, an argument
                 moved into an owning parameter.
        When:    expr_walk, for a MethodCallExpr.
        Expects: e: the MethodCallExpr.
        Returns: nothing.
        Mutates: _writes_within's `written` and `uncertain`.
        Fails:   never.
        Errors:  never.
        """
        decl = getattr(records.get(getattr(e, "nid", None)), "decl", None)
        modify = decl is not None and type(decl).__name__ == "MethodDecl" and decl.is_modify
        obj = getattr(e, "obj", None)
        # A MODIFY method changes its receiver; a non-MODIFY one cannot (E1098).
        receiver = root(obj)
        if receiver is not None:
            if decl is None:
                uncertain.add(receiver)
            elif modify:
                note(receiver, "changed by a MODIFY call", e)
        elif isinstance(obj, SelfRef):
            # An implicit-SELF call (`bumpCount()`): a MODIFY one may write any field of
            # SELF, conservatively all of them (design §4.3).
            for f in self_fields:
                if decl is None:
                    uncertain.add(f".{f}")
                elif modify:
                    note(f".{f}", f"changed by the MODIFY call `{e.method}()`", e)
        params = getattr(decl, "params", None)
        for i, a in enumerate(getattr(e, "args", None) or []):
            r = root(a)
            if r is None:
                continue
            p = params[i] if params is not None and i < len(params) else None
            if p is None:
                uncertain.add(r)
            elif getattr(p, "is_mutable_reference", False) or getattr(p, "is_load", False):
                note(r, "lent mutably", e)
            elif getattr(p, "owns", False) and isinstance(a, VarRef) and _owned_value(program, a):
                note(r, f"moved into `{e.method}`", e)

    def expr_walk(e) -> None:
        """Does:    records the names an expression's calls and steps change or may change.
        When:    stmt_walk, for each statement expression; itself, for each child.
        Expects: e: an expression, or None.
        Returns: nothing.
        Mutates: _writes_within's `written` and `uncertain`.
        Fails:   never.
        Errors:  never.
        """
        if e is None:
            return
        if isinstance(e, MethodCallExpr):
            call_walk(e)
        elif isinstance(e, UnaryExpr) and e.op in _STEPS:
            # Parity rule: `k++` is exactly `k = k + 1`, a store.
            note(root(e.expr), "stepped", e)
        for child in expression_children(e):
            expr_walk(child)

    def moved_from(st) -> None:
        """Does:    records the bare name a `:=` moves, as move_analysis marked it.
        When:    stmt_walk, for a VarDecl, AssignStmt or SelfAssignStmt.
        Expects: st: the statement.
        Returns: nothing.
        Mutates: _writes_within's `written`.
        Fails:   does nothing unless `is_move` is set and the right-hand side is a VarRef.
        Errors:  never.
        """
        rhs = st.init if isinstance(st, VarDecl) else getattr(st, "expr", None)
        if getattr(st, "is_move", False) and isinstance(rhs, VarRef):
            note(rhs.name, "moved", st)

    def stmt_walk(block) -> None:
        """Does:    records the names a block's statements write, then walks their expressions
                 and nested blocks.
        When:    _writes_within; itself, for each nested block.
        Expects: block: a statement list, or None.
        Returns: nothing.
        Mutates: _writes_within's `written` and `uncertain`.
        Fails:   never.
        Errors:  never.
        """
        for st in block or []:
            if st is None:
                continue
            kind = type(st).__name__
            if kind == "AssignStmt":
                note(st.name, "assigned", st)
                moved_from(st)
            elif kind == "SelfAssignStmt":
                note(f".{st.field}", "assigned", st)
                moved_from(st)
            elif kind == "IndexedAssignStmt":
                note(root(getattr(st, "target", None)), "assigned", st)
            elif kind == "MultiAssignStmt":
                if st.first_is_existing:
                    note(st.first_name, "assigned", st)
                if not st.extra_types:
                    for extra in st.extra_names:
                        note(extra, "assigned", st)
            elif isinstance(st, VarDecl):
                moved_from(st)
                t = getattr(st, "type", None)
                if st.op == "=@" and getattr(t, "is_mutable_reference", False):
                    # A MUTABLE REFERENCE bind lends its source mutably; every later write
                    # through the alias is a write to the source.
                    note(root(st.init), "lent mutably", st)
            elif kind == "CStyleForStmt":
                # Its header is no block and holds statements, not expressions.
                stmt_walk([st.init, st.step])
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
             fails: E4100, E4101, E4102, E4103, E4104, E4105, E4116.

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
        ctx.outer_types = {
            p.name: getattr(p, "type", None)
            for p in owner_params(owner)
            if isinstance(getattr(p, "name", None), str)
        }
        ctx.self_fields = tuple(
            f.name for f in (getattr(c, "fields", None) or []) if isinstance(f.name, str)
        )
        ctx.field_types = {
            f.name: getattr(f, "type", None)
            for f in (getattr(c, "fields", None) or [])
            if isinstance(f.name, str)
        }
        _walk_stmts(
            body,
            ctx,
            in_concurrent=False,
            in_parallel=False,
            outer_refs=outer_refs,
            body_locals=set(),
        )


def _walk_stmts(
    stmts, ctx, in_concurrent, in_parallel, outer_refs, body_locals, dying=None, block=None
) -> None:
    """Does:    walks a statement list under the current scope context.
    When:    diagnose_concurrent_scopes, per body; _walk_stmt, for nested blocks; _walk_expr,
             for a lambda's statement body.
    Expects: stmts: a statement list, or None. ctx: the body's _Ctx. in_concurrent: whether a
             CONCURRENT encloses it. in_parallel: whether a PARALLEL body does. outer_refs:
             the non-owning outer locals. body_locals: the names the PARALLEL body declares.
             dying: the names, declared inside the innermost CONCURRENT but in a block that
             ends before it joins, mapped to (that block, whether it is a loop binding); None
             for none. block: how to name this list when it is such a block; None for the
             CONCURRENT body itself, or code outside any CONCURRENT.
    Returns: nothing.
    Mutates: outer_refs, body_locals, dying and the _Ctx, through _walk_stmt.
    Fails:   does nothing for an empty or missing list.
    Errors:  none of its own; violations propagate from _walk_stmt.
    """
    if not stmts:
        return
    dying = {} if dying is None else dying
    for s in stmts:
        _walk_stmt(s, ctx, in_concurrent, in_parallel, outer_refs, body_locals, dying, block)


# What a block is called in E4116's detail, by the statement that holds it.
_BLOCK_KEYWORDS = {
    "WhileStmt": "WHILE loop",
    "UntilStmt": "UNTIL loop",
    "DoWhileStmt": "DO loop",
    "RepeatStmt": "REPEAT loop",
    "ForStmt": "FOR loop",
    "CStyleForStmt": "FOR loop",
    "ForInStmt": "FOR … IN loop",
    "ForEachStmt": "FOR … IN loop",
    "NdForEachStmt": "FOR … IN loop",
    "LoopIterStmt": "LOOP",
}


def _nested_scopes(stmt) -> list[tuple[list, str, list[tuple[str, str]]]]:
    """Does:    names each block one level below a statement, and the names the statement
             binds for it.
    When:    _walk_stmt, for a statement that is neither a CONCURRENT nor a PARALLEL.
    Expects: stmt: a statement node.
    Returns: one `(block, label, bindings)` per block of `statement_blocks(stmt)`: label names
             the block for E4116 (`the IF arm at line 7`); bindings are the loop counter, the
             FOR … IN / LOOP binding and index, a MATCH arm's or RECOVER's bound name, each
             with how E4116 names it (`the counter of the FOR loop at line 7`).
    Mutates: nothing.
    Fails:   never; a statement kind not listed is called `the <kind> block`.
    Errors:  never.
    """
    from compiler.analyze.control_flow_scope import child_values, is_clause_node

    kind = type(stmt).__name__
    line = getattr(stmt, "line", 0) or 0
    loop = _BLOCK_KEYWORDS.get(kind)
    # A clause body is a list, which carries no nid, so match it by identity (`is`).
    clauses = []
    for v in child_values(stmt):
        for c in v if isinstance(v, list) else [v]:
            if is_clause_node(c) and isinstance(getattr(c, "body", None), list):
                clauses.append(c)
    loop_bindings: list[tuple[str, str]] = []
    if loop is not None:
        if kind == "CStyleForStmt":
            var = getattr(getattr(stmt, "init", None), "name", None)
        else:
            var = getattr(stmt, "var", None)
        if var:
            role = "counter" if kind in ("ForStmt", "CStyleForStmt") else "binding"
            loop_bindings.append((var, f"the {role} of the {loop} at line {line}"))
        if getattr(stmt, "index_var", None):
            loop_bindings.append((stmt.index_var, f"the index of the LOOP at line {line}"))
        for var in getattr(stmt, "coords", None) or []:
            loop_bindings.append((var, f"a coordinate of the {loop} at line {line}"))
    out = []
    for body in statement_blocks(stmt):
        clause = next((c for c in clauses if c.body is body), None)
        cline = getattr(clause, "line", 0) or line
        bindings = list(loop_bindings)
        if loop is not None:
            label = f"the body of the {loop} at line {line}"
        elif kind == "IfStmt":
            if body is getattr(stmt, "else_body", None):
                label = f"the ELSE arm at line {line}"
            elif clause is getattr(stmt, "if_clause", None):
                label = f"the IF arm at line {line}"
            else:
                label = f"an ELSE IF arm at line {cline}"
        elif kind == "BlockStmt":
            label = f"the `{{ }}` block at line {line}"
        else:
            word = kind[: -len("Stmt")].upper() if kind.endswith("Stmt") else kind
            label = f"the {word} block at line {cline}"
        bind = getattr(clause, "bind_name", None)
        if isinstance(bind, str) and bind:
            bindings.append((bind, f"the name {label} binds"))
        out.append((body, label, bindings))
    return out


def _judge_dying_name(node, name, ctx, dying, body_locals, line: int) -> None:
    """Does:    applies E4116: a task uses a name that ends before the task joins.
    When:    _walk_expr, for a VarRef or FieldAccess inside a PARALLEL body; _judge_stores,
             for a store's target there.
    Expects: node: the use (the span). name: the name, or None for a use rooted at no name
             (SELF's field: the instance outlives the method that spawns the task). ctx: the
             body's _Ctx. dying, body_locals: as for _walk_stmts. line: the fallback line.
    Returns: nothing, when the name lives until the task joins.
    Mutates: the verdict ledger: CAPTURE_OUTLIVES_TASK on that positive branch.
    Fails:   never.
    Errors:  E4116 through _fire, fatal, when `name` is in `dying` and not the task's own.

    I.L.ii(b): a task registers with the INNERMOST CONCURRENT, and nesting blocks does not
    nest the joins. A name declared in a block inside that CONCURRENT which encloses the
    PARALLEL (an IF / ELSE arm, a loop body, a loop counter or FOR … IN binding, a bare
    `{ }`, an outer task's body) ends at that block's brace while the task still runs, and
    the task captures it by reference: a use of freed memory (design §4.2, gh #743). A use is
    a read, a write, a lend or a move. A name of the CONCURRENT body itself, or from outside
    the CONCURRENT, is not affected; those are E4100's (I.L.vii(a)), which runs after this.
    `detail=` names the block that ends first.
    """
    if name is None or name not in dying or name in body_locals:
        # The task's own name, or one of the CONCURRENT body or outside it: it lives
        # until the scope joins (design §7).
        _vouch(ctx, node, "CAPTURE_OUTLIVES_TASK")
        return
    label, binding = dying[name]
    where = f"the CONCURRENT at line {ctx.concurrent_line}"
    if binding:
        detail = (
            f"`{name}` is {label}, which moves on and ends while this task runs; {where} "
            f"joins later. Copy `{name}` into a task-local first and wrap the loop body in "
            "its own CONCURRENT { }"
        )
    else:
        detail = (
            f"`{name}` is declared in {label}, which ends before {where} joins this task; "
            "wrap that block's tasks in their own CONCURRENT { }"
        )
    _fire(4116, ctx.src, line, at=node, detail=detail)


def _walk_stmt(
    stmt, ctx, in_concurrent, in_parallel, outer_refs, body_locals, dying=None, block=None
) -> None:
    """Does:    applies the scope contract to one statement and walks into it.
    When:    _walk_stmts.
    Expects: stmt: a statement, or None. ctx, in_concurrent, in_parallel, outer_refs,
             body_locals, dying, block: as for _walk_stmts.
    Returns: nothing.
    Mutates: a declaration inside a PARALLEL body joins body_locals; one outside joins
             `ctx.outer_names` and `ctx.outer_types`, and outer_refs when it is a borrow. A
             declaration in a block inside a CONCURRENT joins `dying`. The outermost
             CONCURRENT sets `ctx.written` and `ctx.uncertain`.
    Fails:   does nothing for None.
    Errors:  E4105 through _fire for a PARALLEL outside any CONCURRENT, or whose nearest
             CONCURRENT is outside an enclosing PARALLEL body; for a store inside a
             task, E4116 (_judge_dying_name) when its target dies first, else E4100
             (_judge_outer_store); the expression rules propagate from _walk_expr.

    A CONCURRENT's body runs on the calling thread, so outer names keep accumulating inside
    it, and it starts a fresh `dying`: it is the innermost scope its tasks join. A PARALLEL's
    body starts its own body_locals, and its names die for a task nested in it. Every other
    statement is walked through its expressions and blocks, derived from its fields, so
    inside a task body an assignment's value, a MATCH subject, RECOVER arms, a WHEN arm, a
    bare block and every loop body are checked for a capture, and a PARALLEL inside any of
    them answers to R5. Each such block, inside a CONCURRENT, ends before the scope joins, so
    what it declares and the names it binds (a loop counter) join `dying` for the tasks in it.
    """
    if stmt is None:
        return
    dying = {} if dying is None else dying
    src = ctx.src
    line = getattr(stmt, "line", 0) or 0

    if isinstance(stmt, ConcurrentStmt):
        # CONCURRENT opens a structured scope; the body runs on the calling
        # thread. Locals declared before it stay visible inside (outer_refs
        # keeps accumulating); in_parallel is unchanged. The outermost one
        # records what is written anywhere inside it, for the read-only rule.
        if not in_concurrent:
            ctx.written, ctx.uncertain = _writes_within(
                getattr(stmt, "body", None) or [], ctx.program, ctx.self_fields
            )
        enclosing_line, ctx.concurrent_line = ctx.concurrent_line, line
        # Its tasks join here, even when it is itself inside a task (I.L.ii, the nested
        # CONCURRENT a task opens). The write sets above stay the outermost one's.
        enclosing_own, ctx.scope_is_own = ctx.scope_is_own, True
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            ctx,
            in_concurrent=True,
            in_parallel=in_parallel,
            outer_refs=outer_refs,
            body_locals=body_locals,
            dying={},  # the innermost scope: it joins before any of its body's names end
            block=None,
        )
        ctx.concurrent_line = enclosing_line
        ctx.scope_is_own = enclosing_own
        _vouch_body_confined(ctx, stmt)
        return
    if isinstance(stmt, ParallelStmt):
        # R5 — PARALLEL is only legal inside a (transitively) enclosing
        # CONCURRENT: otherwise the task has no scope to register with, no
        # parent to cancel, no guaranteed join point.
        if not in_concurrent:
            _fire(4105, src, line)
        if not ctx.scope_is_own:
            # gh #750: the nearest CONCURRENT is outside an enclosing PARALLEL body. The
            # task that runs this statement opened no scope, so this one would register
            # with a scope another task's thread joins.
            _fire(
                4105,
                src,
                line,
                at=stmt,
                detail="the nearest CONCURRENT belongs to another task; open a CONCURRENT "
                "inside this task",
                situation="nested_task",
            )
        # Enter the task body: capture rules apply. The enclosing non-owning
        # locals (outer_refs as accumulated so far) become the capture set;
        # body-local declarations start fresh. They end with this task, before
        # the scope joins a task nested in it.
        enclosing_own, ctx.scope_is_own = ctx.scope_is_own, False
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            ctx,
            in_concurrent=True,
            in_parallel=True,
            outer_refs=outer_refs,
            body_locals=set(),
            dying=dict(dying),
            block=f"the body of the outer task (the PARALLEL at line {line})",
        )
        ctx.scope_is_own = enclosing_own
        return

    if isinstance(stmt, VarDecl):
        name = getattr(stmt, "name", None)
        init = getattr(stmt, "init", None)
        if init is not None:
            # Judged before the name is declared: its initializer cannot use it.
            _walk_expr(init, ctx, in_parallel, outer_refs, body_locals, line, dying)
        if in_parallel:
            if name:
                body_locals.add(name)
        else:
            if name and _is_nonowning_decl(stmt):
                outer_refs.add(name)
            if name:
                ctx.outer_names[name] = _is_nonowning_decl(stmt)
                ctx.outer_types[name] = getattr(stmt, "type", None)
        if name and in_concurrent and block is not None:
            dying[name] = (block, False)
        return
    if in_parallel and (
        isinstance(stmt, (AssignStmt, MultiAssignStmt, SelfAssignStmt)) or _step_target(stmt)
    ):
        # A store is a use of its target (I.L.vii(a), design §4.3a): its target is
        # a name, not a VarRef, so the expression walk never sees it.
        _judge_stores(stmt, ctx, body_locals, dying, line)
    # Every other statement: its expressions and its blocks, derived from its
    # fields. A per-kind list is easy to get wrong — `AssignStmt.value` /
    # `.target`, `ReturnStmt.values`, `MatchStmt.subject`,
    # `WhenImplementsStmt.then_body`, `TryStmt.try_body` / `.catches`,
    # `BlockStmt.stmts` are fields no node has — and then inside a task body an
    # assignment's value, a MATCH subject, RECOVER arms, a WHEN arm and a bare block
    # go unchecked for a capture, and a loop's body can be skipped, letting a
    # PARALLEL inside it escape R5.
    for e in statement_expressions(stmt):
        _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, line, dying)
    if isinstance(stmt, CStyleForStmt):
        # Its header holds a declaration and a step statement, not expressions.
        for part in (getattr(stmt.init, "init", None), getattr(stmt.step, "expr", None)):
            _walk_expr(part, ctx, in_parallel, outer_refs, body_locals, line, dying)
    for inner, label, bindings in _nested_scopes(stmt):
        # Each nested block ends at its brace, before the innermost CONCURRENT joins.
        inner_dying = dict(dying)
        for bound, how in bindings:
            if in_parallel:
                body_locals.add(bound)  # the task's own loop counter is its own
            if in_concurrent:
                inner_dying[bound] = (how, True)
        _walk_stmts(
            inner,
            ctx,
            in_concurrent,
            in_parallel,
            outer_refs,
            body_locals,
            inner_dying,
            label if in_concurrent else None,
        )


def _judge_stores(stmt, ctx, body_locals, dying, line: int) -> None:
    """Does:    judges each name a store inside a task body writes that the task did not
             declare: E4116 when it dies before the task joins, else E4100 when it is an
             enclosing name.
    When:    _walk_stmt, for an AssignStmt, MultiAssignStmt, SelfAssignStmt or step statement
             inside a PARALLEL body.
    Expects: stmt: the statement. ctx: the body's _Ctx. body_locals: the task's names.
             dying: as for _walk_stmts. line: the fallback line.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a target the task declared.
    Errors:  E4116 through _judge_dying_name; E4100 through _judge_outer_store and
             _judge_self_store.
    """
    how = "assigned"
    if isinstance(stmt, SelfAssignStmt):
        _judge_self_store(stmt, stmt.field, bool(stmt.chain), ctx, line, how)
        return
    step = _step_target(stmt)
    if step is not None:
        how = "stepped"
        if isinstance(step, FieldAccess):
            # `.n++`: a SELF field (only SelfRef-rooted steps reach here).
            _judge_self_store(stmt, step.field, False, ctx, line, how)
            return
        targets = [step.name]
    elif isinstance(stmt, AssignStmt):
        targets = [stmt.name]
        if stmt.chain:
            how = "written through"
    else:
        targets = [stmt.first_name] if stmt.first_is_existing else []
        if not stmt.extra_types:
            targets += list(stmt.extra_names)
    for name in targets:
        if not isinstance(name, str) or name in body_locals:
            continue
        _judge_dying_name(stmt, name, ctx, dying, body_locals, line)
        if name in ctx.outer_names:
            _judge_outer_store(stmt, name, ctx, line, how)


def _step_target(stmt):
    """Does:    names what a step statement (`k++`, `--k`, `.n++`) steps.
    When:    _walk_stmt and _judge_stores, inside a task body.
    Expects: stmt: any statement.
    Returns: the stepped VarRef, or the stepped SELF FieldAccess; None for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    e = getattr(stmt, "expr", None) if type(stmt).__name__ == "ExprStmt" else None
    if not (isinstance(e, UnaryExpr) and e.op in _STEPS):
        return None
    target = getattr(e, "expr", None)
    if isinstance(target, VarRef):
        return target
    if isinstance(target, FieldAccess) and isinstance(getattr(target, "obj", None), SelfRef):
        return target
    return None


def _root_name(expr):
    """Does:    names the variable a field-access chain starts at.
    When:    _walk_expr, judging a FieldAccess inside a PARALLEL body.
    Expects: expr: a FieldAccess.
    Returns: the root VarRef's name; None for a chain rooted at SELF or at any other
             expression (a call result is a temporary of the task).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    while isinstance(expr, FieldAccess):
        expr = getattr(expr, "obj", None)
    return expr.name if isinstance(expr, VarRef) else None


def _walk_expr(expr, ctx, in_parallel, outer_refs, body_locals, line, dying=None) -> None:
    """Does:    applies the expression rules: inside a PARALLEL body E4116 (a name that dies
             before the task joins), R2 (an outer name or SELF field), R3 (a call on SELF)
             and R4 (a VOLATILE SELF field); anywhere, R6 / R7 (CREATE of the kernel's Task
             or Future).
    When:    _walk_stmt, for each statement expression; itself, for each child.
    Expects: expr: an expression, or None. ctx, in_parallel, outer_refs, body_locals, dying:
             as for _walk_stmts. line: the fallback line.
    Returns: nothing.
    Mutates: the verdict ledger: CONCURRENT_NO_OUTER_BORROW for a name no task shares,
             CONCURRENT_NO_INSTANCE_CALL for a call that captures no instance.
    Fails:   does nothing for None. Another module's own `Task` or `Future` is not the
             kernel's handle and is not judged.
    Errors:  E4101, E4102, E4103, E4104 through _fire; E4116 from _judge_dying_name, before
             E4100 from _judge_outer_name and _judge_self_field.

    The kernel's construction paths emit `new ENVZN::Task(...)` / `new ENVZN::Future<T>(...)` from
    C++ and bypass this pass, so R6 / R7 have no kernel false positives. Every
    sub-expression is walked, derived from the node's fields. A
    LAMBDA's statement body is walked with the task context it is written in, but opens no
    CONCURRENT scope: it runs when called, so a PARALLEL inside it answers to its own
    enclosing scope. The lambda's parameters are its own locals.
    """
    if expr is None:
        return
    dying = {} if dying is None else dying
    src = ctx.src
    eline = getattr(expr, "line", 0) or line

    if isinstance(expr, VarRef):
        # E4116 first: a task's use of a name that ends before the task joins.
        if in_parallel:
            _judge_dying_name(expr, expr.name, ctx, dying, body_locals, eline)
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
        if in_parallel:
            # A field lives as long as what holds it: SELF outlives the spawning method,
            # and a chain rooted at a name lives as long as that name.
            _judge_dying_name(expr, _root_name(expr), ctx, dying, body_locals, eline)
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
        _walk_expr(e, ctx, in_parallel, outer_refs, body_locals, eline, dying)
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
            dying=dying,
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
