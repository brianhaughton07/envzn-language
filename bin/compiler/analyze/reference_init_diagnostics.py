# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/reference_init_diagnostics.py — REFERENCE-local definite-assignment
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.reference_init_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Definite-assignment tracking for `REFERENCE T x =@ EMPTY`
#   locals. A reference declared with the EMPTY-init pattern starts in the
#   UNASSIGNED state; any read that reaches it without a prior `=@` rebind
#   to a real source fires E5024. Keeps the kernel's `LOOP { x =@ ... }`
#   idiom correct while flagging the legitimate "read before rebind" bug.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired: E5024.
#
#   The parser (`_parse_stmt_dispatch`'s REFERENCE branch, parse/parser/
#   stmt_simple.py) requires `=@` on a REFERENCE local (E1111) and parses
#   `EMPTY` to `NoneLit`, so the analyzer sees
#   `VarDecl(op="=@", init=NoneLit())`. The
#   pass walks every method / INIT body in a per-block linear scan with a
#   `bound: dict[name, ASSIGNED|UNASSIGNED]` state map:
#
#     - VarDecl(op="=@", init=NoneLit)   → bound[name] = UNASSIGNED
#     - VarDecl(op="=@", init=<other>)   → bound[name] = ASSIGNED
#     - AssignStmt(op="=@", name=x)      → bound[x]    = ASSIGNED
#     - VarRef(x) where bound[x] == UNASSIGNED → fire E5024 at the read
#
#   Block-bearing statements (IF/WHILE/FOR/MATCH/TRY/…) recurse into the
#   body with a snapshot of the current bound state; per-branch mutations
#   DO NOT propagate back. This conservative join catches the spec's
#   "rebinds inside one IF branch but reads in the join point" case but
#   misses a path-sensitive merge (both branches rebound → still flagged
#   at the join). Loop-iteration fixed-point and cross-method-call effects
#   are also deferred to a future CFG-style extension.
#
#   The kernel pattern `x =@ EMPTY; LOOP { x =@ ...; ... use x ... }`
#   compiles correctly under the per-block linear scan (the rebind always
#   precedes the use within the loop body).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   Module constants
#     UNASSIGNED / ASSIGNED
#
#   diagnose_reference_init(program, src)            — public entry
#   _walk_block(stmts, bound, src)                    — per-block scan
#   _walk_stmt(s, bound, src)                          — per-stmt dispatch
#   _vouch_bound(name)                                 — the positive verdict
#   _check_expr(e, bound, src)                         — recursive expr walker
# ─────────────────────────────────────────────────────────────────────────────
"""REFERENCE-local definite-assignment diagnostic.

Tracks `REFERENCE T x =@ EMPTY` locals and fires E5024 if any read
reaches them on a path where they haven't been `=@`-rebound to a real
source.

A `REFERENCE T x =@ EMPTY` parses to `VarDecl(op="=@", init=NoneLit())`
— the parser requires `=@` on a REFERENCE local and parses `EMPTY` to
`NoneLit`, so the analyzer sees a uniform handle-binding shape. We use
that to identify the "declared EMPTY" pattern.

Flow model (intentionally simple for V1):
  - Per-block linear scan with a `bound: dict[name, ASSIGNED|UNASSIGNED]`
    state map.
  - VarDecl(op="=@", init=NoneLit) → bound[name] = UNASSIGNED.
  - VarDecl(op="=@", init=<other>) → bound[name] = ASSIGNED.
  - AssignStmt(op="=@", name=x) → bound[x] = ASSIGNED.
  - Any expression containing VarRef(x) where bound[x] == UNASSIGNED
    fires E5024 at the read site (line/col).
  - Block-bearing statements (IF/WHILE/FOR/MATCH/TRY/etc.): recurse
    into the body but the per-branch state DOES NOT propagate back
    out. Conservative — a branch-internal rebind is invisible to the
    join point. This catches the spec's "rebinds inside one IF branch
    but reads in the join point" case (the read at the join sees the
    pre-IF UNASSIGNED state).

Limitations (deferred to V2 / a CFG-style extension):
  - No path-sensitive merge: an IF/ELSE that rebinds on BOTH branches
    is still flagged at the join point.
  - No loop-iteration-fixed-point: `WHILE { x =@ ...; ... use x ... }`
    sees the use inside the loop with x still UNASSIGNED on the first
    iteration's pre-state and reports incorrectly. The kernel's pattern
    is `x =@ EMPTY; LOOP { x =@ ...; ... }` where the rebind always
    precedes the use within the loop body — checked correctly by the
    per-block linear scan.
  - Cross-method-call effects (a method call rebinding x) not tracked.

The bug entry's "control-flow case" verification line is satisfied via
the conservative rule (branch-internal rebinds don't leak).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import executable_bodies, index_for, statement_blocks
from compiler.common import ces
from compiler.common.ast_nodes import (
    VarRef,
    VarDecl,
    AssignStmt,
    NoneLit,
    IfStmt,
    WhileStmt,
    ForStmt,
    ForInStmt,
    ForEachStmt,
    MatchStmt,
    TryStmt,
    BlockStmt,
    UntilStmt,
    DoWhileStmt,
    RepeatStmt,
    LoopIterStmt,
    CStyleForStmt,
    ReturnStmt,
    ExprStmt,
    PanicStmt,
    MultiReturnStmt,
    BinaryExpr,
    UnaryExpr,
    FieldAccess,
    MethodCallExpr,
    CreateExpr,
    IndexExpr,
    ArrayLit,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

UNASSIGNED = "UNASSIGNED"
ASSIGNED = "ASSIGNED"


def diagnose_reference_init(program: "Program", src: str, index=None) -> None:
    """Does:    reports E5024 where a `REFERENCE` local declared `=@ EMPTY` is read before it
             is `=@` rebound.
    When:    the analyzer pipeline's `reference_init` pass (pipeline_definition);
             tests/test_ownership_proofs.py.
    Expects: program: the analyzed Program. src: its source file, the fallback location.
             index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the module's `_program`, which _vouch_bound reads; the verdict ledger, through
             _vouch_bound.
    Fails:   does nothing when no such local is read early.
    Errors:  E5024 at the first early read, fatal, so the build fails; with no CES engine, a
             ValueError.

    Every executable body is walked: METHOD, INIT, extra INIT, CONVERSIONS operator, CLEANUP.
    A finding names the class's file, not the program's.
    """
    global _program
    _program = program
    index = index_for(program, index, src)
    for _owner, cls, body in executable_bodies(index):
        _walk_block(body, {}, getattr(cls, "source_file", "") or src)


def _walk_block(stmts, bound: dict, src: str) -> None:
    """Does:    walks one block's statements in source order.
    When:    diagnose_reference_init, for each body; _walk_stmt, for each nested block.
    Expects: stmts: a statement list. bound: name -> ASSIGNED / UNASSIGNED at block entry.
             src: the file to report in.
    Returns: nothing.
    Mutates: bound, as the block's own declarations and `=@` rebinds update it. A caller
             passes a nested block a copy, so the block's changes do not reach the join
             point (a conservative join).
    Fails:   never.
    Errors:  none of its own; E5024 propagates from _check_expr.
    """
    for s in stmts:
        _walk_stmt(s, bound, src)


def _walk_stmt(s, bound: dict, src: str) -> None:
    # VarDecl: classify whether this is an EMPTY-init handle
    # declaration. Read the init expr first (may itself reference
    # other handles), then update `bound` for the new name.
    """Does:    checks one statement's reads and records the bindings it makes.
    When:    _walk_block, for each statement.
    Expects: s: a statement. bound: the live state map. src: the file to report in.
    Returns: nothing.
    Mutates: bound: a `=@` VarDecl sets its name UNASSIGNED (init EMPTY) or ASSIGNED; a plain
             `=@` AssignStmt to a tracked name sets it ASSIGNED. Every nested block is walked
             with a copy of bound.
    Fails:   never.
    Errors:  none of its own; E5024 propagates from _check_expr.

    Each expression is read before the binding it makes is recorded, so `x =@ x.next` still
    sees the state before it. A statement kind with no branch of its own has its expression
    slots checked (`target` included: `alias[0] = 99` writes through `alias`, which reads its
    binding), and every block statement_blocks finds in it is walked (VALUE MATCH, WHEN
    IMPLEMENTS, SYNCHRONIZED, CONCURRENT, PARALLEL, UNSAFE, the N-D FOR).
    """
    if isinstance(s, VarDecl):
        if s.init is not None:
            _check_expr(s.init, bound, src)
        op = getattr(s, "op", "=")
        if op == "=@":
            if isinstance(s.init, NoneLit):
                bound[s.name] = UNASSIGNED
            else:
                bound[s.name] = ASSIGNED
        return

    # AssignStmt with `=@` to a tracked name flips its state to
    # ASSIGNED. Walk the RHS first so a self-referential bind
    # (`x =@ x.next`) still sees the pre-state.
    if isinstance(s, AssignStmt):
        _check_expr(s.expr, bound, src)
        if s.op == "=@" and not s.chain and s.name in bound:
            bound[s.name] = ASSIGNED
        return

    if isinstance(s, ReturnStmt):
        if s.expr is not None:
            _check_expr(s.expr, bound, src)
        return

    if isinstance(s, MultiReturnStmt):
        for e in s.exprs or []:
            _check_expr(e, bound, src)
        return

    if isinstance(s, ExprStmt):
        _check_expr(s.expr, bound, src)
        return

    if isinstance(s, PanicStmt):
        for a in getattr(s, "args", None) or []:
            _check_expr(a, bound, src)
        return

    if isinstance(s, IfStmt):
        if s.if_clause is not None:
            _check_expr(s.if_clause.cond, bound, src)
            _walk_block(s.if_clause.body or [], dict(bound), src)
        for ec in s.elif_clauses or []:
            _check_expr(ec.cond, bound, src)
            _walk_block(ec.body or [], dict(bound), src)
        if s.else_body:
            _walk_block(s.else_body, dict(bound), src)
        return

    if isinstance(s, WhileStmt):
        _check_expr(s.cond, bound, src)
        _walk_block(s.body or [], dict(bound), src)
        return

    if isinstance(s, (UntilStmt, DoWhileStmt)):
        _check_expr(s.cond, bound, src)
        _walk_block(s.body or [], dict(bound), src)
        return

    if isinstance(s, RepeatStmt):
        _check_expr(s.count, bound, src)
        _walk_block(s.body or [], dict(bound), src)
        return

    if isinstance(s, ForStmt):
        _check_expr(s.from_expr, bound, src)
        _check_expr(s.to_expr, bound, src)
        if getattr(s, "step", None) is not None:
            _check_expr(s.step, bound, src)
        _walk_block(s.body or [], dict(bound), src)
        return

    if isinstance(s, (ForInStmt, ForEachStmt, LoopIterStmt)):
        # Iterable expression read at loop entry; body walked with
        # snapshot.
        # A LOOP ITER keeps its source in `iter_expr`.
        for attr in ("iterable", "iter_expr"):
            v = getattr(s, attr, None)
            if v is not None:
                _check_expr(v, bound, src)
                break
        _walk_block(getattr(s, "body", []) or [], dict(bound), src)
        return

    if isinstance(s, CStyleForStmt):
        for attr in ("init", "cond", "step"):
            v = getattr(s, attr, None)
            if v is not None and not isinstance(v, list):
                _check_expr(v, bound, src)
        _walk_block(getattr(s, "body", []) or [], dict(bound), src)
        return

    if isinstance(s, MatchStmt):
        _check_expr(s.expr, bound, src)
        for arm in getattr(s, "when_clauses", None) or []:
            _walk_block(getattr(arm, "body", []) or [], dict(bound), src)
        if getattr(s, "none_body", None):
            _walk_block(s.none_body, dict(bound), src)
        return

    if isinstance(s, TryStmt):
        # `body` and `catch_clauses` — this read `try_body` and `handlers`, which
        # no node has, so a TRY body and its RECOVER arms were never checked.
        _walk_block(getattr(s, "body", []) or [], dict(bound), src)
        for h in getattr(s, "catch_clauses", None) or []:
            _walk_block(getattr(h, "body", []) or [], dict(bound), src)
        if getattr(s, "finally_body", None):
            _walk_block(s.finally_body, dict(bound), src)
        return

    if isinstance(s, BlockStmt):
        _walk_block(s.body or [], dict(bound), src)
        return

    # Other statement shapes (SelfAssignStmt, BreakStmt, ContStmt,
    # SuperInitStmt, MultiAssignStmt, IndexedAssignStmt, AssertStmt,
    # ForeignBlockStmt, etc.) — walk any expression slots they carry.
    # `target` too: `alias[0] = 99` writes THROUGH `alias`, which reads its binding.
    for attr in ("expr", "cond", "value", "args", "exprs", "init", "rhs", "target"):
        v = getattr(s, attr, None)
        if v is None:
            continue
        if isinstance(v, list):
            for e in v:
                _check_expr(e, bound, src)
        else:
            _check_expr(v, bound, src)
    # Every other block-bearing statement — VALUE MATCH, WHEN IMPLEMENTS,
    # SYNCHRONIZED, CONCURRENT, PARALLEL, UNSAFE, the N-D FOR — has its
    # expressions checked above and every block it holds walked here. Each
    # block gets a snapshot, as every arm above does.
    for block in statement_blocks(s):
        _walk_block(block, dict(bound), src)


# The program under analysis, for the proof a bound read vouches.
_program = None


def _vouch_bound(name) -> None:
    """Does:    vouches REFERENCE_BOUND_BEFORE_READ for a read that does not reach an unbound
             REFERENCE local (the positive branch).
    When:    _check_expr, at each VarRef whose name is not UNASSIGNED.
    Expects: name: a VarRef.
    Returns: nothing.
    Mutates: the ledger of the program diagnose_reference_init set in `_program`.
    Fails:   does nothing when no ledger is open, the node has no `nid`, or it does not owe
             the obligation.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or getattr(name, "nid", None) is None:
        return
    from compiler.analyze.acceptance.obligations import REFERENCE_BOUND_BEFORE_READ
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(name).owes(REFERENCE_BOUND_BEFORE_READ.name):
        vouch(_program, name, REFERENCE_BOUND_BEFORE_READ, "reference_init")


def _check_expr(e, bound: dict, src: str) -> None:
    """Does:    walks an expression and reports E5024 on a VarRef whose name is UNASSIGNED.
    When:    _walk_stmt, for each expression a statement reads; itself, recursively.
    Expects: e: an expression, or None. bound: the live state map. src: the file to report in.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_bound, for each other VarRef.
    Fails:   does nothing for None or a literal. A lambda's body is not entered: it runs
             elsewhere.
    Errors:  E5024, fatal, so the build fails; with no CES engine, a ValueError naming the
             local.

    Any expression kind without its own branch (DUPLICATE, IS VALID / IS STATUS, a
    conversion, a conditional) is walked through its dataclass fields, skipping TypeRefs.
    """
    if e is None:
        return
    if isinstance(e, VarRef):
        if bound.get(e.name) != UNASSIGNED:
            _vouch_bound(e)
        if bound.get(e.name) == UNASSIGNED:
            line = getattr(e, "line", 0)
            col = getattr(e, "col", 0)
            if ces._ces:
                ces._ces.report_fatal(5024, src, line, col)
            raise ValueError(
                f"REFERENCE local '{e.name}' read before being "
                f"rebound to a real source (declared `=@ EMPTY`; needs "
                f"`{e.name} =@ <source>` before any read)."
            )
        return
    if isinstance(e, BinaryExpr):
        _check_expr(e.left, bound, src)
        _check_expr(e.right, bound, src)
        return
    if isinstance(e, UnaryExpr):
        _check_expr(e.expr, bound, src)
        return
    if isinstance(e, FieldAccess):
        _check_expr(e.obj, bound, src)
        return
    if isinstance(e, MethodCallExpr):
        _check_expr(e.obj, bound, src)
        for a in e.args or []:
            _check_expr(a, bound, src)
        return
    if isinstance(e, CreateExpr):
        for a in e.args or []:
            _check_expr(a, bound, src)
        return
    if isinstance(e, IndexExpr):
        _check_expr(e.obj, bound, src)
        _check_expr(e.index, bound, src)
        return
    if isinstance(e, ArrayLit):
        for a in e.elements or []:
            _check_expr(a, bound, src)
        return
    # Every other expression — DUPLICATE, IS VALID / IS STATUS, a conversion, a
    # conditional — reads its operands too: descend into each child expression
    # (a LAMBDA's body runs elsewhere, so it is left out). Literals have none.
    if type(e).__name__ == "LambdaExpr":
        return
    from compiler.common.dataclass_fields import fields_of, is_dataclass

    if is_dataclass(e):
        for f in fields_of(e):
            v = getattr(e, f.name, None)
            for item in v if isinstance(v, list) else [v]:
                if is_dataclass(item) and type(item).__name__ != "TypeRef":
                    _check_expr(item, bound, src)
