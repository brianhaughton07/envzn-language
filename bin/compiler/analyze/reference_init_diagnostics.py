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
#   Bug #37 — definite-assignment tracking for `REFERENCE T? x = NONE`
#   locals. A reference declared with the NONE-init pattern starts in the
#   UNASSIGNED state; any read that reaches it without a prior `=@` rebind
#   to a real source fires E5024. Keeps the kernel's `LOOP { x =@ ... }`
#   idiom correct while flagging the legitimate "read before rebind" bug.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired: E5024.
#
#   The parser at parser.py:1886-1897 lifts the `REFERENCE` keyword from
#   `REFERENCE T? x = NONE` and flips the VarDecl op to `=@`, so the
#   analyzer sees a uniform `VarDecl(op="=@", init=NoneLit())` shape. The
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
#   The kernel pattern `x = NONE; LOOP { x =@ ...; ... use x ... }`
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
#   _check_expr(e, bound, src)                         — recursive expr walker
# ─────────────────────────────────────────────────────────────────────────────
"""REFERENCE-local definite-assignment diagnostic (Bug #37).

Tracks `REFERENCE T? x = NONE` locals and fires E5024 if any read
reaches them on a path where they haven't been `=@`-rebound to a real
source.

A `REFERENCE T? x = NONE` parses to `VarDecl(op="=@", init=NoneLit())`
— the parser at parser.py:1886-1897 lifts the `REFERENCE` keyword and
flips the VarDecl op to `=@` so the analyzer sees a uniform handle-
binding shape. We use that to identify the "declared NONE" pattern.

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
    is `x = NONE; LOOP { x =@ ...; ... }` where the rebind always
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
    """Walk every executable body — METHOD, INIT, extra INIT, CONVERSIONS
    operator, CLEANUP — and fire E5024 at any site where a `REFERENCE T? x =
    NONE` local is read before being `=@` rebound. Operators and CLEANUP were
    never walked, and every finding named the program's file rather than the
    class's (Phase 7 of 11, step 11)."""
    global _program
    _program = program
    index = index_for(program, index, src)
    for _owner, cls, body in executable_bodies(index):
        _walk_block(body, {}, getattr(cls, "source_file", "") or src)


def _walk_block(stmts, bound: dict, src: str) -> None:
    """Walk one block in source order. `bound` is the live state at
    block entry; this function MUTATES it as VarDecl/AssignStmt at the
    block's own level fire. Nested blocks are walked with a snapshot
    of the current state and their own internal mutations DO NOT
    propagate back (conservative join)."""
    for s in stmts:
        _walk_stmt(s, bound, src)


def _walk_stmt(s, bound: dict, src: str) -> None:
    # VarDecl: classify whether this is a NONE-init handle
    # declaration. Read the init expr first (may itself reference
    # other handles), then update `bound` for the new name.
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
        # A LOOP ITER keeps its source in `iter_expr`, which this list lacked
        # (Phase 7 of 11, step 16). DEAD-CANDIDATE 2026-10-10 — dropped `expr`
        # and `source`, which no node has.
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
    # SYNCHRONIZED, CONCURRENT, PARALLEL, UNSAFE, the N-D FOR — had its
    # expressions checked here and its body never entered (Phase 7 of 11,
    # step 11). Each block gets a snapshot, as every arm above does.
    for block in statement_blocks(s):
        _walk_block(block, dict(bound), src)


# The program under analysis, for the proof a bound read vouches (Phase 9 of 11, step 4).
_program = None


def _vouch_bound(name) -> None:
    """The positive branch: the name is no REFERENCE local still waiting on its
    `=@` here. Vouched only where it is owed (a REFERENCE local's read)."""
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or getattr(name, "nid", None) is None:
        return
    from compiler.analyze.acceptance.obligations import REFERENCE_BOUND_BEFORE_READ
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(name).owes(REFERENCE_BOUND_BEFORE_READ.name):
        vouch(_program, name, REFERENCE_BOUND_BEFORE_READ, "reference_init")


def _check_expr(e, bound: dict, src: str) -> None:
    """Walk an expression; fire E5024 on any VarRef whose name is
    UNASSIGNED in the current `bound` map."""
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
                f"rebound to a real source (declared `= NONE`; needs "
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
