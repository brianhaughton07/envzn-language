# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/field_validity_diagnostics.py — Phase 2 + 4 null-safety dataflow
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.field_validity_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Track per-class-instance-field state through method / INIT / CLEANUP
#   bodies and reject reads of non-POPULATED class fields (E2080). Also
#   enforce producer-side null safety on named return slots (E2081 for
#   pipe-XOR producers, E2082 for single-return producers).
#
#   The Phase-2 read-side analysis is the file's namesake; the Phase-4
#   producer pass lives here because it shares the dataflow primitives
#   (state lattice, branch-merge join, modified-set tracking).
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   State lattice over each tracked field at each program point:
#     POPULATED — definitely holds a value (assigned in INIT or earlier
#                 statement, not subsequently moved out or set to EMPTY).
#     EMPTY     — definitely empty (just-assigned EMPTY, just-moved-out
#                 via `:=`, declared `.field = EMPTY` in INIT).
#     MAYBE     — unknown (control-merge with disagreeing branches; after
#                 a SELF-MODIFY call's modified set; partial initial
#                 state across multiple INIT overloads).
#     Join:     POPULATED ⊔ EMPTY = MAYBE; MAYBE ⊔ x = MAYBE.
#
#   Tracked-field universe: class-typed instance fields whose declared
#   type names a known class (local + dep). REFERENCE fields (handled
#   by E2077), CONSTANT, FOREIGN_TYPE, storage-shorthand, primitives,
#   STATUS, enum, and STRUCT fields are skipped (none carry an EMPTY
#   state under §IS VALID Applicability). The Phase-1 (E2079)
#   guarantee that every INIT body assigns every tracked field means
#   the initial state is never "implicitly EMPTY because the dev
#   forgot" — `.f = EMPTY` IS the EMPTY initial state.
#
#   Codes raised: E2080 (read-side, declared in the file but currently
#   plumbed through the writers), E2081 (pipe-XOR producer SUCCESS path
#   must populate the value slot), E2082 (single-return producer must
#   reach RETURN with the named slot POPULATED). Pipe-XOR slot reads
#   (`$=`, `$!`) and `IS VALID` predicate reads are explicit carve-outs.
#
#   Side tables read: `program.classes` (the class catalog), the dep
#   `dep_programs` map for cross-module class names, and `program.
#   expr_types` indirectly via the call-site narrowing helpers. The
#   walker tracks per-method "last invalidation cause" (Phase 9) to
#   surface the most-recent state transition that left a field non-
#   POPULATED — surfaced inside the E2080 message. FOREIGN block
#   methods are skipped entirely (the analyzer can't see across the
#   FOREIGN boundary).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ State-lattice constants
#       POPULATED / EMPTY / MAYBE
#
#   ─ Public entries
#       diagnose_return_slot_validity(program, dep_programs)
#                                            — Phase 4 producer (E2081/E2082)
#       diagnose_field_validity(program, dep_programs)
#                                            — Phase 2 read-side (E2080)
#
#   ─ Producer-side (Phase 4) helpers
#       _check_method_returns(m, class_names, class_name)
#       _body_has_foreign(stmts)             — FOREIGN-block carve-out
#       _walk_returns_block(stmts, …)        — return-walker dispatch
#       _walk_returns_stmt(s, …)             — per-statement transitions
#       _check_return_expr(expr, …)          — RETURN-site enforcement
#
#   ─ Read-side (Phase 2) tracked-field selection
#       _is_tracked_class_type(t, class_names)
#       _tracked_fields(c, class_names)
#       _compute_initial_state(c, tracked, class_names)
#                                            — per-INIT initial state union
#
#   ─ Modified-set tracking (Phase 5/8) — precise SELF-MODIFY invalidation
#       _compute_modified_sets(c, tracked_names)
#       _collect_direct_writes_and_calls(stmts, writes, calls)
#       _collect_direct_writes_and_calls_stmt(s, writes, calls)
#       _collect_call_walk_expr(e, calls)
#
#   ─ Statement / expression walkers
#       _join(a, b)                          — lattice join
#       _apply_block(stmts, state, tracked_names)
#       _apply_stmt(s, state, tracked_names) — pure state-transition apply
#       _walk_block(stmts, state, tracked_names, class_name, src, ctx)
#       _walk_stmt(s, state, tracked_names, …)
#       _check_expr(e, state, tracked_names, src, …)
#       _enforce_populated(field_expr, field_name, state, src, …)
#
#   ─ Flow-sensitive helpers (Phase 3 narrowing)
#       _collect_narrowed(cond)              — IS-VALID branch narrowings
#       _collect_negated_narrowed(cond)      — `!` / IS NOT VALID narrowings
#       _merge_into(target, source_states, tracked_names)
#                                            — branch-merge join into target
#       _walk_ifstmt_with_merge(s, state, …) — IF/ELIF/ELSE join driver
#       _walk_loop_with_merge(body, state, …) — loop-body merge driver
#       _block_always_exits(body)            — RETURN/THROW exit detection
#       _initial_state_for_expr(expr, state, op)
#                                            — RHS-form initial state choice
# ─────────────────────────────────────────────────────────────────────────────
"""Class-field validity dataflow diagnostic (E2080).

Phase 2 of the null-safety analyzer (plan: 2026-05-14).

Tracks per-class-instance-field state through each method / INIT /
CLEANUP body. Fires E2080 on any read of a class-typed instance field
whose state at the read site is not provably POPULATED.

──────────────────────────────────────────────────────────────────────
State lattice
──────────────────────────────────────────────────────────────────────

For each tracked field at each program point:

  - POPULATED — definitely holds a value (assigned in INIT or by a
    prior statement; not subsequently moved-out or set to EMPTY).
  - EMPTY     — definitely empty (just assigned EMPTY; just moved out
    via `:= .field`; declared `.field = EMPTY` in INIT).
  - MAYBE     — unknown (control merge with disagreeing branches,
    after a MODIFY-self call, initial state for fields whose per-INIT
    state isn't consistent).

POPULATED ⊔ EMPTY = MAYBE   (conservative join at control merges).
MAYBE ⊔ x = MAYBE.

──────────────────────────────────────────────────────────────────────
Tracked fields (the "class-field universe")
──────────────────────────────────────────────────────────────────────

  - Class-typed instance fields whose declared type names a known
    class (resolved via the local program's `program.classes`).
    Template-parameter-typed fields (`T value`) are skipped —
    instantiation-time type is unknown to the analyzer.
  - REFERENCE fields are skipped (handled by E2077 — existing).
  - CONSTANT, FOREIGN_TYPE, storage-shorthand (T[], {T}, {K:V})
    fields are skipped (no EMPTY state under §IS VALID Applicability).
  - Primitive / STATUS / enum / STRUCT fields are skipped
    (no EMPTY state).

──────────────────────────────────────────────────────────────────────
Initial state per method (entry)
──────────────────────────────────────────────────────────────────────

Computed once per class by walking every INIT body:

  - Per-INIT-per-field: POPULATED if any assignment `.f = <non-EMPTY>`
    / `.f := <expr>` / `.f = CREATE …` reaches the body's end on
    every path; EMPTY if `.f = EMPTY` reaches every path's end; MAYBE
    otherwise (branch-merge with disagreement).
  - Across multiple INIT overloads: union (POPULATED ⊔ EMPTY = MAYBE).

Phase 1 (E2079) guarantees every INIT body assigns every tracked
class field at least once — so the initial state is never "implicitly
EMPTY because the dev forgot". The dev's explicit `.f = EMPTY` IS the
EMPTY initial state.

──────────────────────────────────────────────────────────────────────
Statement transitions (intra-block, no flow-sensitive narrowing yet)
──────────────────────────────────────────────────────────────────────

  - `.field = EMPTY`           → state[.field] = EMPTY
  - `.field = <non-EMPTY>`     → state[.field] = POPULATED
  - `.field := <expr>`         → state[.field] = POPULATED (move-in)
  - `local := .field`          → state[.field] = EMPTY (move-out)
  - `local =@ .field`          → no state change for .field; read
    requires state[.field] == POPULATED
  - Method call on SELF (`->method()` or implicit-self bare call) of
    a MODIFY method → invalidate every tracked field's state to MAYBE
    (conservative — the call could mutate any field).

──────────────────────────────────────────────────────────────────────
Read-site enforcement (E2080)
──────────────────────────────────────────────────────────────────────

Fires when a `.field` access is read in a context that requires the
field be non-EMPTY:

  - `.field->method(...)`     — method call on the field
  - `.field.subField` /
    `.field.subField->call()` — field chain
  - `.field[i]`               — indexed access through the field
  - RHS of `=@`               — REFERENCE bind FROM the field
  - RHS of `:=`               — MOVE FROM the field

Reads where the state is POPULATED are silent.

──────────────────────────────────────────────────────────────────────
Carve-outs (no enforcement here)
──────────────────────────────────────────────────────────────────────

  - Pipe-XOR slot reads (`$=`, `$!` inside qualifying IF/WHILE block):
    skipped. Producer-side E2081 (planned Phase 4) ensures SUCCESS
    branches populate the slot.
  - REFERENCE-typed expressions: existing E2073/E2074/E2077 cover
    those.
  - Pure read-only inspection within `IS VALID` itself: `IF .field IS
    VALID THEN` — the IS VALID predicate is allowed regardless of
    state; that's the whole point of the check.

──────────────────────────────────────────────────────────────────────
Phase scope
──────────────────────────────────────────────────────────────────────

Phase 2: intra-block linear scan; control-bearing statements (IF /
WHILE / MATCH / TRY) walk their bodies with a snapshot — internal
state changes do not propagate to siblings or to the post-block join.
Phase 3 adds flow-sensitive narrowing (IF-IS-VALID, early-return,
MATCH per-arm).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    owned,
    statement_blocks,
)
from compiler.analyze.resolve_names import (
    ensure_expression_types_resolved,
    head_name,
    is_array_like,
    is_mutable_reference,
    is_reference,
)
from compiler.common.ast_node_index import group_by_node
from compiler.common.ast_nodes import (
    SelfRef,
    VarRef,
    VarDecl,
    AssignStmt,
    SelfAssignStmt,
    IndexedAssignStmt,
    MultiAssignStmt,
    MultiReturnStmt,
    NoneLit,
    IfStmt,
    WhileStmt,
    ForStmt,
    ForInStmt,
    ForEachStmt,
    UntilStmt,
    DoWhileStmt,
    RepeatStmt,
    LoopIterStmt,
    CStyleForStmt,
    MatchStmt,
    TryStmt,
    BlockStmt,
    ReturnStmt,
    ExprStmt,
    PanicStmt,
    UnsafeStmt,
    SynchronizedStmt,
    ConcurrentStmt,
    ParallelStmt,
    NdForEachStmt,
    ValueMatchStmt,
    WhenImplementsStmt,
    BinaryExpr,
    UnaryExpr,
    FieldAccess,
    MethodCallExpr,
    CreateExpr,
    IndexExpr,
    ArrayLit,
    IsValidExpr,
    IsStatusExpr,
    PipeResultExpr,
    ForeignBlockStmt,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

POPULATED = "POPULATED"
EMPTY = "EMPTY"
MAYBE = "MAYBE"


def handle_type_names(program, dep_programs=None) -> set[str]:
    """The names of the types whose value is a handle that may be EMPTY (I.D.iv):
    every class that is not a VALUE CLASS, and every interface — a lens is a class
    handle seen through an interface, and as nullable as one (gh #558). The module's
    own and its dependencies'."""
    names: set[str] = set()
    for p in [program, *(dep_programs or {}).values()]:
        names.update(
            c.name
            for c in getattr(p, "classes", []) or []
            if not getattr(c, "is_value_class", False)
        )
        names.update(i.name for i in getattr(p, "interfaces", []) or [])
    return names


def diagnose_return_slot_validity(
    program: "Program", dep_programs: "dict[str, object] | None" = None, index=None
) -> None:
    """Phase 4: producer-side null-safety enforcement.

    E2081 — pipe-XOR producer: for every method declared
        `RETURNS (T value | STATUS s)` where the value slot is class-
        typed OR REFERENCE-typed, every SUCCESS return path must
        populate the value slot (`value := …` or `value =@ …`).

    E2082 — single-return producer: for every method declared
        `RETURNS T` (T class-typed) with a NAMED return slot, every
        return path of the named slot (`RETURN(result)`) must reach
        the RETURN with the slot POPULATED. Anonymous returns of
        rvalue expressions (`RETURN(CREATE Foo())`,
        `RETURN(other->call())`) are assumed populated; the dataflow
        skips them.
    """
    # VALUE CLASS fields/locals are value-typed and never EMPTY (like primitives /
    # STRUCT / enum), so they carry no validity state — exclude them from the tracked
    # set so E2080 does not false-fire on a value-class field read (sibling of the
    # E2079 init exemption; 2026-06-24).
    class_names = handle_type_names(program, dep_programs)
    # Every body with a return slot: METHODs and CONVERSIONS operators; the
    # operators were never checked (Phase 7 of 11, step 12). INIT and CLEANUP
    # return nothing.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for owner, c, _body in executable_bodies(index):
        if type(owner).__name__ in ("MethodDecl", "ConversionOp"):
            judged = _check_method_returns(
                owner, class_names, c.name, getattr(c, "source_file", "") or ""
            )
            if judged and type(owner).__name__ == "MethodDecl":
                _vouch_slots_returned(program, owner)
    # DEAD-CANDIDATE 2026-10-08 — the METHOD-only loop replaced above.
    # for c in program.classes:
    #     for m in c.methods:
    #         _check_method_returns(m, class_names, c.name)


def _vouch_slots_returned(program, m) -> None:
    """RETURNS_ON_EVERY_PATH for a method with pipe or extra slots (Phase 9 of 11,
    step 4): every path returns (E1119, `definite_return`, which runs first) and the
    named slot is populated on every success path (E2081/E2082, just walked — a
    refusal is fatal). A slotless method is the definite-return rule's to vouch."""
    if not (getattr(m, "return_is_pipe", False) or getattr(m, "extra_returns", None)):
        return
    from compiler.analyze.definite_return_diagnostics import _block_returns, _needs_definite_return

    if _needs_definite_return(m) and not _block_returns(getattr(m, "body", None) or []):
        return
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(m)
        or not ledger.entry_of(m).owes("RETURNS_ON_EVERY_PATH")
    ):
        return
    from compiler.analyze.acceptance.obligations import RETURNS_ON_EVERY_PATH
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, m, RETURNS_ON_EVERY_PATH, "return_slot_validity")


def _check_method_returns(m, class_names: set[str], class_name: str, class_file: str = "") -> bool:
    """Per-method producer enforcement. Walks `m.body` tracking the
    return slot's state; fires E2081 / E2082 at every RETURN site
    where the slot is read but not provably POPULATED. True when the
    method was judged — walked, or its slot cannot be EMPTY — and False
    for a FOREIGN body, which no rule can see into."""
    return_name = getattr(m, "return_name", "") or ""
    return_type = m.return_type
    if not return_name:
        return True  # anonymous return slot — no name to track
    is_pipe = getattr(m, "return_is_pipe", False)
    is_ref_slot = getattr(m, "returns_is_reference", False) or getattr(
        m, "returns_is_mutable_reference", False
    )
    # The slot is "trackable" if it's class-typed or REFERENCE-typed.
    # Primitive slots (int32, etc.) auto-zero — no EMPTY state.
    slot_is_class = (
        return_type is not None
        and not getattr(return_type, "is_array", False)
        and not getattr(return_type, "is_optional", False)
        and (return_type.name in class_names or is_ref_slot)
    )
    if not slot_is_class:
        return True  # a primitive slot is never EMPTY
    # Pipe-XOR producer: need the status slot's name to detect
    # FAILURE-path RETURNs that don't read the value slot.
    status_name = ""
    if is_pipe:
        extras = getattr(m, "extra_returns", []) or []
        if extras and len(extras) > 0:
            status_name = getattr(extras[0], "name", "") or ""
    diagnostic_code = 2081 if is_pipe else 2082
    src = getattr(m, "source_file", "") or class_file
    # Phase 5 (2026-05-14): the dataflow infrastructure below uses
    # proper IF/ELIF/ELSE branch-merge and loop-body merge — RETURN
    # sites see the joined state of every path that reaches them, so
    # methods that assign the slot conditionally on every path won't
    # produce false positives.
    #
    # FOREIGN block carve-out: a body that contains any FOREIGN block
    # is opaque at the Envzn level; the analyzer can't see into raw
    # C++. Skip the whole method in that case — devs writing FOREIGN
    # bodies are expected to handle slot initialization themselves.
    if _body_has_foreign(m.body or []):
        return False
    state = {return_name: EMPTY}
    tracked = {return_name}
    _walk_returns_block(
        m.body or [], state, tracked, return_name, status_name, diagnostic_code, class_name, src
    )
    return True


def _body_has_foreign(stmts) -> bool:
    """TRUE when any statement in `stmts` (or nested blocks) is a
    ForeignBlockStmt. Methods with raw-C++ bodies skip the slot check
    because the analyzer can't track assignments through the FOREIGN
    boundary."""
    for s in stmts:
        if isinstance(s, ForeignBlockStmt):
            return True
        # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): then_body, stmts, block, try_body.
        for attr in ("body", "else_body", "finally_body"):
            v = getattr(s, attr, None)
            if isinstance(v, list) and _body_has_foreign(v):
                return True
        if isinstance(s, IfStmt):
            if s.if_clause is not None and _body_has_foreign(s.if_clause.body or []):
                return True
            for ec in s.elif_clauses or []:
                if _body_has_foreign(ec.body or []):
                    return True
            if s.else_body and _body_has_foreign(s.else_body):
                return True
        if isinstance(s, MatchStmt):
            for arm in getattr(s, "when_clauses", None) or []:
                body = getattr(arm, "body", None)
                if isinstance(body, list) and _body_has_foreign(body):
                    return True
    return False


def _walk_returns_block(
    stmts,
    state: dict,
    tracked: set[str],
    return_name: str,
    status_name: str,
    diag_code: int,
    class_name: str,
    src: str,
) -> None:
    """Dispatch each statement in `stmts` to `_walk_returns_stmt`."""
    for s in stmts:
        _walk_returns_stmt(s, state, tracked, return_name, status_name, diag_code, class_name, src)


def _walk_returns_stmt(
    s,
    state: dict,
    tracked: set[str],
    return_name: str,
    status_name: str,
    diag_code: int,
    class_name: str,
    src: str,
) -> None:
    """Apply per-statement state transitions and enforce return-slot
    POPULATED at every RETURN site. Recurses into nested blocks."""
    # AssignStmt to the return slot — update state.
    if isinstance(s, AssignStmt):
        if not getattr(s, "chain", []) and s.name in tracked:
            if isinstance(s.expr, NoneLit) and s.op == "=":
                state[s.name] = EMPTY
            else:
                state[s.name] = POPULATED
        return
    # A multi-assign (`ka, kb := .pair()`) fills EVERY slot it names — the
    # first and each extra. Without this arm a pipe slot filled that way read as
    # unpopulated at the RETURN, and E2081 fired on correct code (gh #415;
    # `HashBucket.removeEntry`'s `removedKey, removedValue := slot->takeOut()`).
    if isinstance(s, MultiAssignStmt):
        for name in [s.first_name, *(s.extra_names or [])]:
            if name in tracked:
                state[name] = POPULATED
        return
    # VarDecl can be a re-decl of the named slot in some forms; tolerate.
    if isinstance(s, VarDecl):
        if s.name in tracked and s.init is not None:
            if isinstance(s.init, NoneLit) and getattr(s, "op", "=") == "=":
                state[s.name] = EMPTY
            else:
                state[s.name] = POPULATED
        return
    # ReturnStmt — the load-bearing check.
    if isinstance(s, ReturnStmt):
        if s.expr is not None:
            _check_return_expr(s.expr, state, return_name, status_name, diag_code, src)
        return
    if isinstance(s, MultiReturnStmt):
        # Multi-RETURN: each expression-slot maps to a returned value.
        # For pipe-XOR, single-slot RETURN is the norm; multi-RETURN is
        # the comma-form (non-pipe). Check each slot expression.
        for e in s.exprs or []:
            _check_return_expr(e, state, return_name, status_name, diag_code, src)
        return

    # Phase 5: IF/ELIF/ELSE with proper branch-merge via the shared
    # helper. The helper expects walk_block_fn(body, state, tracked,
    # class_name, src) — wrap our 4-arg variant in a closure that
    # threads the return_name/status_name/diag_code through.
    def _wb(body, st, tracked_set, cn, sf, ctx=None):
        _walk_returns_block(body, st, tracked_set, return_name, status_name, diag_code, cn, sf)

    def _ce(e, st, tracked_set, sf, ctx=None):
        # No expression-level narrowing or read enforcement on return
        # slots — RETURN sites are checked separately. Pass-through.
        pass

    if isinstance(s, IfStmt):
        _walk_ifstmt_with_merge(s, state, tracked, class_name, src, _ce, _wb)
        return
    # Loop bodies: walk with merge.
    if isinstance(
        s,
        (
            WhileStmt,
            UntilStmt,
            DoWhileStmt,
            RepeatStmt,
            ForStmt,
            ForInStmt,
            ForEachStmt,
            LoopIterStmt,
            CStyleForStmt,
            NdForEachStmt,
        ),
    ):
        body = getattr(s, "body", None) or []
        _walk_loop_with_merge(body, state, tracked, class_name, src, _wb)
        return
    if isinstance(s, MatchStmt):
        arm_exits = []
        for arm in getattr(s, "when_clauses", None) or []:
            body = getattr(arm, "body", None)
            if isinstance(body, list):
                arm_state = dict(state)
                _walk_returns_block(
                    body, arm_state, tracked, return_name, status_name, diag_code, class_name, src
                )
                if not _block_always_exits(body):
                    arm_exits.append(arm_state)
        if getattr(s, "none_body", None):
            else_state = dict(state)
            _walk_returns_block(
                s.none_body,
                else_state,
                tracked,
                return_name,
                status_name,
                diag_code,
                class_name,
                src,
            )
            # `MatchStmt` has `none_body`; there is no `else_body`. The guard
            # above already tests the right field — this line did not, so it
            # raised AttributeError the moment a MATCH carried a none-arm.
            if not _block_always_exits(s.none_body):
                arm_exits.append(else_state)
        else:
            arm_exits.append(dict(state))
        if arm_exits:
            _merge_into(state, arm_exits, tracked)
        return
    # The kinds the named-field tail below never reached (Phase 7 of 11, step
    # 12): it walked the FIRST block field it found and stopped, so a TRY's
    # RECOVER arms and FINALLY were skipped, and VALUE MATCH and WHEN IMPLEMENTS
    # arms (no `body` field) were never entered — a RETURN of an EMPTY slot in
    # any of them went unchecked. The rules are the E2080 walk's (step 5).
    #   VALUE MATCH and WHEN IMPLEMENTS choose one arm; with no DEFAULT / ELSE
    #   the state from before the statement is one of the outcomes.
    if isinstance(s, (ValueMatchStmt, WhenImplementsStmt)):
        if isinstance(s, ValueMatchStmt):
            arms = [c.body for c in (s.when_clauses or [])]
            fallback = s.default_body
        else:
            arms = [s.if_body or []]
            fallback = s.else_body
        exits = []
        for body in arms + ([fallback] if fallback else []):
            arm_state = dict(state)
            _walk_returns_block(
                body or [], arm_state, tracked, return_name, status_name, diag_code, class_name, src
            )
            if not _block_always_exits(body or []):
                exits.append(arm_state)
        if not fallback:
            exits.append(dict(state))
        if exits:
            _merge_into(state, exits, tracked)
        return
    #   A TRY body, each RECOVER arm and the FINALLY start from the state before
    #   the TRY, and none of their writes is assumed afterwards; a PARALLEL task
    #   likewise.
    if isinstance(s, (TryStmt, ParallelStmt)):
        for block in statement_blocks(s):
            _walk_returns_block(
                block, dict(state), tracked, return_name, status_name, diag_code, class_name, src
            )
        return
    #   Every other block runs once, in place: a bare block, SYNCHRONIZED,
    #   UNSAFE, CONCURRENT.
    for block in statement_blocks(s):
        _walk_returns_block(
            block, state, tracked, return_name, status_name, diag_code, class_name, src
        )
    # DEAD-CANDIDATE 2026-10-08 — the first-field tail replaced above.
    # # SYNCHRONIZED / TRY / BlockStmt — body mutations propagate
    # # (no implicit branching). Walk body in-place, not snapshot.
    # for attr in ("body", "then_body", "stmts", "block",
    #              "try_body", "finally_body"):
    #     v = getattr(s, attr, None)
    #     if isinstance(v, list):
    #         _walk_returns_block(v, state, tracked, return_name,
    #                             status_name, diag_code, class_name, src)
    #         return


def _check_return_expr(
    expr, state: dict, return_name: str, status_name: str, diag_code: int, src: str
) -> None:
    """At a RETURN(expr) site: if expr is the named return slot and the
    slot's state isn't POPULATED, fire the diagnostic. Other expr
    shapes (status-slot, StatusLit, CreateExpr, MethodCallExpr, etc.)
    are assumed populated or are FAILURE-branch returns that don't
    read the value slot."""
    # FAILURE-branch: returning the status slot — no value-slot check.
    if isinstance(expr, VarRef) and expr.name == status_name and status_name:
        return
    # Returning the value/result slot directly.
    if isinstance(expr, VarRef) and expr.name == return_name:
        cur = state.get(return_name)
        if cur == POPULATED:
            return
        line = getattr(expr, "line", 0) or 0
        col = getattr(expr, "col", 0) or 0
        if ces._ces:
            ces._ces.report_fatal(diag_code, src, line, col)
        detail = "EMPTY" if cur == EMPTY else "MAYBE"
        kind = "pipe-XOR SUCCESS slot" if diag_code == 2081 else "return slot"
        raise ValueError(
            f"line {line}: {kind} '{return_name}' may be EMPTY at "
            f"this RETURN (state: {detail}). Assign the slot before "
            f"returning. See E{diag_code}."
        )
    # Anonymous-expression return (CreateExpr, MethodCallExpr,
    # StatusLit, etc.) — V1 conservative: assume populated. Future
    # tightening: track expression-typed POPULATED-ness.
    return


def diagnose_field_validity(
    program: "Program", dep_programs: "dict[str, object] | None" = None, index=None
) -> None:
    """Phase 2: walk every class's method/INIT/CLEANUP bodies and
    fire E2080 on reads of class-typed instance fields that aren't
    provably POPULATED at the read site.

    Phase 6 (2026-05-14): `class_names` extended to include
    dep-module classes so fields whose type lives in a dep (String
    in ENVZN, etc.) are tracked when consumed from downstream
    modules."""
    global _program
    _program = program
    # VALUE CLASS fields/locals are value-typed and never EMPTY (like primitives /
    # STRUCT / enum), so they carry no validity state — exclude them from the tracked
    # set so E2080 does not false-fire on a value-class field read (sibling of the
    # E2079 init exemption; 2026-06-24).
    class_names = handle_type_names(program, dep_programs)
    # The statements and calls a MODIFY method's write set is built from, per
    # body, off the shared node index (Phase 7 step 5).
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    rows_by_owner = group_by_node(
        owned(index, ("SelfAssignStmt", "AssignStmt", "VarDecl", "MethodCallExpr")),
        key=lambda row: row[1],
    )
    # Each expression's resolved type (Phase 8 of 11, step 9).
    resolved_types = ensure_expression_types_resolved(program, index)
    for c in program.classes:
        tracked = _tracked_fields(c, class_names)
        # NO early-out on an empty `tracked`. A class that declares no
        # class-typed FIELD still has method bodies, and those bodies still
        # declare class-typed LOCALS — which Phase 7 tracks (VarDecl seeding
        # below, `local->method()` enforcement in `_check_expr`). Skipping the
        # class here skipped its locals with it, so
        #
        #     Gadget g          // or `Gadget g = EMPTY`
        #     int32 n = g->get()
        #
        # compiled clean and SIGSEGV'd — a null deref reaching signal 11 with no
        # source location, against the I.A memory-safety floor and I.D(d)'s
        # promise that the analyzer "will not finish a compilation" in which a
        # class-typed value is dereferenced without proof it is not EMPTY. The
        # guard dates from the original field-only pass (87c007ce) and was
        # correct then; Phase 7 added locals without revisiting it. gh #174.
        #
        # An empty `tracked` is safe downstream: `_compute_initial_state`
        # returns `{}` and `_compute_modified_sets` maps every method to an
        # empty set, so no FIELD check fires — only the local ones. The sibling
        # producer pass (E2081/E2082) has always walked every class unguarded.
        tracked_names = {f.name for f in tracked}
        initial_state = _compute_initial_state(c, tracked, class_names)
        src = getattr(c, "source_file", "") or getattr(program, "source_file", "")
        # Phase 5/8: per-class precise modified-set. For each MODIFY
        # method, compute which tracked fields its body may write
        # (direct `.field = X` / `.field := X` / `.field =@ X` plus
        # transitively via SELF-MODIFY-calls). SELF-MODIFY calls at
        # the call site invalidate ONLY the called method's modified
        # set, not all fields — replaces the original conservative
        # "invalidate everything" rule with precise tracking.
        modified_set_per_method = _compute_modified_sets(c, tracked_names, rows_by_owner)
        # Phase 9: per-method "last invalidation cause" map. Records the
        # (line, kind) of the most-recent state transition that left a
        # field non-POPULATED. Surfaced in E2080 messages.
        # Phase 7: class_names + tracked_locals exposed via ctx so the
        # walker can recognize class-typed local declarations and add
        # them to the dataflow alongside fields.
        ctx = {
            "modified_set_per_method": modified_set_per_method,
            "tracked_names": tracked_names,
            "class_names": class_names,
            "causes": {},
            # gh #416 — "a REFERENCE can never be EMPTY". The REFERENCE-
            # argument read point (`_check_reference_args`) resolves a call's
            # callee to learn which parameters are REFERENCE / MUTABLE
            # REFERENCE, and it does that by reusing arg_ownership's
            # `_callee_params`, which needs the symbol tables, the resolved
            # expression types (a `local->m(x)` receiver is resolved by type)
            # and the class whose body is being walked (an implicit-self call
            # `m(x)` resolves against it). All three may be absent — a caller
            # that runs this pass before expr_typing gets no argument check,
            # never a crash (`_check_reference_args` returns early).
            "tables": getattr(program, "symbols", None),
            "expr_resolved_types": resolved_types,
            "class_name": c.name,
            "in_instance": bool(
                getattr(c, "instantiated_from", None) or getattr(c, "template_args", None)
            ),
        }
        # A conversion operator's body is a body too (gh #566): a CONVERSIONS
        # block's operators and a class's own.
        for m in [*c.methods, *(getattr(c, "operators", None) or [])]:
            method_entry = dict(initial_state)
            # Phase 7: seed class-typed method params as POPULATED at
            # method entry. Callers are responsible for passing valid
            # handles — Envzn's calling convention forbids passing
            # EMPTY for non-optional class params.
            params = ([m.from_param] if type(m).__name__ == "ConversionOp" else m.params) or []
            for p in params:
                if _is_tracked_class_type(p.type, class_names):
                    method_entry[p.name] = POPULATED
            _walk_block(m.body or [], method_entry, tracked_names, c.name, src, ctx)
        # Every INIT, from its own entry: no field is set yet, and each class-typed
        # parameter arrives populated. A read before the write is E2080's, and a
        # read after it is proven (Phase 9 of 11, step 4: INITs were never walked).
        for init in [c.init, *(getattr(c, "extra_inits", None) or [])]:
            if init is None:
                continue
            init_entry = {name: EMPTY for name in tracked_names}
            for p in getattr(init, "params", None) or []:
                if _is_tracked_class_type(p.type, class_names):
                    init_entry[p.name] = POPULATED
            _walk_block(init.body or [], init_entry, tracked_names, c.name, src, ctx)
        cleanup = getattr(c, "cleanup", None)
        if cleanup is not None:
            body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
            _walk_block(body or [], dict(initial_state), tracked_names, c.name, src, ctx)


# ── Tracked-field selection ───────────────────────────────────────────


def _is_tracked_resolved_class(resolved, class_names: set[str]) -> bool:
    """`_is_tracked_class_type` over a resolved type (Phase 8 of 11, step 9): not
    a reference, not an array, not an always-present type, and a tracked class."""
    if is_reference(resolved) or is_mutable_reference(resolved) or is_array_like(resolved):
        return False
    name = head_name(resolved)
    if name is None or name in primitives.always_present_type_names():
        return False
    return name in class_names


def _is_tracked_class_type(t, class_names: set[str]) -> bool:
    """Phase 7: same filter as `_tracked_fields` for VarDecl locals.
    Skips primitive, REFERENCE-typed, array/brace, String, and types
    not in the class catalog."""
    if t is None:
        return False
    if getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False):
        return False
    # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
    #   or getattr(t, "is_brace", False)
    if _is_array_shaped(t):
        return False
    if t.name in primitives.always_present_type_names():
        return False
    return t.name in class_names


def _initial_state_for_expr(expr, state: dict, op: str) -> str:
    """Phase 7: derive the initial state of a freshly-declared class
    local from its init expression.

      - CreateExpr / MethodCallExpr / CloneCall      → POPULATED
        (assumes callee returns a valid handle; conservative ok)
      - NoneLit (= EMPTY)                            → EMPTY
      - VarRef whose state is known                  → mirror that state
      - FieldAccess SelfRef whose field is tracked   → mirror field state
      - Anything else                                → POPULATED (rvalue)
    """
    if expr is None:
        return EMPTY
    if isinstance(expr, NoneLit):
        return EMPTY
    if isinstance(expr, VarRef):
        cur = state.get(expr.name)
        return cur if cur is not None else POPULATED
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        cur = state.get(expr.field)
        return cur if cur is not None else POPULATED
    return POPULATED


def _compute_modified_sets(c, tracked_names: set[str], rows_by_owner: list) -> dict[str, set[str]]:
    """Phase 8 (null-safety): for each MODIFY method on class `c`,
    compute the set of tracked-field names the method's body may
    write — direct field writes (SelfAssignStmt) AND transitive
    writes via SELF-MODIFY-call chains. Iterates to fixed-point.

    Returns: `{method_name → set of field names}`. Methods not
    listed produce no field invalidation at their call sites
    (non-MODIFY methods, or MODIFY methods that don't touch any
    tracked field)."""
    direct: dict[str, set[str]] = {}
    self_modify_calls: dict[str, set[str]] = {}
    for m in c.methods:
        if not getattr(m, "is_modify", False):
            continue
        direct[m.name] = set()
        self_modify_calls[m.name] = set()
        # Every write and SELF call in the body, off the node index. The walk
        # this replaces missed RECOVER arms, MATCH `NONE` / VALUE MATCH bodies,
        # WHEN IMPLEMENTS, every block statement it did not name and the calls
        # in a local's initialiser — a field a MODIFY method may EMPTY there
        # stayed POPULATED at the caller (Phase 7 step 5).
        rows: list = next((r for owner, r in rows_by_owner if owner is m), [])
        _collect_writes_and_calls(rows, direct[m.name], self_modify_calls[m.name], tracked_names)
    # Transitive closure via fixed-point iteration: a method's
    # modified-set unions every called-MODIFY-method's modified-set.
    changed = True
    while changed:
        changed = False
        for name, calls in self_modify_calls.items():
            for callee in calls:
                callee_mods = direct.get(callee)
                if callee_mods is None:
                    continue
                before = len(direct[name])
                direct[name] |= callee_mods
                if len(direct[name]) > before:
                    changed = True
    return direct


def _collect_writes_and_calls(
    rows, writes: set[str], calls: set[str], tracked_names: set[str]
) -> None:
    """Record every direct write to a tracked field — `.f = …`, or a move out
    of it (`x := .f`) — and every SELF method call, over a body's rows."""
    for entry, _owner, _c in rows:
        s = entry.node
        if isinstance(s, SelfAssignStmt):
            if s.field in tracked_names:
                writes.add(s.field)
        elif isinstance(s, AssignStmt):
            if (
                s.op == ":="
                and isinstance(s.expr, FieldAccess)
                and isinstance(s.expr.obj, SelfRef)
                and s.expr.field in tracked_names
            ):
                writes.add(s.expr.field)
        elif isinstance(s, VarDecl):
            if (
                getattr(s, "op", "=") == ":="
                and isinstance(s.init, FieldAccess)
                and isinstance(s.init.obj, SelfRef)
                and s.init.field in tracked_names
            ):
                writes.add(s.init.field)
        elif isinstance(s, MethodCallExpr) and isinstance(s.obj, SelfRef):
            calls.add(s.method)


def _is_array_shaped(t) -> bool:
    """True for every ARRAY spelling an AST `TypeRef` can carry: the dynamic
    `T[]` (`is_array`), and the fixed `T[N]` / SSO `T[N+]` (both `fixed_dims`).

    Testing `is_array` alone is the trap. A fixed `Widget[2]` sets `fixed_dims`
    and leaves `is_array` False, so it reads as a bare `Widget` handle and joins
    the null-safety universe — `Widget[2] objs := EMPTY` then reports E2080 on a
    variable that is an ARRAY OF Widget, not a Widget. (`dims` is the EvIR
    spelling and does not exist on a TypeRef, so testing that matches nothing
    at all.)

    An N-D array (`is_ndarray`: the spine `T[,]`, runtime `T[m,n]` and fixed `T[3,4]`)
    is the same trap one form further: `Widget[m,n] grid` read as a `Widget` handle
    and `grid->clone()` reported E2080 on it (fixed 2026-11-05)."""
    return bool(
        getattr(t, "is_array", False)
        or getattr(t, "is_ndarray", False)
        or (getattr(t, "fixed_dims", None) or [])
    )


def _tracked_fields(c, class_names: set[str]) -> list:
    """Return the subset of `c.fields` subject to validity tracking
    under Phase 2. See module docstring for the exclusion list."""
    out = []
    for f in getattr(c, "fields", []) or []:
        if getattr(f, "is_constant", False):
            continue
        if getattr(f, "is_reference", False):
            continue
        if getattr(f, "foreign_cpp_type", None) is not None:
            continue
        t = f.type
        if t is None:
            continue
        if _is_array_shaped(t):
            continue
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        # if getattr(t, "is_brace", False):
        #     continue
        # The ALWAYS-PRESENT containers (I.D.vii.b) are auto-initialized to their
        # default before INIT runs (I.E.e.i) and can never be EMPTY, so they are
        # not tracked. Read the shared set — this used to be a bare
        # `t.name == "String"`, which left a `ByteBuffer` field reported as
        # possibly-EMPTY with a remedy that is itself E6068 (gh #209).
        if t.name in primitives.always_present_type_names():
            continue
        if t.name not in class_names:
            continue
        out.append(f)
    return out


# ── Initial-state computation ─────────────────────────────────────────


def _compute_initial_state(c, tracked, class_names) -> dict:
    """Compute the per-field state at the entry of every method body —
    the union across all INIT overloads of the field's state at the
    INIT body's end. Per-INIT analysis is intra-block (no flow
    narrowing in Phase 2)."""
    tracked_names = {f.name for f in tracked}
    all_inits = []
    if c.init is not None:
        all_inits.append(c.init)
    all_inits.extend(getattr(c, "extra_inits", []) or [])
    if not all_inits:
        # No INITs at all — fields default to EMPTY (Phase 1 E2079 would
        # have fired if any INIT existed and missed assignment; with
        # zero INITs, the auto-default-ctor leaves class fields EMPTY).
        return {name: EMPTY for name in tracked_names}
    union: dict = {}
    for init in all_inits:
        per_init = {name: EMPTY for name in tracked_names}
        _apply_block(init.body or [], per_init, tracked_names)
        for name in tracked_names:
            cur = union.get(name)
            new = per_init[name]
            union[name] = _join(cur, new) if cur is not None else new
    return union


def _join(a: str | None, b: str | None) -> str:
    """Lattice join: POPULATED ⊔ EMPTY = MAYBE; MAYBE ⊔ x = MAYBE."""
    if a is None:
        return b or EMPTY
    if b is None:
        return a
    if a == b:
        return a
    return MAYBE


def _apply_block(stmts, state: dict, tracked_names: set[str]) -> None:
    """Apply intra-block statement transitions to `state` for purposes
    of initial-state computation. Does NOT fire diagnostics — only
    tracks state. Control-bearing statements walk their bodies with a
    snapshot; internal mutations do not propagate (conservative)."""
    for s in stmts:
        _apply_stmt(s, state, tracked_names)


def _apply_stmt(s, state: dict, tracked_names: set[str]) -> None:
    """Apply a single statement's state-transition rules without reading
    `.field`. Used for the initial-state computation and as the inner
    step of `_apply_block`."""
    if isinstance(s, SelfAssignStmt):
        # `.field <op> rhs` — only top-level field-name writes affect
        # state. Chained-LHS forms (`.f.sub = X`) read .f but don't
        # rewrite it; skip them (conservative — Phase 2 doesn't track
        # nested fields).
        if not getattr(s, "chain", []):
            if s.field in tracked_names:
                if isinstance(s.expr, NoneLit) and s.op == "=":
                    state[s.field] = EMPTY
                else:
                    state[s.field] = POPULATED
        return
    if isinstance(s, AssignStmt):
        # `local := .field` — MOVE-out from the field; state goes EMPTY.
        if (
            s.op == ":="
            and isinstance(s.expr, FieldAccess)
            and isinstance(s.expr.obj, SelfRef)
            and s.expr.field in tracked_names
        ):
            state[s.expr.field] = EMPTY
        return
    if isinstance(s, IfStmt):
        snap = dict(state)
        if s.if_clause is not None:
            _apply_block(s.if_clause.body or [], dict(snap), tracked_names)
        for ec in s.elif_clauses or []:
            _apply_block(ec.body or [], dict(snap), tracked_names)
        if s.else_body:
            _apply_block(s.else_body, dict(snap), tracked_names)
        return
    # Other statement shapes: recurse into block-bearing attrs
    # conservatively, with snapshot semantics (no propagation back).
    # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): then_body, stmts, block.
    for attr in ("body", "else_body", "finally_body"):
        v = getattr(s, attr, None)
        if isinstance(v, list):
            _apply_block(v, dict(state), tracked_names)
    if isinstance(s, MatchStmt):
        for arm in getattr(s, "when_clauses", None) or []:
            body = getattr(arm, "body", None)
            if isinstance(body, list):
                _apply_block(body, dict(state), tracked_names)


# ── Per-method walk with diagnostics ──────────────────────────────────


def _walk_block(
    stmts, state: dict, tracked_names: set[str], class_name: str, src: str, ctx: dict | None = None
) -> None:
    """Walk one block in source order, checking reads against `state`
    and applying transitions. Phase 5: branch-merge handled at the
    IF/MATCH/loop level.

    `ctx` is threaded into EVERY nested body (gh #416, 2026-10-24). It used
    to be dropped at the first IF / loop / MATCH / TRY / block boundary —
    those arms called `_walk_block(..., src)` with no ctx — and everything
    the walk keeps in ctx went with it: the class catalog that makes a
    class-typed LOCAL tracked at all (so `Widget a := EMPTY` declared inside
    an IF body was never tracked, and `a->size()` beside it compiled clean),
    the per-method MODIFY write sets (so a SELF-MODIFY call inside a loop
    never invalidated the fields it writes), the invalidation causes the
    E2080 message prints, and — the reason this was found — the symbol
    tables the REFERENCE-argument check (E2080 / E2169) resolves a callee
    with. A rule that only held in a method's top-level statements would
    be a rule in name only; the census for #416 measured what the
    threading newly reaches."""
    for s in stmts:
        _walk_stmt(s, state, tracked_names, class_name, src, ctx)


def _walk_stmt(
    s, state: dict, tracked_names: set[str], class_name: str, src: str, ctx: dict | None = None
) -> None:
    """Inspect a single statement: walk its expressions to fire E2080 on
    read-of-non-POPULATED, then update `state` with the statement's
    transition. Dispatches structured statements to the branch-merge
    helpers (`_walk_ifstmt_with_merge`, `_walk_loop_with_merge`)."""
    # SelfAssignStmt: walk RHS (for reads), then update state for the
    # written field. Chained-LHS (.f.sub = X) reads .f.
    if isinstance(s, SelfAssignStmt):
        if s.expr is not None:
            _check_expr(s.expr, state, tracked_names, src, ctx)
            if s.op == "=@":
                # `.ref =@ x` binds a REFERENCE field — gh #416 read point.
                _check_reference_source(s.expr, state, src, ctx, "bind")
        if not getattr(s, "chain", []):
            if s.field in tracked_names:
                line = getattr(s, "line", 0) or 0
                if isinstance(s.expr, NoneLit) and s.op == "=":
                    state[s.field] = EMPTY
                    if ctx is not None:
                        ctx.get("causes", {})[s.field] = (line, "assigned EMPTY")
                else:
                    state[s.field] = POPULATED
                    if ctx is not None:
                        ctx.get("causes", {}).pop(s.field, None)
        return
    if isinstance(s, AssignStmt):
        if s.expr is not None:
            _check_expr(s.expr, state, tracked_names, src, ctx)
            if s.op == "=@":
                # `r =@ x` re-binds a REFERENCE local — gh #416 read point.
                _check_reference_source(s.expr, state, src, ctx, "bind")
            line = getattr(s, "line", 0) or 0
            # MOVE-out from a self-field — field becomes EMPTY.
            if (
                s.op == ":="
                and isinstance(s.expr, FieldAccess)
                and isinstance(s.expr.obj, SelfRef)
                and s.expr.field in tracked_names
            ):
                state[s.expr.field] = EMPTY
                if ctx is not None:
                    ctx.get("causes", {})[s.expr.field] = (line, "moved out")
            # The LHS takes the SOURCE's state as it was BEFORE the move —
            # computed here, ahead of the move-out below (gh #416 census,
            # 2026-10-24). The two used to run the other way round, so
            # `key := body` first marked `body` EMPTY and then mirrored that
            # EMPTY into `key`: a move made its destination look empty. It
            # was latent while ctx was dropped at nested-block boundaries
            # (a local declared inside an IF was never tracked, so `body`
            # was not in `state`); threading ctx exposed it in
            # kernel/src/CommandLineArguments.ev (`key := body`, then
            # `optionNamed(key)`). VarDecl below already had this order.
            lhs_state = None
            if (
                isinstance(s.name, str)
                and s.name in state
                and not (isinstance(s.expr, NoneLit) and s.op == "=")
            ):
                lhs_state = _initial_state_for_expr(s.expr, state, s.op)
            # MOVE-out from a local — local becomes EMPTY.
            if s.op == ":=" and isinstance(s.expr, VarRef) and s.expr.name in state:
                state[s.expr.name] = EMPTY
                if ctx is not None:
                    ctx.get("causes", {})[s.expr.name] = (line, "moved out")
            # Update LHS local state if LHS is a tracked local.
            if isinstance(s.name, str) and s.name in state:
                if isinstance(s.expr, NoneLit) and s.op == "=":
                    state[s.name] = EMPTY
                    if ctx is not None:
                        ctx.get("causes", {})[s.name] = (line, "assigned EMPTY")
                else:
                    state[s.name] = lhs_state if lhs_state is not None else POPULATED
                    if ctx is not None and state[s.name] != EMPTY:
                        ctx.get("causes", {}).pop(s.name, None)
        return
    if isinstance(s, IndexedAssignStmt):
        # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): lhs, index, rhs (IndexedAssignStmt is `target` + `expr`).
        for attr in ("target", "expr"):
            v = getattr(s, attr, None)
            if v is not None:
                _check_expr(v, state, tracked_names, src, ctx)
        return
    if isinstance(s, VarDecl):
        if s.init is not None:
            _check_expr(s.init, state, tracked_names, src, ctx)
            if getattr(s, "op", "=") == "=@":
                # `REFERENCE T r =@ x` — gh #416 read point. A REFERENCE is
                # never EMPTY (I.I.iv), so the place it is bound to must be
                # provably POPULATED here, exactly as a dereference would
                # require. `_check_expr` above already enforced a `.field`
                # source and the root of a `local.f` / `local[i]` source;
                # what it never enforced is a BARE tracked local, because a
                # bare `x` is not a dereference. Under `=@` it is.
                _check_reference_source(s.init, state, src, ctx, "bind")
            if (
                getattr(s, "op", "=") == ":="
                and isinstance(s.init, FieldAccess)
                and isinstance(s.init.obj, SelfRef)
                and s.init.field in tracked_names
            ):
                state[s.init.field] = EMPTY
                if ctx is not None:
                    line = getattr(s, "line", 0) or 0
                    ctx.get("causes", {})[s.init.field] = (line, "moved out")
        # Phase 7: track class-typed locals.
        if ctx is not None and _is_tracked_class_type(s.type, ctx.get("class_names", set())):
            line = getattr(s, "line", 0) or 0
            state[s.name] = _initial_state_for_expr(s.init, state, getattr(s, "op", "="))
            if state[s.name] == EMPTY:
                ctx.get("causes", {})[s.name] = (line, "declared without init")
            else:
                ctx.get("causes", {}).pop(s.name, None)
            # MOVE-from-VarRef: source local becomes EMPTY.
            if (
                getattr(s, "op", "=") == ":="
                and isinstance(s.init, VarRef)
                and s.init.name in state
            ):
                state[s.init.name] = EMPTY
                ctx.get("causes", {})[s.init.name] = (line, "moved out")
        return
    if isinstance(s, ReturnStmt):
        if s.expr is not None:
            _check_expr(s.expr, state, tracked_names, src, ctx)
        return
    if isinstance(s, MultiReturnStmt):
        for e in s.exprs or []:
            _check_expr(e, state, tracked_names, src, ctx)
        return
    if isinstance(s, MultiAssignStmt):
        if getattr(s, "rhs", None) is not None:
            _check_expr(s.rhs, state, tracked_names, src, ctx)
        # Each class-typed name the destructure declares holds a returned handle,
        # which is trusted as present exactly as `X x := y->make()` is (Brian,
        # 2026-11-24).
        if ctx is not None and not getattr(s, "first_is_existing", False):
            names = [s.first_name, *(s.extra_names or [])]
            types = [s.first_type, *(s.extra_types or [])]
            for name, t in zip(names, types):
                if t is not None and _is_tracked_class_type(t, ctx.get("class_names", set())):
                    state[name] = POPULATED
                    ctx.get("causes", {}).pop(name, None)
        return
    if isinstance(s, ExprStmt):
        _check_expr(s.expr, state, tracked_names, src, ctx)
        return
    if isinstance(s, PanicStmt):
        for a in getattr(s, "args", None) or []:
            _check_expr(a, state, tracked_names, src, ctx)
        return
    if isinstance(s, IfStmt):
        _walk_ifstmt_with_merge(
            s, state, tracked_names, class_name, src, _check_expr, _walk_block, ctx
        )
        return
    if isinstance(s, WhileStmt):
        _check_expr(s.cond, state, tracked_names, src, ctx)
        _walk_loop_with_merge(s.body or [], state, tracked_names, class_name, src, _walk_block, ctx)
        return
    if isinstance(s, (UntilStmt, DoWhileStmt)):
        _check_expr(s.cond, state, tracked_names, src, ctx)
        _walk_loop_with_merge(s.body or [], state, tracked_names, class_name, src, _walk_block, ctx)
        return
    if isinstance(s, RepeatStmt):
        if getattr(s, "count", None) is not None:
            _check_expr(s.count, state, tracked_names, src, ctx)
        _walk_loop_with_merge(s.body or [], state, tracked_names, class_name, src, _walk_block, ctx)
        return
    if isinstance(s, ForStmt):
        for attr in ("from_expr", "to_expr", "step"):
            v = getattr(s, attr, None)
            if v is not None:
                _check_expr(v, state, tracked_names, src, ctx)
        _walk_loop_with_merge(s.body or [], state, tracked_names, class_name, src, _walk_block, ctx)
        return
    if isinstance(s, (ForInStmt, ForEachStmt, LoopIterStmt)):
        # A LOOP ITER keeps its source in `iter_expr`, which this list lacked, so a
        # LOOP ITER over a possibly-EMPTY field was never checked (step 16).
        # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): expr, source.
        for attr in ("iterable", "iter_expr"):
            v = getattr(s, attr, None)
            if v is not None:
                _check_expr(v, state, tracked_names, src, ctx)
                break
        if (
            isinstance(s, ForInStmt)
            and not (ctx or {}).get("in_instance")
            and _yields_emptyable(s.iterable)
        ):
            # A native object array's slot may be EMPTY (Brian, 2026-11-24), and the
            # loop variable is that slot: it is tested before a member is reached.
            state[s.var] = MAYBE
        _walk_loop_with_merge(
            getattr(s, "body", []) or [], state, tracked_names, class_name, src, _walk_block, ctx
        )
        return
    if isinstance(s, CStyleForStmt):
        for attr in ("init", "cond", "step"):
            v = getattr(s, attr, None)
            if v is not None and not isinstance(v, list):
                _check_expr(v, state, tracked_names, src, ctx)
        _walk_loop_with_merge(
            getattr(s, "body", []) or [], state, tracked_names, class_name, src, _walk_block, ctx
        )
        return
    if isinstance(s, MatchStmt):
        scrutinee = getattr(
            s, "expr", None
        )  # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): `scrutinee` fallback.
        # MATCH on a self-field exempts the scrutinee from E2080 — the
        # WHEN arms perform the narrowing the read needs. Otherwise
        # walk the scrutinee normally so any nested reads are checked.
        scrutinee_field = None
        if (
            isinstance(scrutinee, FieldAccess)
            and isinstance(scrutinee.obj, SelfRef)
            and scrutinee.field in tracked_names
        ):
            scrutinee_field = scrutinee.field
        elif scrutinee is not None:
            _check_expr(scrutinee, state, tracked_names, src, ctx)
        # Phase 5: each arm produces an exit state; merge all into the
        # post-MATCH outer state. If MATCH is exhaustive (covers all
        # cases of the scrutinee), the merge reflects the join of
        # every arm. If non-exhaustive, the pre-MATCH state is also
        # in the merge (the "no arm matched" implicit fall-through).
        arm_exits = []
        # The arms are `when_clauses` (WhenClause: type_name, bind_name, body).
        # This read `s.arms`, `arm.kind` and `arm.type` — none of which exist —
        # so no MATCH arm was ever walked and the narrowing below never applied
        # (Phase 7 step 5). A typed arm proves the scrutinee field populated;
        # the absent case is `none_body`, below.
        for arm in getattr(s, "when_clauses", None) or []:
            arm_state = dict(state)
            if scrutinee_field is not None and getattr(arm, "type_name", None):
                arm_state[scrutinee_field] = POPULATED
            body = getattr(arm, "body", None)
            if isinstance(body, list):
                _walk_block(body, arm_state, tracked_names, class_name, src, ctx)
            if not _block_always_exits(body or []):
                arm_exits.append(arm_state)
        # Was `getattr(s, "else_body", ...)` — a field `MatchStmt` does not have,
        # so this whole branch was DEAD and the none-arm never analyzed.
        if getattr(s, "none_body", None):
            else_state = dict(state)
            _walk_block(s.none_body, else_state, tracked_names, class_name, src, ctx)
            if not _block_always_exits(s.none_body):
                arm_exits.append(else_state)
        else:
            # No explicit else — conservative fall-through with pre-MATCH state.
            arm_exits.append(dict(state))
        if arm_exits:
            _merge_into(state, arm_exits, tracked_names)
        return
    if isinstance(s, TryStmt):
        # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): `try_body` and `handlers` fallbacks.
        _walk_block(
            getattr(s, "body", None) or [], dict(state), tracked_names, class_name, src, ctx
        )
        for h in getattr(s, "catch_clauses", None) or []:
            _walk_block(
                getattr(h, "body", []) or [], dict(state), tracked_names, class_name, src, ctx
            )
        if getattr(s, "finally_body", None):
            _walk_block(s.finally_body, dict(state), tracked_names, class_name, src, ctx)
        return
    if isinstance(s, BlockStmt):
        # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): `stmts` fallback.
        _walk_block(
            getattr(s, "body", None) or [], dict(state), tracked_names, class_name, src, ctx
        )
        return
    # The statement kinds this walk had no arm for (Phase 7 step 5) — the
    # catch-all below checks expression slots only, so a read inside any of
    # their bodies went unchecked.
    #   Bodies that run once, in place: UNSAFE, SYNCHRONIZED, a CONCURRENT
    #   scope (its tasks join at its end).
    if isinstance(s, (UnsafeStmt, SynchronizedStmt, ConcurrentStmt)):
        mutex_expr = getattr(s, "mutex_expr", None)
        if mutex_expr is not None:
            _check_expr(mutex_expr, state, tracked_names, src, ctx)
        _walk_block(s.body or [], state, tracked_names, class_name, src, ctx)
        return
    #   A PARALLEL task runs at some point inside its CONCURRENT scope: its
    #   reads are checked against the state it starts from, and its writes are
    #   not assumed afterwards (the TRY rule above).
    if isinstance(s, ParallelStmt):
        _walk_block(s.body or [], dict(state), tracked_names, class_name, src, ctx)
        return
    #   An N-D FOR EACH is a loop.
    if isinstance(s, NdForEachStmt):
        if getattr(s, "iterable", None) is not None:
            _check_expr(s.iterable, state, tracked_names, src, ctx)
        _walk_loop_with_merge(s.body or [], state, tracked_names, class_name, src, _walk_block, ctx)
        return
    #   VALUE MATCH and WHEN IMPLEMENTS choose one arm; with no DEFAULT / ELSE
    #   the state from before the statement is one of the outcomes.
    if isinstance(s, (ValueMatchStmt, WhenImplementsStmt)):
        if isinstance(s, ValueMatchStmt):
            _check_expr(s.expr, state, tracked_names, src, ctx)
            arms = [c.body for c in (s.when_clauses or [])]
            fallback = s.default_body
        else:
            arms = [s.if_body or []]
            fallback = s.else_body
        exits = []
        for body in arms + ([fallback] if fallback else []):
            arm_state = dict(state)
            _walk_block(body or [], arm_state, tracked_names, class_name, src, ctx)
            if not _block_always_exits(body or []):
                exits.append(arm_state)
        if not fallback:
            exits.append(dict(state))
        if exits:
            _merge_into(state, exits, tracked_names)
        return
    # Catch-all: walk known expression slots conservatively.
    # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): scrutinee.
    for attr in ("expr", "cond", "value", "args", "exprs", "init", "rhs", "message", "iterable"):
        v = getattr(s, attr, None)
        if v is None:
            continue
        if isinstance(v, list):
            for e in v:
                _check_expr(e, state, tracked_names, src, ctx)
        else:
            _check_expr(v, state, tracked_names, src, ctx)


# ── Expression walker with read-site enforcement ──────────────────────


def _check_expr(e, state: dict, tracked_names: set[str], src: str, ctx: dict | None = None) -> None:
    """Walk an expression, firing E2080 on any field-read where the
    field's state at this program point is not POPULATED.

    Phase 5: when the expression is a SELF-rooted call to a MODIFY
    method on the enclosing class (`ctx['modify_set']` contains the
    method name), every tracked field's state is invalidated to MAYBE
    — the call could have mutated any field. Conservative per locked
    answer #1; a tighter "modified set per method" analysis is future
    work."""
    if e is None:
        return
    if isinstance(e, IsValidExpr):
        subject = e.expr
        if isinstance(subject, FieldAccess) and isinstance(subject.obj, SelfRef):
            return
        _check_expr(subject, state, tracked_names, src, ctx)
        return
    if isinstance(e, IsStatusExpr):
        _check_expr(e.expr, state, tracked_names, src, ctx)
        return
    if isinstance(e, PipeResultExpr):
        return
    if isinstance(e, FieldAccess):
        if isinstance(e.obj, SelfRef) and e.field in tracked_names:
            _enforce_populated(e, e.field, state, src, ctx)
        elif isinstance(e.obj, VarRef) and e.obj.name in state:
            # Phase 7: `local.field` — local must be POPULATED.
            if _enforce_populated(e.obj, e.obj.name, state, src, ctx):
                _vouch_present(e, "RECEIVER_NOT_EMPTY")
        elif (
            isinstance(e.obj, FieldAccess)
            and isinstance(e.obj.obj, SelfRef)
            and e.obj.field in tracked_names
        ):
            # `.head.next` — the receiver `.head` must be POPULATED; the same check the
            # recursion below made, now also the outer read's proof.
            if _enforce_populated(e.obj, e.obj.field, state, src, ctx):
                _vouch_present(e, "RECEIVER_NOT_EMPTY")
        else:
            _check_expr(e.obj, state, tracked_names, src, ctx)
        return
    if isinstance(e, MethodCallExpr):
        # `.field->method()` — `.field` must be POPULATED.
        if (
            isinstance(e.obj, FieldAccess)
            and isinstance(e.obj.obj, SelfRef)
            and e.obj.field in tracked_names
        ):
            if _enforce_populated(e.obj, e.obj.field, state, src, ctx):
                _vouch_present(e, "CALL_RECEIVER_NOT_EMPTY")
        elif isinstance(e.obj, VarRef) and e.obj.name in state:
            # Phase 7: `local->method()` — local must be POPULATED.
            if _enforce_populated(e.obj, e.obj.name, state, src, ctx):
                _vouch_present(e, "CALL_RECEIVER_NOT_EMPTY")
        else:
            _check_expr(e.obj, state, tracked_names, src, ctx)
        for a in e.args or []:
            _check_expr(a, state, tracked_names, src, ctx)
        # gh #416: every argument bound to a REFERENCE / MUTABLE REFERENCE
        # parameter of the resolved callee must be provably non-EMPTY. Checked
        # BEFORE the MODIFY invalidation below — the arguments are evaluated
        # against the state from before the call, not after it.
        _check_reference_args(e, state, src, ctx)
        # Phase 8 (NS): SELF-rooted MODIFY call → invalidate the
        # called method's tracked-modified-set (precise per-method
        # tracking, replaces the original "invalidate everything"
        # rule). If the method isn't in the modified-set map, fall
        # back to invalidating nothing (non-MODIFY method).
        if ctx is not None and isinstance(e.obj, SelfRef):
            ms_map = ctx.get("modified_set_per_method", {})
            mod_fields = ms_map.get(e.method)
            if mod_fields:
                line = getattr(e, "line", 0) or 0
                cause = (line, f"invalidated by call to `{e.method}()`")
                for n in mod_fields:
                    if n in tracked_names:
                        state[n] = MAYBE
                        ctx.get("causes", {})[n] = cause
        return
    if isinstance(e, IndexExpr):
        if (
            isinstance(e.obj, FieldAccess)
            and isinstance(e.obj.obj, SelfRef)
            and e.obj.field in tracked_names
        ):
            _enforce_populated(e.obj, e.obj.field, state, src, ctx)
        elif isinstance(e.obj, VarRef) and e.obj.name in state:
            # Phase 7: `local[i]` — local must be POPULATED.
            _enforce_populated(e.obj, e.obj.name, state, src, ctx)
        else:
            _check_expr(e.obj, state, tracked_names, src, ctx)
        for ix in getattr(e, "indices", None) or []:
            _check_expr(ix, state, tracked_names, src, ctx)
        if getattr(e, "index", None) is not None:
            _check_expr(e.index, state, tracked_names, src, ctx)
        return
    if isinstance(e, BinaryExpr):
        _check_expr(e.left, state, tracked_names, src, ctx)
        _check_expr(e.right, state, tracked_names, src, ctx)
        return
    if isinstance(e, UnaryExpr):
        _check_expr(e.expr, state, tracked_names, src, ctx)
        return
    if isinstance(e, CreateExpr):
        for a in getattr(e, "args", None) or []:
            _check_expr(a, state, tracked_names, src, ctx)
        # gh #416: an INIT's REFERENCE parameters, same rule as a method's.
        _check_reference_args(e, state, src, ctx)
        return
    if isinstance(e, ArrayLit):
        for a in e.elements or []:
            _check_expr(a, state, tracked_names, src, ctx)
        return
    if type(e).__name__ == "LambdaExpr":
        return  # its body is its own scope
    # Every other expression — a conversion (`h.f INTO ByteBuffer`), a DUPLICATE, a
    # format — reads its operands like any other: walk each (Phase 9 of 11, step 4;
    # a conversion's operand was never checked).
    import dataclasses

    if dataclasses.is_dataclass(e) and not isinstance(e, type):
        for f in dataclasses.fields(e):
            v = getattr(e, f.name, None)
            for item in v if isinstance(v, list) else [v]:
                if (
                    dataclasses.is_dataclass(item)
                    and not isinstance(item, type)
                    and type(item).__name__.endswith(("Expr", "Ref", "Access", "Lit"))
                ):
                    _check_expr(item, state, tracked_names, src, ctx)


# ── Phase 3: flow-sensitive narrowing helpers ─────────────────────────


def _yields_emptyable(iterable) -> bool:
    """Does a FOR-IN over `iterable` bind an EMPTY-able element — a native array of
    a class or interface that is not always present? Not in a template instance,
    whose body is judged where it is written (gh #423)."""
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.analyze.element_receiver_diagnostics import emptyable_element, native_array

    resolved = proven_type(_program, iterable)
    if resolved is None or not native_array(resolved) or not resolved.args:
        return False
    return emptyable_element(resolved.args[0])


def _collect_narrowed(cond) -> set[str]:
    """Return the set of self-field names that should be narrowed to
    POPULATED when `cond` evaluates to TRUE. Recognises:
      - `.field IS VALID`
      - AND-chain — both sides compose (union of narrowings)
      - OR-chain (Phase 13) — only names narrowed by BOTH sides survive
        (intersection); if either side fails to narrow a name, we can't
        prove POPULATED in the TRUE branch.
    Negated forms (`IS NOT VALID`) feed _collect_negated_narrowed.
    """
    out: set[str] = set()
    if isinstance(cond, IsValidExpr) and not getattr(cond, "negated", False):
        t = cond.expr
        if isinstance(t, FieldAccess) and isinstance(t.obj, SelfRef):
            out.add(t.field)
        elif isinstance(t, VarRef):
            # Phase 7: local IS VALID narrows the local.
            out.add(t.name)
        return out
    if isinstance(cond, BinaryExpr) and getattr(cond, "op", "") in ("AND", "&&", "and"):
        out |= _collect_narrowed(cond.left)
        out |= _collect_narrowed(cond.right)
        return out
    if isinstance(cond, BinaryExpr) and getattr(cond, "op", "") in ("OR", "||", "or"):
        return _collect_narrowed(cond.left) & _collect_narrowed(cond.right)
    return out


def _collect_negated_narrowed(cond) -> set[str]:
    """Return the set of self-field names that should be narrowed to
    EMPTY when `cond` evaluates to TRUE — i.e., the `IS NOT VALID`
    forms in the cond. AND-chains compose (union). OR-chains
    intersect (Phase 13) — only names whose negation holds in BOTH
    sides survive. Phase 7: also recognises local-name narrowing."""
    out: set[str] = set()
    if isinstance(cond, IsValidExpr) and getattr(cond, "negated", False):
        t = cond.expr
        if isinstance(t, FieldAccess) and isinstance(t.obj, SelfRef):
            out.add(t.field)
        elif isinstance(t, VarRef):
            out.add(t.name)
        return out
    if isinstance(cond, BinaryExpr) and getattr(cond, "op", "") in ("AND", "&&", "and"):
        out |= _collect_negated_narrowed(cond.left)
        out |= _collect_negated_narrowed(cond.right)
        return out
    if isinstance(cond, BinaryExpr) and getattr(cond, "op", "") in ("OR", "||", "or"):
        return _collect_negated_narrowed(cond.left) & _collect_negated_narrowed(cond.right)
    return out


def _merge_into(target: dict, source_states: list, tracked_names: set[str]) -> None:
    """Phase 5: merge a list of branch-exit states into `target`. For
    each tracked name, join across all source states (using the same
    `_join` lattice as initial-state computation). The merged value
    replaces the current `target[name]`.

    The pre-merge contents of `target` are NOT included in the merge —
    the caller is expected to have included the pre-state as one of
    `source_states` when appropriate (e.g., no-ELSE IF where the
    falsy branch carries the pre-state forward)."""
    for name in tracked_names:
        merged = None
        for st in source_states:
            merged = _join(merged, st.get(name))
        if merged is not None:
            target[name] = merged


def _walk_ifstmt_with_merge(
    s, state, tracked_names, class_name, src, check_expr_fn, walk_block_fn, ctx=None
) -> None:
    """Phase 5: shared IF/ELIF/ELSE handler with proper branch-merge.

    Each path (THEN, every ELIF, ELSE-or-implicit) is walked with a
    snapshot. Paths that always exit (RETURN/THROW) are excluded from
    the post-IF merge. Phase 3 narrowing is applied per-branch:
      - THEN: cond's IS-VALID fields → POPULATED; IS-NOT-VALID → EMPTY
      - ELSE: inverse
      - implicit-ELSE (no explicit else): falsy narrowing of pre-state
        is the "fall-through" path

    `check_expr_fn` and `walk_block_fn` are the per-pass callbacks so
    this helper serves both the field-validity walker and the return-
    slot validity walker."""
    paths = []

    # Narrowing applies to every name the state tracks — fields AND class-typed
    # locals/params (gh #416, 2026-10-24). The guard was `f in tracked_names`,
    # and `tracked_names` is the FIELD set only: `_collect_narrowed` has
    # returned local names since Phase 7, and every one of them was thrown
    # away here. So `Widget a := EMPTY / IF a IS VALID THEN { a->size() }`
    # raised E2080 on the guarded call — the proof the diagnostic's own remedy
    # names was not accepted for a local. #416 made it load-bearing: the
    # REFERENCE read points take the same proof, so without this the rule
    # would have had no way to satisfy it for a variable. A name the state
    # does not hold is still ignored, as before.
    if s.if_clause is not None:
        check_expr_fn(s.if_clause.cond, state, tracked_names, src, ctx)
        then_state = dict(state)
        for f in _collect_narrowed(s.if_clause.cond):
            if f in tracked_names or f in state:
                then_state[f] = POPULATED
        for f in _collect_negated_narrowed(s.if_clause.cond):
            if f in tracked_names or f in state:
                then_state[f] = EMPTY
        walk_block_fn(s.if_clause.body or [], then_state, tracked_names, class_name, src, ctx)
        if not _block_always_exits(s.if_clause.body or []):
            paths.append(then_state)

    for ec in s.elif_clauses or []:
        check_expr_fn(ec.cond, state, tracked_names, src, ctx)
        ec_state = dict(state)
        for f in _collect_narrowed(ec.cond):
            if f in tracked_names or f in state:
                ec_state[f] = POPULATED
        for f in _collect_negated_narrowed(ec.cond):
            if f in tracked_names or f in state:
                ec_state[f] = EMPTY
        walk_block_fn(ec.body or [], ec_state, tracked_names, class_name, src, ctx)
        if not _block_always_exits(ec.body or []):
            paths.append(ec_state)

    has_explicit_else = bool(s.else_body)
    if has_explicit_else:
        else_state = dict(state)
        if s.if_clause is not None:
            for f in _collect_narrowed(s.if_clause.cond):
                if f in tracked_names or f in state:
                    else_state[f] = EMPTY
            for f in _collect_negated_narrowed(s.if_clause.cond):
                if f in tracked_names or f in state:
                    else_state[f] = POPULATED
        walk_block_fn(s.else_body, else_state, tracked_names, class_name, src, ctx)
        if not _block_always_exits(s.else_body):
            paths.append(else_state)
    else:
        # Implicit-else: the falsy-of-IF (and falsy-of-each-ELIF, but
        # conservative just uses falsy-of-IF) carries pre-state forward.
        implicit_else = dict(state)
        if s.if_clause is not None:
            for f in _collect_narrowed(s.if_clause.cond):
                if f in tracked_names or f in state:
                    implicit_else[f] = EMPTY
            for f in _collect_negated_narrowed(s.if_clause.cond):
                if f in tracked_names or f in state:
                    implicit_else[f] = POPULATED
        paths.append(implicit_else)

    if paths:
        # Phase 7: merge over pre-branch state keys (fields + existing
        # locals) — NEW locals introduced inside branches don't survive
        # the merge (scope ends with the branch body).
        merge_keys = set(state.keys()) | tracked_names
        _merge_into(state, paths, merge_keys)


def _walk_loop_with_merge(
    body, state, tracked_names, class_name, src, walk_block_fn, ctx=None
) -> None:
    """Phase 12: walk a loop body to fixed-point. Each iteration walks
    the body with a snapshot of the current outer state and merges
    the body-exit state back in. Repeat until the outer state stops
    changing or a per-method iteration cap is hit (currently 5 —
    real kernel loops converge in ≤2 iterations; the cap guards
    against pathological non-convergence).

    A loop may execute 0 times (pre-loop state survives) OR N times
    (body-exit may differ each iteration). The fixed-point captures
    "any state the loop could leave us in"."""
    MAX_ITER = 5
    for _ in range(MAX_ITER):
        merge_keys = set(state.keys()) | tracked_names
        before = {n: state.get(n) for n in merge_keys}
        body_state = dict(state)
        walk_block_fn(body, body_state, tracked_names, class_name, src, ctx)
        _merge_into(state, [dict(state), body_state], merge_keys)
        after = {n: state.get(n) for n in merge_keys}
        if after == before:
            return


def _block_always_exits(body: "list | None") -> bool:
    """Mirror of `Emitter._block_always_exits` (L-12.1): TRUE when the
    last statement of `body` is RETURN / MultiRETURN / THROW. The
    Phase 3 post-IF narrowing applies only when the truthy branch is
    guaranteed to exit (so the post-IF code runs only along the falsy
    path). MVP: last-statement check; deeper analysis (every-path)
    deferred."""
    if not body:
        return False
    last = body[-1]
    if isinstance(last, (PanicStmt, ReturnStmt, MultiReturnStmt)):
        return True
    # An IF whose every arm — THEN, each ELIF, and an explicit ELSE — always
    # exits also exits (gh #416 census, 2026-10-24). Without it the shape
    #
    #     IF .length == 1 THEN {
    #         IF popFirst() THEN { …; RETURN (value) } ELSE { …; RETURN (s) }
    #     }
    #
    # counted the outer THEN as falling through, so the MAYBE that the inner
    # condition's MODIFY call leaves on `.head` was merged into the code after
    # the IF, which only the `.length != 1` path reaches. That false E2080 was
    # latent while ctx was dropped at nested-block boundaries (the MODIFY
    # invalidation needs ctx); threading ctx exposed it at three
    # kernel/src/LinkedList.ev sites. No ELSE means the fall-through path
    # exists, so it does not exit.
    if isinstance(last, IfStmt) and last.if_clause is not None and last.else_body:
        return (
            _block_always_exits(last.if_clause.body or [])
            and all(_block_always_exits(ec.body or []) for ec in (last.elif_clauses or []))
            and _block_always_exits(last.else_body)
        )
    return False


# The program under analysis, for the proofs a POPULATED read vouches (Phase 9 of
# 11, step 4).
_program = None


def _vouch_present(node, claim: str) -> None:
    """The positive branch: the receiver is POPULATED on every path to this read.
    Never in the census-only mode, where a failing read does not stop the build."""
    if _program is None or _census_report_only():
        return
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(node).owes(claim):
        vouch(_program, node, getattr(owed, claim), "field_validity")


def _enforce_populated(
    field_expr, field_name: str, state: dict, src: str, ctx: dict | None = None, kind: str = "deref"
) -> bool:
    """Fire E2080 if `state[field_name]` is not POPULATED; True when it is. Phase 9:
    print cause-location context (where the field became non-POPULATED)
    to stderr before the canonical E2080 report so users see WHERE the
    state was lost, not just the read site.

    `kind` names the read point (gh #416): "deref" — the original reads (a
    method call, field chain or index through the value); "bind" — the
    source of a `=@`; "ref-arg" — an argument to a REFERENCE / MUTABLE
    REFERENCE parameter. All three are one rule — the value is used as if it
    were present — so they share E2080 (Brian's ruling, 2026-10-24); the kind
    only shapes the `detail` line and the census output."""
    cur = state.get(field_name)
    if cur == POPULATED:
        return True
    line = getattr(field_expr, "line", 0) or 0
    col = getattr(field_expr, "col", 0) or 0
    cause_str = ""
    if ctx is not None:
        cause = ctx.get("causes", {}).get(field_name)
        if cause is not None:
            cause_line, cause_kind = cause
            cause_str = f" — {cause_kind} at line {cause_line}"
    if _census_report_only():
        _census_line("E2080", src, line, col, f"{field_name} [{kind}]{cause_str}")
        return False
    import sys as _sys

    print(
        f"\n[E2080] '{field_name}' may be EMPTY at line {line}{cause_str}",
        file=_sys.stderr,
    )
    if ces._ces:
        # #15 spans: pass the offending node so `span_of` derives the full
        # range. Without `at=` the literal line/col render as a bare point —
        # a one-column caret, no end position, and nothing a fix-it can take an
        # extent from. `field_expr` is the FieldAccess / VarRef being read, so
        # the caret lands on the receiver that may be EMPTY.
        detail = None
        if kind == "bind":
            detail = (
                f"`{field_name}` may be EMPTY here, and `=@` would bind a "
                f"REFERENCE to it — a REFERENCE can never be EMPTY"
            )
        elif kind == "ref-arg":
            detail = (
                f"`{field_name}` may be EMPTY here, and it is passed to a "
                f"REFERENCE parameter — a REFERENCE can never be EMPTY"
            )
        if detail is None:
            ces._ces.report_fatal(2080, src, line, col, at=field_expr)
        else:
            ces._ces.report_fatal(2080, src, line, col, at=field_expr, detail=detail)
    raise ValueError(
        f"line {line}: '{field_name}' may be EMPTY"
        f"{cause_str}. Use `IS VALID` to qualify it. See E2080."
    )


# ── gh #416: a REFERENCE can never be EMPTY ───────────────────────────
#
# Rule (Brian, 2026-10-13; Constitution I.I.iv (b)): a `REFERENCE` /
# `MUTABLE REFERENCE` is never EMPTY. A reference lowers to a bare typed
# pointer with no presence test, and E6041 already calls `IF r IS NOT VALID`
# on a REFERENCE pointless — so the place a reference is taken from must be
# PROVEN populated at the point the reference comes into being. There are two
# such points, and this pass now treats both as reads:
#
#   (1) the source of a `=@` bind  — `REFERENCE Widget w =@ a`
#   (2) an argument bound to a REFERENCE / MUTABLE REFERENCE parameter
#                                   — `look(a)` where `look(REFERENCE Widget w)`
#
# Two codes, by what the source IS (rulings 2026-10-24):
#
#   - a tracked VARIABLE / field that may be EMPTY on some path → E2080, the
#     same code a dereference of it raises. The proof that clears it is the
#     proof that clears a dereference: `IF a IS VALID THEN { … }`, an early
#     exit on `IS NOT VALID`, or `a ?? fallback` (which is not a bare
#     variable, so it is not a tracked read at all).
#   - the literal `EMPTY` → E2169. No flow analysis is involved; the program
#     states the violation outright. Before this check, a literal EMPTY passed
#     to a REFERENCE parameter reached the verifier, which could not lower the
#     VALUE-shaped null into a BORROW slot and stopped with the internal
#     E9039 emit:unlowerable-construct — a crash report for a user mistake.
#
# A `.field` source needs nothing new: `_check_expr` already enforces every
# read of a tracked self-field, and the ROOT of a `local.f` / `local[i]`
# source. What it never enforced is a BARE tracked local, because a bare `x`
# is not a dereference; under `=@` or in a REFERENCE argument slot it is.


def _census_report_only() -> bool:
    """CENSUS INSTRUMENT (gh #416, labelled — not a feature switch): with
    `EV_NULLREF_REPORT_ONLY=1` in the environment, every E2080 / E2169 this
    pass would raise is printed as one `NULLREF_WOULD_FIRE` line instead, and
    compilation continues — so one run over the kernel, the workspace modules,
    the smokes and the benchmarks lists every site the rule would stop, rather
    than the first. The same mode prints `NULLREF_OWNING_WOULD_FIRE` for the
    measured-not-enforced owning-parameter case (`_check_reference_args`).
    Never set in a real build; remove once #416's enforcement has settled."""
    import os as _os

    return _os.environ.get("EV_NULLREF_REPORT_ONLY") == "1"


def _census_line(
    code: str, src: str, line: int, col: int, what: str, tag: str = "NULLREF_WOULD_FIRE"
) -> None:
    print(f"{tag} {code} {src}:{line}:{col} {what}")


def _tracked_place_name(expr, state: dict, ctx: dict | None) -> str | None:
    """The state key `expr` names when it is a BARE tracked local / param —
    else None. The type guard matters: the state dict keys fields and locals
    by bare name in one namespace, so a non-class local that happens to share
    a tracked field's name (`int32 next` beside a `Node next` field) would
    otherwise be judged by the field's state. When the expression's resolved
    type is known and is a REFERENCE (already proven non-EMPTY) or not a
    tracked class, it is not a tracked place."""
    if not isinstance(expr, VarRef) or expr.name not in state:
        return None
    if ctx is not None and ctx.get("expr_resolved_types") is not None:
        # The expression's resolved type (Phase 8 of 11, step 9).
        resolved = ctx["expr_resolved_types"].get(expr.nid)
        if resolved is not None and (
            is_reference(resolved)
            or is_mutable_reference(resolved)
            or not _is_tracked_resolved_class(resolved, ctx.get("class_names", set()))
        ):
            return None
    return expr.name


def _report_empty_to_reference(node, src: str, what: str) -> None:
    """E2169 — the literal `EMPTY` given where a REFERENCE comes into being."""
    line = getattr(node, "line", 0) or 0
    col = getattr(node, "col", 0) or 0
    if _census_report_only():
        _census_line("E2169", src, line, col, f"EMPTY [{what}]")
        return
    detail = (
        f"the literal EMPTY is {what} — a REFERENCE can never be EMPTY; "
        f"pass or bind a value that is present"
    )
    if ces._ces:
        ces._ces.report_fatal(2169, src, line, col, at=node, detail=detail)
    raise ValueError(f"line {line}: EMPTY {what}; a REFERENCE can never be EMPTY. See E2169.")


def _check_reference_source(expr, state: dict, src: str, ctx: dict | None, kind: str) -> None:
    """Read point (1): the source of a `=@`. Literal EMPTY → E2169; a bare
    tracked local that is not POPULATED → E2080. Every other source shape was
    already checked by `_check_expr` (self-field reads, `local.f` / `local[i]`
    roots) or carries no EMPTY state (a call result, a REFERENCE)."""
    if isinstance(expr, NoneLit):
        _report_empty_to_reference(expr, src, "bound with `=@`")
        return
    name = _tracked_place_name(expr, state, ctx)
    if name is not None:
        _enforce_populated(expr, name, state, src, ctx, kind=kind)


def _param_is_reference(p) -> bool:
    t = getattr(p, "type", None)
    return bool(
        getattr(p, "is_reference", False)
        or getattr(p, "is_mutable_reference", False)
        or getattr(t, "is_reference", False)
        or getattr(t, "is_mutable_reference", False)
    )


_PLACES = frozenset({"VarRef", "FieldAccess", "IndexExpr", "MultiIndexExpr", "SelfRef"})


def _admit_reference_argument(arg) -> None:
    """The positive branch (Phase 9 of 11, step 4), recorded for the argument-mode
    proof: this argument is fit for the REFERENCE parameter it lands in. Never in
    the census-only mode, where a failing read does not stop the build."""
    if _program is None or _census_report_only() or getattr(arg, "nid", None) is None:
        return
    if _program.reference_arguments_admitted is None:
        _program.reference_arguments_admitted = set()
    _program.reference_arguments_admitted.add(arg.nid)


def _check_reference_args(call, state: dict, src: str, ctx: dict | None) -> None:
    """Read point (2): every argument a call binds to a REFERENCE / MUTABLE
    REFERENCE parameter. The callee is resolved by arg_ownership's
    `_callee_params` — the same resolution the borrow-into-move check uses —
    so the two passes can never disagree about which parameter an argument
    lands on. An unresolved callee (FOREIGN, a built-in receiver, a receiver
    whose type is unknown) is skipped, as it is there.

    Census-only (never enforced): an argument that may be EMPTY bound to a
    plain OWNING class parameter. The method-entry seeding in
    `diagnose_field_validity` assumes every class-typed parameter arrives
    POPULATED, but no call site has ever checked that; the census measures how
    far the assumption is from the code."""
    if ctx is None or ctx.get("tables") is None:
        return
    from compiler.analyze.arg_ownership_diagnostics import _callee_params

    params, args, _cls, _m = _callee_params(
        call, ctx.get("class_name"), ctx["tables"], ctx.get("expr_resolved_types")
    )
    if not params or not args:
        return
    variadic = bool(getattr(params[-1], "variadic", False))
    for i, arg in enumerate(args):
        if i < len(params):
            p = params[i]
        elif variadic:
            p = params[-1]
        else:
            break
        if _param_is_reference(p):
            if isinstance(arg, NoneLit):
                _report_empty_to_reference(
                    arg, src, f"passed to REFERENCE parameter `{getattr(p, 'name', '?')}`"
                )
                continue
            name = _tracked_place_name(arg, state, ctx)
            if name is not None:
                if _enforce_populated(arg, name, state, src, ctx, kind="ref-arg"):
                    _admit_reference_argument(arg)
            elif type(arg).__name__ not in _PLACES:
                _admit_reference_argument(arg)  # a temporary: a value, never EMPTY-tracked
        elif _census_report_only():
            # MEASURED, NOT ENFORCED (gh #416 census): a possibly-EMPTY value
            # handed to a plain owning class parameter.
            pt = getattr(p, "type", None)
            if not _is_tracked_class_type(pt, ctx.get("class_names", set())):
                continue
            line = getattr(arg, "line", 0) or 0
            col = getattr(arg, "col", 0) or 0
            if isinstance(arg, NoneLit):
                _census_line(
                    "-",
                    src,
                    line,
                    col,
                    f"EMPTY -> owning `{getattr(p, 'name', '?')}`",
                    tag="NULLREF_OWNING_WOULD_FIRE",
                )
                continue
            name = _tracked_place_name(arg, state, ctx)
            if name is not None and state.get(name) != POPULATED:
                _census_line(
                    "-",
                    src,
                    line,
                    col,
                    f"{name}({state.get(name)}) -> owning `{getattr(p, 'name', '?')}`",
                    tag="NULLREF_OWNING_WOULD_FIRE",
                )


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled MODIFY write-set walk used before the node
# index (Phase 7 step 5). Replaced by `_collect_writes_and_calls`; remove after a clean
# full-suite run.
# def _collect_direct_writes_and_calls(stmts, writes: set[str],
#                                        calls: set[str],
#                                        tracked_names: set[str]) -> None:
#     """Walk `stmts`, recording every direct SELF-field write into
#     `writes` and every SELF-MODIFY-call's method name into `calls`.
#     Recurses through nested block-bearing statements."""
#     for s in stmts:
#         _collect_direct_writes_and_calls_stmt(s, writes, calls, tracked_names)
#
#
# def _collect_direct_writes_and_calls_stmt(s, writes: set[str],
#                                             calls: set[str],
#                                             tracked_names: set[str]) -> None:
#     """Record direct writes to tracked fields and the set of SELF-method
#     calls reachable from `s`. Recurses into nested blocks."""
#     # Direct field writes: SelfAssignStmt without chain writes the
#     # outer field; chain-LHS still "touches" the outer field but
#     # doesn't replace it — conservative: count chain writes too.
#     if isinstance(s, SelfAssignStmt):
#         if s.field in tracked_names:
#             writes.add(s.field)
#     # AssignStmt with `:= .field` RHS moves out → field becomes EMPTY,
#     # which counts as a mutation for invalidation purposes.
#     if isinstance(s, AssignStmt):
#         if (s.op == ":=" and isinstance(s.expr, FieldAccess)
#                 and isinstance(s.expr.obj, SelfRef)
#                 and s.expr.field in tracked_names):
#             writes.add(s.expr.field)
#     if isinstance(s, VarDecl):
#         if (getattr(s, "op", "=") == ":=" and isinstance(s.init, FieldAccess)
#                 and isinstance(s.init.obj, SelfRef)
#                 and s.init.field in tracked_names):
#             writes.add(s.init.field)
#     # MethodCallExpr on SELF — record the method name; transitive
#     # closure will resolve whether it's MODIFY and what it touches.
#     _collect_call_walk_expr(getattr(s, "expr", None), calls)
#     _collect_call_walk_expr(getattr(s, "cond", None), calls)
#     for attr in ("args", "exprs"):
#         v = getattr(s, attr, None)
#         if isinstance(v, list):
#             for e in v:
#                 _collect_call_walk_expr(e, calls)
#     # Recurse into nested blocks.
#     for attr in ("body", "then_body", "else_body", "stmts", "block",
#                  "try_body", "finally_body"):
#         v = getattr(s, attr, None)
#         if isinstance(v, list):
#             _collect_direct_writes_and_calls(v, writes, calls, tracked_names)
#     if isinstance(s, IfStmt):
#         if s.if_clause is not None:
#             _collect_direct_writes_and_calls(s.if_clause.body or [],
#                                                 writes, calls, tracked_names)
#         for ec in (s.elif_clauses or []):
#             _collect_direct_writes_and_calls(ec.body or [],
#                                                 writes, calls, tracked_names)
#         if s.else_body:
#             _collect_direct_writes_and_calls(s.else_body, writes, calls,
#                                                 tracked_names)
#     if isinstance(s, MatchStmt):
#         for arm in (getattr(s, "when_clauses", None) or []):
#             body = getattr(arm, "body", None)
#             if isinstance(body, list):
#                 _collect_direct_writes_and_calls(body, writes, calls,
#                                                     tracked_names)
#
# def _collect_call_walk_expr(e, calls: set[str]) -> None:
#     """Walk an expression collecting every SELF-rooted method-call
#     method name into `calls`. Recurses through composite expressions."""
#     if e is None:
#         return
#     if isinstance(e, MethodCallExpr):
#         if isinstance(e.obj, SelfRef):
#             calls.add(e.method)
#         _collect_call_walk_expr(e.obj, calls)
#         for a in (e.args or []):
#             _collect_call_walk_expr(a, calls)
#         return
#     if isinstance(e, BinaryExpr):
#         _collect_call_walk_expr(e.left, calls)
#         _collect_call_walk_expr(e.right, calls)
#         return
#     if isinstance(e, UnaryExpr):
#         _collect_call_walk_expr(e.expr, calls)
#         return
#     if isinstance(e, FieldAccess):
#         _collect_call_walk_expr(e.obj, calls)
#         return
#     if isinstance(e, IndexExpr):
#         _collect_call_walk_expr(e.obj, calls)
#         if getattr(e, "index", None) is not None:
#             _collect_call_walk_expr(e.index, calls)
#         for ix in (getattr(e, "indices", None) or []):
#             _collect_call_walk_expr(ix, calls)
#         return
#     if isinstance(e, CreateExpr):
#         for a in (getattr(e, "args", None) or []):
#             _collect_call_walk_expr(a, calls)
#         return
#     if isinstance(e, ArrayLit):
#         for a in (e.elements or []):
#             _collect_call_walk_expr(a, calls)
#         return


# ── DEAD-CANDIDATE 2026-10-07 — E2080's MATCH-arm head before Phase 7 step 5 (D22): it read
# `s.arms`, `arm.kind` and `arm.type`, which no node has, so this never ran. Replaced by the
# `when_clauses` / `type_name` read; remove after a clean full-suite run.
# for arm in (getattr(s, "arms", None) or []):
#     arm_state = dict(state)
#     if scrutinee_field is not None:
#         arm_kind = (getattr(arm, "kind", None)
#                     or getattr(arm, "match_kind", None) or "")
#         arm_type = (getattr(arm, "type", None)
#                     or getattr(arm, "type_name", None))
#         if arm_kind == "empty" or arm_kind == "EMPTY":
#             arm_state[scrutinee_field] = EMPTY
#         elif arm_type is not None:
#             arm_state[scrutinee_field] = POPULATED
#     cond = getattr(arm, "cond", None)
#     if cond is not None:
#         _check_expr(cond, arm_state, tracked_names, src, ctx)
