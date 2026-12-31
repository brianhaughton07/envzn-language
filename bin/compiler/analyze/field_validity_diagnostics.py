# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/field_validity_diagnostics.py — null-safety dataflow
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
#   walker tracks per-method "last invalidation cause" to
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
#       handle_type_names(program, dep_programs)
#                                            — the class names that can be EMPTY
#       diagnose_return_slot_validity(program, dep_programs)
#                                            — producer side (E2081/E2082)
#       diagnose_field_validity(program, dep_programs)
#                                            — read side (E2080)
#
#   ─ Producer-side helpers
#       _check_method_returns(m, class_names, class_name)
#       _body_has_foreign(stmts)             — FOREIGN-block carve-out
#       _walk_returns_block(stmts, …)        — return-walker dispatch
#       _walk_returns_stmt(s, …)             — per-statement transitions
#       _check_return_expr(expr, …)          — RETURN-site enforcement
#
#   ─ Read-side tracked-field selection
#       _is_tracked_class_type(t, class_names)
#       _tracked_fields(c, class_names)
#       _compute_initial_state(c, tracked, class_names)
#                                            — per-INIT initial state union
#
#   ─ Modified-set tracking — precise SELF-MODIFY invalidation
#       _compute_modified_sets(c, tracked_names, rows_by_owner)
#       _collect_writes_and_calls(...)
#       _is_array_shaped(t)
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
#   ─ Flow-sensitive helpers (narrowing)
#       _collect_narrowed(cond)              — IS-VALID branch narrowings
#       _collect_negated_narrowed(cond)      — `!` / IS NOT VALID narrowings
#       _merge_into(target, source_states, tracked_names)
#                                            — branch-merge join into target
#       _walk_ifstmt_with_merge(s, state, …) — IF/ELIF/ELSE join driver
#       _walk_loop_with_merge(body, state, …) — loop-body merge driver
#       _block_always_exits(body)            — RETURN/PANIC/UNREACHABLE! exit detection
#       _initial_state_for_expr(expr, state, op)
#                                            — RHS-form initial state choice
#       _yields_emptyable(iterable), _is_tracked_resolved_class(resolved, …)
#
#   ─ a REFERENCE can never be EMPTY
#       _census_report_only, _census_line, _tracked_place_name,
#       _report_empty_to_reference, _check_reference_source, _param_is_reference,
#       _admit_reference_argument, _check_reference_args
#
#   ─ Positive verdicts
#       _vouch_slots_returned, _vouch_present
# ─────────────────────────────────────────────────────────────────────────────
"""Class-field validity dataflow diagnostic (E2080).

The read side of the null-safety analyzer.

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

E2079 guarantees every INIT body assigns every tracked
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
    skipped. Producer-side E2081 ensures SUCCESS
    branches populate the slot.
  - REFERENCE-typed expressions: existing E2073/E2074/E2077 cover
    those.
  - Pure read-only inspection within `IS VALID` itself: `IF .field IS
    VALID THEN` — the IS VALID predicate is allowed regardless of
    state; that's the whole point of the check.

──────────────────────────────────────────────────────────────────────
Scope
──────────────────────────────────────────────────────────────────────

An intra-block linear scan; control-bearing statements (IF / WHILE /
MATCH / TRY) walk their bodies with a snapshot — internal state
changes do not propagate to siblings or to the post-block join —
plus flow-sensitive narrowing (IF-IS-VALID, early-return, MATCH
per-arm).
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
    UnreachableStmt,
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
    """Does:    names the types whose value is a handle that may be EMPTY (I.D.iv): every
             class that is not a VALUE CLASS, and every interface.
    When:    diagnose_return_slot_validity and diagnose_field_validity; init_field_diagnostics.
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by name,
             or None.
    Returns: the set of names, the module's own and its dependencies'.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An interface counts because a lens is a class handle seen through an interface, and as
    nullable as one. A VALUE CLASS is value-typed and never EMPTY, so it carries no
    validity state (the sibling of the E2079 init exemption).
    """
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
    """Does:    enforces producer-side null safety on named return slots: E2081 for a
             pipe-XOR producer's SUCCESS path, E2082 for a single-return producer.
    When:    the analyzer pipeline's `return_slot_validity` pass (pipeline_definition);
             tests/test_returns_family_reach.py, tests/test_e2081_multi_assign.py.
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by name,
             or None. index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_slots_returned.
    Fails:   a method whose slot cannot be EMPTY, or whose body holds a FOREIGN block, is not
             walked.
    Errors:  none of its own; the first E2081 / E2082 propagates from _check_return_expr,
             fatal, so the build fails.

    E2081: a method declared `RETURNS (T value | STATUS s)` whose value slot is class-typed
    or REFERENCE-typed must populate it (`value := …` or `value =@ …`) on every SUCCESS
    path. E2082: a method declared `RETURNS T` (T class-typed) with a NAMED slot must reach
    `RETURN(result)` with the slot POPULATED. Anonymous returns of rvalue expressions
    (`RETURN(CREATE Foo())`, `RETURN(other->call())`) are assumed populated. Every body with a
    return slot is checked, METHODs and CONVERSIONS operators alike.
    """
    # VALUE CLASS fields/locals are value-typed and never EMPTY (like primitives /
    # STRUCT / enum), so they carry no validity state — exclude them from the tracked
    # set so E2080 does not false-fire on a value-class field read (sibling of the
    # E2079 init exemption).
    class_names = handle_type_names(program, dep_programs)
    # Every body with a return slot: METHODs and CONVERSIONS operators. INIT and
    # CLEANUP return nothing.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for owner, c, _body in executable_bodies(index):
        if type(owner).__name__ in ("MethodDecl", "ConversionOp"):
            judged = _check_method_returns(
                owner, class_names, c.name, getattr(c, "source_file", "") or ""
            )
            if judged and type(owner).__name__ == "MethodDecl":
                _vouch_slots_returned(program, owner)


def _vouch_slots_returned(program, m) -> None:
    """Does:    vouches RETURNS_ON_EVERY_PATH for a method with pipe or extra slots.
    When:    diagnose_return_slot_validity, after a METHOD was judged.
    Expects: program: the analyzed Program. m: the MethodDecl.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing for a slotless method (the definite-return rule's to vouch), a body
             that does not return on every path, no ledger, or a method that does not owe it.
    Errors:  never.

    Every path returns (E1119, `definite_return`, which runs first) and the named slot is
    populated on every success path (E2081 / E2082, just walked; a refusal is fatal).
    """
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
    """Does:    walks one method's body tracking its named return slot, and enforces the slot
             POPULATED at every RETURN that returns it.
    When:    diagnose_return_slot_validity, for each METHOD and CONVERSIONS operator.
    Expects: m: the method. class_names: handle_type_names' set. class_name: the class's
             name. class_file: the class's file, the fallback.
    Returns: True when the method was judged: walked, or its slot is anonymous or cannot be
             EMPTY. False for a body with a FOREIGN block, which no rule can see into.
    Mutates: nothing.
    Fails:   returns False, judging nothing, for a FOREIGN body; devs writing one handle slot
             initialization themselves.
    Errors:  none of its own; E2081 (pipe) or E2082 propagates from _check_return_expr.

    The slot is trackable when class-typed or REFERENCE-typed; a primitive slot auto-zeros
    and has no EMPTY state. The dataflow merges IF/ELIF/ELSE branches and loop bodies,
    so a RETURN sees the joined state of every path that reaches it.
    """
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
    # The dataflow infrastructure below uses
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
    """Does:    tests whether a statement list, or a nested block, holds a FOREIGN block.
    When:    _check_method_returns; itself, recursively.
    Expects: stmts: a statement list.
    Returns: True when any ForeignBlockStmt is found in a `body`, `else_body` or
             `finally_body`, an IF arm, or a MATCH arm.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for s in stmts:
        if isinstance(s, ForeignBlockStmt):
            return True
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
    """Does:    walks each statement of a block for the return-slot check.
    When:    _check_method_returns; _walk_returns_stmt, for nested blocks; its `_wb` wrapper.
    Expects: stmts: a statement list. state: name -> lattice value. tracked: the slot names.
             return_name, status_name: the slots. diag_code: 2081 or 2082. class_name: the
             class's name. src: the file to report in.
    Returns: nothing.
    Mutates: state, through _walk_returns_stmt.
    Fails:   never.
    Errors:  none of its own; E2081 / E2082 propagate.
    """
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
    """Does:    applies one statement's effect on the return slot and checks every RETURN.
    When:    _walk_returns_block.
    Expects: s: a statement. state, tracked, return_name, status_name, diag_code,
             class_name, src: as for _walk_returns_block.
    Returns: nothing.
    Mutates: state: an assignment or declaration of a tracked slot sets it EMPTY (`= EMPTY`)
             or POPULATED; a multi-assign fills every slot it names (the
             `removedKey, removedValue := slot->takeOut()` shape); branches merge.
    Fails:   never.
    Errors:  none of its own; E2081 / E2082 propagate from _check_return_expr.

    IF / ELIF / ELSE and loops merge through the shared helpers; a MATCH merges its arms that
    fall through. VALUE MATCH and WHEN IMPLEMENTS choose one arm, and with no DEFAULT / ELSE
    the state before them is an outcome too. A TRY body, each RECOVER arm, the FINALLY and a
    PARALLEL task each start from the state before, and none of their writes is assumed
    afterwards. Any other block (a bare block, SYNCHRONIZED, UNSAFE, CONCURRENT) runs once, in
    place. RECOVER arms, FINALLY, VALUE MATCH and WHEN IMPLEMENTS arms are all entered.
    """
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
    # unpopulated at the RETURN, and E2081 fired on correct code (as in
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

    # IF/ELIF/ELSE with proper branch-merge via the shared
    # helper. The helper expects walk_block_fn(body, state, tracked,
    # class_name, src) — wrap our 4-arg variant in a closure that
    # threads the return_name/status_name/diag_code through.
    def _wb(body, st, tracked_set, cn, sf, ctx=None):
        """Does:    adapts _walk_returns_block to the block-walker shape the merge helpers call.
        When:    _walk_ifstmt_with_merge and _walk_loop_with_merge, for each branch or body.
        Expects: body: a statement list. st: the branch's state. tracked_set: the tracked names.
                 cn: the class name. sf: the file. ctx: ignored.
        Returns: nothing.
        Mutates: st, through _walk_returns_block.
        Fails:   never.
        Errors:  none of its own; E2081 / E2082 propagate.
        """
        _walk_returns_block(body, st, tracked_set, return_name, status_name, diag_code, cn, sf)

    def _ce(e, st, tracked_set, sf, ctx=None):
        # No expression-level narrowing or read enforcement on return
        # slots — RETURN sites are checked separately. Pass-through.
        """Does:    nothing: the expression-checker slot of the merge helpers, left empty because
                 RETURN sites are checked separately.
        When:    _walk_ifstmt_with_merge, for each condition.
        Expects: e, st, tracked_set, sf, ctx: ignored.
        Returns: nothing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
    # The kinds the named-field tail below cannot reach: it walks the FIRST
    # block field it finds and stops, so a TRY's RECOVER arms and FINALLY, and
    # VALUE MATCH and WHEN IMPLEMENTS arms (no `body` field), are handled here —
    # a RETURN of an EMPTY slot in any of them is checked. The rules are the
    # E2080 walk's.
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


def _check_return_expr(
    expr, state: dict, return_name: str, status_name: str, diag_code: int, src: str
) -> None:
    """Does:    reports the slot diagnostic when a RETURN returns the named slot while it is not
             POPULATED.
    When:    _walk_returns_stmt, for each RETURN and each MULTI-RETURN expression.
    Expects: expr: the returned expression. state: the live state. return_name, status_name:
             the slots. diag_code: 2081 or 2082. src: the file to report in.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for the status slot (a FAILURE return reads no value slot) and for
             any other expression, which V1 assumes populated.
    Errors:  E2081 or E2082, fatal, so the build fails; with no CES engine, a ValueError
             naming the code.
    """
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
    """Does:    reports E2080 on every read of a class-typed field or local that is not
             provably POPULATED at the read site, and on a possibly-EMPTY place a
             REFERENCE is taken from; E2169 for a literal EMPTY given to a REFERENCE.
    When:    the analyzer pipeline's `field_validity` pass (pipeline_definition);
             tests/test_reference_never_empty.py.
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by name,
             or None. index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the module's `_program`; the program's expression types, through
             ensure_expression_types_resolved; the verdict ledger and
             `program.reference_arguments_admitted`, on the positive branches.
    Fails:   a read whose state is POPULATED is silent.
    Errors:  none of its own; the first E2080 or E2169 propagates, fatal, so the build fails.
             Under EV_NULLREF_REPORT_ONLY=1 each is printed instead and the build continues.

    Every method, CONVERSIONS operator, INIT and CLEANUP of every class is walked.
    A method starts from the INITs' joined end state, with its class-typed parameters
    POPULATED; an INIT starts with every field EMPTY. `class_names` includes dependency classes, so
    a field typed by a dependency's class is tracked. There is NO early-out for a class with no
    tracked field: its bodies still declare class-typed locals, and skipping them let `Gadget g`
    then `g->get()` compile clean and SIGSEGV.
    """
    global _program
    _program = program
    # VALUE CLASS fields/locals are value-typed and never EMPTY (like primitives /
    # STRUCT / enum), so they carry no validity state — exclude them from the tracked
    # set so E2080 does not false-fire on a value-class field read (sibling of the
    # E2079 init exemption).
    class_names = handle_type_names(program, dep_programs)
    # The statements and calls a MODIFY method's write set is built from, per
    # body, off the shared node index.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    rows_by_owner = group_by_node(
        owned(index, ("SelfAssignStmt", "AssignStmt", "VarDecl", "MethodCallExpr")),
        key=lambda row: row[1],
    )
    # Each expression's resolved type.
    resolved_types = ensure_expression_types_resolved(program, index)
    for c in program.classes:
        tracked = _tracked_fields(c, class_names)
        # NO early-out on an empty `tracked`. A class that declares no
        # class-typed FIELD still has method bodies, and those bodies still
        # declare class-typed LOCALS — which this walk tracks (VarDecl seeding
        # below, `local->method()` enforcement in `_check_expr`). Skipping the
        # class here would skip its locals with it, so
        #
        #     Gadget g          // or `Gadget g = EMPTY`
        #     int32 n = g->get()
        #
        # would compile clean and SIGSEGV — a null deref reaching signal 11 with no
        # source location, against the I.A memory-safety floor and I.D(d)'s
        # promise that the analyzer "will not finish a compilation" in which a
        # class-typed value is dereferenced without proof it is not EMPTY.
        #
        # An empty `tracked` is safe downstream: `_compute_initial_state`
        # returns `{}` and `_compute_modified_sets` maps every method to an
        # empty set, so no FIELD check fires — only the local ones. The sibling
        # producer pass (E2081/E2082) has always walked every class unguarded.
        tracked_names = {f.name for f in tracked}
        initial_state = _compute_initial_state(c, tracked, class_names)
        src = getattr(c, "source_file", "") or getattr(program, "source_file", "")
        # Per-class precise modified-set. For each MODIFY
        # method, compute which tracked fields its body may write
        # (direct `.field = X` / `.field := X` / `.field =@ X` plus
        # transitively via SELF-MODIFY-calls). SELF-MODIFY calls at
        # the call site invalidate ONLY the called method's modified
        # set, not all fields — replaces the original conservative
        # "invalidate everything" rule with precise tracking.
        modified_set_per_method = _compute_modified_sets(c, tracked_names, rows_by_owner)
        # Per-method "last invalidation cause" map. Records the
        # (line, kind) of the most-recent state transition that left a
        # field non-POPULATED. Surfaced in E2080 messages.
        # `class_names` + tracked_locals exposed via ctx so the
        # walker can recognize class-typed local declarations and add
        # them to the dataflow alongside fields.
        ctx = {
            "modified_set_per_method": modified_set_per_method,
            "tracked_names": tracked_names,
            "class_names": class_names,
            "causes": {},
            # "A REFERENCE can never be EMPTY". The REFERENCE-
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
        # A conversion operator's body is a body too: a CONVERSIONS
        # block's operators and a class's own.
        for m in [*c.methods, *(getattr(c, "operators", None) or [])]:
            method_entry = dict(initial_state)
            # Seed class-typed method params as POPULATED at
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
        # read after it is proven.
        #
        # A REFERENCE field rides the same walk (gh #727, I.D.iv(f)): it starts
        # UNBOUND, `.f =@ x` binds it, and the IF / MATCH / loop joins keep it
        # bound only where every path bound it. It is never EMPTY, so it may not
        # be read, SELF may not be observed, and INIT may not return until it is
        # bound (E1121). Its state lives under `_ref_key(name)`, a key no field,
        # local or IS VALID narrowing can spell.
        ref_fields = _init_reference_fields(c)
        for init in [c.init, *(getattr(c, "extra_inits", None) or [])]:
            if init is None:
                continue
            init_entry = {name: EMPTY for name in tracked_names}
            for p in getattr(init, "params", None) or []:
                if _is_tracked_class_type(p.type, class_names):
                    init_entry[p.name] = POPULATED
            init_ctx = ctx
            if ref_fields:
                for name in ref_fields:
                    init_entry[_ref_key(name)] = EMPTY
                init_ctx = {**ctx, "init_ref_fields": ref_fields, "init_decl": init}
            _walk_block(init.body or [], init_entry, tracked_names, c.name, src, init_ctx)
            # Falling off the end of INIT is a return point. A body whose last
            # statement always exits (RETURN, PANIC, an IF exiting on every arm)
            # was checked at each of those exits instead.
            if ref_fields and not _block_always_exits(init.body or []):
                _require_references_bound(init_entry, src, init_ctx, None)
        cleanup = getattr(c, "cleanup", None)
        if cleanup is not None:
            body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
            _walk_block(body or [], dict(initial_state), tracked_names, c.name, src, ctx)


# ── Tracked-field selection ───────────────────────────────────────────


def _is_tracked_resolved_class(resolved, class_names: set[str]) -> bool:
    """Does:    applies _is_tracked_class_type's test to a resolved type.
    When:    _tracked_place_name.
    Expects: resolved: a ResolvedType. class_names: handle_type_names' set.
    Returns: True for a handle class or interface that is not a reference, an array or an
             always-present type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if is_reference(resolved) or is_mutable_reference(resolved) or is_array_like(resolved):
        return False
    name = head_name(resolved)
    if name is None or name in primitives.always_present_type_names():
        return False
    return name in class_names


def _is_tracked_class_type(t, class_names: set[str]) -> bool:
    """Does:    tests whether a written type is one the null-safety walk tracks.
    When:    diagnose_field_validity, seeding class-typed parameters; _walk_stmt, for
             locals; _check_reference_args, in the census.
    Expects: t: a TypeRef, or None. class_names: handle_type_names' set.
    Returns: True for a handle class or interface; False for None, a REFERENCE or MUTABLE
             REFERENCE, any array, an always-present type (String, ByteBuffer, …), or a name
             not in class_names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return False
    if getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False):
        return False
    if _is_array_shaped(t):
        return False
    if t.name in primitives.always_present_type_names():
        return False
    return t.name in class_names


def _initial_state_for_expr(expr, state: dict, op: str) -> str:
    """Does:    picks the state a freshly declared or assigned class local takes from its
             source expression.
    When:    _walk_stmt, for a VarDecl of a tracked type and an assignment to a tracked local.
    Expects: expr: the source expression, or None. state: the live state. op: the operator.
    Returns: EMPTY for None or a literal EMPTY; the source's state for a tracked VarRef or
             SELF field; POPULATED for anything else (a CREATE or call result is assumed a
             valid handle).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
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
    """Does:    computes, for each MODIFY method of a class, the tracked fields its body may
             write, directly or through the SELF calls it makes, to a fixed point.
    When:    diagnose_field_validity, once per class.
    Expects: c: the ClassDecl. tracked_names: its tracked fields. rows_by_owner: the node
             index rows grouped by body owner.
    Returns: method name -> set of field names; a non-MODIFY method is absent, so a call to it
             invalidates nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The writes come off the node index, so RECOVER arms, MATCH `NONE` / VALUE MATCH bodies,
    WHEN IMPLEMENTS, every block statement and the calls in a local's initialiser are all
    seen: a field a MODIFY method may EMPTY there does not stay POPULATED at the caller.
    """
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
        # stayed POPULATED at the caller.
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
    """Does:    records a body's direct writes to tracked fields and its SELF method calls.
    When:    _compute_modified_sets, per MODIFY method.
    Expects: rows: the body's node-index rows. writes, calls: the sets to fill.
             tracked_names: the tracked fields.
    Returns: nothing.
    Mutates: writes, with each `.f = …` and each move out of a field (`x := .f`); calls, with
             each method called on SELF.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    tests whether a TypeRef is any array spelling: the dynamic `T[]`, the fixed
             `T[N]` / SSO `T[N+]`, or an N-D array.
    When:    _is_tracked_class_type and _tracked_fields.
    Expects: t: a TypeRef.
    Returns: True for `is_array`, `is_ndarray` or a non-empty `fixed_dims`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Testing `is_array` alone is the trap: a fixed `Widget[2]` sets only `fixed_dims`, so it
    read as a bare `Widget` handle and `Widget[2] objs := EMPTY` reported E2080 on an array.
    (`dims` is the EvIR spelling and does not exist on a TypeRef.) An N-D array is the same
    trap one form further: `Widget[m,n] grid` read as a handle and `grid->clone()` reported
    E2080.
    """
    return bool(
        getattr(t, "is_array", False)
        or getattr(t, "is_ndarray", False)
        or (getattr(t, "fixed_dims", None) or [])
    )


def _tracked_fields(c, class_names: set[str]) -> list:
    """Does:    selects the fields of a class that validity tracking covers.
    When:    diagnose_field_validity, once per class.
    Expects: c: the ClassDecl. class_names: handle_type_names' set.
    Returns: the fields typed by a handle class or interface; a constant, REFERENCE,
             FOREIGN_TYPE, untyped or array field, or one of an always-present type, is left
             out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The always-present containers (I.D.vii.b) are initialized before INIT runs (I.E.e.i) and
    can never be EMPTY. This read the shared set rather than a bare `t.name == "String"`,
    which left a `ByteBuffer` field reported with a remedy that is itself E6068.
    """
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
        # The ALWAYS-PRESENT containers (I.D.vii.b) are auto-initialized to their
        # default before INIT runs (I.E.e.i) and can never be EMPTY, so they are
        # not tracked. Read the shared set — this used to be a bare
        # `t.name == "String"`, which left a `ByteBuffer` field reported as
        # possibly-EMPTY with a remedy that is itself E6068.
        if t.name in primitives.always_present_type_names():
            continue
        if t.name not in class_names:
            continue
        out.append(f)
    return out


# ── Initial-state computation ─────────────────────────────────────────


def _compute_initial_state(c, tracked, class_names) -> dict:
    """Does:    computes each tracked field's state at the entry of a method: the join, over
             every INIT, of its state at that INIT's end.
    When:    diagnose_field_validity, once per class; ownership_proofs.
    Expects: c: the ClassDecl. tracked: its tracked fields. class_names: unused.
    Returns: field name -> lattice value; every field EMPTY when the class has no INIT (the
             default constructor leaves class fields EMPTY).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Per-INIT analysis is intra-block, with no flow narrowing.
    """
    tracked_names = {f.name for f in tracked}
    all_inits = []
    if c.init is not None:
        all_inits.append(c.init)
    all_inits.extend(getattr(c, "extra_inits", []) or [])
    if not all_inits:
        # No INITs at all — fields default to EMPTY (E2079 would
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
    """Does:    joins two lattice values: equal values stay, POPULATED with EMPTY is MAYBE, and
             MAYBE with anything is MAYBE.
    When:    _compute_initial_state and _merge_into.
    Expects: a, b: lattice values, or None.
    Returns: the join; the other value when one is None, and EMPTY when both are.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if a is None:
        return b or EMPTY
    if b is None:
        return a
    if a == b:
        return a
    return MAYBE


def _apply_block(stmts, state: dict, tracked_names: set[str]) -> None:
    """Does:    applies a block's state transitions without reporting anything.
    When:    _compute_initial_state, over each INIT body; _apply_stmt, for nested blocks.
    Expects: stmts: a statement list. state: the live state. tracked_names: the tracked
             fields.
    Returns: nothing.
    Mutates: state, through _apply_stmt.
    Fails:   never.
    Errors:  never.
    """
    for s in stmts:
        _apply_stmt(s, state, tracked_names)


def _apply_stmt(s, state: dict, tracked_names: set[str]) -> None:
    """Does:    applies one statement's field-state transition without reading fields.
    When:    _apply_block.
    Expects: s: a statement. state, tracked_names: as for _apply_block.
    Returns: nothing.
    Mutates: state: an unchained `.f = EMPTY` sets f EMPTY, any other unchained write sets it
             POPULATED, and `x := .f` sets f EMPTY.
    Fails:   never.
    Errors:  never.

    Nested blocks (IF arms, `body` / `else_body` / `finally_body`, MATCH arms) are walked on
    copies, so their changes do not propagate: the conservative rule. A chained write
    (`.f.sub = X`) does not rewrite `.f`.
    """
    if isinstance(s, SelfAssignStmt):
        # `.field <op> rhs` — only top-level field-name writes affect
        # state. Chained-LHS forms (`.f.sub = X`) read .f but don't
        # rewrite it; skip them (conservative — nested fields are not
        # tracked).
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
    """Does:    walks one block in source order, checking reads against the state and
             applying each statement's transition.
    When:    diagnose_field_validity, per body; _walk_stmt and the merge helpers, for nested
             blocks.
    Expects: stmts: a statement list. state: the live state. tracked_names: the tracked
             fields. class_name: the class's name. src: the file to report in. ctx: the
             per-class context, or None.
    Returns: nothing.
    Mutates: state and ctx, through _walk_stmt.
    Fails:   never.
    Errors:  none of its own; E2080 / E2169 propagate.

    `ctx` is threaded into EVERY nested body. It used to be dropped at
    the first IF / loop / MATCH / TRY / block boundary, and with it went the class catalog
    that makes a class-typed local tracked at all, the per-method MODIFY write sets, the
    invalidation causes the E2080 message prints, and the symbol tables the REFERENCE-argument
    check resolves a callee with. A rule that held only in a method's top-level statements
    would be a rule in name only.
    """
    for s in stmts:
        _walk_stmt(s, state, tracked_names, class_name, src, ctx)


def _walk_stmt(
    s, state: dict, tracked_names: set[str], class_name: str, src: str, ctx: dict | None = None
) -> None:
    """Does:    checks one statement's reads against the state, then applies its transition;
             structured statements go to the branch-merge helpers.
    When:    _walk_block.
    Expects: s: a statement. state, tracked_names, class_name, src, ctx: as for _walk_block.
    Returns: nothing.
    Mutates: state: a field or local written EMPTY, moved out of (`:=`), or written a value;
             a class-typed local declared or destructured (trusted present); a FOR-IN
             variable over a native object array set MAYBE. ctx["causes"], the last invalidation of
             each name.
    Fails:   never.
    Errors:  none of its own; E2080 and E2169 propagate from _check_expr and
             _check_reference_source.

    An `=@` source is a read point: a REFERENCE is never EMPTY (I.I.iv), so the
    place it binds must be provably POPULATED, a bare tracked local included. In an
    assignment the LHS takes the source's state as it was BEFORE a move-out: the other order
    would make `key := body` mirror the EMPTY it had just put on `body`.
    MATCH, VALUE MATCH and WHEN IMPLEMENTS merge their arms (a typed MATCH arm proves a SELF
    scrutinee POPULATED); TRY arms and a PARALLEL task start from copies; UNSAFE,
    SYNCHRONIZED and CONCURRENT bodies run in place; loops reach a fixed point. Every other
    statement has its expression slots checked.
    """
    # SelfAssignStmt: walk RHS (for reads), then update state for the
    # written field. Chained-LHS (.f.sub = X) reads .f.
    if isinstance(s, SelfAssignStmt):
        if s.expr is not None:
            _check_expr(s.expr, state, tracked_names, src, ctx)
            if s.op == "=@":
                # `.ref =@ x` binds a REFERENCE field — a read point.
                _check_reference_source(s.expr, state, src, ctx, "bind")
        if _ref_key(s.field) in state:
            if getattr(s, "chain", []):
                # `.r.g = v` writes THROUGH the REFERENCE: a read of `.r`.
                _require_reference_bound(s, s.field, state, src, ctx)
            else:
                # `.r =@ x` binds it. Any other operator is E1120's (the
                # reference_fields pass, later), which names the real mistake;
                # counting it as the bind keeps E1121 from eclipsing it.
                state[_ref_key(s.field)] = POPULATED
            # No return: a SHARED MUTABLE REFERENCE field is also a tracked field
            # (it is not `is_reference`), and its E2080 state updates below.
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
                # `r =@ x` re-binds a REFERENCE local — a read point.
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
            # computed here, ahead of the move-out below. The other order
            # would have `key := body` first mark `body` EMPTY and then mirror
            # that EMPTY into `key`: a move would make its destination look
            # empty (kernel/src/CommandLineArguments.ev: `key := body`, then
            # `optionNamed(key)`). VarDecl below uses the same order.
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
        for attr in ("target", "expr"):
            v = getattr(s, attr, None)
            if v is not None:
                _check_expr(v, state, tracked_names, src, ctx)
        return
    if isinstance(s, VarDecl):
        if s.init is not None:
            _check_expr(s.init, state, tracked_names, src, ctx)
            if getattr(s, "op", "=") == "=@":
                # `REFERENCE T r =@ x` — a read point. A REFERENCE is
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
        # Track class-typed locals.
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
        # A RETURN out of INIT hands SELF to the caller: every REFERENCE field
        # must be bound by then.
        _require_references_bound(state, src, ctx, s)
        return
    if isinstance(s, MultiReturnStmt):
        for e in s.exprs or []:
            _check_expr(e, state, tracked_names, src, ctx)
        return
    if isinstance(s, MultiAssignStmt):
        if getattr(s, "rhs", None) is not None:
            _check_expr(s.rhs, state, tracked_names, src, ctx)
        # Each class-typed name the destructure declares holds a returned handle,
        # which is trusted as present exactly as `X x := y->make()` is.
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
        # LOOP ITER over a possibly-EMPTY field was never checked.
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
            # A native object array's slot may be EMPTY, and the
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
        )  # the MATCH subject, read from `expr`: no AST node declares any other name for it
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
        # Each arm produces an exit state; merge all into the
        # post-MATCH outer state. If MATCH is exhaustive (covers all
        # cases of the scrutinee), the merge reflects the join of
        # every arm. If non-exhaustive, the pre-MATCH state is also
        # in the merge (the "no arm matched" implicit fall-through).
        arm_exits = []
        # The arms are `when_clauses` (WhenClause: type_name, bind_name, body).
        # A typed arm proves the scrutinee field populated;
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
            _merge_into(state, arm_exits, _merge_names(tracked_names, state))
        return
    if isinstance(s, TryStmt):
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
        _walk_block(
            getattr(s, "body", None) or [], dict(state), tracked_names, class_name, src, ctx
        )
        return
    # The statement kinds this walk had no arm for — the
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
        ref_keys = _ref_keys(state)
        if ref_keys and not fallback and exits and _value_match_is_exhaustive(s):
            # A MATCH that names every case of its ENUM / STATUS (E4040 refuses
            # one that does not) has no path around its arms, so a REFERENCE
            # field every arm binds is bound after it. Only the REFERENCE keys
            # take this: the tracked fields keep their conservative join below.
            _merge_into(state, exits, ref_keys)
        if not fallback:
            exits.append(dict(state))
        if exits:
            _merge_into(state, exits, _merge_names(tracked_names, state))
        return
    # Catch-all: walk known expression slots conservatively.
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
    """Does:    walks an expression and reports E2080 on a read through a tracked field or local
             that is not POPULATED.
    When:    _walk_stmt, for each expression a statement reads; the IF merge helper, for each
             condition; itself, recursively.
    Expects: e: an expression, or None. state, tracked_names, src, ctx: as for _walk_block.
    Returns: nothing.
    Mutates: state: a SELF call to a MODIFY method sets each field in its modified set MAYBE
             and records the cause. The verdict ledger, RECEIVER_NOT_EMPTY /
             CALL_RECEIVER_NOT_EMPTY, through _vouch_present.
    Fails:   does nothing for None, a pipe-slot read, or a lambda (its body is its own
             scope). `.field IS VALID` is the test itself and never a violation.
    Errors:  none of its own; E2080 propagates from _enforce_populated, E2080 / E2169 from
             _check_reference_args.

    Read points: a method call, field chain or subscript through a field or local. A call's
    REFERENCE arguments are checked against the state from before the call, ahead of its
    MODIFY invalidation. The invalidation is precise: only the called method's
    modified set, never every field. Any other expression kind (a conversion, a DUPLICATE, a
    format) is walked through its operands.
    """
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
    if isinstance(e, SelfRef):
        # SELF itself, anywhere other than the receiver of a field read or a
        # method call (both handled below, without descending into it): SELF
        # escapes. Bare SELF is refused at parse (E1085), so this is the
        # conservative net, not a shape the language spells today.
        _require_references_bound(state, src, ctx, e, observed=True)
        return
    if isinstance(e, FieldAccess):
        if isinstance(e.obj, SelfRef):
            if _ref_key(e.field) in state:
                # `.r`, `.r.g`, `.r->m()`, `.r` as an argument: a read.
                _require_reference_bound(e, e.field, state, src, ctx)
            if e.field in tracked_names:
                _enforce_populated(e, e.field, state, src, ctx)
            return
        if isinstance(e.obj, VarRef) and e.obj.name in state:
            # `local.field` — local must be POPULATED.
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
            # `local->method()` — local must be POPULATED.
            if _enforce_populated(e.obj, e.obj.name, state, src, ctx):
                _vouch_present(e, "CALL_RECEIVER_NOT_EMPTY")
        elif _is_self_receiver(e.obj):
            pass  # a SELF call is judged below, after its arguments
        else:
            _check_expr(e.obj, state, tracked_names, src, ctx)
        for a in e.args or []:
            _check_expr(a, state, tracked_names, src, ctx)
        if _is_self_receiver(e.obj):
            # `->m()` / `m()` / `SUPER->m()` inside INIT: the method sees SELF,
            # and may read any REFERENCE field. No callee summary — any SELF call
            # while one is unbound is refused (gh #727).
            _require_references_bound(state, src, ctx, e, observed=True)
        # Every argument bound to a REFERENCE / MUTABLE REFERENCE
        # parameter of the resolved callee must be provably non-EMPTY. Checked
        # BEFORE the MODIFY invalidation below — the arguments are evaluated
        # against the state from before the call, not after it.
        _check_reference_args(e, state, src, ctx)
        # SELF-rooted MODIFY call → invalidate the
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
            # `local[i]` — local must be POPULATED.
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
        # An INIT's REFERENCE parameters, same rule as a method's.
        _check_reference_args(e, state, src, ctx)
        return
    if isinstance(e, ArrayLit):
        for a in e.elements or []:
            _check_expr(a, state, tracked_names, src, ctx)
        return
    if type(e).__name__ == "LambdaExpr":
        # Its body is its own scope — but a lambda that reaches SELF stores SELF,
        # and may run before a REFERENCE field is bound.
        if _ref_keys(state) and _mentions_self(e):
            _require_references_bound(state, src, ctx, e, observed=True)
        return
    # Every other expression — a conversion (`h.f INTO ByteBuffer`), a DUPLICATE, a
    # format — reads its operands like any other: walk each, a
    # conversion's operand included.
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


# ── flow-sensitive narrowing helpers ──────────────────────────────────


def _yields_emptyable(iterable) -> bool:
    """Does:    tests whether a FOR-IN over an expression binds an element that may be EMPTY.
    When:    _walk_stmt, for a FOR-IN outside a template instance (one is judged where it is
             written).
    Expects: iterable: the loop's source expression.
    Returns: True for a native array of a class or interface that is not always present;
             False for an unknown type or anything else.
    Mutates: nothing.
    Fails:   returns False when the type is not proven.
    Errors:  never.
    """
    from compiler.analyze.acceptance.proof import proven_type
    from compiler.analyze.element_receiver_diagnostics import emptyable_element, native_array

    resolved = proven_type(_program, iterable)
    if resolved is None or not native_array(resolved) or not resolved.args:
        return False
    return emptyable_element(resolved.args[0])


def _collect_narrowed(cond) -> set[str]:
    """Does:    names the fields and locals a condition proves POPULATED when it is TRUE.
    When:    _walk_ifstmt_with_merge; facts.
    Expects: cond: a condition expression.
    Returns: the names: `.f IS VALID` gives `f`, `x IS VALID` gives `x`; an AND
             unions both sides; an OR keeps only names both sides narrow. Empty
             for anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set[str] = set()
    if isinstance(cond, IsValidExpr) and not getattr(cond, "negated", False):
        t = cond.expr
        if isinstance(t, FieldAccess) and isinstance(t.obj, SelfRef):
            out.add(t.field)
        elif isinstance(t, VarRef):
            # Local IS VALID narrows the local.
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
    """Does:    names the fields and locals a condition proves EMPTY when it is TRUE: its
             `IS NOT VALID` tests.
    When:    _walk_ifstmt_with_merge; facts.
    Expects: cond: a condition expression.
    Returns: the names; an AND unions both sides, an OR keeps only names both sides
             narrow. Empty for anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    joins a list of branch-exit states into a target state.
    When:    _walk_returns_stmt, _walk_stmt and the merge helpers.
    Expects: target: the state to update. source_states: the branch-exit states.
             tracked_names: the names to merge.
    Returns: nothing.
    Mutates: target, each name set to the join across source_states; a name none of them
             holds is left as it was.
    Fails:   never.
    Errors:  never.

    The target's own values are NOT part of the join: a caller that wants the pre-state
    merged (a no-ELSE IF, whose false path carries it forward) includes it in source_states.
    """
    for name in tracked_names:
        merged = None
        for st in source_states:
            merged = _join(merged, st.get(name))
        if merged is not None:
            target[name] = merged


def _walk_ifstmt_with_merge(
    s, state, tracked_names, class_name, src, check_expr_fn, walk_block_fn, ctx=None
) -> None:
    """Does:    walks an IF / ELSE IF / ELSE with narrowing in each branch and merges the
             branches that fall through.
    When:    _walk_stmt and _walk_returns_stmt, for each IfStmt.
    Expects: s: the IfStmt. state, tracked_names, class_name, src: the walk's. check_expr_fn,
             walk_block_fn: the calling walker's expression and block callbacks. ctx: the
             per-class context, or None.
    Returns: nothing.
    Mutates: state, set to the merge of the fall-through paths over its pre-IF names.
    Fails:   never.
    Errors:  none of its own; the callbacks' diagnostics propagate.

    Each path starts from a copy. THEN narrows the condition's IS VALID names to POPULATED
    and its IS NOT VALID names to EMPTY; an ELSE, or the implicit fall-through when there is
    none, takes the inverse of the IF condition. A path that always exits is left out of the
    merge. Narrowing applies to every name the state holds, locals and parameters too:
    it once applied to fields only, so `IF a IS VALID THEN { a->size() }`
    raised E2080 on a guarded local. Names declared inside a branch do not survive the merge.
    """
    paths = []

    # Narrowing applies to every name the state tracks — fields AND class-typed
    # locals/params. The guard was `f in tracked_names`,
    # and `tracked_names` is the FIELD set only: `_collect_narrowed`
    # returns local names too, and that guard threw every one of them away, so
    # `Widget a := EMPTY / IF a IS VALID THEN { a->size() }` raised E2080 on the
    # guarded call — the proof the diagnostic's own remedy names was not
    # accepted for a local. The REFERENCE read points take the same proof, so
    # without this the rule would have no way to satisfy it for a variable. A name the state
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
        # Merge over pre-branch state keys (fields + existing
        # locals) — NEW locals introduced inside branches don't survive
        # the merge (scope ends with the branch body).
        merge_keys = set(state.keys()) | tracked_names
        _merge_into(state, paths, merge_keys)


def _walk_loop_with_merge(
    body, state, tracked_names, class_name, src, walk_block_fn, ctx=None
) -> None:
    """Does:    walks a loop body to a fixed point, merging each pass's exit state into the
             state before the loop.
    When:    _walk_stmt and _walk_returns_stmt, for each loop.
    Expects: body: the loop body. state, tracked_names, class_name, src: the walk's.
             walk_block_fn: the calling walker's block callback. ctx: the per-class context,
             or None.
    Returns: nothing.
    Mutates: state, joined with every body-exit state.
    Fails:   stops after 5 passes when the state has not settled; real kernel loops converge
             in 2 or fewer.
    Errors:  none of its own; the callback's diagnostics propagate.

    A loop may run 0 times (the pre-loop state survives) or N times, so the fixed point holds
    any state the loop could leave.
    """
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
    """Does:    tests whether a block always exits: its last statement is a RETURN, a
             MULTI-RETURN, a PANIC or an UNREACHABLE!, or an IF whose every arm, an explicit
             ELSE included, always exits (L-12.1).
    When:    the merge logic in _walk_stmt, _walk_returns_stmt and the two merge helpers,
             to leave an exiting path out of a merge.
    Expects: body: a statement list, or None.
    Returns: True when it always exits; False for an empty block, and for an IF with no ELSE
             (its fall-through path exists).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A last-statement check, not every-path analysis. The nested-IF case: without it an
    outer THEN whose inner IF returns on both arms counts as falling through, so the MAYBE an inner
    MODIFY call left on `.head` reaches code only the other path runs, a false E2080 at three
    kernel/src/LinkedList.ev sites.
    """
    if not body:
        return False
    last = body[-1]
    if isinstance(last, (PanicStmt, ReturnStmt, MultiReturnStmt)):
        return True
    # UNREACHABLE! aborts the program and never continues (I.L; E4001's terminator
    # list), so its path joins nothing — unlike ASSERT(FALSE), which RELEASE strips.
    # (gh #727: the kernel's list-iterator INITs end their unbound arm with it.)
    # BREAK / CONTINUE are terminators too, but they leave only the loop body: their
    # state still reaches the code after (or the head of) the loop, so they stay out.
    if isinstance(last, UnreachableStmt):
        return True
    # An IF whose every arm — THEN, each ELIF, and an explicit ELSE — always
    # exits also exits. Without it the shape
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


# The program under analysis, for the proofs a POPULATED read vouches.
_program = None


def _vouch_present(node, claim: str) -> None:
    """Does:    vouches that a read's receiver is POPULATED on every path to it.
    When:    _check_expr, after _enforce_populated passes.
    Expects: node: the reading expression. claim: the obligation's name.
    Returns: nothing.
    Mutates: the ledger of the program in `_program`.
    Fails:   does nothing in census-only mode (where a failing read does not stop the
             build), with no program or ledger, or when the node does not owe the claim.
    Errors:  never.
    """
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
    """Does:    reports E2080 when a name's state is not POPULATED.
    When:    _check_expr, at each read point; _check_reference_source and
             _check_reference_args.
    Expects: field_expr: the node read. field_name: its state key. state: the live state.
             src: the file to report in. ctx: the per-class context, or None. kind: "deref",
             "bind" (an `=@` source) or "ref-arg" (a REFERENCE argument).
    Returns: True when the name is POPULATED; False in census-only mode after printing a
             NULLREF_WOULD_FIRE line.
    Mutates: stderr: prints where the name became non-POPULATED, when known, before
             reporting.
    Fails:   returns False without stopping the build under EV_NULLREF_REPORT_ONLY=1.
    Errors:  E2080, fatal, so the build fails, with a detail line for "bind" and "ref-arg".
             A ValueError naming E2080 always follows the report.

    All three kinds are one rule, the value used as if it were present, so they share E2080;
    the kind shapes only the detail line and the census output.
    `at=` gives the report the receiver's full span.
    """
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
        # Spans: pass the offending node so `span_of` derives the full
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


# ── a REFERENCE field is bound before INIT lets SELF go (gh #727) ──────
#
# Rule (Constitution I.D.iv(f)): a `REFERENCE` field is never EMPTY and lowers
# to a raw pointer with no check, so INIT binds it with `=@` on every path
# before it is read, before SELF can be observed, and before INIT returns
# (E1121). The state rides the INIT walk above under `_ref_key(name)`: EMPTY
# (unbound) at INIT entry, POPULATED once bound, joined like every other name.
# Only INIT walks carry it (`ctx["init_ref_fields"]`); a method starts after
# every INIT returned, so every REFERENCE field is bound there.

_REF_KEY_PREFIX = "@ref."


def _ref_key(name: str) -> str:
    """Does:    names the state key a REFERENCE field's bound-ness lives under.
    When:    the INIT walk, wherever a REFERENCE field is bound, read or joined.
    Expects: name: the field's name.
    Returns: a key no field, local, parameter or IS VALID narrowing can spell.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _REF_KEY_PREFIX + name


def _ref_keys(state: dict) -> set[str]:
    """Does:    lists the REFERENCE-field keys a state carries.
    When:    _merge_names; _check_expr, for a lambda.
    Expects: state: the live state.
    Returns: the keys made by _ref_key; empty outside an INIT walk.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {k for k in state if k.startswith(_REF_KEY_PREFIX)}


def _merge_names(tracked_names: set[str], state: dict) -> set[str]:
    """Does:    names what a MATCH / VALUE MATCH / WHEN IMPLEMENTS join merges: the tracked
             fields plus any REFERENCE-field keys.
    When:    _walk_stmt, at those joins.
    Expects: tracked_names: the tracked fields. state: the state before the join.
    Returns: the union.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tracked_names | _ref_keys(state)


def _value_match_is_exhaustive(s) -> bool:
    """Does:    tests whether a VALUE MATCH names every case of its ENUM or STATUS subject.
    When:    _walk_stmt, at a VALUE MATCH join inside INIT.
    Expects: s: a ValueMatchStmt (a WhenImplementsStmt answers False).
    Returns: True only when match_coverage judges the subject and finds no case missing.
    Mutates: nothing.
    Fails:   False when there is no program under analysis or the subject cannot be judged.
    Errors:  never.
    """
    if _program is None or not isinstance(s, ValueMatchStmt):
        return False
    from compiler.analyze.status_exhaustiveness_diagnostics import match_coverage

    coverage = match_coverage(_program, s)
    return coverage is not None and not coverage[1]


def _init_reference_fields(c) -> list[str]:
    """Does:    lists the REFERENCE fields an INIT of the class must bind.
    When:    diagnose_field_validity, once per class.
    Expects: c: the ClassDecl.
    Returns: the names of its REFERENCE and SHARED MUTABLE REFERENCE fields, an optional
             one left out — the set reference_fields has always required an INIT to bind.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [
        f.name
        for f in getattr(c, "fields", None) or []
        if (getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False))
        and not getattr(getattr(f, "type", None), "is_optional", False)
    ]


def _is_self_receiver(obj) -> bool:
    """Does:    tests whether a call's receiver is SELF: `->m()`, an implicit `m()`, or
             `SUPER->m()` (a parent method runs on SELF too).
    When:    _check_expr, for each MethodCallExpr.
    Expects: obj: the call's receiver.
    Returns: True for a SelfRef or the synthetic `__super__` VarRef.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return isinstance(obj, SelfRef) or (isinstance(obj, VarRef) and obj.name == "__super__")


def _mentions_self(node) -> bool:
    """Does:    tests whether an expression reaches SELF anywhere inside it.
    When:    _check_expr, for a lambda inside INIT.
    Expects: node: any AST value.
    Returns: True when a SelfRef occurs at any depth.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if isinstance(node, SelfRef):
        return True
    if isinstance(node, (list, tuple)):
        return any(_mentions_self(x) for x in node)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return any(_mentions_self(getattr(node, f.name, None)) for f in dataclasses.fields(node))
    return False


def _report_unbound_reference(node, src: str, detail: str, msg: str) -> None:
    """Does:    reports E1121 at a node.
    When:    _require_reference_bound and _require_references_bound.
    Expects: node: the node to span. src: the file. detail: the per-site line. msg: the
             ValueError text when no CES engine is active.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E1121, fatal; then a ValueError naming it.
    """
    line = getattr(node, "line", 0) or 0
    col = getattr(node, "col", 0) or 0
    if ces._ces:
        ces._ces.report_fatal(1121, src, line, col, at=node, detail=detail)
    raise ValueError(f"line {line}: {msg} (E1121)")


def _require_reference_bound(node, field: str, state: dict, src: str, ctx: dict | None) -> None:
    """Does:    reports E1121 when INIT reads a REFERENCE field not bound on every path to
             the read.
    When:    _check_expr, at `.r`; _walk_stmt, at a write through `.r.g = v`.
    Expects: node: the read. field: the field's name. state: the live state. src: the file.
             ctx: the INIT walk's context.
    Returns: nothing when the field is bound, or is not one this walk carries.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E1121, fatal.
    """
    cur = state.get(_ref_key(field))
    if cur is None or cur == POPULATED:
        return
    how = "is not yet bound" if cur == EMPTY else "is not bound on every path to here"
    _report_unbound_reference(
        node,
        src,
        f"REFERENCE field `.{field}` {how}: INIT must bind it with `=@` before it is read",
        f"REFERENCE field `.{field}` read in INIT before it is bound with `=@`",
    )


def _require_references_bound(
    state: dict, src: str, ctx: dict | None, node, observed: bool = False
) -> None:
    """Does:    reports E1121 when SELF leaves INIT's hands — a return, or an observation —
             while a REFERENCE field is not bound on every path.
    When:    diagnose_field_validity, at INIT's end; _walk_stmt, at a RETURN; _check_expr,
             at a SELF method call, a stray SELF, or a lambda reaching SELF.
    Expects: state: the live state. src: the file. ctx: the walk's context. node: the
             observing node, the RETURN, or None for falling off the end. observed: True for
             an observation.
    Returns: nothing outside an INIT walk, or when every REFERENCE field is bound.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E1121, fatal: an observation spans the observing node; a return spans the INIT,
             as the never-bound case always has.
    """
    if ctx is None or not ctx.get("init_ref_fields"):
        return
    unbound = [n for n in ctx["init_ref_fields"] if state.get(_ref_key(n)) != POPULATED]
    if not unbound:
        return
    names = ", ".join(f"`.{n}`" for n in unbound)
    cls = ctx.get("class_name", "?")
    if observed:
        _report_unbound_reference(
            node,
            src,
            f"SELF is used here while REFERENCE field(s) {names} are not bound on every "
            f"path; a method may read them, so INIT must bind them with `=@` first",
            f"class '{cls}': SELF observed in INIT before REFERENCE field(s) "
            f"{', '.join(unbound)} are bound with `=@`",
        )
    init = ctx.get("init_decl")
    where = (
        f"at the RETURN on line {getattr(node, 'line', 0) or 0}"
        if node is not None
        else "at the end of INIT"
    )
    _report_unbound_reference(
        init if init is not None else node,
        src,
        f"REFERENCE field(s) {names} are not bound with `=@` on every path {where}",
        f"class '{cls}': INIT does not assign non-optional REFERENCE field(s) "
        f"{', '.join(unbound)} with `=@` on every path",
    )


# ── a REFERENCE can never be EMPTY ────────────────────────────────────
#
# Rule (Constitution I.I.iv (b)): a `REFERENCE` /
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
# Two codes, by what the source IS:
#
#   - a tracked VARIABLE / field that may be EMPTY on some path → E2080, the
#     same code a dereference of it raises. The proof that clears it is the
#     proof that clears a dereference: `IF a IS VALID THEN { … }` or an early
#     exit on `IS NOT VALID`.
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
    """Does:    tests whether the null-reference census mode is on: EV_NULLREF_REPORT_ONLY=1.
    When:    _vouch_present, _enforce_populated, _report_empty_to_reference,
             _admit_reference_argument and _check_reference_args.
    Expects: nothing.
    Returns: True when the variable is "1".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A CENSUS INSTRUMENT, not a feature switch: in it every E2080 / E2169 this pass would
    raise prints one NULLREF_WOULD_FIRE line and compilation continues, so one run over the
    kernel, the workspace modules, the smokes and the benchmarks lists every site. It also
    prints NULLREF_OWNING_WOULD_FIRE for the measured-not-enforced owning-parameter case.
    Never set in a real build; to be removed once the REFERENCE enforcement has settled.
    """
    import os as _os

    return _os.environ.get("EV_NULLREF_REPORT_ONLY") == "1"


def _census_line(
    code: str, src: str, line: int, col: int, what: str, tag: str = "NULLREF_WOULD_FIRE"
) -> None:
    """Does:    prints one census line: `<tag> <code> <file>:<line>:<col> <what>`.
    When:    _enforce_populated, _report_empty_to_reference and _check_reference_args, in
             census-only mode.
    Expects: code: the code, or "-". src, line, col: the location. what: the site. tag: the
             line's tag, NULLREF_WOULD_FIRE by default.
    Returns: nothing.
    Mutates: stdout.
    Fails:   never.
    Errors:  never.
    """
    print(f"{tag} {code} {src}:{line}:{col} {what}")


def _tracked_place_name(expr, state: dict, ctx: dict | None) -> str | None:
    """Does:    names the state key an expression reads when it is a bare tracked local or
             parameter.
    When:    _check_reference_source and _check_reference_args.
    Expects: expr: an expression. state: the live state. ctx: the per-class context, or None.
    Returns: the name; None for anything but a VarRef the state holds, or one whose resolved
             type is a reference or not a tracked class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The type guard matters: the state keys fields and locals by bare name in one namespace,
    so an `int32 next` beside a `Node next` field would otherwise be judged by the field's
    state.
    """
    if not isinstance(expr, VarRef) or expr.name not in state:
        return None
    if ctx is not None and ctx.get("expr_resolved_types") is not None:
        # The expression's resolved type.
        resolved = ctx["expr_resolved_types"].get(expr.nid)
        if resolved is not None and (
            is_reference(resolved)
            or is_mutable_reference(resolved)
            or not _is_tracked_resolved_class(resolved, ctx.get("class_names", set()))
        ):
            return None
    return expr.name


def _report_empty_to_reference(node, src: str, what: str) -> None:
    """Does:    reports E2169: the literal EMPTY given where a REFERENCE comes into being.
    When:    _check_reference_source and _check_reference_args.
    Expects: node: the EMPTY literal. src: the file to report in. what: where it was given.
    Returns: nothing.
    Mutates: nothing.
    Fails:   in census-only mode, prints a NULLREF_WOULD_FIRE line and returns.
    Errors:  E2169, fatal, so the build fails. A ValueError naming E2169 always follows the
             report.
    """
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
    """Does:    checks read point (1), the source of an `=@`: a literal EMPTY is E2169, a bare
             tracked local that is not POPULATED is E2080.
    When:    _walk_stmt, for an `=@` VarDecl, AssignStmt or SelfAssignStmt.
    Expects: expr: the source expression. state: the live state. src: the file to report in.
             ctx: the per-class context, or None. kind: the read point's name.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for any other source: a field read or a `local.f` / `local[i]`
             root is already checked by _check_expr, and a call result or a REFERENCE has no
             EMPTY state.
    Errors:  none of its own; E2169 or E2080 propagate.
    """
    if isinstance(expr, NoneLit):
        _report_empty_to_reference(expr, src, "bound with `=@`")
        return
    name = _tracked_place_name(expr, state, ctx)
    if name is not None:
        _enforce_populated(expr, name, state, src, ctx, kind=kind)


def _param_is_reference(p) -> bool:
    """Does:    tests whether a parameter is a REFERENCE or MUTABLE REFERENCE, by its own
             flags or its type's.
    When:    _check_reference_args, for each argument's parameter.
    Expects: p: a Param.
    Returns: True when any of the four flags is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = getattr(p, "type", None)
    return bool(
        getattr(p, "is_reference", False)
        or getattr(p, "is_mutable_reference", False)
        or getattr(t, "is_reference", False)
        or getattr(t, "is_mutable_reference", False)
    )


_PLACES = frozenset({"VarRef", "FieldAccess", "IndexExpr", "MultiIndexExpr", "SelfRef"})


def _admit_reference_argument(arg) -> None:
    """Does:    records that an argument is fit for the REFERENCE parameter it lands in, for
             the argument-mode proof.
    When:    _check_reference_args, on its positive branches.
    Expects: arg: the argument expression.
    Returns: nothing.
    Mutates: `program.reference_arguments_admitted`, created on first use, gains the node id.
    Fails:   does nothing in census-only mode, with no program, or for a node with no id.
    Errors:  never.
    """
    if _program is None or _census_report_only() or getattr(arg, "nid", None) is None:
        return
    if _program.reference_arguments_admitted is None:
        _program.reference_arguments_admitted = set()
    _program.reference_arguments_admitted.add(arg.nid)


def _check_reference_args(call, state: dict, src: str, ctx: dict | None) -> None:
    """Does:    checks read point (2): every argument a call or CREATE binds to a REFERENCE or
             MUTABLE REFERENCE parameter.
    When:    _check_expr, for each MethodCallExpr and CreateExpr.
    Expects: call: the call. state: the live state. src: the file to report in. ctx: the
             per-class context, or None.
    Returns: nothing.
    Mutates: `program.reference_arguments_admitted`, through _admit_reference_argument.
    Fails:   does nothing with no ctx or symbol tables, or an unresolved callee (FOREIGN, a
             built-in receiver, a receiver of unknown type), as arg_ownership does.
    Errors:  none of its own; E2169 for a literal EMPTY and E2080 for a possibly-EMPTY tracked
             local propagate.

    The callee is resolved by arg_ownership's `_callee_params`, the resolution the
    borrow-into-move check uses, so the two passes cannot disagree about which parameter an
    argument lands on. A temporary is admitted: it is a value, never EMPTY-tracked. In census
    mode only, it also measures (never enforces) a possibly-EMPTY value handed to a plain
    owning class parameter: the method-entry seeding assumes every class-typed parameter
    arrives POPULATED, and no call site has ever checked that.
    """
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
            # MEASURED, NOT ENFORCED: a possibly-EMPTY value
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
