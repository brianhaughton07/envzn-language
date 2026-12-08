# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/pipe_caller_diagnostics.py — pipe-caller `$=` / `$!` scope check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.pipe_caller_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Phase 4c of the language_version 2.0 reference-checker. Restricts the
#   pipe-result tokens `$=` and `$!` (and `$#`) to the body of a THEN /
#   ELSE / WHILE-DO arm whose enclosing condition is a method-call shape
#   the emitter can lower as a pipe-call. Anywhere else the tokens point
#   at an uninitialised temp and are rejected (E6053).
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body threading an `in_qualifying`
#   flag. The flag flips to True when entering the THEN / ELIF / ELSE body
#   of an IfStmt whose `cond` is a qualifying call, or the body of a
#   WhileStmt whose `cond` is qualifying. FOR-IN / MATCH inherit the
#   parent's flag but introduce no new qualifying scope.
#
#   A "qualifying" condition (per `_is_qualifying_condition`) is one of:
#     - bare `MethodCallExpr`
#     - bare `IndexExpr` (lowers to `subscript()` pipe-call on the receiver)
#     - `NOT <call>` / `NOT <indexed>`
#     - left-associative `AND` chain whose rightmost leaf is a call/indexed
#   OR-chains and method calls embedded in the middle of an AND-chain are
#   intentionally NOT qualifying — short-circuit can skip the call.
#
#   The pass does NOT verify that the called method is actually pipe-shaped
#   (`return_is_pipe == True`); that's an emit-time concern (Phase 4d).
#
#   Gated to `program.language_version == "2.0"`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_pipe_caller(program)                     — public entry (2.0 gated)
#   _walk_stmts(stmts, in_qualifying, source_file, pctx)    — recursive stmt walker
#   _walk_stmt(stmt, in_qualifying, source_file, pctx)      — per-stmt dispatch
#   _walk_expr(expr, in_qualifying, source_file, pctx)      — recursive expr walker
#   _is_qualifying_condition(cond)                    — condition shape test
#   _cond_consume_leaf(cond)                          — the legal pipe producer of a cond
#                                                       (call OR fallible conversion)
#   _fire_convert_value_use(expr, …)                  — E6064 for a fallible AS/INTO
# ─────────────────────────────────────────────────────────────────────────────
"""Pipe-caller `$=` / `$!` scope diagnostic (E6053).

Phase 4c of the reference-checker REFERENCE redesign. Validates that
the Phase 4a tokens `$=` and `$!` only appear inside a qualifying
THEN / ELSE / WHILE-DO body whose enclosing IF / WHILE condition is
a method-call expression. Outside any such body, the tokens are a
compile error (E6053).

A "qualifying" condition is syntactically:

    IF        <method-call> THEN  …  [ELSE …]
    IF NOT    <method-call> THEN  …  [ELSE …]
    WHILE     <method-call> DO    …
    WHILE NOT <method-call> DO    …

The analyzer does NOT verify that the called method is actually
pipe-shaped (`return_is_pipe == True`); that's a downstream concern
the emitter handles when it tries to lower `$=` / `$!`. A `$=` against
a non-pipe call is a different error class — invalid emission target
— and lives with Phase 4d.

The pass also walks bodies linked off each statement (nested IFs,
loops, MATCH arms, etc.) so a `$=` deeply nested inside a qualifying
block is still accepted.

Gated to `program.language_version == "2.0"`.
"""

from __future__ import annotations

import dataclasses
import types
from compiler.common.ast_node_index import EXCLUDED_FIELDS
from compiler.analyze.control_flow_scope import (
    LEAF_FIELDS,
    child_values,
    executable_bodies,
    expression_children,
    index_for,
    is_clause_node,
    is_expression_node,
    statement_blocks,
)
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name, is_dynamic_array

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    PipeResultExpr,
    MethodCallExpr,
    UnaryExpr,
    VarDecl,
    IfStmt,
    WhileStmt,
    ForInStmt,
    MatchStmt,
    ValueMatchStmt,
    WhenImplementsStmt,
    BinaryExpr,
    FieldAccess,
    IndexExpr,
    CreateExpr,
    ArrayLit,
    ConvertExpr,
    IsValidExpr,
    IsStatusExpr,
    ExprStmt,
    MultiAssignStmt,
    VarRef,
    AssignStmt,
    SelfAssignStmt,
    ReturnStmt,
)
from compiler.common.supertype_edges import class_parent_ref, edge_table_key

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# The "tracker" threaded through the walk encodes the qualifying-scope
# state AND the per-pipe-block read accounting:
#   - tracker is None  → NOT inside a qualifying THEN / ELSE / WHILE-DO
#                        body; any PipeResultExpr here is E6053.
#   - tracker is a set → inside a qualifying block; the set holds the
#                        success-slot indices already read in this block.
#                        A second read of the same slot is E6061 (the
#                        slot is move-consumed on first read).
# A fresh qualifying block (IF/WHILE whose own condition is a pipe call)
# starts a NEW empty set. Nested NON-qualifying control flow inside a
# qualifying block inherits a COPY of the set per branch, so reads on
# mutually-exclusive paths don't cross-flag, while straight-line sibling
# reads in the same block share the set and are caught.


def diagnose_pipe_caller(program: "Program", index=None) -> None:
    """Walk every method / INIT / cleanup body; fire E6053 on every
    PipeResultExpr seen outside a qualifying THEN / ELSE / WHILE-DO
    body, E6061 on a second read of a pipe success slot within one
    qualifying block, and E6064 on a pipe-XOR PRODUCER whose result is
    used directly as a value (assigned / passed / operated on) instead
    of being consumed via the `IF <producer> THEN { … $= … }` idiom —
    a pipe-shaped CALL, or a FALLIBLE `AS`/`INTO` conversion (I.D.viii(e),
    the return-shape fallibility axis of (d))."""
    program_source = getattr(program, "source_file", "")
    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program, index)
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    pctx = {
        "expr_types": expr_types,
        "program": program,
        "index": getattr(program, "callee_index", None),
        "hier": build_type_hierarchy(tables) if tables is not None else None,
    }
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP; operators were never walked (Phase 7 of 11, step 12). Bug #169's
    # rule stands: the file is the offending class's own, not the merged
    # program's (empty for a multi-file build).
    index = index_for(program, index, program_source)
    for _owner, c, body in executable_bodies(index):
        source_file = getattr(c, "source_file", "") or program_source
        pctx["class"] = c  # a `.field = $=` binding reads its field here
        _walk_stmts(body, None, source_file, pctx)
        _vwalk_stmts(body, program, tables, expr_types, source_file)


# DEAD-CANDIDATE 2026-10-08 — the class-by-class loop replaced above.
#     for c in program.classes:
#         # Bug #169: use the offending CLASS's own source_file, not the merged
#         # program-level one (empty for kernel/multi-file builds → E6053/E6061/
#         # E6064 showed `:391:0` with no filename, costing a multi-hour
#         # wrong-file debug). Same fix as #193; mirrors the W10086 sibling.
#         source_file = getattr(c, "source_file", "") or program_source
#         all_inits = []
#         if c.init is not None:
#             all_inits.append(c.init)
#         all_inits.extend(getattr(c, "extra_inits", []) or [])
#         for ii in all_inits:
#             _walk_stmts(ii.body, None, source_file, pctx)
#             _vwalk_stmts(ii.body, program, tables, expr_types, source_file)
#         for m in c.methods:
#             _walk_stmts(m.body, None, source_file, pctx)
#             _vwalk_stmts(m.body, program, tables, expr_types, source_file)
#         cleanup = getattr(c, "cleanup", None)
#         if cleanup is not None:
#             body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
#             _walk_stmts(body or [], None, source_file, pctx)
#             _vwalk_stmts(body or [], program, tables, expr_types, source_file)


class _PipeScope(set):
    """The set of success-slot indices already read in one qualifying block —
    plus the DECLARATION that opened it.

    The set alone is what E6061 (double-read) needs. `decl` is what makes the
    success slot's TYPE knowable: `expr_typing.py:1246` types every `$=` as
    UNKNOWN and defers to "the analyzer pass where the call site is known",
    and this is that pass. Without the producer a `$=` is known to be legally
    placed but not what produced it.

    `arm` is which SIDE of the pipe-XOR this block is on — "success" or
    "failure". A pipe-XOR call populates exactly one side (I.M.i(b)), so the
    arm decides which token family is readable here: `$=`/`$RETURNED` on the
    success side, `$!`/`$#` on the failure side. Reading across is E6053.

    The arm is a SEMANTIC fact, not the `ELSE` keyword: `IF NOT call() THEN`
    puts the FAILURE side in the THEN and the success side in the ELSE, so the
    arm is computed from the condition and inverted for the else-body.
    """

    __slots__ = ("decl", "tparams", "arm", "converts_to")

    def __init__(
        self, iterable=(), decl=None, tparams=frozenset(), arm="success", converts_to=None
    ):
        super().__init__(iterable)
        self.decl = decl
        self.tparams = tparams
        self.arm = arm
        # A fallible conversion opened the block (`IF (v AS int64)`): its one
        # success slot is the conversion's target, not a method's (gh #550).
        self.converts_to = converts_to

    def copy(self):
        return _PipeScope(
            self, decl=self.decl, tparams=self.tparams, arm=self.arm, converts_to=self.converts_to
        )

    def success_slots(self) -> list:
        """The producer's declared success slots, as TypeRefs."""
        if self.decl is not None:
            from compiler.common.pipe_shapes import pipe_success_slots

            return list(pipe_success_slots(self.decl) or ())
        return [self.converts_to] if self.converts_to is not None else []


def _producer_decl(cond, pctx):
    """`(MethodDecl, type_params)` for a qualifying condition's pipe call.

    The type params are the METHOD's unioned with the OWNER's. Only the owner's
    matter in practice: `ReferenceIterator OF T` declares `next()` returning
    `REFERENCE T value`, so the slot's spelling is `T` — a parameter of the
    INTERFACE, not of the method — and judging it against the concrete
    `DataValue` it binds to would reject every correct generic iteration.

    Uses the universal resolver, so an overloaded name that mixes a pipe-XOR
    and a plain overload picks the one this call actually binds — the case a
    name-only lookup cannot answer."""
    if pctx is None:
        return None, frozenset()
    index = pctx.get("index")
    from compiler.common.pipe_shapes import pipe_cond_leaf

    subscripted = pipe_cond_leaf(cond)
    if isinstance(subscripted, IndexExpr) and index is not None:
        # `IF xs[i] THEN { … $= … }`: the subscript lowers to the receiver's
        # `subscript(i)`, a pipe-XOR method on Array and its kin, so that method is
        # the producer and its slot `$=`'s type. It had none, and the condition, the
        # slot, its binding and the IF chain stayed unjudged (census, Phase 9 step 4).
        return _subscript_producer(subscripted, index, pctx)
    call = _cond_pipe_leaf(cond)
    if call is None:
        return None, frozenset()
    if index is None:
        return None, frozenset()
    from compiler.analyze.support import (
        Resolution,
        receiver_type_key,
        call_arg_types,
        resolve_callee,
        ARRAY_RECEIVER,
    )

    # A FOREIGN BIND producer (`IF FOREIGN::ev_fs_dir_open(path) THEN { .h = $= }`):
    # it has no receiver to resolve through, and its success slots went unjudged,
    # so a handle took whatever the C function returned (gh #563). The call's
    # recorded resolution names the bind.
    record = (getattr(pctx.get("program"), "call_resolutions", None) or {}).get(
        getattr(call, "nid", None)
    )
    if type(getattr(record, "decl", None)).__name__ == "ForeignDecl":
        return record.decl, frozenset()
    et = pctx.get("expr_types") or {}
    owner = receiver_type_key(call, et)
    if owner is None or owner is ARRAY_RECEIVER:
        return None, frozenset()
    sig, why = resolve_callee(
        index,
        owner,
        getattr(call, "method", None),
        call_arg_types(call, et),
        list(getattr(call, "args", None) or []),
    )
    if why is not Resolution.RESOLVED or sig is None:
        return None, frozenset()
    from compiler.analyze.support import _TYPE_PARAMS_KEY

    decl = getattr(sig, "decl", None)
    tp = set(getattr(decl, "type_params", None) or ())
    bucket = index.get(getattr(sig, "owner", None)) or {}
    tp |= set(bucket.get(_TYPE_PARAMS_KEY) or ())
    return decl, frozenset(tp)


def _subscript_producer(node, index, pctx):
    """`(MethodDecl, type_params)` of the `subscript` method a subscript condition
    binds, or `(None, frozenset())` when its receiver declares none."""
    from compiler.analyze.support import (
        Resolution,
        receiver_type_key,
        resolve_callee,
        ARRAY_RECEIVER,
        _TYPE_PARAMS_KEY,
    )

    et = pctx.get("expr_types") or {}
    owner = receiver_type_key(node, et)
    if owner is None or owner is ARRAY_RECEIVER or owner == "FOREIGN":
        return None, frozenset()
    position = node.index
    sig, why = resolve_callee(
        index, owner, "subscript", [et.get(getattr(position, "nid", None))], [position]
    )
    if why is not Resolution.RESOLVED or sig is None:
        return None, frozenset()
    decl = getattr(sig, "decl", None)
    tp = set(getattr(decl, "type_params", None) or ())
    bucket = index.get(getattr(sig, "owner", None)) or {}
    tp |= set(bucket.get(_TYPE_PARAMS_KEY) or ())
    return decl, frozenset(tp)


def _cond_is_negated(cond) -> bool:
    """Is the pipe leaf of `cond` wrapped in `NOT`?

    Mirrors `analyzer_support.pipe_cond_leaf`'s walk — descend an AND-chain
    rightward, then look for the NOT — but reports the WRAPPER rather than
    unwrapping it, because the wrapper is what decides which branch is the
    success side. `IF NOT queue->dequeue() THEN { … } ELSE { … }` runs the THEN
    on FAILURE, so the THEN is the failure arm and the ELSE is the success arm.
    Without this the arm check would be exactly inverted on every negated
    condition, rejecting correct code and admitting the broken kind.
    """
    from compiler.common.pipe_shapes import pipe_cond_negated

    return pipe_cond_negated(cond)


def _branch_tracker(cond, tracker, pctx=None, arm=None):
    """Tracker handed to a branch body: a fresh empty set when the branch's
    own condition opens a new pipe block; otherwise a COPY of the inherited
    tracker (so reads on this branch don't leak to siblings), or None when
    not inside any qualifying block.

    `arm` names the side this body sits on. Callers pass "success" or
    "failure" for a body they are opening from a condition; a NOT on that
    condition flips it here, so every caller states the arm the SYNTAX implies
    and the semantics are corrected in one place."""
    if _is_qualifying_condition(cond):
        _d, _tp = _producer_decl(cond, pctx)
        side = arm or "success"
        if _cond_is_negated(cond):
            side = "failure" if side == "success" else "success"
        from compiler.common.ast_nodes import ConvertExpr
        from compiler.common.pipe_shapes import pipe_cond_leaf

        leaf = pipe_cond_leaf(cond)
        converts_to = leaf.target if isinstance(leaf, ConvertExpr) else None
        return _PipeScope(decl=_d, tparams=_tp, arm=side, converts_to=converts_to)
    if tracker is None:
        return None
    return tracker.copy()


def _walk_stmts(stmts, tracker, source_file: str, pctx=None) -> None:
    """Recurse through a list of statements. Sibling statements share the
    same `tracker` object so straight-line success-slot reads accumulate
    (and a repeat is caught)."""
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, tracker, source_file, pctx)


def _check_slot_binding(stmt, tracker, source_file, pctx) -> None:
    """(e) for pipe-XOR: the success slot's declared type must fit the name it
    is bound to.

    `Token got := $=` was unchecked in both directions — `expr_typing.py:1246`
    types every `$=` as UNKNOWN, so the declaration arm saw no type and could
    form no verdict, and a slot bound to the wrong type reached clang.

    The type match belongs HERE, on the binding, and NOT on the `IF` condition:
    the condition tests the STATUS slot and is always STATUS-to-bool, so there
    is nothing there to match. And `$=` is null/empty unless that STATUS is
    SUCCESS (Brian, 2026-08-31) — which is exactly why E6053 restricts the read
    to the proven-SUCCESS branch, and why reading the value slot is meaningful
    only where this check runs.

    Admission is `analyzer_support.slot_fits`, the same rule the destructure
    check uses; the two must not drift."""
    if tracker is None or pctx is None or not ces._ces:
        return
    # A declaration's initializer, or an assignment's value (gh #550: `x = $RETURNED`
    # was never judged, and a String slot reached clang as an int32 store).
    init = stmt.init if isinstance(stmt, VarDecl) else stmt.expr
    slot_index = 0
    if (
        isinstance(init, IndexExpr)
        and isinstance(init.obj, PipeResultExpr)
        and isinstance(init.index, INTEGER_LITERALS)
    ):
        slot_index, init = init.index.value, init.obj  # `$=[1]` reads slot 1
    if not isinstance(init, PipeResultExpr) or init.kind != "slot":
        return
    from compiler.analyze.support import report_refused_conversion, slot_fits

    slots = tracker.success_slots()
    if not slots or slot_index >= len(slots):
        return
    # The callee's declared success slot, resolved in the callee's scope, meets
    # the local's declared type (Phase 8 of 11: the algebra reads resolved types).
    from compiler.analyze.resolve_names import resolve_operand

    tparams: frozenset = getattr(tracker, "tparams", frozenset())
    got = resolve_operand(pctx.get("program"), slots[slot_index], tuple(sorted(tparams)))
    want = _binding_type(pctx.get("program"), stmt, tparams, pctx.get("class"))
    if want is None:
        return  # an assignment target no table resolved
    # The positive branches (Phase 9 of 11, step 4): the slot's declared type is the
    # value's, and the admission rule ADMITS it into the declared local.
    from compiler.analyze.acceptance.obligations import (
        ASSIGNMENT_TYPES_COMPATIBLE,
        ASSIGNMENT_VALUE_TYPED,
    )
    from compiler.analyze.acceptance.proof import is_proven, vouch
    from compiler.analyze.support import SlotVerdict, slot_verdict

    if is_proven(got) and isinstance(stmt, SelfAssignStmt):
        # A field write owes VALUE_CONVERTS: the slot's declared type is admitted into
        # the field's (gh #563: `.handle = $=` after a FOREIGN BIND).
        if (
            is_proven(want)
            and slot_verdict(got, want, pctx.get("hier"), tparams) is SlotVerdict.ADMITTED
        ):
            _vouch_if_owed(pctx.get("program"), stmt, "VALUE_CONVERTS")
    elif is_proven(got):
        vouch(pctx.get("program"), stmt, ASSIGNMENT_VALUE_TYPED, "pipe_caller")
        if (
            is_proven(want)
            and slot_verdict(got, want, pctx.get("hier"), tparams) is SlotVerdict.ADMITTED
        ):
            vouch(pctx.get("program"), stmt, ASSIGNMENT_TYPES_COMPATIBLE, "pipe_caller")
            if isinstance(stmt, VarDecl):
                # ADMITTED is the slot's own type or an upcast of it (the local's
                # type is an ancestor): no narrowing, so no recovery. Equality missed
                # one instance under two names (`ENVZN:Array[ENVZN:Path]`).
                _vouch_if_owed(pctx.get("program"), stmt, "RECOVERY_NOT_PROVABLY_WRONG")
    if slot_fits(got, want, pctx.get("hier"), tparams):
        return
    report_refused_conversion(
        got, want, source_file, getattr(stmt, "line", 0) or 0, getattr(stmt, "col", 0) or 0, at=stmt
    )


# DEAD-CANDIDATE 2026-11-24 — its one caller, the recovery proof on a `$=` binding,
# now reads the ADMITTED verdict instead of comparing types; remove after a clean
# full-suite run.
# def _unref(resolved):
#     from compiler.common.resolved_type import TypeKind
#     if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
#         return resolved.args[0]
#     return resolved


def _vouch_if_owed(program, node, claim_name: str) -> None:
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(node)
        or claim_name not in ledger.entry_of(node).outstanding
    ):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, node, getattr(owed, claim_name), "pipe_caller")


def _binding_type(program, stmt, tparams, class_decl=None):
    """The type a slot read is bound into: a declaration's written type, an
    assignment target's — its declared binding, or a chain's last field — or a
    SELF field's declared type (`class_decl`'s)."""
    from compiler.analyze.resolve_names import resolve_operand
    from compiler.common.ces import CompilerInvariantError

    if isinstance(stmt, VarDecl):
        return resolve_operand(program, getattr(stmt, "type", None))
    tables = getattr(program, "symbols", None)
    if isinstance(stmt, SelfAssignStmt):
        # `.field = $=`: the field's declared type (a chain, `.a.b = $=`, is the
        # chained-target table's, as for an assignment).
        if not stmt.chain:
            field = next(
                (f for f in (getattr(class_decl, "fields", None) or ()) if f.name == stmt.field),
                None,
            )
            if field is None:
                return None
            try:
                return resolve_operand(program, field.type, tuple(sorted(tparams)))
            except CompilerInvariantError:
                return None
    if stmt.chain:
        written = (tables.chained_target_types if tables is not None else {}).get(stmt.nid)
    else:
        written = (tables.bound_assign_targets if tables is not None else {}).get(stmt.nid)
    if written is None:
        return None
    try:
        return resolve_operand(program, written, tuple(sorted(tparams)))
    except CompilerInvariantError:
        return None


def _vouch_slot_types(node, tracker, pctx, only: "int | None" = None) -> None:
    """The positive branch for a success-slot read (Phase 9 of 11, step 4): the
    condition's callee declares its success slots, and they resolve — every one for
    a bare `$=` (RESULT_TYPED), slot `only` for a `$=[i]` (SUBSCRIPT_TYPED). The
    typer cannot type `$=` itself; the slot is the producer's, known only here."""
    program = (pctx or {}).get("program")
    if tracker is None or program is None:
        return
    from compiler.analyze.acceptance.obligations import RESULT_TYPED, SUBSCRIPT_TYPED
    from compiler.analyze.acceptance.proof import is_proven, vouch
    from compiler.analyze.resolve_names import resolve_operand

    slots = tracker.success_slots()
    if not slots:
        return
    tparams = tuple(sorted(getattr(tracker, "tparams", frozenset())))
    if only is not None:
        if only >= len(slots) or not is_proven(resolve_operand(program, slots[only], tparams)):
            return
        vouch(program, node, SUBSCRIPT_TYPED, "pipe_caller")
        return
    if all(is_proven(resolve_operand(program, slot, tparams)) for slot in slots):
        vouch(program, node, RESULT_TYPED, "pipe_caller")


def _vouch_slot_subscript(node, tracker, pctx, slot_index: int) -> None:
    """SUBSCRIPT_TARGET_INDEXABLE for `$=[i]`: the producer declares a slot `i`."""
    program = (pctx or {}).get("program")
    ledger = getattr(program, "verdict_ledger", None)
    if tracker is None or ledger is None or not ledger.has_entry(node):
        return
    if 0 <= slot_index < len(tracker.success_slots()) and ledger.entry_of(node).owes(
        "SUBSCRIPT_TARGET_INDEXABLE"
    ):
        from compiler.analyze.acceptance.obligations import SUBSCRIPT_TARGET_INDEXABLE
        from compiler.analyze.acceptance.proof import vouch

        vouch(program, node, SUBSCRIPT_TARGET_INDEXABLE, "pipe_caller")


def _vouch_pipe_condition(clause, pctx) -> None:
    """CONDITION_IS_BOOLEAN for a pipe condition (Phase 9 of 11, step 4): the clause
    tests the STATUS of a call that is truly a pipe-XOR producer — a resolved callee
    declared `(T | STATUS)`, or a fallible conversion — through NOT if any, after an
    AND whose other side is itself a boolean. A boolean condition is
    control_flow_proofs'; anything else stays owed."""
    program = (pctx or {}).get("program")
    ledger = getattr(program, "verdict_ledger", None)
    cond = clause.cond
    if (
        ledger is None
        or cond is None
        or not ledger.has_entry(clause)
        or not ledger.entry_of(clause).owes("CONDITION_IS_BOOLEAN")
    ):
        return
    from compiler.analyze.acceptance.proof import proven_type, vouch
    from compiler.analyze.operator_proofs import category

    leaf = cond
    operators: list = []  # the AND / NOT the STATUS test passes through
    if isinstance(leaf, BinaryExpr) and leaf.op in ("&&", "AND"):
        if category(proven_type(program, leaf.left)) != "boolean":
            return
        operators.append((leaf, ("BINARY_OPERATOR_DEFINED", "OPERANDS_COMPATIBLE")))
        leaf = leaf.right
    if isinstance(leaf, UnaryExpr) and leaf.op in ("NOT", "!"):
        operators.append((leaf, ("UNARY_OPERATOR_DEFINED",)))
        leaf = leaf.expr
    if isinstance(leaf, MethodCallExpr):
        decl, _tparams = _producer_decl(cond, pctx)
        if decl is None:
            # A FOREIGN call has no receiver to resolve through; its binding is
            # the call's recorded resolution.
            record = (getattr(program, "call_resolutions", None) or {}).get(leaf.nid)
            decl = getattr(record, "decl", None)
        produces = decl is not None and getattr(decl, "return_is_pipe", False)
    elif isinstance(leaf, ConvertExpr):
        produces = bool(getattr(leaf, "is_fallible", False))
    elif isinstance(leaf, IndexExpr):
        decl, _tparams = _producer_decl(cond, pctx)
        produces = decl is not None and getattr(decl, "return_is_pipe", False)
    else:
        produces = False
    if produces:
        from compiler.analyze.acceptance.obligations import CALL_PIPE_CONSUMED, CONDITION_IS_BOOLEAN

        vouch(program, clause, CONDITION_IS_BOOLEAN, "pipe_caller")
        # NOT and AND read the call's STATUS as a boolean, which is what a pipe
        # condition tests: each is defined on it.
        from compiler.analyze.acceptance import obligations as owed

        for node, claims in operators:
            for claim in claims:
                if ledger.has_entry(node) and ledger.entry_of(node).owes(claim):
                    vouch(program, node, getattr(owed, claim), "pipe_caller")
        # The pipe result is consumed by this IF / WHILE pipe (E6064, E6078).
        if (
            isinstance(leaf, MethodCallExpr)
            and ledger.has_entry(leaf)
            and ledger.entry_of(leaf).owes(CALL_PIPE_CONSUMED.name)
        ):
            vouch(program, leaf, CALL_PIPE_CONSUMED, "pipe_caller")


def _walk_stmt(stmt, tracker, source_file: str, pctx=None) -> None:
    """Dispatch per statement kind; open a fresh pipe-block tracker for
    IF/WHILE bodies whose condition is a qualifying method-call shape."""
    if isinstance(stmt, (VarDecl, AssignStmt, SelfAssignStmt)):
        _check_slot_binding(stmt, tracker, source_file, pctx)
    if tracker is not None and getattr(tracker, "arm", None) == "success":
        _check_slot_is_bound(stmt, tracker, source_file)
    # IF: the condition is itself outside the branch bodies; each branch
    # body opens a fresh tracker iff its condition is a pipe call, else a
    # copy of the inherited tracker.
    if isinstance(stmt, IfStmt):
        ic = getattr(stmt, "if_clause", None)
        if ic is not None:
            _vouch_pipe_condition(ic, pctx)
            _walk_expr(ic.cond, tracker, source_file, pctx)
            _walk_stmts(
                ic.body, _branch_tracker(ic.cond, tracker, pctx, arm="success"), source_file, pctx
            )
        for ec in getattr(stmt, "elif_clauses", None) or []:
            _vouch_pipe_condition(ec, pctx)
            _walk_expr(ec.cond, tracker, source_file, pctx)
            _walk_stmts(
                ec.body, _branch_tracker(ec.cond, tracker, pctx, arm="success"), source_file, pctx
            )
        if getattr(stmt, "else_body", None):
            # ELSE is the failure path of the IF's own condition — so it opens a
            # pipe scope on the FAILURE arm, where `$!`/`$#` are the readable
            # tokens and `$=` is E6053. (`_branch_tracker` flips this again if
            # the condition is negated.)
            else_cond = getattr(ic, "cond", None) if ic is not None else None
            _walk_stmts(
                stmt.else_body,
                _branch_tracker(else_cond, tracker, pctx, arm="failure"),
                source_file,
                pctx,
            )
        return
    # WHILE: body opens a fresh tracker iff the condition is a pipe call.
    if isinstance(stmt, WhileStmt):
        cond = getattr(stmt, "cond", None)
        _vouch_pipe_condition(stmt, pctx)
        _walk_expr(cond, tracker, source_file, pctx)
        # A WHILE-DO body runs on the SUCCESS of its condition — it is the
        # success arm, and has no failure counterpart to read `$!` in.
        _walk_stmts(
            getattr(stmt, "body", None) or [],
            _branch_tracker(cond, tracker, pctx, arm="success"),
            source_file,
            pctx,
        )
        return
    # FOR-IN / MATCH — never open a new qualifying scope; hand the body a
    # copy of the inherited tracker (or None).
    if isinstance(stmt, ForInStmt):
        _walk_expr(getattr(stmt, "iterable", None), tracker, source_file, pctx)
        body_tr = tracker.copy() if tracker is not None else None
        _walk_stmts(getattr(stmt, "body", None) or [], body_tr, source_file, pctx)
        return
    if isinstance(stmt, MatchStmt):
        # The subject is `expr`; this read `scrutinee`, and an arm `cond`, which
        # no node has, so a MATCH subject was never checked and its NONE body
        # never walked (Phase 7 of 11, step 12).
        _walk_expr(getattr(stmt, "expr", None), tracker, source_file, pctx)
        arms = [
            arm.body
            for arm in (getattr(stmt, "when_clauses", None) or [])
            if isinstance(getattr(arm, "body", None), list)
        ]
        if isinstance(getattr(stmt, "none_body", None), list):
            arms.append(stmt.none_body)
        for body in arms:
            _walk_stmts(body, tracker.copy() if tracker is not None else None, source_file, pctx)
        return
    # Every other statement: its expressions and its blocks, derived from its
    # fields. The named lists this replaces skipped an UNTIL / DO-WHILE condition,
    # a REPEAT count, a SYNCHRONIZED mutex, VALUE MATCH, WHEN and RECOVER arms,
    # and named `then_body`, `stmts` and `block`, which no node has (Phase 7 of
    # 11, step 12). VALUE MATCH and WHEN arms are alternatives, so each starts
    # from a copy of the reads so far; any other block shares them, so a second
    # read after it is still a second read.
    for e in expression_children(stmt):
        _walk_expr(e, tracker, source_file, pctx)
    alternatives = isinstance(stmt, (ValueMatchStmt, WhenImplementsStmt))
    for block in statement_blocks(stmt):
        _walk_stmts(
            block,
            tracker.copy() if (alternatives and tracker is not None) else tracker,
            source_file,
            pctx,
        )
    # DEAD-CANDIDATE 2026-10-08 — the MATCH branch and named-field tail replaced above.
    # if isinstance(stmt, MatchStmt):
    #     _walk_expr(getattr(stmt, "scrutinee", None), tracker, source_file, pctx)
    #     for arm in (getattr(stmt, "when_clauses", None) or []):
    #         cond = getattr(arm, "cond", None)
    #         if cond is not None:
    #             _walk_expr(cond, tracker, source_file, pctx)
    #         body = getattr(arm, "body", None)
    #         if isinstance(body, list):
    #             _walk_stmts(body, tracker.copy() if tracker is not None else None, source_file, pctx)
    #     return
    # # Visit expression-bearing statement attributes.
    # for attr in ("expr", "init", "rhs", "scrutinee", "message",
    #              "from_expr", "to_expr", "step"):
    #     e = getattr(stmt, attr, None)
    #     if e is not None and not isinstance(e, list):
    #         _walk_expr(e, tracker, source_file, pctx)
    # for attr in ("args", "values", "exprs"):
    #     items = getattr(stmt, attr, None)
    #     if items:
    #         for e in items:
    #             _walk_expr(e, tracker, source_file, pctx)
    # # Recurse into any block-bearing fallback.
    # for attr in ("body", "then_body", "else_body", "stmts",
    #              "block", "finally_body"):
    #     items = getattr(stmt, attr, None)
    #     if isinstance(items, list):
    #         _walk_stmts(items, tracker, source_file, pctx)


# ── E6109: `$=` is typeless until it is bound (I.M.i(c.iii)) ──────────────────
# The success branch may only BIND the slot: declare a local with it, store it in
# an existing local or a data field, or — when the slot is a REFERENCE — bind a
# local REFERENCE to it. Anything else acts on a value whose type the reader has to
# look up in another method's signature, and is E6109. A REFERENCE may never bind
# an OWNED slot (Brian, 2026-10-27): the slot is an implicit local of the branch, so
# such a borrow would outlive its owner whenever it escaped the branch.


def _is_slot_read(e) -> bool:
    """`$=` / `$RETURNED`, or `$=[i]` (an IndexExpr over one)."""
    if isinstance(e, PipeResultExpr):
        return e.kind == "slot"
    if not isinstance(e, IndexExpr):
        return False
    obj = getattr(e, "obj", None)  # bind, then test: narrowing a getattr() temporary is lost
    return isinstance(obj, PipeResultExpr) and obj.kind == "slot"


def _slot_index_of(e) -> int:
    if isinstance(e, IndexExpr):
        ixs = _index_children(e)
        return ixs[0].value if (ixs and isinstance(ixs[0], INTEGER_LITERALS)) else 0
    return 0


def _slot_is_reference(decl, i: int):
    """True / False for a known producer's slot `i`; None when the producer is unknown
    (a verdict is never invented — the arm check's rule)."""
    if decl is None:
        return None
    if i == 0:
        return bool(
            getattr(decl, "returns_is_reference", False)
            or getattr(decl, "returns_is_mutable_reference", False)
        )
    extra = list(getattr(decl, "extra_returns", None) or [])
    if i - 1 >= len(extra):
        return None
    p = extra[i - 1]
    return bool(getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False))


def _slot_spelling(decl, i: int) -> str:
    """The success slot's declared type, as the developer would write the binding."""
    from compiler.common.pipe_shapes import pipe_slots_of

    slots, _status = pipe_slots_of(decl)
    t = slots[i] if 0 <= i < len(slots) else None
    name = getattr(t, "name", None)
    if not name:
        return "T"
    return name + ("[]" if getattr(t, "is_array", False) else "")


def _bound_slot_reads(stmt, decl) -> tuple[set, list]:
    """(nids of the slot reads this statement BINDS, [(read, situation)] it binds wrongly).

    A wrong binding is a REFERENCE bind (`=@`) that the rule does not admit: of an
    owned slot (`owned_borrow`), or into anything but a local (`other`)."""
    ok: set = set()
    bad: list = []
    if isinstance(stmt, VarDecl):
        rhs, op, local = getattr(stmt, "init", None), getattr(stmt, "op", "="), True
    elif isinstance(stmt, AssignStmt):
        rhs, op, local = stmt.expr, stmt.op, not stmt.chain
    elif isinstance(stmt, SelfAssignStmt):
        rhs, op, local = stmt.expr, stmt.op, False
    elif isinstance(stmt, MultiAssignStmt):
        rhs, op, local = getattr(stmt, "rhs", None), getattr(stmt, "op", ":="), True
    else:
        return ok, bad
    if rhs is None or not _is_slot_read(rhs):
        return ok, bad
    if op != "=@":
        ok.add(rhs.nid)
        return ok, bad
    is_ref = _slot_is_reference(decl, _slot_index_of(rhs))
    if is_ref is False:
        bad.append((rhs, "owned_borrow"))
    elif not local:
        bad.append((rhs, "other"))
    else:
        ok.add(rhs.nid)  # a local REFERENCE to a REFERENCE slot (or unknown)
    return ok, bad


def _own_expressions(stmt) -> list:
    """The expressions a statement evaluates itself — its own fields and its clauses'
    conditions — never the statements of its blocks, which are walked on their own."""
    out = list(expression_children(stmt))
    for v in child_values(stmt):
        for c in v if isinstance(v, list) else [v]:
            if is_clause_node(c):
                out.extend(expression_children(c))
    return out


def _unbound_reads(expr, parent, field: str, ok: set, out: list) -> None:
    """Every slot read under `expr` that is not a binding, with the use it is put to.
    `parent` is the node holding `expr` and `field` the name it holds it under."""
    if expr is None:
        return
    if _is_slot_read(expr):
        if expr.nid not in ok:
            out.append((expr, _use_of(parent, field)))
        if isinstance(expr, IndexExpr):  # `$=[i]`: its index is an ordinary expression
            for ix in _index_children(expr):
                _unbound_reads(ix, expr, "index", ok, out)
        return
    for f in dataclasses.fields(expr):
        if f.name in LEAF_FIELDS or (type(expr).__name__, f.name) in EXCLUDED_FIELDS:
            continue  # the same skips as `child_values`
        v = getattr(expr, f.name, None)
        for c in v if isinstance(v, list) else [v]:
            if is_expression_node(c):
                _unbound_reads(c, expr, f.name, ok, out)


def _use_of(parent, field: str) -> str:
    """The situation key for a slot read held by `parent` under `field`."""
    if isinstance(parent, ReturnStmt):
        return "return"
    if field == "obj" and isinstance(parent, (MethodCallExpr, FieldAccess, IndexExpr)):
        return "member"  # `$=->m()`, `$=.f`, `$=[k]` on its value
    if isinstance(parent, (BinaryExpr, UnaryExpr, IsValidExpr, IsStatusExpr)):
        return "operand"
    if field == "args":
        return "argument"
    return "other"


def _check_slot_is_bound(stmt, tracker, source_file: str) -> None:
    """E6109 for every `$=` in `stmt` that is not a binding of it."""
    decl = getattr(tracker, "decl", None)
    ok, bad = _bound_slot_reads(stmt, decl)
    found: list = list(bad)
    skip = ok | {r.nid for r, _s in bad}
    for e in _own_expressions(stmt):
        if isinstance(stmt, ReturnStmt) and _is_slot_read(e):
            _unbound_reads(e, stmt, "value", skip, found)
        else:
            _unbound_reads(e, None, "", skip, found)
    for read, situation in found:
        _fire_unbound(read, situation, decl, source_file)


def _fire_unbound(read, situation: str, decl, source_file: str) -> None:
    line = getattr(read, "line", 0) or 0
    col = getattr(read, "col", 0) or 0
    token = read.obj if isinstance(read, IndexExpr) else read
    line = line or getattr(token, "line", 0) or 0
    col = col or getattr(token, "col", 0) or 0
    spelled = ("$=[%d]" % _slot_index_of(read)) if isinstance(read, IndexExpr) else "$="
    if situation == "owned_borrow":
        detail = (
            f"write `{_slot_spelling(decl, _slot_index_of(read))} v := {spelled}` and borrow `v`"
        )
    else:
        detail = f"write `{_slot_spelling(decl, _slot_index_of(read))} v := {spelled}` and use `v`"
    if ces._ces:
        ces._ces.report_error(
            6109, source_file, line, col, detail=detail, situation=situation, at=read
        )
        return
    raise ValueError(
        f"line {line}: `{spelled}` is typeless — bind it to a local "
        f"before using it ({situation}). See E6109."
    )


def _fire_scope_error(kind, line, source_file, at=None) -> None:
    """E6053 — a pipe-result token outside any qualifying block.

    SPANS PROTOCOL: `at` is the offending token itself — the `$=` / `$!` / `$#`,
    or the `$=[i]` IndexExpr wrapping one. It is the whole subject of the
    diagnostic, and without it the report rendered as a bare point: no caret on
    the token that is out of scope, in a method that may contain several."""
    if ces._ces:
        ces._ces.report_fatal(
            6053, source_file, line, (getattr(at, "col", 0) or 0) if at is not None else 0, at=at
        )
    label = {"slot": "$=", "status": "$!", "errcode": "$#"}.get(kind, "$=")
    raise ValueError(
        f"line {line}: '{label}' is only valid on the RHS "
        f"inside the THEN / ELSE / WHILE-DO body of a "
        f"method-call condition. See E6053."
    )


# Which arm each token family may be read on. `$=`/`$RETURNED` is the success
# slot; `$!`/`$#` (and their `$ERR_MESSAGE`/`$ERR_CODE` aliases, which share
# token kind per I.M.i(c.i)) are the failure STATUS's message and code.
_TOKEN_ARM = {"slot": "success", "status": "failure", "errcode": "failure"}
_ARM_SITUATION = {
    "slot": "success_token_in_failure_arm",
    "status": "failure_token_in_success_arm",
    "errcode": "failure_token_in_success_arm",
}


def _check_token_arm(expr, tracker, line, source_file) -> None:
    """E6053 when a pipe token is read on the wrong side of the pipe-XOR.

    Silent when the arm is unknown — `tracker` is None (already reported as the
    out-of-scope case) or carries no `arm`. A missing arm must never invent a
    verdict: this pass hands inherited trackers down through non-qualifying
    control flow, and guessing "success" there would fire on correct code."""
    if tracker is None:
        return
    arm = getattr(tracker, "arm", None)
    if arm is None:
        return
    kind = str(getattr(expr, "kind", "") or "")
    want = _TOKEN_ARM.get(kind)
    if want is None or want == arm:
        return
    # E6053's catalog Example/Corrected teach the OUT-OF-SCOPE case ("move it
    # inside the block"), which misreads here — the token IS inside the block,
    # just on the wrong side. The catalog carries one example per code, so the
    # arm-specific remedy rides in `detail`.
    # Short by house style (corpus median 6 words): name the arm and the token
    # that IS readable here. Both ran to ~33 words explaining the model, which
    # is the situation message's job, not the per-site detail's.
    if arm == "failure":
        detail = "this is the FAILURE arm — read `$!` or `$#`"
    else:
        detail = "this is the SUCCESS arm — read `$=` here"
    if ces._ces:
        ces._ces.report_fatal(
            6053,
            source_file,
            line,
            getattr(expr, "col", 0) or 0,
            detail=detail,
            situation=_ARM_SITUATION.get(kind),
            at=expr,
        )


def _index_children(expr) -> list:
    """The subscript expressions of an index node, for BOTH shapes: a 1-D
    `IndexExpr` carries `index` (singular), an N-D multi-index carries `indices`.
    Every caller here previously read only `indices`, which silently returned
    nothing for the 1-D form."""
    ixs = getattr(expr, "indices", None)
    if ixs:
        return list(ixs)
    one = getattr(expr, "index", None)
    return [one] if one is not None else []


def _vouch_token(pctx, token, read: bool) -> None:
    """The positive branch (Phase 9 of 11, step 4): the token sits inside an
    IF-pipe and on its arm (E6053); a success-slot read is its slot's first (E6061).
    A read the slot-binding rule refuses (E6109) stops the build at its own report."""
    program = (pctx or {}).get("program")
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    entry = ledger.entry_of(token)
    # A status token (`$!`, `$#`) is a re-readable value, never the consumed success
    # slot, so READ_ONCE holds of it vacuously; a slot read here is its first (E6061
    # refuses a second, fatally).
    claims = [owed.PIPE_RESULT_IN_IF_PIPE, owed.PIPE_SUCCESS_READ_ONCE]
    for claim in claims:
        if entry.owes(claim.name):
            vouch(program, token, claim, "pipe_caller")


def _note_success_read(tracker, slot_idx, line, source_file) -> None:
    """Record a read of success slot `slot_idx` in the current pipe block;
    fire E6061 if that slot was already read (it is move-consumed on the
    first read)."""
    if slot_idx in tracker:
        if ces._ces:
            ces._ces.report_fatal(6061, source_file, line, 0)
        raise ValueError(
            f"line {line}: the pipe success value (slot {slot_idx}) is "
            f"read a second time; it is consumed on first read. Bind it "
            f"to a local on the first read. See E6061."
        )
    tracker.add(slot_idx)


def _walk_expr(expr, tracker, source_file: str, pctx=None) -> None:
    """Recurse through `expr`. Fire E6053 for a pipe-result token outside a
    qualifying scope, and E6061 for a second read of a success slot."""
    if expr is None:
        return
    # `$=[i]` parses as IndexExpr over a `kind="slot"` PipeResultExpr. Treat
    # it as a read of success slot `i` (default 0 when the index isn't an
    # int literal) so it shares the slot-read accounting with bare `$=`.
    _ix_obj = getattr(expr, "obj", None)
    # BIND then test. `isinstance(getattr(...), T)` narrows the TEMPORARY, so
    # `expr.obj.kind` was still an attribute read on `object`.
    if (
        isinstance(expr, IndexExpr)
        and isinstance(_ix_obj, PipeResultExpr)
        and _ix_obj.kind == "slot"
    ):
        line = getattr(expr.obj, "line", 0) or getattr(expr, "line", 0) or 0
        if tracker is None:
            _fire_scope_error("slot", line, source_file, at=expr)
        # `IndexExpr` carries `index` (SINGULAR) — `indices` is the N-D node's
        # field. Reading `indices` here always yielded None → `[]` → slot_idx 0
        # for EVERY `$=[i]`, so `$=[0]` followed by `$=[1]` looked like two reads
        # of slot 0 and fired E6061. `$=[1]` therefore never worked at all; the
        # `or []` idiom swallowed the mismatch silently. This is load-bearing now
        # that `Dictionary.remove()` RETURNS `(K removedKey, V removedValue |
        # STATUS)` — reading both halves via the pipe form is its normal use.
        ixs = _index_children(expr)
        slot_idx = ixs[0].value if (ixs and isinstance(ixs[0], INTEGER_LITERALS)) else 0
        _note_success_read(tracker, slot_idx, line, source_file)
        _vouch_token(pctx, _ix_obj, read=True)
        if ixs and isinstance(ixs[0], INTEGER_LITERALS):
            _vouch_slot_types(expr, tracker, pctx, only=slot_idx)
            _vouch_slot_types(_ix_obj, tracker, pctx)
            _vouch_slot_subscript(expr, tracker, pctx, slot_idx)
        for ix in ixs:
            _walk_expr(ix, tracker, source_file, pctx)
        return
    if isinstance(expr, PipeResultExpr):
        line = getattr(expr, "line", 0) or 0
        if tracker is None:
            _fire_scope_error(expr.kind, line, source_file, at=expr)
        # THE ARM CHECK (I.M.i(c), 2026-09-02). Being inside a qualifying block
        # is necessary but NOT sufficient: the call populated exactly one side,
        # so a token belonging to the other side reads a slot never written.
        # Until this landed, `IF f() THEN {…} ELSE { x := $RETURNED }` compiled
        # clean and handed back a default value — `0` from a `find`, which is a
        # VALID index, so a failed search read as a hit at position 0.
        _check_token_arm(expr, tracker, line, source_file)
        # Only the success slot (`$=` / `$RETURNED`) is move-consumed; the
        # status slot (`$!` / `$#`) is a re-readable value, so it is exempt.
        if expr.kind == "slot":
            _note_success_read(tracker, 0, line, source_file)
            _vouch_slot_types(expr, tracker, pctx)
        _vouch_token(pctx, expr, read=expr.kind == "slot")
        return
    # Composite expressions — recurse.
    if isinstance(expr, BinaryExpr):
        _walk_expr(expr.left, tracker, source_file, pctx)
        _walk_expr(expr.right, tracker, source_file, pctx)
        return
    if isinstance(expr, UnaryExpr):
        _walk_expr(expr.expr, tracker, source_file, pctx)
        return
    if isinstance(expr, FieldAccess):
        _walk_expr(expr.obj, tracker, source_file, pctx)
        return
    if isinstance(expr, MethodCallExpr):
        _walk_expr(expr.obj, tracker, source_file, pctx)
        for a in expr.args or []:
            _walk_expr(a, tracker, source_file, pctx)
        return
    if isinstance(expr, IndexExpr):
        _walk_expr(expr.obj, tracker, source_file, pctx)
        for ix in _index_children(expr):
            _walk_expr(ix, tracker, source_file, pctx)
        return
    if isinstance(expr, (IsValidExpr, IsStatusExpr)):
        _walk_expr(expr.expr, tracker, source_file, pctx)
        return
    if isinstance(expr, ArrayLit):
        for el in expr.elements or []:
            _walk_expr(el, tracker, source_file, pctx)
        return
    if isinstance(expr, CreateExpr):
        for a in getattr(expr, "args", None) or []:
            _walk_expr(a, tracker, source_file, pctx)
        return
    # Every other expression — a STATUS literal's message and code, a conversion,
    # an N-D subscript, a DUPLICATE — through its children, read off its fields:
    # the hand-picked list above missed them, so `FAILURE($!)` on the success arm
    # escaped E6053 (gh #555).
    from compiler.analyze.control_flow_scope import expression_children

    for child in expression_children(expr):
        _walk_expr(child, tracker, source_file, pctx)


def _is_qualifying_condition(cond) -> bool:
    """A qualifying condition is one of:
      - a method-call expression,
      - a `NOT <method-call>` unary,
      - a left-associative `AND`-chain whose rightmost leaf is a
        method-call (or NOT-wrapped method-call).

    OR-chains and method-calls embedded in the middle of an AND-chain
    are intentionally NOT qualifying — short-circuit evaluation can
    skip the call, leaving `$=` / `$!` reading an uninitialised temp.
    Restricting to the rightmost-AND-leaf form guarantees the pipe-call
    runs precisely on the path that takes the THEN branch."""
    if cond is None:
        return False
    if isinstance(cond, MethodCallExpr):
        return True
    # V1 Part F piece 4: a fallible conversion `x AS T` / `x INTO T` (RETURNS
    # (T | STATUS)) is a pipe-XOR producer too, consumed via `$=` / `$RETURNED`
    # in the THEN/ELSE body — mirrors the emitter's _pipe_convert_leaf_or_none.
    # (Recognised structurally as any ConvertExpr; whether it is actually
    # fallible is resolved at emit against the conversion registry.)
    if isinstance(cond, ConvertExpr):
        return True
    # IndexExpr `arr[i]` lowers to `arr->subscript(i)` — when subscript
    # is a pipe-XOR method on the receiver class (Array, etc.), the
    # IndexExpr IS a qualifying pipe-call condition. The analyzer
    # mirrors the emitter's `_pipe_call_method_or_none` extension.
    if isinstance(cond, IndexExpr):
        return True
    if isinstance(cond, UnaryExpr) and getattr(cond, "op", "") in ("NOT", "!"):
        return isinstance(cond.expr, (MethodCallExpr, IndexExpr, ConvertExpr))
    if isinstance(cond, BinaryExpr) and getattr(cond, "op", "") in ("AND", "&&"):
        return _is_qualifying_condition(cond.right)
    return False


# ─────────────────────────────────────────────────────────────────────────────
# E6064 — pipe-shaped call result used directly as a value.
#
# A pipe-XOR method (`RETURNS (value | STATUS)`) yields a mutually-exclusive
# pair, NOT a plain value. The only legitimate uses are:
#   - a bare statement that discards the result (`Stdio->printline(...)`),
#   - the rightmost pipe-leaf of an `IF`/`WHILE` condition, consumed via
#     `$=` / `$!` inside the qualifying body.
# Any other position — a VarDecl/assignment RHS, a call argument, an
# operator operand, a `RETURN` value — flows the pipe tuple into a value
# slot and is ill-typed. This walk fires E6064 at each such site.
#
# The check is deliberately scoped to direct `MethodCallExpr` nodes. The
# `IndexExpr` form (`arr[i]`, which lowers to a pipe-XOR `subscript`) is
# excluded — `x := arr[i]` is pervasive and its consumption story is the
# IndexExpr-as-pipe-condition path, a separate (and far riskier) surface.
# ─────────────────────────────────────────────────────────────────────────────


def _is_pipe_xor_call(call, tables, expr_types) -> bool:
    """True when `call` resolves to a method whose return is pipe-XOR.

    THE POLARITY OF A FAILED RESOLUTION IS THIS FUNCTION'S WHOLE CONTRACT: it
    answers False both for "resolved, not a pipe" and for "could not resolve",
    because its caller (E6064) fires on True and must never fire on a call it
    did not understand. A caller that fires on FALSE cannot use it — it would
    report every unresolvable call. `_call_pipe_candidates` below is the
    three-valued form for those callers; this stays exactly as it was.
    """
    cands = _call_pipe_candidates(call, tables, expr_types)
    return cands is not None and all(bool(getattr(mm, "return_is_pipe", False)) for mm in cands)


# The two static operations on `opaque[T]` (I.D.v(b)), as the candidates
# `_call_pipe_candidates` reports: only `return_is_pipe` is read.
_OPAQUE_STATIC_SHAPES = {
    "wrap": (types.SimpleNamespace(name="wrap", return_is_pipe=False),),
    "unwrap": (types.SimpleNamespace(name="unwrap", return_is_pipe=True),),
}


def _call_pipe_candidates(call, tables, expr_types):
    """The same resolution, three-valued: the surviving method candidates, or
    None when the call could not be resolved at all (a FOREIGN bind, an
    unresolved receiver, a name this pass cannot see). None means DON'T KNOW and
    every caller must treat it as such.

    Extracted 2026-09-22 unchanged from `_is_pipe_xor_call`, whose docstring
    follows and still describes the resolution exactly.

    True when `call` (a MethodCallExpr) resolves to a method whose return
    is pipe-XOR (`return_is_pipe`). Resolves the receiver type from the
    Phase-1 `expr_types` side table, then looks the method up on the
    receiver's class/interface declaration.

    NOT the universal resolver's question, and deliberately so (measured
    2026-08-31, P6 spike: 2,852 agreements, ZERO disagreements either way, 145
    resolver declines). `resolve_callee` answers "which overload does this call
    BIND" — it discriminates on argument types and declines when it cannot. This
    asks "is EVERY candidate of this name pipe-shaped", an over-approximation
    that exists so E6064 never fires on a call that might bind a plain overload.
    Routing it through the resolver would trade 145 correct conservative answers
    for declines and gain nothing: the resolver never finds a pipe-shaped callee
    this one misses. The two live side by side on purpose.

    Overload-aware and deliberately conservative: a name like `toInt64` can
    mix a pipe-XOR overload (`toInt64(String) → (int64 | STATUS)`) with
    plain ones (`toInt64(int32) → int64`). Without full argument-type
    overload resolution, we narrow by arity (param count) and fire ONLY
    when EVERY surviving candidate is pipe-XOR — so a call that could bind
    a plain overload never false-fires. Any unresolved leg returns False
    (no fire); the check trades some true positives for zero over-firing."""
    if tables is None or expr_types is None:
        return None
    obj = getattr(call, "obj", None)
    # `opaque[T]->wrap` / `->unwrap` have no class to look up: the kernel's
    # `opaque` is a hand-written PRIMITIVE that is never published. Their
    # shapes are fixed by I.D.v(b) — `unwrap` is pipe-XOR, `wrap` is not.
    # Any other name is E2104's to report; this answers DON'T KNOW for it.
    if type(obj).__name__ == "OpaqueReceiver":
        shapes = _OPAQUE_STATIC_SHAPES.get(call.method)
        return list(shapes) if shapes is not None else None
    recv_t = resolved_of(expr_types, obj) if obj is not None else None
    if recv_t is None or not head_name(recv_t):
        return None
    # Array / primitive receivers: their only pipe method (`subscript`) is
    # reached via IndexExpr, which this check intentionally excludes.
    if is_dynamic_array(recv_t):
        return None
    decl = None
    if hasattr(tables, "lookup_class"):
        decl = tables.lookup_class(head_name(recv_t))
    if decl is None and hasattr(tables, "lookup_interface"):
        decl = tables.lookup_interface(head_name(recv_t))
    if decl is None:
        return None
    by_name = [
        mm for mm in getattr(decl, "methods", []) if getattr(mm, "name", None) == call.method
    ]
    # INHERITED METHODS COUNT (2026-09-16). This read `decl.methods` alone, so a
    # pipe-shaped method reached through EXTENDS was invisible and E6064 stayed
    # silent on exactly the shape it exists to catch:
    #
    #   CLASS Stack[T] EXTENDS Array[T]
    #   Array.remove(int64) RETURNS (T removed | STATUS status)   -- a PIPE
    #   Stack.popLast:  value := remove(.length - 1)              -- used as a VALUE
    #
    # With no diagnostic, the assignment lowered as if `remove` returned the
    # element, emitted `value = this->remove(...)`, and the developer met it as
    # clang's "no viable overloaded '='" inside a template instantiation two
    # files away.
    #
    # Bare names on each hop: `extends` keeps a generic parent's argument list
    # (`Array<T>`) while the class tables are keyed on the declared name. The
    # ARGUMENTS do not matter here — this asks only "is this method pipe-shaped",
    # which is a property of the declaration, not of an instantiation.
    if not by_name:
        _seen = {getattr(decl, "name", None)}
        _cur = decl
        while not by_name:
            # Only a CLASS climbs: an interface's EXTENDS is a list of contracts.
            _parent = class_parent_ref(_cur) if type(_cur).__name__ == "ClassDecl" else None
            if _parent is None:
                break
            # The parent's `(name, module)` key (M1: an instance stays whole),
            # resolved by module (Phase 8 of 11, step 6b).
            _parent_key = edge_table_key(_cur, _parent, tables)
            if not _parent_key[0] or _parent_key in _seen:
                break
            _seen.add(_parent_key)
            _cur = tables.lookup_class(_parent_key) or (
                tables.lookup_interface(_parent_key)
                if hasattr(tables, "lookup_interface")
                else None
            )
            if _cur is None:
                break
            by_name = [
                mm
                for mm in getattr(_cur, "methods", [])
                if getattr(mm, "name", None) == call.method
            ]
    if not by_name:
        return None
    nargs = len(getattr(call, "args", None) or [])
    cands = [mm for mm in by_name if len(getattr(mm, "params", None) or []) == nargs]
    if not cands:
        # No arity match (e.g. a defaulted/variadic shape we don't model) —
        # fall back to all same-named overloads and stay conservative.
        cands = by_name
    return cands


def _fire_value_use(call, source_file, fallback_line: int = 0) -> None:
    """E6064 — a pipe-shaped call's result used directly as a value. The
    `print`/`printline` shorthand synthesises a line-0 MethodCallExpr, so
    fall back to the enclosing statement's line for the report."""
    line = (getattr(call, "line", 0) or 0) or fallback_line
    method = getattr(call, "method", "<call>")
    if ces._ces:
        # SPANS (2026-09-16): reported at col 0 with no `at=`, so a developer got
        # `file:140:0` and no caret for a diagnostic whose remedy rewrites the
        # very expression it is pointing at. The detail names the METHOD because
        # the call may be one of several on the line.
        ces._ces.report_fatal(
            6064,
            source_file,
            line,
            getattr(call, "col", 0) or 0,
            detail=(
                f"`{method}` returns a pipe — a success value "
                f"OR a STATUS — so its result is not a value"
            ),
            at=call,
        )
    raise ValueError(
        f"line {line}: the result of pipe-shaped '{method}' cannot be used "
        f"directly as a value; consume it with "
        f"IF {method}(...) THEN {{ x := $= }}. See E6064."
    )


def _cond_pipe_leaf(cond):
    """The single MethodCallExpr that is the legitimate pipe-leaf of `cond`
    (rightmost AND-leaf, NOT-unwrapped) — mirrors `_is_qualifying_condition`
    / the emitter's `_pipe_call_method_or_none`. Returns None when the leaf
    isn't a bare method call (e.g. an IndexExpr or a non-call expression)."""
    from compiler.common.pipe_shapes import pipe_cond_leaf

    target = pipe_cond_leaf(cond)
    return target if isinstance(target, MethodCallExpr) else None


def _cond_consume_leaf(cond):
    """The node that is the LEGAL pipe producer of `cond` — a bare method call
    OR a fallible `AS`/`INTO` conversion (rightmost AND-leaf, NOT-unwrapped).

    Distinct from `_cond_pipe_leaf`, which narrows to a MethodCallExpr because
    its caller (`_cond_pipe_call_info`) asks a question only a CALL can answer —
    which overload binds. The value-position walk asks a different question: is
    this node the one place a pipe-XOR producer is allowed to stand. A fallible
    conversion and a fallible call are the same SHAPE (I.D.viii(b) — the pipe-XOR
    of I.M.i), so they get the same exemption, which is why the two helpers
    accept different node sets over the one shared walk.
    """
    from compiler.common.pipe_shapes import pipe_cond_leaf

    target = pipe_cond_leaf(cond)
    return target if isinstance(target, (MethodCallExpr, ConvertExpr)) else None


def _fire_convert_value_use(expr, source_file, fallback_line: int = 0) -> None:
    """E6064 — a FALLIBLE conversion's result used directly as a value.

    Same code, same rule, different producer: I.D.viii(d) makes the declared
    RETURN SHAPE the fallibility marker, so `RETURNS (T | STATUS)` on an
    `OPERATOR AS|INTO` yields the pipe-XOR pair of I.M.i and (e) requires it be
    consumed as the condition of an `IF`/`WHILE`. Before this fired, a fallible
    `INTO` in a value position was admitted by the analyzer and clang met it as
    `no viable conversion from '_EvTuple<char32_t, _EvStatus>' to 'char32_t'`.
    """
    line = (getattr(expr, "line", 0) or 0) or fallback_line
    kind = getattr(expr, "kind", "INTO")
    tgt = getattr(getattr(expr, "target", None), "name", None) or "<type>"
    if ces._ces:
        ces._ces.report_fatal(
            6064,
            source_file,
            line,
            getattr(expr, "col", 0) or 0,
            detail=(
                f"`{kind} {tgt}` is a FALLIBLE conversion — it "
                f"returns a success value OR a STATUS "
                f"(I.D.viii(d)), so its result is not a value"
            ),
            at=expr,
        )
    raise ValueError(
        f"line {line}: the result of the fallible conversion "
        f"'{kind} {tgt}' cannot be used directly as a value; consume it with "
        f"IF x {kind} {tgt} THEN {{ {tgt} v := $RETURNED }}. See E6064."
    )


def _vwalk_stmts(stmts, program, tables, expr_types, source_file: str) -> None:
    if not stmts:
        return
    for s in stmts:
        _vwalk_stmt(s, program, tables, expr_types, source_file)


def _vwalk_stmt(stmt, program, tables, expr_types, source_file: str) -> None:
    """Dispatch per statement kind, classifying each expression slot as a
    value position (E6064 fires on a pipe call there) or a legal
    discard/consume position (exempt). The statement's own line is threaded
    into the expr walk as the fallback report line (synthetic `printline`
    calls carry line 0)."""
    ln = getattr(stmt, "line", 0) or 0
    # IF / WHILE: the condition's rightmost pipe-leaf is the legal consume
    # site; everything else in the condition is a value position. Bodies
    # recurse unchanged.
    if isinstance(stmt, IfStmt):
        ic = getattr(stmt, "if_clause", None)
        if ic is not None:
            _vwalk_cond(ic.cond, program, tables, expr_types, source_file, ln)
            _vwalk_stmts(ic.body, program, tables, expr_types, source_file)
        for ec in getattr(stmt, "elif_clauses", None) or []:
            _vwalk_cond(ec.cond, program, tables, expr_types, source_file, ln)
            _vwalk_stmts(ec.body, program, tables, expr_types, source_file)
        if getattr(stmt, "else_body", None):
            _vwalk_stmts(stmt.else_body, program, tables, expr_types, source_file)
        return
    if isinstance(stmt, WhileStmt):
        _vwalk_cond(getattr(stmt, "cond", None), program, tables, expr_types, source_file, ln)
        _vwalk_stmts(getattr(stmt, "body", None) or [], program, tables, expr_types, source_file)
        return
    # Bare call statement — the result is discarded (the legal
    # `Stdio->printline(...)` fire-and-forget form). Only its arguments are
    # value positions.
    if isinstance(stmt, ExprStmt):
        # A top-level method-call expression statement discards its result,
        # so the outermost call is NOT a value use; its arguments still are.
        _vwalk_expr(
            getattr(stmt, "expr", None), program, tables, expr_types, source_file, False, None, ln
        )
        return
    if isinstance(stmt, MultiAssignStmt):
        # E6078 — multi-assign is NOT a legal way to consume a pipe-XOR.
        #
        # It USED to be documented as "the second legal pipe-consume form", and
        # that is exactly the bug: multi-assign binds EVERY slot unconditionally,
        # but a pipe-XOR populates only ONE side. On the FAILURE path it binds
        # slots the callee never wrote — for a REFERENCE slot that is a NULL, and
        # the deref happens BEFORE the STATUS is even read. Both
        # `dateTimeHashableSmoke` and `decimal128Smoke` SIGSEGV'd this way on a
        # DELIBERATE miss. The IF form is null-safe by construction.
        _rhs = getattr(stmt, "rhs", None)
        if isinstance(_rhs, MethodCallExpr) and _is_pipe_xor_call(_rhs, tables, expr_types):
            _line = getattr(_rhs, "line", 0) or ln or 0
            _m = getattr(_rhs, "method", "<call>")
            if ces._ces:
                ces._ces.report_fatal(
                    6078,
                    source_file,
                    _line,
                    0,
                    detail=(
                        f"`{_m}(...)` returns pipe-XOR, so multi-assign would "
                        f"bind its value slot(s) even on the FAILURE path "
                        f"(an unpopulated slot). Consume it with "
                        f"`IF {_m}(...) THEN {{ x := $RETURNED }}`"
                    ),
                )
            raise ValueError(
                f"line {_line}: pipe-XOR result of '{_m}' consumed by multi-assign. See E6078."
            )
        _vwalk_expr(_rhs, program, tables, expr_types, source_file, False, None, ln)
        return
    # FOR-IN / MATCH — iterable / scrutinee / arm conditions are value
    # positions; bodies recurse.
    if isinstance(stmt, ForInStmt):
        _vwalk_expr(
            getattr(stmt, "iterable", None),
            program,
            tables,
            expr_types,
            source_file,
            True,
            None,
            ln,
        )
        _vwalk_stmts(getattr(stmt, "body", None) or [], program, tables, expr_types, source_file)
        return
    if isinstance(stmt, MatchStmt):
        # `expr`, not `scrutinee`; and the NONE body (Phase 7 of 11, step 12).
        _vwalk_expr(
            getattr(stmt, "expr", None), program, tables, expr_types, source_file, True, None, ln
        )
        for arm in getattr(stmt, "when_clauses", None) or []:
            if isinstance(getattr(arm, "body", None), list):
                _vwalk_stmts(arm.body, program, tables, expr_types, source_file)
        if isinstance(getattr(stmt, "none_body", None), list):
            _vwalk_stmts(stmt.none_body, program, tables, expr_types, source_file)
        return
    # Every other statement's expressions are value positions and its blocks are
    # walked, both derived from its fields. Only IF and WHILE consume a pipe as a
    # condition (I.M.i); the named lists this replaces never looked at an UNTIL or
    # DO-WHILE condition, a REPEAT count or a SYNCHRONIZED mutex, and never entered
    # VALUE MATCH, WHEN or RECOVER arms (Phase 7 of 11, step 12).
    for e in expression_children(stmt):
        _vwalk_expr(e, program, tables, expr_types, source_file, True, None, ln)
    for block in statement_blocks(stmt):
        _vwalk_stmts(block, program, tables, expr_types, source_file)
    # DEAD-CANDIDATE 2026-10-08 — the MATCH branch and named-field tail replaced above.
    # if isinstance(stmt, MatchStmt):
    #     _vwalk_expr(getattr(stmt, "scrutinee", None),
    #                 program, tables, expr_types, source_file, True, None, ln)
    #     for arm in (getattr(stmt, "when_clauses", None) or []):
    #         cond = getattr(arm, "cond", None)
    #         if cond is not None:
    #             _vwalk_expr(cond, program, tables, expr_types, source_file, True, None, ln)
    #         body = getattr(arm, "body", None)
    #         if isinstance(body, list):
    #             _vwalk_stmts(body, program, tables, expr_types, source_file)
    #     return
    # # Generic value-bearing statement slots (VarDecl.init, AssignStmt.expr,
    # # ReturnStmt.expr, THROW message, indexed-assign target/rhs, …) — all
    # # value positions.
    # for attr in ("expr", "init", "rhs", "scrutinee", "message",
    #              "from_expr", "to_expr", "step", "target"):
    #     e = getattr(stmt, attr, None)
    #     if e is not None and not isinstance(e, list):
    #         _vwalk_expr(e, program, tables, expr_types, source_file, True, None, ln)
    # for attr in ("args", "values", "exprs"):
    #     items = getattr(stmt, attr, None)
    #     if items:
    #         for e in items:
    #             _vwalk_expr(e, program, tables, expr_types, source_file, True, None, ln)
    # # Recurse into any block-bearing fallback.
    # for attr in ("body", "then_body", "else_body", "stmts",
    #              "block", "finally_body"):
    #     items = getattr(stmt, attr, None)
    #     if isinstance(items, list):
    #         _vwalk_stmts(items, program, tables, expr_types, source_file)


def _vwalk_cond(cond, program, tables, expr_types, source_file: str, line: int = 0) -> None:
    """Walk an IF/WHILE condition as a value context, exempting the single
    rightmost pipe-leaf call (the legal consume site)."""
    if cond is None:
        return
    exempt = _cond_consume_leaf(cond)
    _check_cond_is_boolean(cond, exempt, program, tables, expr_types, source_file, line)
    _vwalk_expr(cond, program, tables, expr_types, source_file, True, exempt, line)


# Types that legitimately stand between an IF/WHILE and its THEN. `boolean` is
# the rule; `STATUS` is the rule too, because SUCCESS/FAILURE ARE TRUE/FALSE —
# that auto-conversion is what lets the pipe idiom satisfy a boolean-only rule
# rather than be an exception to it.
_COND_OK: frozenset = frozenset({"boolean", "STATUS"})


def _cond_leaf_is_not_pipe(leaf, program, tables, expr_types) -> bool:
    """True only when `leaf` is POSITIVELY KNOWN not to be pipe-XOR-shaped.

    The name is the contract. This decides whether to REPORT, so "don't know"
    has to answer False — the opposite of `_is_pipe_xor_call`, which reports on
    True and folds "don't know" into False. Getting that backwards is not
    theoretical: the first cut of this check called `_is_pipe_xor_call` and read
    its False as "not a pipe", which made every call it could not resolve a
    false refusal. `kernel/src/File.ev:124` — `IF FOREIGN::open(.path, flags,
    mode) THEN { .fd = $RETURNED }` — was the one site in the whole kernel that
    caught it, and it is not an int-as-truthy at all: a FOREIGN bind with an
    error convention IS pipe-shaped, and `$RETURNED` is its success slot. The
    resolver simply cannot see a FOREIGN declaration.

    A conversion is different and needs no resolution: `is_fallible` is a stamp
    `expr_diagnostics` already left after binding this very use site against the
    registry, so its absence is an answer rather than a silence.
    """
    if isinstance(leaf, ConvertExpr):
        return not getattr(leaf, "is_fallible", False)
    if isinstance(leaf, MethodCallExpr):
        # A FOREIGN call resolves against the bind table, not the class tables —
        # `FOREIGN::open(...)` is `MethodCallExpr(VarRef("FOREIGN"), "open")` and
        # has no receiver type, so the ordinary resolver declines it and the
        # blanket "unresolved -> silent" below would exempt every FOREIGN call in
        # a condition. That is the `if (fd)` C idiom this rule exists to kill, so
        # it is answered here instead. Since 2026-09-22 a binding's pipe-ness is
        # SPELLED on its RETURNS list, so this is the same `|` test as everywhere
        # else rather than special knowledge about SETS_ERRNO.
        obj = getattr(leaf, "obj", None)
        if isinstance(obj, VarRef) and getattr(obj, "name", None) == "FOREIGN":
            for fd in getattr(program, "foreigns", None) or []:
                if getattr(fd, "name", None) == leaf.method:
                    return not getattr(fd, "return_is_pipe", False)
            return False  # undeclared — E2092's to report, not ours
        cands = _call_pipe_candidates(leaf, tables, expr_types)
        if cands is None:
            return False  # unresolved — not ours to judge
        return not any(bool(getattr(mm, "return_is_pipe", False)) for mm in cands)
    return False


def _check_cond_is_boolean(
    cond, leaf, program, tables, expr_types, source_file: str, line: int
) -> None:
    """E2149 for a CALL or CONVERSION condition that produces neither a boolean
    nor a pipe.

    Brian's rule, 2026-09-22: "every IF, ELSE IF, or WHILE must be followed by an
    expression that evaluates into a boolean" — with no exception for the pipe,
    which SATISFIES the rule via STATUS -> TRUE/FALSE rather than escaping it.

    `octet_diagnostics` owns that rule and already enforces it, but it returns
    early on four node classes — ConvertExpr, MethodCallExpr, IndexExpr,
    MultiIndexExpr — because a pipe is typed by its SUCCESS SLOT, so the type
    alone cannot tell `IF list->at(0) THEN` (a pipe whose slot is int32) from
    `IF obj->count() THEN` (a plain int32). That exemption asks the wrong
    question: WHAT KIND OF NODE is this, when the question is DOES THIS PRODUCE
    A PIPE. So a total conversion got a pipe's free pass and reached clang as a
    `$=` destructure of a value with no halves (`no matching function for call
    to '_EvGet'` — Phase 8 family #2, the eight `IF <int> AS decimal128 THEN`
    rows), and `IF obj->count() THEN` was admitted outright.

    The check lives HERE, not there, because this pass is the one that knows
    which overload bound and whether a conversion resolved fallible, and that
    knowledge arrives two passes after `octet_diagnostics` runs. It covers only
    the node classes that pass waves through, so the two never double-report.

    NOT YET COVERED: `IndexExpr`/`MultiIndexExpr`. Whether `IF xs[i] THEN` is a
    pipe depends on whether the container declares a fallible `subscript` — a
    resolution this function does not do, and guessing would turn every
    plain-array test into a false refusal.
    """
    if leaf is None:
        return
    if not _cond_leaf_is_not_pipe(leaf, program, tables, expr_types):
        return  # a pipe, or unresolved — not a refusal here
    ct = resolved_of(expr_types, cond)
    name = head_name(ct) if ct is not None else None
    if name is None or is_dynamic_array(ct) or name in _COND_OK:
        return  # unresolved is another pass's to report
    if ces._ces:
        ces._ces.report_error(
            2149,
            source_file or "",
            getattr(cond, "line", 0) or line or 0,
            getattr(cond, "col", 0) or 0,
            at=cond,
            detail=f"this condition evaluates to `{name}`, not a boolean",
        )


def _vouch_consumed(program, call) -> None:
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    if ledger is not None and ledger.entry_of(call).owes(owed.CALL_PIPE_CONSUMED.name):
        vouch(program, call, owed.CALL_PIPE_CONSUMED, "pipe_caller")


def _vwalk_expr(
    expr, program, tables, expr_types, source_file: str, value_ctx: bool, exempt=None, line: int = 0
) -> None:
    """Recurse through `expr`. Fire E6064 on a pipe-shaped MethodCallExpr in
    a value position (`value_ctx` True) unless it is the exempt consume-leaf.
    A call's receiver and arguments are always value positions, so children
    recurse with `value_ctx=True` regardless of this node's context. `line`
    is the enclosing-statement fallback for the report."""
    if expr is None:
        return
    if isinstance(expr, MethodCallExpr):
        if value_ctx and expr is not exempt and _is_pipe_xor_call(expr, tables, expr_types):
            _fire_value_use(expr, source_file, line)
        elif _is_pipe_xor_call(expr, tables, expr_types):
            # The positive branch (Phase 9 of 11, step 4): a pipe call discarded
            # whole, or the one leaf an IF / WHILE consumes.
            _vouch_consumed(program, expr)
        _vwalk_expr(expr.obj, program, tables, expr_types, source_file, True, exempt, line)
        for a in expr.args or []:
            _vwalk_expr(a, program, tables, expr_types, source_file, True, exempt, line)
        return
    if isinstance(expr, ConvertExpr):
        # `is_fallible` is stamped by `expr_diagnostics._check_convert_expr`,
        # which resolved this very use site against the conversion registry. Read
        # rather than re-derived, so the position rule and the E2086/E2087/E2105
        # coherence rules can never disagree about which operator bound here.
        if value_ctx and expr is not exempt and getattr(expr, "is_fallible", False):
            _fire_convert_value_use(expr, source_file, line)
        # The SOURCE of a conversion is always a value position — a fallible
        # producer nested there is refused even when the conversion itself is
        # the legal condition leaf. (This branch is also why a pipe CALL inside
        # a conversion's source is now seen at all; the walk had no ConvertExpr
        # case, so it stopped at the conversion.)
        _vwalk_expr(
            getattr(expr, "value", None),
            program,
            tables,
            expr_types,
            source_file,
            True,
            exempt,
            line,
        )
        return
    if isinstance(expr, BinaryExpr):
        _vwalk_expr(expr.left, program, tables, expr_types, source_file, value_ctx, exempt, line)
        _vwalk_expr(expr.right, program, tables, expr_types, source_file, value_ctx, exempt, line)
        return
    if isinstance(expr, UnaryExpr):
        _vwalk_expr(expr.expr, program, tables, expr_types, source_file, value_ctx, exempt, line)
        return
    if isinstance(expr, FieldAccess):
        _vwalk_expr(expr.obj, program, tables, expr_types, source_file, True, exempt, line)
        return
    if isinstance(expr, IndexExpr):
        _vwalk_expr(expr.obj, program, tables, expr_types, source_file, True, exempt, line)
        for ix in _index_children(expr):
            _vwalk_expr(ix, program, tables, expr_types, source_file, True, exempt, line)
        idx = getattr(expr, "index", None)
        if idx is not None:
            _vwalk_expr(idx, program, tables, expr_types, source_file, True, exempt, line)
        return
    if isinstance(expr, (IsValidExpr, IsStatusExpr)):
        _vwalk_expr(expr.expr, program, tables, expr_types, source_file, True, exempt, line)
        return
    if isinstance(expr, ArrayLit):
        for el in expr.elements or []:
            _vwalk_expr(el, program, tables, expr_types, source_file, True, exempt, line)
        return
    if isinstance(expr, CreateExpr):
        for a in getattr(expr, "args", None) or []:
            _vwalk_expr(a, program, tables, expr_types, source_file, True, exempt, line)
        return
