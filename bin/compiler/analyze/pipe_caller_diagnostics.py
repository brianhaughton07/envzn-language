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
#   Part of the reference checker. Restricts the
#   pipe-result tokens `$=` and `$!` (and `$#`) to the body of a THEN /
#   ELSE / WHILE-DO arm whose enclosing condition is a method-call shape
#   the emitter can lower as a pipe-call. Anywhere else the tokens point
#   at an uninitialised temp and are rejected (E6053).
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body threading a `_PipeScope`
#   tracker. A fresh tracker opens when entering the THEN / ELIF / ELSE body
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
#   (`return_is_pipe == True`); that's an emit-time concern.
#
#   Runs on every module; no `language_version` gate applies.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_pipe_caller(program, index)              — public entry
#   _walk_stmts(stmts, tracker, source_file, pctx)    — recursive stmt walker
#   _walk_stmt(stmt, tracker, source_file, pctx)      — per-stmt dispatch
#   _walk_expr(expr, tracker, source_file, pctx)      — recursive expr walker
#   _is_qualifying_condition(cond)                    — condition shape test
#   _cond_consume_leaf(cond)                          — the legal pipe producer of a cond
#                                                       (call OR fallible conversion)
#   _fire_convert_value_use(expr, …)                  — E6064 for a fallible AS/INTO
# ─────────────────────────────────────────────────────────────────────────────
"""Pipe-caller `$=` / `$!` scope diagnostic (E6053).

Part of the reference checker. Validates that
the pipe-result tokens `$=` and `$!` only appear inside a qualifying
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
— and is checked elsewhere.

The pass also walks bodies linked off each statement (nested IFs,
loops, MATCH arms, etc.) so a `$=` deeply nested inside a qualifying
block is still accepted.

Runs on every module; no `language_version` gate applies.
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
    """Does:    checks the pipe-result tokens and pipe producers of every executable body: a token
             outside a qualifying THEN / ELSE / WHILE-DO body or on the wrong arm, a second read
             of a success slot, a `$=` used without being bound, a pipe-XOR producer (a call or a
             FALLIBLE `AS`/`INTO`, I.D.viii(e)) used as a value, and a non-boolean call or
             conversion condition; vouching the positive verdicts on the way.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index; tests/test_returns_family_reach.py.
    Expects: program: the analyzed Program, with symbols, resolved types and `callee_index`. index:
             the node index, or None to build one through index_for.
    Returns: nothing.
    Mutates: the program's verdict ledger, through the walks' vouches.
    Fails:   never quietly on its own; the walks decline what they cannot resolve.
    Errors:  E6053, E6061, E6109, E2149, E10096 (and the octet refusals) through _walk_stmts; E6064,
             E6078 and E2149 through _vwalk_stmts. See those for which are fatal.

    Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP — is
    walked. The file is the offending class's own, not the merged program's (empty for a
    multi-file build). No `language_version` gate is applied.
    """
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
    # CLEANUP — is walked. The file is the offending class's own, not the merged
    # program's (empty for a multi-file build).
    index = index_for(program, index, program_source)
    for _owner, c, body in executable_bodies(index):
        source_file = getattr(c, "source_file", "") or program_source
        pctx["class"] = c  # a `.field = $=` binding reads its field here
        _walk_stmts(body, None, source_file, pctx)
        _vwalk_stmts(body, program, tables, expr_types, source_file)


class _PipeScope(set):
    """The set of success-slot indices already read in one qualifying block —
    plus the DECLARATION that opened it.

    The set alone is what E6061 (double-read) needs. `decl` is what makes the
    success slot's TYPE knowable: `expr_typing._compute_type` types every `$=` as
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
        """Does:    opens the read accounting of one qualifying block.
        When:    _branch_tracker, for a body whose condition is a pipe producer; copy.
        Expects: iterable: slot indices already read. decl: the producer's declaration, or None.
                 tparams: the type parameters in scope for its slots. arm: "success" or "failure".
                 converts_to: a fallible conversion's target TypeRef, or None.
        Returns: nothing.
        Mutates: self: the set's contents and the four slots.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(iterable)
        self.decl = decl
        self.tparams = tparams
        self.arm = arm
        # A fallible conversion opened the block (`IF (v AS int64)`): its one
        # success slot is the conversion's target, not a method's.
        self.converts_to = converts_to

    def copy(self):
        """Does:    copies the scope, keeping its producer, type parameters, arm and target.
        When:    _branch_tracker and _walk_stmt, so reads on one branch do not leak to its siblings.
        Expects: nothing.
        Returns: a new _PipeScope.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _PipeScope(
            self, decl=self.decl, tparams=self.tparams, arm=self.arm, converts_to=self.converts_to
        )

    def success_slots(self) -> list:
        """Does:    lists the producer's declared success slots, as TypeRefs.
        When:    _check_slot_binding, _vouch_slot_types and _vouch_slot_subscript.
        Expects: nothing.
        Returns: the declaration's pipe success slots; for a fallible conversion, its one target; []
                 when neither is known.
        Mutates: nothing.
        Fails:   returns [] as above.
        Errors:  never.
        """
        if self.decl is not None:
            from compiler.common.pipe_shapes import pipe_success_slots

            return list(pipe_success_slots(self.decl) or ())
        return [self.converts_to] if self.converts_to is not None else []


def _producer_decl(cond, pctx):
    """Does:    finds the declaration a qualifying condition's pipe producer binds, with the type
             parameters its slots may name.
    When:    _branch_tracker and _vouch_pipe_condition.
    Expects: cond: an IF / WHILE condition. pctx: the pass context, or None.
    Returns: (decl, type_params): for a subscript leaf, the receiver's `subscript` method
             (_subscript_producer); for a FOREIGN bind call, its ForeignDecl and no parameters; for
             a method call, the overload the universal resolver binds, with the method's type
             parameters unioned with its owner's. (None, frozenset()) when nothing resolves.
    Mutates: nothing.
    Fails:   returns (None, frozenset()) as above.
    Errors:  never.

    The owner's parameters matter: `ReferenceIterator OF T` declares `next()` returning `REFERENCE T
    value`, so the slot's spelling is a parameter of the INTERFACE, and judging it against the
    concrete type it binds to would reject every correct generic iteration. The universal resolver
    picks the overload this call actually binds when a name mixes a pipe-XOR and a plain overload.
    """
    if pctx is None:
        return None, frozenset()
    index = pctx.get("index")
    from compiler.common.pipe_shapes import pipe_cond_leaf

    subscripted = pipe_cond_leaf(cond)
    if isinstance(subscripted, IndexExpr) and index is not None:
        # `IF xs[i] THEN { … $= … }`: the subscript lowers to the receiver's
        # `subscript(i)`, a pipe-XOR method on Array and its kin, so that method is
        # the producer and its slot `$=`'s type. Without one, the condition, the
        # slot, its binding and the IF chain would stay unjudged.
        return _subscript_producer(subscripted, index, pctx)
    call = _cond_pipe_leaf(cond)
    if call is None:
        return None, frozenset()
    if index is None:
        return None, frozenset()
    from compiler.analyze.support import (
        Resolution,
        home_of,
        receiver_type_key,
        call_arg_types,
        resolve_callee,
        ARRAY_RECEIVER,
    )

    # A FOREIGN BIND producer (`IF FOREIGN::ev_fs_dir_open(path) THEN { .h = $= }`):
    # it has no receiver to resolve through, and its success slots went unjudged,
    # so a handle took whatever the C function returned. The call's
    # recorded resolution names the bind.
    record = (getattr(pctx.get("program"), "call_resolutions", None) or {}).get(
        getattr(call, "nid", None)
    )
    if type(getattr(record, "decl", None)).__name__ == "ForeignDecl":
        return record.decl, frozenset()
    et = pctx.get("expr_types") or {}
    owner = receiver_type_key(call, et, home_of(pctx.get("program")))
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
    """Does:    finds the `subscript` method a subscript condition (`IF xs[i] THEN`) binds.
    When:    _producer_decl.
    Expects: node: the IndexExpr. index: the callee index. pctx: the pass context.
    Returns: (decl, type_params), as for _producer_decl; (None, frozenset()) for an array or FOREIGN
             receiver, or when the receiver declares no `subscript` that resolves.
    Mutates: nothing.
    Fails:   returns (None, frozenset()) as above.
    Errors:  never.
    """
    from compiler.analyze.support import (
        Resolution,
        home_of,
        receiver_type_key,
        resolve_callee,
        ARRAY_RECEIVER,
        _TYPE_PARAMS_KEY,
    )

    et = pctx.get("expr_types") or {}
    owner = receiver_type_key(node, et, home_of(pctx.get("program")))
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
    """Does:    tests whether a condition's pipe leaf is wrapped in NOT.
    When:    _branch_tracker, to flip the arm.
    Expects: cond: an IF / WHILE condition.
    Returns: pipe_shapes.pipe_cond_negated(cond).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Mirrors `pipe_shapes.pipe_cond_leaf`'s walk but reports the WRAPPER, because the wrapper decides
    which branch is the success side: `IF NOT queue->dequeue() THEN { … } ELSE { … }` runs the THEN
    on FAILURE. Without this the arm check would be exactly inverted on every negated condition.
    """
    from compiler.common.pipe_shapes import pipe_cond_negated

    return pipe_cond_negated(cond)


def _branch_tracker(cond, tracker, pctx=None, arm=None):
    """Does:    picks the tracker a branch body is walked with.
    When:    _walk_stmt, for each IF, ELSE-IF, ELSE and WHILE body.
    Expects: cond: the branch's condition, or None. tracker: the inherited tracker, or None. pctx:
             the pass context. arm: the side the SYNTAX implies, "success" or "failure".
    Returns: a fresh _PipeScope when the condition is qualifying, its arm flipped under NOT; else a
             copy of the inherited tracker; None when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    walks a statement list for the token checks.
    When:    diagnose_pipe_caller, per body; _walk_stmt, per nested block.
    Expects: stmts: a statement list, or None. tracker: the current _PipeScope, or None outside any
             qualifying block. source_file: the class's file. pctx: the pass context (expr_types,
             program, the callee index `index`, the type hierarchy `hier`, the current `class`), or
             None.
    Returns: nothing.
    Mutates: tracker, shared by sibling statements so a straight-line second read is caught.
    Fails:   does nothing for an empty list.
    Errors:  none of its own; _walk_stmt's propagate.
    """
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, tracker, source_file, pctx)


def _check_slot_binding(stmt, tracker, source_file, pctx) -> None:
    """Does:    checks that a success slot bound by a declaration or assignment (`x := $=`, `x =
             $=[1]`, `.f = $=`) fits the binding's declared type, and vouches the binding's
             positive verdicts.
    When:    _walk_stmt, for each VarDecl, AssignStmt and SelfAssignStmt.
    Expects: stmt: the statement. tracker: the current _PipeScope, or None. source_file: the file.
             pctx: the pass context, or None.
    Returns: nothing.
    Mutates: the program's verdict ledger: ASSIGNMENT_VALUE_TYPED, ASSIGNMENT_TYPES_COMPATIBLE and
             RECOVERY_NOT_PROVABLY_WRONG for a declaration or assignment, VALUE_CONVERTS for a field
             write.
    Fails:   does nothing outside a qualifying block, with no CES engine, when the value is not a
             slot read, when the producer's slots are unknown, or when the target has no resolved
             type.
    Errors:  E10096, or an octet refusal (E2139, E2145, E2147, E2149), through
             support.report_refused_conversion; fatal.

    The match belongs HERE, on the binding, not on the IF condition, which tests the STATUS slot.
    `$=` is null/empty unless that STATUS is SUCCESS. Admission is
    `support.slot_fits`, the rule the destructure check uses; the two must not drift. Unjudged,
    `x = $RETURNED` with a String slot would reach clang as an int32 store.
    """
    if tracker is None or pctx is None or not ces._ces:
        return
    # A declaration's initializer, or an assignment's value (`x = $RETURNED` with a
    # String slot must not reach clang as an int32 store).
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
    # the local's declared type (the algebra reads resolved types).
    from compiler.analyze.resolve_names import resolve_operand

    tparams: frozenset = getattr(tracker, "tparams", frozenset())
    got = resolve_operand(pctx.get("program"), slots[slot_index], tuple(sorted(tparams)))
    want = _binding_type(pctx.get("program"), stmt, tparams, pctx.get("class"))
    if want is None:
        return  # an assignment target no table resolved
    # The positive branches: the slot's declared type is the
    # value's, and the admission rule ADMITS it into the declared local.
    from compiler.analyze.acceptance.obligations import (
        ASSIGNMENT_TYPES_COMPATIBLE,
        ASSIGNMENT_VALUE_TYPED,
    )
    from compiler.analyze.acceptance.proof import is_proven, vouch
    from compiler.analyze.support import SlotVerdict, slot_verdict

    if is_proven(got) and isinstance(stmt, SelfAssignStmt):
        # A field write owes VALUE_CONVERTS: the slot's declared type is admitted into
        # the field's (`.handle = $=` after a FOREIGN BIND).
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


def _vouch_if_owed(program, node, claim_name: str) -> None:
    """Does:    vouches one named obligation for a node when it is still outstanding.
    When:    _check_slot_binding.
    Expects: program: the analyzed Program. node: the AST node. claim_name: an obligation name.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when no ledger is open or the claim is not outstanding.
    Errors:  never.
    """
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
    """Does:    resolves the type a slot read is bound into.
    When:    _check_slot_binding; status_exhaustiveness_diagnostics; qualifier_licence.
    Expects: program: the analyzed Program. stmt: a VarDecl, AssignStmt or SelfAssignStmt. tparams:
             the type parameters in scope. class_decl: the enclosing class, for a SELF field, or
             None.
    Returns: a declaration's written type; a SELF field's declared type; an assignment target's
             declared binding or a chain's last field, from the symbol tables. None when no table
             holds it or it does not resolve.
    Mutates: nothing.
    Fails:   returns None, swallowing CompilerInvariantError from the resolution.
    Errors:  never.
    """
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
    """Does:    vouches that a success-slot read is typed: every slot resolves, for a bare `$=`
             (RESULT_TYPED), or slot `only` does, for a `$=[i]` (SUBSCRIPT_TYPED).
    When:    _walk_expr, at each slot read.
    Expects: node: the read. tracker: the current _PipeScope, or None. pctx: the pass context. only:
             the slot index, or None for a bare `$=`.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing outside a block, without a program, with no known slots, or when a slot
             does not resolve.
    Errors:  never.

    The typer cannot type `$=` itself; the slot is the producer's, known only here.
    """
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
    """Does:    vouches SUBSCRIPT_TARGET_INDEXABLE for `$=[i]` when the producer declares a slot
             `i`.
    When:    _walk_expr, for a `$=[i]` with a literal index.
    Expects: node: the IndexExpr. tracker: the current _PipeScope, or None. pctx: the pass context.
             slot_index: i.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing outside a block, with no ledger or entry, when i is out of range, or when
             the obligation is not owed.
    Errors:  never.
    """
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
    """Does:    vouches CONDITION_IS_BOOLEAN for a clause whose condition tests the STATUS of a real
             pipe-XOR producer (a resolved `(T | STATUS)` callee or a fallible conversion),
             through NOT and after an AND whose other side is boolean; and vouches that NOT and
             AND, and CALL_PIPE_CONSUMED for the call.
    When:    _walk_stmt, for each IF clause, ELSE-IF clause and WHILE.
    Expects: clause: the clause or WhileStmt, with a `cond`. pctx: the pass context.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when no ledger is open, the clause does not owe the obligation, or the
             leaf is not a pipe producer. A boolean condition is control_flow_proofs'.
    Errors:  never.
    """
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
    """Does:    checks one statement for the token rules and walks into it, opening a fresh pipe
             block for each IF / ELSE-IF / ELSE / WHILE body whose condition qualifies.
    When:    _walk_stmts.
    Expects: stmt: a statement. tracker: the current _PipeScope, or None. source_file: the class's
             file. pctx: the pass context (expr_types, program, the callee index `index`, the type
             hierarchy `hier`, the current `class`), or None.
    Returns: nothing.
    Mutates: tracker and the verdict ledger, through the checks.
    Fails:   never.
    Errors:  E10096 and the octet refusals through _check_slot_binding; E6109 through
             _check_slot_is_bound, on the success arm; E6053 and E6061 through _walk_expr.

    FOR-IN and MATCH bodies, and VALUE MATCH and WHEN arms, are walked with a copy of the tracker;
    any other block shares it, so a read after it is still a second read. A MATCH subject is `expr`
    (it read `scrutinee`, which no node has), and its NONE body is walked.
    """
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
        # never walked.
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
    # and named `then_body`, `stmts` and `block`, which no node has. VALUE MATCH
    # and WHEN arms are alternatives, so each starts from a copy of the reads so
    # far; any other block shares them, so a second read after it is still a
    # second read.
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


# ── E6109: `$=` is typeless until it is bound (I.M.i(c.iii)) ──────────────────
# The success branch may only BIND the slot: declare a local with it, store it in
# an existing local or a data field, or — when the slot is a REFERENCE — bind a
# local REFERENCE to it. Anything else acts on a value whose type the reader has to
# look up in another method's signature, and is E6109. A REFERENCE may never bind
# an OWNED slot: the slot is an implicit local of the branch, so
# such a borrow would outlive its owner whenever it escaped the branch.


def _is_slot_read(e) -> bool:
    """Does:    tests whether an expression reads a success slot: `$=` / `$RETURNED`, or `$=[i]`.
    When:    _bound_slot_reads and _unbound_reads.
    Expects: e: an expression.
    Returns: True for a slot PipeResultExpr or an IndexExpr over one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(e, PipeResultExpr):
        return e.kind == "slot"
    if not isinstance(e, IndexExpr):
        return False
    obj = getattr(e, "obj", None)  # bind, then test: narrowing a getattr() temporary is lost
    return isinstance(obj, PipeResultExpr) and obj.kind == "slot"


def _slot_index_of(e) -> int:
    """Does:    reads the slot index of a slot read.
    When:    _bound_slot_reads and _fire_unbound.
    Expects: e: a slot read.
    Returns: the integer literal index of `$=[i]`; 0 for a bare `$=` or a non-literal index.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(e, IndexExpr):
        ixs = _index_children(e)
        return ixs[0].value if (ixs and isinstance(ixs[0], INTEGER_LITERALS)) else 0
    return 0


def _slot_is_reference(decl, i: int):
    """Does:    tests whether a producer's success slot `i` is a REFERENCE.
    When:    _bound_slot_reads, for a `=@` binding.
    Expects: decl: the producer's declaration, or None. i: the slot index.
    Returns: True or False for a known slot; None when the producer or the slot is unknown (a
             verdict is never invented).
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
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
    """Does:    spells a success slot's declared type as the developer would write the binding.
    When:    _fire_unbound, for the remedy.
    Expects: decl: the producer's declaration, or None. i: the slot index.
    Returns: the type name, with `[]` for an array; "T" when unknown.
    Mutates: nothing.
    Fails:   returns "T" as above.
    Errors:  never.
    """
    from compiler.common.pipe_shapes import pipe_slots_of

    slots, _status = pipe_slots_of(decl)
    t = slots[i] if 0 <= i < len(slots) else None
    name = getattr(t, "name", None)
    if not name:
        return "T"
    return name + ("[]" if getattr(t, "is_array", False) else "")


def _bound_slot_reads(stmt, decl) -> tuple[set, list]:
    """Does:    sorts a statement's slot read, if any, into a legal binding or a wrong one.
    When:    _check_slot_is_bound.
    Expects: stmt: a statement. decl: the producer's declaration, or None.
    Returns: (ok, bad): the nids of slot reads this statement binds, and [(read, situation)] for a
             REFERENCE bind (`=@`) the rule refuses — of an owned slot (`owned_borrow`) or into
             anything but a local (`other`). Both empty when the statement binds no slot read.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    lists the expressions a statement evaluates itself: its own fields and its clauses'
             conditions, never the statements of its blocks.
    When:    _check_slot_is_bound.
    Expects: stmt: a statement.
    Returns: the list of expressions.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = list(expression_children(stmt))
    for v in child_values(stmt):
        for c in v if isinstance(v, list) else [v]:
            if is_clause_node(c):
                out.extend(expression_children(c))
    return out


def _unbound_reads(expr, parent, field: str, ok: set, out: list) -> None:
    """Does:    collects every slot read under an expression that is not a binding, with the use it
             is put to.
    When:    _check_slot_is_bound; recursively.
    Expects: expr: an expression, or None. parent: the node holding it. field: the name it is held
             under. ok: nids to skip. out: the list to fill.
    Returns: nothing.
    Mutates: out: appends (read, situation).
    Fails:   does nothing for None.
    Errors:  never.
    """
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
    """Does:    names the situation of a slot read from where it is held.
    When:    _unbound_reads.
    Expects: parent: the holding node, or None. field: the field it is held under.
    Returns: "return", "member" (receiver of a call, field read or index), "operand", "argument", or
             "other".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    rejects every `$=` in a statement that is not a binding of it (I.M.i(c.iii)): `$=`
             is typeless until it is bound.
    When:    _walk_stmt, on the success arm.
    Expects: stmt: a statement. tracker: the current _PipeScope. source_file: the file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E6109 through _fire_unbound, for the first such read.
    """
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
    """Does:    reports a slot read that is not a legal binding, with the binding to write.
    When:    _check_slot_is_bound.
    Expects: read: the slot read. situation: the use (`owned_borrow`, `return`, `member`, …). decl:
             the producer's declaration, or None. source_file: the file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E6109 with its situation; the error stops the pass, so the build fails. With no CES
             engine, a ValueError.
    """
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
    """Does:    reports a pipe-result token outside any qualifying block.
    When:    _walk_expr.
    Expects: kind: the token kind ("slot", "status", "errcode"). line: its line. source_file: the
             file. at: the token, or the `$=[i]` wrapping it, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6053, spanning the token; fatal, so the build fails. With no CES engine, a ValueError
             naming the token.
    """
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
    """Does:    rejects a pipe token read on the wrong side of the pipe-XOR: `$=` on the failure
             arm, `$!` / `$#` on the success arm.
    When:    _walk_expr, for each PipeResultExpr.
    Expects: expr: the token. tracker: the current _PipeScope, or None. line: its line. source_file:
             the file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   silent when the arm is unknown: a missing arm must never invent a verdict. With no CES
             engine it reports nothing.
    Errors:  E6053 with situation `success_token_in_failure_arm` or `failure_token_in_success_arm`;
             fatal.

    The catalog example teaches the out-of-scope case, so the arm-specific remedy rides in `detail`.
    """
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
    """Does:    lists the subscript expressions of an index node, for both shapes: a 1-D IndexExpr's
             `index`, an N-D node's `indices`.
    When:    _walk_expr, _vwalk_expr, _slot_index_of and _unbound_reads.
    Expects: expr: an index node.
    Returns: the subscripts; [] when it has none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Every caller previously read only `indices`, which silently returned nothing for the 1-D form.
    """
    ixs = getattr(expr, "indices", None)
    if ixs:
        return list(ixs)
    one = getattr(expr, "index", None)
    return [one] if one is not None else []


def _vouch_token(pctx, token, read: bool) -> None:
    """Does:    vouches PIPE_RESULT_IN_IF_PIPE and PIPE_SUCCESS_READ_ONCE for a token that passed
             the scope and arm checks.
    When:    _walk_expr, after each token's checks.
    Expects: pctx: the pass context. token: the PipeResultExpr. read: whether it is a success-slot
             read; not consulted.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when no ledger is open.
    Errors:  never.

    A status token is re-readable, so READ_ONCE holds of it vacuously; a slot read here is its first
    (E6061 refuses a second). A read E6109 refuses stops the build at its own report.
    """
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
    """Does:    records a read of a success slot in the current block, refusing a second.
    When:    _walk_expr, at each slot read.
    Expects: tracker: the current _PipeScope. slot_idx: the slot. line, source_file: the location.
    Returns: nothing.
    Mutates: tracker: adds slot_idx.
    Fails:   never.
    Errors:  E6061 when the slot was already read: it is move-consumed on first read. Fatal; with no
             CES engine, a ValueError.
    """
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
    """Does:    walks an expression for the token rules: a token must sit in a qualifying block and
             on its arm, and a success slot is read once.
    When:    _walk_stmt, for conditions and statement expressions; recursively.
    Expects: expr: an expression, or None. tracker: the current _PipeScope, or None. source_file:
             the class's file. pctx: the pass context (expr_types, program, the callee index
             `index`, the type hierarchy `hier`, the current `class`), or None.
    Returns: nothing.
    Mutates: tracker and the verdict ledger.
    Fails:   does nothing for None.
    Errors:  E6053 through _fire_scope_error and _check_token_arm; E6061 through _note_success_read.

    `IndexExpr` carries `index` (SINGULAR): reading `indices` made every `$=[i]` slot 0, so `$=[0]`
    then `$=[1]` fired E6061 and `$=[1]` never worked — load-bearing since `Dictionary.remove()`
    returns two success slots. THE ARM CHECK (I.M.i(c)): without it, `IF f() THEN
    {…} ELSE { x := $RETURNED }` would compile and read `0` from a failed `find`, a valid index.
    Expressions outside the named cases are walked through their children: the hand-picked list
    missed them, so `FAILURE($!)` on the success arm escaped E6053.
    """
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
        # THE ARM CHECK (I.M.i(c)). Being inside a qualifying block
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
    # escaped E6053.
    from compiler.analyze.control_flow_scope import expression_children

    for child in expression_children(expr):
        _walk_expr(child, tracker, source_file, pctx)


def _is_qualifying_condition(cond) -> bool:
    """Does:    tests whether a condition's shape lets its body read the pipe tokens.
    When:    _branch_tracker.
    Expects: cond: a condition, or None.
    Returns: True for a method call, a conversion (whether it is fallible is decided
             elsewhere), an IndexExpr (it lowers to a pipe-XOR `subscript`), a NOT over one
             of the three, or an AND-chain whose rightmost leaf qualifies; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    OR-chains and calls in the middle of an AND-chain do NOT qualify: short-circuit evaluation can
    skip the call, leaving `$=` / `$!` reading an uninitialised temp. The rightmost-AND-leaf form
    guarantees the call runs on exactly the path that takes the THEN.
    """
    if cond is None:
        return False
    if isinstance(cond, MethodCallExpr):
        return True
    # A fallible conversion `x AS T` / `x INTO T` (RETURNS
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
    """Does:    tests whether a call resolves to methods that are all pipe-XOR.
    When:    _vwalk_stmt (E6078) and _vwalk_expr (E6064).
    Expects: call: a MethodCallExpr. tables, expr_types: the symbol tables and resolved types.
    Returns: True when every candidate _call_pipe_candidates finds has `return_is_pipe`; False when
             any does not, or when the call does not resolve.
    Mutates: nothing.
    Fails:   returns False for an unresolved call.
    Errors:  never.

    THE POLARITY OF A FAILED RESOLUTION IS THIS FUNCTION'S WHOLE CONTRACT: its callers fire on True
    and must never fire on a call they did not understand. A caller that fires on FALSE cannot use
    it; `_call_pipe_candidates` is the three-valued form.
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
    """Does:    lists the method candidates a call may bind, by receiver type and name, climbing
             EXTENDS, narrowed by arity.
    When:    _is_pipe_xor_call; _cond_leaf_is_not_pipe; octet_diagnostics._returns_plain_value.
    Expects: call: a MethodCallExpr. tables, expr_types: the symbol tables and resolved types.
    Returns: the candidates (all same-named ones when none has the arity); fixed shapes for the
             `opaque[T]` statics `wrap` and `unwrap` (I.D.v(b)); None — DON'T KNOW — without tables
             or types, for an unresolved or array receiver, an unknown class, or a name found
             nowhere.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.

    The candidate search `_is_pipe_xor_call` uses. NOT the universal resolver's question,
    deliberately (measured over the corpus: 2,852 agreements, ZERO disagreements, 145 resolver
    declines): it asks "is EVERY candidate of this name pipe-shaped", so E6064 never fires on a
    call that might bind a plain overload. INHERITED METHODS COUNT: a pipe-shaped `Array.remove`
    reached through `Stack EXTENDS Array` was invisible, and the developer met clang's "no viable
    overloaded '='" two files away.
    """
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
    # INHERITED METHODS COUNT. This read `decl.methods` alone, so a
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
            # resolved by module.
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
    """Does:    reports a pipe-shaped call's result used directly as a value.
    When:    _vwalk_expr.
    Expects: call: the MethodCallExpr. source_file: the file. fallback_line: the enclosing
             statement's line, for a synthetic `printline` call with line 0.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6064, spanning the call and naming the method; fatal. With no CES engine, a
             ValueError.
    """
    line = (getattr(call, "line", 0) or 0) or fallback_line
    method = getattr(call, "method", "<call>")
    if ces._ces:
        # SPANS: reported at col 0 with no `at=`, so a developer got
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
    """Does:    picks the method call that is a condition's pipe leaf (rightmost AND-leaf,
             NOT-unwrapped).
    When:    _producer_decl, which asks which overload binds — a question only a call answers.
    Expects: cond: a condition.
    Returns: the MethodCallExpr; None when the leaf is not a bare method call (an IndexExpr, a
             conversion, anything else).
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    from compiler.common.pipe_shapes import pipe_cond_leaf

    target = pipe_cond_leaf(cond)
    return target if isinstance(target, MethodCallExpr) else None


def _cond_consume_leaf(cond):
    """Does:    picks the node that is a condition's LEGAL pipe producer: a method call or a
             conversion, as the rightmost AND-leaf, NOT-unwrapped.
    When:    _vwalk_cond, to exempt it from the value-position rule.
    Expects: cond: a condition.
    Returns: the MethodCallExpr or ConvertExpr; None for any other leaf.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.

    A fallible conversion and a fallible call are the same SHAPE (I.D.viii(b), the pipe-XOR of
    I.M.i), so they get the same exemption; `_cond_pipe_leaf` narrows to calls for its own question.
    """
    from compiler.common.pipe_shapes import pipe_cond_leaf

    target = pipe_cond_leaf(cond)
    return target if isinstance(target, (MethodCallExpr, ConvertExpr)) else None


def _fire_convert_value_use(expr, source_file, fallback_line: int = 0) -> None:
    """Does:    reports a FALLIBLE conversion's result used directly as a value.
    When:    _vwalk_expr.
    Expects: expr: the ConvertExpr. source_file: the file. fallback_line: the enclosing statement's
             line.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6064, spanning the conversion; fatal. With no CES engine, a ValueError.

    I.D.viii(d) makes the declared RETURN SHAPE the fallibility marker, and (e) requires the pair be
    consumed as an IF / WHILE condition. Before this fired, clang met a fallible `INTO` in a value
    position as `no viable conversion from '_EvTuple<char32_t, _EvStatus>' to 'char32_t'`.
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
    """Does:    walks a statement list for the value-position rules.
    When:    diagnose_pipe_caller, per body; _vwalk_stmt, per nested block.
    Expects: stmts: a statement list, or None. program, tables, expr_types: the Program, its symbol
             tables and resolved types. source_file: the file.
    Returns: nothing.
    Mutates: the verdict ledger, through _vwalk_expr.
    Fails:   does nothing for an empty list.
    Errors:  none of its own; _vwalk_stmt's propagate.
    """
    if not stmts:
        return
    for s in stmts:
        _vwalk_stmt(s, program, tables, expr_types, source_file)


def _vwalk_stmt(stmt, program, tables, expr_types, source_file: str) -> None:
    """Does:    classifies each expression slot of a statement as a value position or a legal
             discard / consume position, and walks it.
    When:    _vwalk_stmts.
    Expects: stmt: a statement. program, tables, expr_types, source_file: as for _vwalk_stmts.
    Returns: nothing.
    Mutates: the verdict ledger, through _vwalk_expr.
    Fails:   never.
    Errors:  E6078 for a pipe-XOR call consumed by a multi-assign; fatal, and with no CES engine a
             ValueError. E6064 and E2149 through _vwalk_cond and _vwalk_expr.

    An IF / WHILE condition's rightmost pipe leaf is the legal consume site; a bare call statement
    discards its result. Multi-assign is NOT a legal consume form: it binds every slot
    unconditionally, so on the FAILURE path a REFERENCE slot is NULL and is dereferenced before the
    STATUS is read (`dateTimeHashableSmoke` and `decimal128Smoke` SIGSEGV'd on a deliberate miss).
    The statement's line is the fallback for synthetic `printline` calls.
    """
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
        # `expr`, not `scrutinee`; and the NONE body.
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
    # VALUE MATCH, WHEN or RECOVER arms.
    for e in expression_children(stmt):
        _vwalk_expr(e, program, tables, expr_types, source_file, True, None, ln)
    for block in statement_blocks(stmt):
        _vwalk_stmts(block, program, tables, expr_types, source_file)


def _vwalk_cond(cond, program, tables, expr_types, source_file: str, line: int = 0) -> None:
    """Does:    walks an IF / WHILE condition as a value context, exempting its one legal pipe
             producer, after checking that a call or conversion condition is boolean.
    When:    _vwalk_stmt.
    Expects: cond: the condition, or None. program, tables, expr_types, source_file: as for
             _vwalk_stmts. line: the statement's line.
    Returns: nothing.
    Mutates: the verdict ledger, through _vwalk_expr.
    Fails:   does nothing for None.
    Errors:  E2149 through _check_cond_is_boolean; E6064 through _vwalk_expr.
    """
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
    """Does:    tests whether a condition leaf is POSITIVELY KNOWN not to be pipe-XOR-shaped.
    When:    _check_cond_is_boolean.
    Expects: leaf: the condition's consume leaf. program, tables, expr_types: as for _vwalk_stmts.
    Returns: for a conversion, whether it is not fallible (`is_fallible`, stamped by
             expr_diagnostics); for a FOREIGN call, whether its binding is not a declared pipe
             (False when undeclared); for any other call, whether no candidate is a pipe (False when
             unresolved); False otherwise.
    Mutates: nothing.
    Fails:   returns False for "don't know".
    Errors:  never.

    The name is the contract: this decides whether to REPORT, so "don't know" answers False — the
    opposite of `_is_pipe_xor_call`. Reading that function's False as "not a pipe" would refuse
    `IF FOREIGN::open(.path, flags, mode) THEN { .fd = $RETURNED }` in `kernel/src/File.ev`. A
    binding's pipe-ness is SPELLED on its RETURNS list.
    """
    if isinstance(leaf, ConvertExpr):
        return not getattr(leaf, "is_fallible", False)
    if isinstance(leaf, MethodCallExpr):
        # A FOREIGN call resolves against the bind table, not the class tables —
        # `FOREIGN::open(...)` is `MethodCallExpr(VarRef("FOREIGN"), "open")` and
        # has no receiver type, so the ordinary resolver declines it and the
        # blanket "unresolved -> silent" below would exempt every FOREIGN call in
        # a condition. That is the `if (fd)` C idiom this rule exists to kill, so
        # it is answered here instead. A binding's pipe-ness is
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
    """Does:    rejects a CALL or CONVERSION condition that produces neither a boolean nor a pipe
             (every IF, ELSE IF or WHILE is followed by a boolean; a pipe satisfies that
             through STATUS -> TRUE/FALSE).
    When:    _vwalk_cond.
    Expects: cond: the condition. leaf: its consume leaf, or None. program, tables, expr_types,
             source_file: as for _vwalk_stmts. line: the fallback line.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing without a leaf, when the leaf may be a pipe, when the condition's type is
             unresolved, an array, boolean or STATUS, or with no CES engine. An IndexExpr or
             MultiIndexExpr condition is NOT YET COVERED.
    Errors:  E2149 naming the condition's type; the error stops the pass, so the build fails.

    octet_diagnostics owns the boolean rule but waves four node classes through, because a pipe is
    typed by its success slot. This pass knows which overload bound and whether a conversion
    resolved fallible, so it covers exactly those classes and the two never double-report. Without
    it a total conversion would reach clang as a `$=` destructure (`no matching function for call
    to '_EvGet'`), and `IF obj->count() THEN` would be admitted outright.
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
    """Does:    vouches CALL_PIPE_CONSUMED for a pipe call that is discarded whole or is the leaf an
             IF / WHILE consumes.
    When:    _vwalk_expr.
    Expects: program: the analyzed Program. call: the MethodCallExpr.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when no ledger is open or the call does not owe it.
    Errors:  never.
    """
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    if ledger is not None and ledger.entry_of(call).owes(owed.CALL_PIPE_CONSUMED.name):
        vouch(program, call, owed.CALL_PIPE_CONSUMED, "pipe_caller")


def _vwalk_expr(
    expr, program, tables, expr_types, source_file: str, value_ctx: bool, exempt=None, line: int = 0
) -> None:
    """Does:    walks an expression for the value-position rules: a pipe-XOR call or a fallible
             conversion in a value position is refused unless it is the exempt consume leaf.
    When:    _vwalk_stmt and _vwalk_cond; recursively.
    Expects: expr: an expression, or None. program, tables, expr_types, source_file: as for
             _vwalk_stmts. value_ctx: whether this position is a value. exempt: the consume leaf, or
             None. line: the statement's line, the report's fallback.
    Returns: nothing.
    Mutates: the verdict ledger: CALL_PIPE_CONSUMED for a pipe call not in a value position.
    Fails:   does nothing for None or an expression kind it does not list.
    Errors:  E6064 through _fire_value_use and _fire_convert_value_use.

    A call's receiver and arguments, and a conversion's source, are always value positions. A 1-D
    IndexExpr's subscript is walked twice: once through _index_children and once through `index`.
    """
    if expr is None:
        return
    if isinstance(expr, MethodCallExpr):
        if value_ctx and expr is not exempt and _is_pipe_xor_call(expr, tables, expr_types):
            _fire_value_use(expr, source_file, line)
        elif _is_pipe_xor_call(expr, tables, expr_types):
            # The positive branch: a pipe call discarded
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
