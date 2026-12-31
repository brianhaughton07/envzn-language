# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/reference_op_diagnostics.py — `=@` op-discipline for REFERENCE LHS
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.reference_op_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   E1111 enforcement at every assignment site where the LHS resolves to a
#   REFERENCE — the rebind operator `=@` is required, and bare `=` / `:=`
#   are not valid. The parser already enforces this at the *declaration*
#   position (`REFERENCE T? x = ...` is rejected at parse time); this pass
#   covers every *re-assignment* site (SELF-field rebinds, local rebinds,
#   chained-LHS where the terminal segment is REFERENCE).
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired: E1111, E3021, E1122 (_reject_rebind_on_non_reference) and
#   E1125 (_reject_shared_bind_outside_init). `_reject_rebind_on_non_reference`
#   covers the inverse direction (`=@` targeting a non-REFERENCE field).
#
#   Per class, the pass collects the REFERENCE-field name set up front and
#   tracks REFERENCE locals as they're declared (in source order). It
#   then walks every method / INIT / CLEANUP body:
#
#     - `SelfAssignStmt` with `.field` (no chain) where field is REFERENCE
#       and op != "=@"  → fire E1111.
#     - Chained-LHS rebinds (`.foo.refField = ...`) are conservatively
#       skipped — the terminal segment's class isn't resolved without a
#       typing pass; the emitter catches the wrong op downstream.
#     - `AssignStmt` to a local name in `ref_locals` with op != "=@"
#       → fire E1111. `ref_locals` starts with the method's REFERENCE return
#       slots (`RETURNS (REFERENCE K key | …)`), and a MUTABLE REFERENCE slot
#       until its first `=@` (else `key = node.key` would reach clang).
#
#   Nested statement blocks are walked with a snapshot of `ref_locals` so
#   the nested scope's additions don't leak back (matches
#   `reference_init_diagnostics`'s conservative join).
#
#   `_reject_rebind_on_non_reference` is the companion rule: any `=@`
#   whose target is NOT a REFERENCE field is rejected with a
#   `ValueError` pointing to `=` (primitive/value) or `:=` (ownership
#   transfer) as the intended operator.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_reference_op(program, src)                — public entry
#   _collect_reference_fields(c)                       — per-class REF fields
#   _walk_block(stmts, c, ref_fields, ref_locals, src) — per-block walker
#   _walk_stmt(s, c, ref_fields, ref_locals, src)      — per-stmt dispatch
#   _fire(stmt, src, c)                                 — E1111 reporter
#   _reject_rebind_on_non_reference(program)            — the inverse rule
#   _reject_shared_bind_outside_init(program)           — E1125, SHARED field `=@` off INIT
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.reference_op_diagnostics — E1111 enforcement at every
SelfAssignStmt / AssignStmt site where the LHS resolves to a REFERENCE.

The parser already enforces E1111 at REFERENCE local *declaration*
position (`REFERENCE T? x = ...` is rejected; `=@` is required). This
analyzer covers every *re-assignment* site:

  - `.refField = ...`  — SELF-field rebind where the field's declared
    type is REFERENCE.
  - `localRef = ...`   — AssignStmt to a local whose declared type is
    REFERENCE (parser couldn't catch this because the op-discipline
    check runs at decl time; subsequent reassignments need their own
    sweep).
  - Chained-LHS variants (`.foo.refField = ...`) where the terminal
    field on the receiver class is REFERENCE.

For each match, if the op is not `=@`, fire E1111.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    iter_statements,
    member_name,
    statement_blocks,
)
from compiler.common import ces, primitives
from compiler.common.ast_nodes import (
    AssignStmt,
    InitDecl,
    SelfAssignStmt,
    VarDecl,
    CreateExpr,
    MethodCallExpr,
)
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name

# The program under analysis, for the one check that needs its side-tables
# (`expr_types` / `symbols`). A one-slot list rather than threading `program`
# through eight walker signatures, matching `move_analysis._move_params`.
_PROGRAM: list = [None]
if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program
from compiler.analyze.support import _iter_self_assigns


def diagnose_reference_op(program: "Program", src: str, index=None) -> None:
    """Does:    checks the assignment operator at every site whose target is REFERENCE-typed
             (a class field, a local or return slot, or a chain's last field): only `=@` may
             rebind one (E1111), and `=@` may not bind a temporary (E3021).
    When:    the analyzer pipeline's `reference_op` pass (pipeline_definition); tests
             (test_reference_return_slot_op, test_floor_rules_2026_11_19,
             test_ownership_proofs).
    Expects: program: the analyzed Program. src: the module path, the fallback location.
             index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the module-level `_PROGRAM`, `_UNBOUND_MUTABLE_SLOTS` and `_MUTABLE_LOCALS`,
             reset per body; the verdict ledger (REFERENCE_TARGET_REBOUND).
    Fails:   a chained target whose chain does not resolve is not judged.
    Errors:  none of its own; the first E1111 or E3021 propagates, fatal, so the build fails.

    Every executable body is walked — METHOD, INIT, extra INIT, CONVERSIONS operator, CLEANUP.
    A body starts knowing its REFERENCE
    return slots as REFERENCE locals, its MUTABLE REFERENCE parameters as bound (so `=`
    writes through them), and its other parameters and slots as owned.
    """
    _PROGRAM[0] = program
    index = index_for(program, index, src)
    for owner, c, body in executable_bodies(index):
        # Locals declared as REFERENCE inside the body — the set grows as the
        # body is walked in source order. It starts with the method's own
        # REFERENCE return slots, which are bound like any REFERENCE local.
        immutable, mutable = _reference_return_slots(owner)
        _UNBOUND_MUTABLE_SLOTS[0] = mutable
        # A MUTABLE REFERENCE parameter is bound by its call: `=` writes through it.
        _MUTABLE_LOCALS[0] = {
            p.name
            for p in (getattr(owner, "params", None) or ())
            if not isinstance(p, str)
            and (
                getattr(p, "is_mutable_reference", False)
                or getattr(getattr(p, "type", None), "is_mutable_reference", False)
            )
        }
        _walk_block(
            body, c, _collect_reference_fields(c), immutable | mutable, src, _owned_slots(owner)
        )


# The current body's `MUTABLE REFERENCE` return slots: in `ref_locals` until
# their first `=@`, then out of it, because a bound one is written through.
_UNBOUND_MUTABLE_SLOTS: "list[set[str]]" = [set()]

# The current body's bound `MUTABLE REFERENCE` locals and parameters: `=` on one
# writes through it to its referent (I.I.iv(b)), never rebinding it.
_MUTABLE_LOCALS: "list[set[str]]" = [set()]


def _reference_return_slots(owner) -> "tuple[set[str], set[str]]":
    """Does:    names the return slots of a body's owner that are REFERENCE, split into
             immutable and mutable.
    When:    diagnose_reference_op, per body.
    Expects: owner: the body's owner (a method, operator, INIT or class).
    Returns: `(immutable, mutable)`, two sets of slot names; both empty for an owner with no
             named REFERENCE slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `RETURNS (REFERENCE K key | STATUS s)` names a slot the body binds with `=@`. It was never
    in `ref_locals`, so `key = node.key` passed this pass and reached clang as an assignment
    of a value to a pointer. A `MUTABLE REFERENCE` slot has the same hole until it is bound;
    after its `=@`, `=` is a write through it, which E3039 answers in V1.
    """
    imm: set[str] = set()
    mut: set[str] = set()
    name = getattr(owner, "return_name", None)
    if name and getattr(owner, "returns_is_reference", False):
        imm.add(name)
    elif name and getattr(owner, "returns_is_mutable_reference", False):
        mut.add(name)
    for p in getattr(owner, "extra_returns", None) or []:
        t = getattr(p, "type", None)
        if not getattr(p, "name", None):
            continue
        if getattr(p, "is_mutable_reference", False) or getattr(t, "is_mutable_reference", False):
            mut.add(p.name)
        elif getattr(p, "is_reference", False) or getattr(t, "is_reference", False):
            imm.add(p.name)
    return imm, mut


def _owned_slots(owner) -> set[str]:
    """Does:    names the parameters and return slots of a body's owner that are no REFERENCE.
    When:    diagnose_reference_op, per body, seeding the walk's owned locals.
    Expects: owner: the body's owner.
    Returns: the set of names; a lambda's bare-name parameter (a str, no mode) is left out,
             as is every REFERENCE or MUTABLE REFERENCE parameter or slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A bare `name = …` on one writes an owned value. Whether a REFERENCE parameter may be
    written is not this rule's to answer.
    """

    def _is_ref(p) -> bool:
        """Does:    tests whether a parameter or slot is a REFERENCE or MUTABLE REFERENCE, by its
                 own flags or its type's.
        When:    _owned_slots, for each parameter and extra return slot.
        Expects: p: a Param.
        Returns: True when either carries `is_reference` or `is_mutable_reference`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        t = getattr(p, "type", None)
        return any(
            getattr(x, flag, False)
            for x in (p, t)
            for flag in ("is_reference", "is_mutable_reference")
        )

    # A lambda's bare-name parameter (a str, no mode) is not known to be owned.
    owned = {
        p.name
        for p in (getattr(owner, "params", None) or ())
        if not isinstance(p, str) and getattr(p, "name", None) and not _is_ref(p)
    }
    name = getattr(owner, "return_name", None)
    if name and not (
        getattr(owner, "returns_is_reference", False)
        or getattr(owner, "returns_is_mutable_reference", False)
    ):
        owned.add(name)
    owned |= {
        p.name
        for p in (getattr(owner, "extra_returns", None) or ())
        if getattr(p, "name", None) and not _is_ref(p)
    }
    return owned


def _collect_reference_fields(c) -> set[str]:
    """Does:    names the REFERENCE fields a class declares.
    When:    diagnose_reference_op, per body.
    Expects: c: a ClassDecl.
    Returns: the set of field names with `is_reference`; a MUTABLE REFERENCE field is not
             included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return {f.name for f in c.fields if getattr(f, "is_reference", False)}


def _walk_block(
    stmts,
    c,
    ref_fields: set[str],
    ref_locals: set[str],
    src: str,
    owned_locals: "set[str] | None" = None,
) -> None:
    """Does:    walks one block's statements in source order.
    When:    diagnose_reference_op, per body; _walk_stmt, for each nested block.
    Expects: stmts: a statement list. c: the class. ref_fields: its REFERENCE fields.
             ref_locals: the REFERENCE locals in scope. src: the fallback file.
             owned_locals: the owned locals in scope, or None for an empty set.
    Returns: nothing.
    Mutates: ref_locals and owned_locals, as declarations appear. A caller passes a nested
             block copies, so the nested scope's additions do not leak out.
    Fails:   never.
    Errors:  none of its own; E1111 and E3021 propagate from _walk_stmt.
    """
    if owned_locals is None:
        owned_locals = set()
    for s in stmts:
        _walk_stmt(s, c, ref_fields, ref_locals, src, owned_locals)


def _walk_stmt(
    s,
    c,
    ref_fields: set[str],
    ref_locals: set[str],
    src: str,
    owned_locals: "set[str] | None" = None,
) -> None:
    # VarDecl — track REFERENCE locals so subsequent AssignStmts to
    # them can be checked. Parser-side E1111 already enforces `=@` at
    # the declaration itself.
    """Does:    checks one statement's assignment operator against its target, and walks its
             nested blocks.
    When:    _walk_block, for each statement.
    Expects: s: a statement. c, ref_fields, ref_locals, src, owned_locals: as for
             _walk_block.
    Returns: nothing.
    Mutates: ref_locals, owned_locals and `_MUTABLE_LOCALS`: a VarDecl files its name under
             exactly one of them by its declared mode, and an `=@` to an unbound MUTABLE
             REFERENCE slot takes it out of ref_locals. The verdict ledger, through
             _vouch_rebound.
    Fails:   never.
    Errors:  none of its own; E1111 (through _fire, _judge_chained) for `=` or `:=` on a
             REFERENCE field, local or chained last field; E3021 (through _check_rebind_rhs)
             for an `=@` declaration or assignment that binds a temporary.

    THREE kinds of local, not two. A REFERENCE local is read-only through the name, so `=` on
    it is E1111. A MUTABLE REFERENCE local accepts BOTH operators: `m = m + 1` writes THROUGH
    the borrow to the referent (I.I.iv(b), asserted by smokes/a1_I_I_iv_b_mutableReference)
    while `=@` rebinds it. An owned local accepts neither `=@` (E6038, another rule) nor a
    rebind. A chained target is judged at its last field, found through the declared types.
    Nested blocks are derived from the statement's fields, so every arm is entered once: an
    IF's ELSE, a VALUE MATCH arm and its DEFAULT, a WHEN IMPLEMENTS arm and a RECOVER arm.
    """
    if owned_locals is None:
        owned_locals = set()
    if isinstance(s, VarDecl):
        # THREE kinds, not two, and the middle one belongs to NEITHER set.
        # A REFERENCE local is read-only through the name, so `=` on it is
        # E1111. A MUTABLE REFERENCE local accepts BOTH operators and neither
        # arm may claim it: `m = m + 1` writes THROUGH the borrow to the
        # referent (I.I.iv(b), asserted verbatim by
        # smokes/a1_I_I_iv_b_mutableReference) while `=@` rebinds it. An owned
        # local accepts neither `=@` (E6038, the arm below) nor a rebind.
        if getattr(s, "op", "=") == "=@":
            _check_rebind_rhs(getattr(s, "init", None), s, c, src)
        if getattr(s.type, "is_mutable_reference", False):
            ref_locals.discard(s.name)
            owned_locals.discard(s.name)
            _MUTABLE_LOCALS[0].add(s.name)
        elif getattr(s.type, "is_reference", False):
            ref_locals.add(s.name)
            owned_locals.discard(s.name)
            _MUTABLE_LOCALS[0].discard(s.name)
        else:
            owned_locals.add(s.name)
            ref_locals.discard(s.name)
            _MUTABLE_LOCALS[0].discard(s.name)
        return

    if isinstance(s, SelfAssignStmt):
        # `.field` direct or `.field.chain[...]` — REFERENCE-ness is
        # decided by the terminal segment's field on its owning class.
        # For the bare `.field <op> ...` form the owning class is the
        # current class (`c`); we check `field in ref_fields`.
        chain = getattr(s, "chain", []) or []
        if not chain:
            if s.field in ref_fields and s.op != "=@":
                _fire(s, src, c)
            elif s.field in ref_fields or s.field in {
                f.name for f in (getattr(c, "fields", None) or ())
            }:
                # The positive branch: a REFERENCE field
                # re-bound with `=@`, or a field of this class that is no REFERENCE.
                _vouch_rebound(s)
        else:
            # The chain's last field, found through the declared types.
            terminal = _terminal_field(_field_named(c, s.field), chain)
            _judge_chained(s, terminal, src, c)
        # Chained-LHS form: the terminal segment's class is resolved by
        # the type system at emit time; conservative skip here since
        # this analyzer doesn't carry a typing pass. The emitter still
        # gates on `_reference_fields` for the terminal field — wrong
        # op would surface as a downstream emit mismatch. (Bug-followup:
        # wire chained-LHS REFERENCE detection once `_expr_types` is
        # available at analyzer time.)
        return

    if isinstance(s, AssignStmt):
        if s.chain:
            # A write into another object's field, judged at its last field.
            bound = (
                getattr(getattr(_PROGRAM[0], "symbols", None), "bound_assign_targets", None) or {}
            ).get(getattr(s, "nid", None))
            terminal = (
                _terminal_field(
                    _field_named(_class_of(getattr(bound, "type", bound)), s.chain[0]), s.chain[1:]
                )
                if bound is not None
                else None
            )
            _judge_chained(s, terminal, src, c)
        if not s.chain and s.name in ref_locals and s.op != "=@":
            _fire(s, src, c)
        elif not s.chain and (
            s.name in ref_locals
            or s.name in owned_locals
            or s.op == "=@"
            or (
                s.op == "="
                and s.name in _MUTABLE_LOCALS[0]
                and s.name not in _UNBOUND_MUTABLE_SLOTS[0]
            )
        ):
            # The positive branch: a REFERENCE local re-bound with `=@`, a local this
            # walk saw declared as no REFERENCE, or any `=@` — which re-binds,
            # whatever its target is, and so never writes a REFERENCE with `=`/`:=`.
            _vouch_rebound(s)
        # `=@` binds a BORROW, so its RHS must be something that outlives the
        # statement. A by-value method call yields a TEMPORARY, and binding to
        # it dangles at once — E3021, checked for both this arm and the
        # declaration arm by `_check_rebind_rhs`.
        if not s.chain and s.op == "=@":
            _check_rebind_rhs(getattr(s, "expr", None), s, c, src)
            if s.name in _UNBOUND_MUTABLE_SLOTS[0]:
                ref_locals.discard(s.name)
        return

    # Nested blocks — recurse with a snapshot of `ref_locals` so the
    # nested scope's additions don't leak back to the parent (mirrors
    # `reference_init_diagnostics.py`'s conservative join). Every block the
    # statement holds, derived from its fields, so every arm is entered once: an
    # IF's ELSE, a VALUE MATCH arm and its DEFAULT, a WHEN IMPLEMENTS arm and a
    # RECOVER arm.
    for block in statement_blocks(s):
        _walk_block(block, c, ref_fields, set(ref_locals), src, set(owned_locals))


def _returns_a_borrow(call, program) -> "bool | None":
    """Does:    tests whether a method call yields a borrow (its declaration RETURNS REFERENCE
             or MUTABLE REFERENCE) rather than a value the caller must own.
    When:    _check_rebind_rhs, for an `=@` whose source is a method call.
    Expects: call: a MethodCallExpr. program: the analyzed Program.
    Returns: True when any same-named method on the receiver's class returns a reference;
             False when none does; None when the callee cannot be resolved.
    Mutates: nothing.
    Fails:   returns None, so the call is left alone, with no symbol tables, an untyped or
             lowercase receiver type, or no method of that name.
    Errors:  never.
    """
    expr_types = resolved_table(program) or {}
    tables = getattr(program, "symbols", None)
    if tables is None:
        return None
    recv_t = resolved_of(expr_types, getattr(call, "obj", None))
    name = head_name(recv_t)
    if not name or not name[0].isupper():
        return None
    decl = tables.lookup_class(name) if hasattr(tables, "lookup_class") else None
    if decl is None:
        return None
    named = [
        m
        for m in (getattr(decl, "methods", None) or [])
        if getattr(m, "name", None) == getattr(call, "method", None)
    ]
    if not named:
        return None
    return any(
        getattr(m, "returns_is_reference", False)
        or getattr(m, "returns_is_mutable_reference", False)
        for m in named
    )


def _check_rebind_rhs(rhs, stmt, c, src: str) -> None:
    """Does:    reports E3021 when the source of an `=@` is a temporary the borrow cannot
             outlive: a CREATE, or a method call that returns by value.
    When:    _walk_stmt, for an `=@` declaration or plain `=@` assignment.
    Expects: rhs: the source expression, or None. stmt: the binding statement. c: the class.
             src: the fallback file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for None, any other expression kind, a call that returns a borrow
             or cannot be resolved, or before diagnose_reference_op has set `_PROGRAM`.
    Errors:  E3021, fatal, so the build fails; with no CES engine, a SyntaxError naming E3021.

    The LHS being owned is NOT the error: the L-8 OWNING -> HANDLE mode flip
    (smokes/modeFlipSmoke) rebinds an owned local to `holder->storedRef()`, which RETURNS
    MUTABLE REFERENCE, and that is the feature working. What dangles is a by-value RHS:
    `w =@ src->view(0, 5)` lowers to `_ev_unique<StringView>(...).get()`, a handle to a
    temporary destroyed at the end of that very statement. In ASSIGNMENT position that
    reached clang ("no viable conversion from 'ENVZN::StringView *' to
    '_ev_unique<StringView>'"); in DECLARATION position it was worse, compiling and reading
    freed storage with no diagnostic at all.
    """
    if rhs is None or _PROGRAM[0] is None:
        return
    if isinstance(rhs, CreateExpr):
        _what = "a freshly created value"
    elif isinstance(rhs, MethodCallExpr):
        if _returns_a_borrow(rhs, _PROGRAM[0]) is not False:
            return  # borrow, or unresolved — leave it alone
        _what = f"the value returned by `{getattr(rhs, 'method', '?')}()`"
    else:
        return
    line = getattr(stmt, "line", 0)
    _fsrc = getattr(c, "source_file", "") or src
    if ces._ces:
        ces._ces.report_fatal(
            3021,
            _fsrc,
            line,
            getattr(stmt, "col", 0) or 0,
            at=stmt,
            detail=(
                f"`=@` binds a borrow, but {_what} is a temporary that "
                f"nothing owns — it is destroyed at the end of this "
                f"statement, leaving the borrow dangling"
            ),
        )
    raise SyntaxError(
        f"Line {line}: `=@` cannot bind to {_what} — a temporary is destroyed "
        f"at the end of the statement and the borrow would dangle. Bind the "
        f"value to an owning local first, or call a method that RETURNS "
        f"REFERENCE. See E3021."
    )


def _class_of(type_ref):
    """Does:    finds the class, STRUCT or UNION a declared type names.
    When:    _terminal_field, following a chain; _walk_stmt, for an AssignStmt chain's root.
    Expects: type_ref: a TypeRef, or None.
    Returns: the declaration; a primitive with a backing class (`opaque`) names that class,
             and a class's own PRIVATE STRUCT is found when exactly one has the name. None
             for a primitive, an array, or a name that does not resolve.
    Mutates: nothing.
    Fails:   returns None with no symbol tables in `_PROGRAM`.
    Errors:  never.

    The last field's own flags then say whether it is a REFERENCE.
    """
    if (
        type_ref is None
        or getattr(type_ref, "is_array", False)
        or getattr(type_ref, "fixed_dims", None)
    ):
        return None
    tables = getattr(_PROGRAM[0], "symbols", None)
    name = getattr(type_ref, "name", None)
    if tables is None or not name or not hasattr(tables, "lookup_class"):
        return None
    backing = primitives.get(name)
    if backing is not None and backing.backing_class:
        name = backing.backing_class  # `opaque` holds its `PRIMITIVE Opaque` block's fields
    nested = [
        d
        for structs in (getattr(tables, "class_nested_structs", None) or {}).values()
        for n, d in structs.items()
        if n == name
    ]
    # A class's own PRIVATE STRUCT is in no module table; one of the name is unambiguous.
    return (
        tables.lookup_class(name)
        or tables.structs.get(name)
        or tables.unions.get(name)
        or (nested[0] if len(nested) == 1 else None)
    )


def _field_named(cls, name):
    """Does:    finds a declaration's field by name.
    When:    _walk_stmt and _terminal_field.
    Expects: cls: a declaration, or None. name: the field name.
    Returns: the first field of that name, or None.
    Mutates: nothing.
    Fails:   returns None for None or a missing field.
    Errors:  never.
    """
    return next((f for f in (getattr(cls, "fields", None) or ()) if f.name == name), None)


def _terminal_field(field, rest):
    """Does:    follows a chain of field names from a field through each field's declared
             class.
    When:    _walk_stmt, for a chained SelfAssignStmt or AssignStmt.
    Expects: field: the chain's first field, or None. rest: the remaining field names.
    Returns: the last field, or None where a link does not resolve.
    Mutates: nothing.
    Fails:   returns None for an unresolved link.
    Errors:  never.
    """
    for name in rest:
        if field is None:
            return None
        field = _field_named(_class_of(field.type), name)
    return field


def _judge_chained(stmt, terminal, src: str, c) -> None:
    """Does:    applies E1111 to a chained target: a REFERENCE last field takes only `=@`.
    When:    _walk_stmt, for a chained SelfAssignStmt or AssignStmt.
    Expects: stmt: the assignment. terminal: its last field, or None. src: the fallback file.
             c: the class.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_rebound, for a last field that is neither a
             misused REFERENCE nor a MUTABLE REFERENCE.
    Fails:   does nothing when the chain did not resolve.
    Errors:  none of its own; E1111 through _fire.
    """
    if terminal is None:
        return
    if getattr(terminal, "is_reference", False) and stmt.op != "=@":
        _fire(stmt, src, c)
    elif not getattr(terminal, "is_mutable_reference", False):
        _vouch_rebound(stmt)


def _vouch_rebound(stmt) -> None:
    """Does:    vouches REFERENCE_TARGET_REBOUND for an assignment that writes no REFERENCE
             with `=` or `:=`.
    When:    _walk_stmt and _judge_chained, on their positive branches.
    Expects: stmt: the assignment statement.
    Returns: nothing.
    Mutates: the ledger of the program in `_PROGRAM`.
    Fails:   does nothing when no ledger is open, the node has no entry, or it does not owe
             the obligation.
    Errors:  never.
    """
    program = _PROGRAM[0]
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import REFERENCE_TARGET_REBOUND
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(REFERENCE_TARGET_REBOUND.name):
        vouch(program, stmt, REFERENCE_TARGET_REBOUND, "reference_op")


def _fire(stmt, src: str, c=None) -> None:
    """Does:    reports E1111 for one assignment that writes a REFERENCE without `=@`.
    When:    _walk_stmt and _judge_chained.
    Expects: stmt: the assignment. src: the MODULE path, the fallback. c: the class, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E1111, fatal, so the build fails; with no CES engine, a SyntaxError naming
             E1111.

    `src` alone would point the developer at a directory rather than the line, so the class's
    own `source_file` (one class per file) is preferred whenever the caller supplies it, which
    both call sites do. The column comes from `at=`.
    """
    # `ces.span_of` reads the column, as it does for every report.
    line = getattr(stmt, "line", 0)
    _fsrc = (getattr(c, "source_file", "") or src) if c is not None else src
    if ces._ces:
        ces._ces.report_fatal(1111, _fsrc, line, at=stmt)
    raise SyntaxError(
        f"Line {line}: REFERENCE types require usage of `=@` for assignment. See E1111."
    )


# ── `=@` LHS must be a REFERENCE field ──────────────────────────────


def _reject_rebind_on_non_reference(program: "Program", index=None) -> None:
    """Does:    reports E1122 for an `=@` whose target is a field of this class that is not a
             REFERENCE or MUTABLE REFERENCE.
    When:    the analyzer pipeline's `reject_rebind_non_reference` pass (pipeline_definition);
             tests/test_passes.py, tests/test_mono_census_fixes.py.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   a chained target (`.head.next.prev_ref =@ .x`) is trusted, not judged: per-class
             field lookup along the chain is V2 work.
    Errors:  E1122, fatal, so the build fails; with no CES engine, a SyntaxError naming E1122.

    `_validate_reference_fields` (reference_field_diagnostics) checks REFERENCE-field `=@`
    sites, but only in classes that have a REFERENCE field; a HANDLE-mode local is checked in
    `_validate_local_handles`. This closes the rest: `=@` on a plain field in any class, which
    would emit a raw pointer into a value field. Every executable body is checked. The report
    names the STATEMENT's own file and span, never the class's: an instance's or an included
    body can come from another file, and pairing the class's file with the statement's line
    pointed at an unrelated line (`Array.ev:61`, a doc comment).
    """
    # Every executable body, CLEANUP and CONVERSIONS operators included.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for owner, c, mbody in executable_bodies(index):
        ref_field_names = {
            f.name
            for f in c.fields
            if getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False)
        }
        mname = member_name(c, owner)
        for sa in _iter_self_assigns(mbody):
            if getattr(sa, "op", "=") != "=@":
                continue
            # Chained-LHS rebind (e.g. `.head.next.prev_ref =@ .x`):
            # the actual write target is the last chain link, not
            # `.head`. V1 trusts the chain target — full per-class
            # field-type lookup along the chain is V2 work.
            if getattr(sa, "chain", None):
                continue
            if sa.field not in ref_field_names:
                # The STATEMENT's own file and span, never the class's file: an
                # instance's (or an included) body can come from another file, and
                # pairing the class's file with the statement's line pointed at an
                # unrelated line (`Array.ev:61`, a doc comment).
                src = ces.file_of(sa) or getattr(c, "source_file", "")
                line = getattr(sa, "line", 0) or 0
                if ces._ces:
                    ces._ces.report_fatal(
                        1122,
                        src,
                        line,
                        getattr(sa, "col", 0) or 0,
                        at=sa,
                        detail=f"`.{sa.field}` in `{c.name}` is not a REFERENCE field — "
                        f"use `:=` to transfer ownership or `=` to assign a value",
                    )
                raise SyntaxError(
                    f"class '{c.name}' / {mname}: `=@` may only assign "
                    f"to a REFERENCE field; `.{sa.field}` is not a "
                    f"REFERENCE field. Use `=` for primitive/value "
                    f"assignment or `:=` for ownership transfer. See E1122."
                )


# ── a SHARED MUTABLE REFERENCE field is bound only in its class's INIT ──


def _reject_shared_bind_outside_init(program: "Program", index=None) -> None:
    """Does:    reports E1125 for an `=@` into a SHARED MUTABLE REFERENCE field anywhere but
             its own class's INIT.
    When:    the analyzer pipeline's `shared_bind_outside_init` pass (pipeline_definition);
             tests/test_shared_bind_outside_init.py.
    Expects: program: the analyzed Program, its `symbols` built (an AssignStmt's root is
             found through `bound_assign_targets`). index: the pipeline's node index, or
             None to build one.
    Returns: nothing.
    Mutates: the module-level `_PROGRAM`, for the chain lookups.
    Fails:   a chain whose links do not resolve is not judged.
    Errors:  E1125, fatal, so the build fails; with no CES engine, a SyntaxError naming
             E1125.

    Constitution I.I.vi(c): a SHARED MUTABLE REFERENCE field is bound at INIT from a
    MUTABLE REFERENCE parameter, and the bind takes a strong count. The one legal form is
    `.sf =@ <param>` inside the declaring class's own INIT (an extra INIT included); what
    that form must prove is left to E3048 (verify/shared_ref_flow) and the reference-field
    checks, untouched here. Every other `=@` into such a field is E1125 (gh #733):
      - `x.sf =@ y` in any body, `x` a parameter or a local (an AssignStmt chain);
      - `.a.sf =@ y`, a field of another object reached through SELF (a SelfAssignStmt
        chain), in any body, INIT included;
      - `.sf =@ y` in a METHOD, an operator or the CLEANUP of the declaring class.
    Those binds had no proof (E3048 checks construction sites only) and no lowering (a raw
    pointer stored into `_ev_shared<T>`, which clang refused, E9028). `=` and `:=` on such
    a field are other rules'.
    """
    _PROGRAM[0] = program
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    bound_targets = getattr(getattr(program, "symbols", None), "bound_assign_targets", None) or {}
    for owner, c, body in executable_bodies(index):
        in_init = isinstance(owner, InitDecl)
        for s in iter_statements(body):
            if getattr(s, "op", None) != "=@":
                continue
            if isinstance(s, SelfAssignStmt):
                chain = getattr(s, "chain", None) or []
                if chain:
                    terminal = _terminal_field(_field_named(c, s.field), chain)
                    where = "through another object, not SELF"
                else:
                    terminal = _field_named(c, s.field)
                    if in_init:
                        continue  # the legal form: SELF's own field, in its INIT
                    where = f"in `{member_name(c, owner)}`, which is not an INIT"
                shown = ".".join([f".{s.field}", *chain])
            elif isinstance(s, AssignStmt) and s.chain:
                bound = bound_targets.get(getattr(s, "nid", None))
                if bound is None:
                    continue
                terminal = _terminal_field(
                    _field_named(_class_of(getattr(bound, "type", bound)), s.chain[0]),
                    s.chain[1:],
                )
                where = f"through `{s.name}`, not SELF"
                shown = ".".join([s.name, *s.chain])
            else:
                continue
            if terminal is None or not getattr(terminal, "is_mutable_reference", False):
                continue
            src = ces.file_of(s) or getattr(c, "source_file", "")
            line = getattr(s, "line", 0) or 0
            if ces._ces:
                ces._ces.report_fatal(
                    1125,
                    src,
                    line,
                    getattr(s, "col", 0) or 0,
                    at=s,
                    detail=f"`{shown}` is a SHARED MUTABLE REFERENCE field, bound {where} — "
                    f"bind it in its class's INIT and pass the shared object at construction",
                )
            raise SyntaxError(
                f"Line {line}: `{shown} =@` binds a SHARED MUTABLE REFERENCE field outside "
                f"its class's INIT. See E1125."
            )
