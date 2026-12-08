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
#   Codes fired: E1111. Bug #32 helper `_reject_rebind_on_non_reference`
#   also reports a no-code ValueError for the inverse direction (`=@`
#   targeting a non-REFERENCE field).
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
#       until its first `=@` (2026-10-12; `key = node.key` reached clang).
#
#   Nested statement blocks are walked with a snapshot of `ref_locals` so
#   the nested scope's additions don't leak back (matches
#   `reference_init_diagnostics`'s conservative join).
#
#   `_reject_rebind_on_non_reference` is the Bug #32 companion: any `=@`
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
#   _reject_rebind_on_non_reference(program)            — Bug #32 inverse rule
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
    member_name,
    statement_blocks,
)
from compiler.common import ces, primitives
from compiler.common.ast_nodes import (
    AssignStmt,
    SelfAssignStmt,
    VarDecl,
    CreateExpr,
    MethodCallExpr,
)
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import head_name
# DEAD-CANDIDATE 2026-10-08 — used only by the retired walk(s) below: IfStmt, MatchStmt

# The program under analysis, for the one check that needs its side-tables
# (`expr_types` / `symbols`). A one-slot list rather than threading `program`
# through eight walker signatures, matching `move_analysis._move_params`.
_PROGRAM: list = [None]
if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program
from compiler.analyze.support import _iter_self_assigns
# DEAD-CANDIDATE 2026-10-08 — used only by the retired walk(s) below: _all_inits


def diagnose_reference_op(program: "Program", src: str, index=None) -> None:
    """Walk every executable body — METHOD, INIT, extra INIT, CONVERSIONS
    operator, CLEANUP — and check op-discipline on every assignment whose LHS
    is REFERENCE-typed (class field, local, or chained-final-segment).
    Operators were never walked (Phase 7 of 11, step 11)."""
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
    """The named return slots of `owner` that are REFERENCE: (immutable, mutable).

    `RETURNS (REFERENCE K key | STATUS s)` names a slot the body binds with
    `=@`. It was never in `ref_locals`, so `key = node.key` passed this pass
    and reached clang as an assignment of a value to a pointer. A `MUTABLE
    REFERENCE` slot has the same hole until it is bound; after its `=@`, `=`
    is a write through it, which E3039 answers in V1."""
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
    """The parameters and named return slots of `owner` that are no REFERENCE: a
    bare `name = …` on one writes an owned value, so the walk knows it as owned
    from the start (Phase 9 of 11, step 4). A REFERENCE parameter is left out —
    whether one may be written is not this rule's to answer."""

    def _is_ref(p) -> bool:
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
    """Return the set of REFERENCE-typed field names declared on class `c`."""
    return {f.name for f in c.fields if getattr(f, "is_reference", False)}


def _walk_block(
    stmts,
    c,
    ref_fields: set[str],
    ref_locals: set[str],
    src: str,
    owned_locals: "set[str] | None" = None,
) -> None:
    """Walk one block. `ref_locals` is mutated as new REFERENCE locals
    appear in source order; the analyzer follows simple source-order
    flow (nested blocks see the enclosing scope's locals but their own
    additions don't leak out)."""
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
                # The positive branch (Phase 9 of 11, step 4): a REFERENCE field
                # re-bound with `=@`, or a field of this class that is no REFERENCE.
                _vouch_rebound(s)
        else:
            # gh #531: the chain's last field, found through the declared types.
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
            # gh #531: a write into another object's field, judged at its last field.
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
    # statement holds, derived from its fields: the hand-listed descent this
    # replaces walked an IF's ELSE twice and never entered a VALUE MATCH arm,
    # its DEFAULT, a WHEN IMPLEMENTS arm or a RECOVER arm (Phase 7 of 11,
    # step 11).
    for block in statement_blocks(s):
        _walk_block(block, c, ref_fields, set(ref_locals), src, set(owned_locals))


# DEAD-CANDIDATE 2026-10-08 — the hand-listed descent replaced above.
#     for attr in ("body", "else_body", "then_body", "finally_body"):
#         nested = getattr(s, attr, None)
#         if isinstance(nested, list):
#             _walk_block(nested, c, ref_fields, set(ref_locals), src,
#                         set(owned_locals))
#     if isinstance(s, IfStmt):
#         if s.if_clause is not None:
#             _walk_block(s.if_clause.body or [], c, ref_fields, set(ref_locals),
#                         src, set(owned_locals))
#         for ec in (s.elif_clauses or []):
#             _walk_block(ec.body or [], c, ref_fields, set(ref_locals), src,
#                         set(owned_locals))
#         if s.else_body:
#             _walk_block(s.else_body, c, ref_fields, set(ref_locals), src,
#                         set(owned_locals))
#     if isinstance(s, MatchStmt):
#         for wc in (s.when_clauses or []):
#             _walk_block(getattr(wc, "body", []) or [], c, ref_fields,
#                          set(ref_locals), src, set(owned_locals))
#         if getattr(s, "none_body", None):
#             _walk_block(s.none_body, c, ref_fields, set(ref_locals), src,
#                         set(owned_locals))


def _returns_a_borrow(call, program) -> "bool | None":
    """Does this method call yield a BORROW (its declaration RETURNS REFERENCE
    or MUTABLE REFERENCE), rather than a value the caller must own?

    None when the callee cannot be resolved — an unresolved call is left alone,
    the conservative default this file keeps everywhere else."""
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
    """E3021 — the RHS of `=@` must be something the borrow can outlive.

    `=@` binds a borrow, and the LHS being owned is NOT the error: the L-8
    OWNING -> HANDLE mode flip (smokes/modeFlipSmoke) rebinds an owned local to
    `holder->storedRef()`, which RETURNS MUTABLE REFERENCE, and that is the
    feature working. What dangles is a by-value RHS: `w =@ src->view(0, 5)`
    lowers to `_ev_unique<StringView>(...).get()`, a handle to a temporary
    destroyed at the end of that very statement. In ASSIGNMENT position that
    reached clang ("no viable conversion from 'ENVZN::StringView *' to
    '_ev_unique<StringView>'"); in DECLARATION position it was worse, compiling
    and reading freed storage with no diagnostic at all."""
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
    """The class, STRUCT or UNION a declared type names, or None (a primitive, an
    array, unresolved); the last field's own flags say whether it is a REFERENCE."""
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
    return next((f for f in (getattr(cls, "fields", None) or ()) if f.name == name), None)


def _terminal_field(field, rest):
    """Follow `rest` field names from `field` through each field's declared class;
    the last field, or None where a link does not resolve."""
    for name in rest:
        if field is None:
            return None
        field = _field_named(_class_of(field.type), name)
    return field


def _judge_chained(stmt, terminal, src: str, c) -> None:
    """E1111 for a chained target: a REFERENCE last field takes only `=@`. A target
    whose chain does not resolve is not judged."""
    if terminal is None:
        return
    if getattr(terminal, "is_reference", False) and stmt.op != "=@":
        _fire(stmt, src, c)
    elif not getattr(terminal, "is_mutable_reference", False):
        _vouch_rebound(stmt)


def _vouch_rebound(stmt) -> None:
    program = _PROGRAM[0]
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import REFERENCE_TARGET_REBOUND
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(REFERENCE_TARGET_REBOUND.name):
        vouch(program, stmt, REFERENCE_TARGET_REBOUND, "reference_op")


def _fire(stmt, src: str, c=None) -> None:
    """Report E1111 for a single offending assignment.

    `src` is the MODULE path, so a report built on it alone points the
    developer at a directory rather than at the line. The class's own
    `source_file` is the file the statement is in (one class per file), and
    is preferred whenever the caller can supply it — which both call sites
    now can. `src` remains the fallback for a class carrying no source file."""
    # #15 Phase 3 — this site's hand-rolled getattr pair was the ONE precedent
    # for reading a column; `ces.span_of` is now that reader for everyone, so
    # the one-off becomes the general case.
    line = getattr(stmt, "line", 0)
    _fsrc = (getattr(c, "source_file", "") or src) if c is not None else src
    if ces._ces:
        ces._ces.report_fatal(1111, _fsrc, line, at=stmt)
    raise SyntaxError(
        f"Line {line}: REFERENCE types require usage of `=@` for assignment. See E1111."
    )


# ── Bug #32: `=@` LHS must be a REFERENCE field ──────────────────────
# Extracted from module_driver.py (analyzer-pass / diagnostic-module
# split).


def _reject_rebind_on_non_reference(program: "Program", index=None) -> None:
    """Bug #32 — `=@` LHS must be a REFERENCE field (or HANDLE-mode local;
    that case is handled by Bug #30 in `_validate_local_handles`).

    Bug #29's `_validate_reference_fields` already verifies REFERENCE-
    field `=@` sites, but it only walks classes that have at least one
    REFERENCE field. The remaining gap closed here: `=@` on a non-
    REFERENCE field in any class — including classes without any
    REFERENCE fields — must produce a clear diagnostic instead of the
    silently-broken raw-pointer-into-value-field emit.
    """
    # Every executable body — CLEANUP and CONVERSIONS operators were never
    # checked (Phase 7 of 11, step 11).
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
