# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/lifetime_analysis.py — handle-guarantor classification
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.lifetime_analysis
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Classify the lifetime guarantor of every REFERENCE-bound local in
#   every method/INIT body. Catches "handle escape" patterns — a handle
#   sourced from a local that the method's caller still holds after the
#   local's scope ends. Closes L-10.1.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Public entries:
#     - `analyze_program(program)` — walk every class / INIT / method;
#       returns and side-stashes `dict[(class, method), {handle: kind}]`
#       on `program.handle_guarantors`. Kind ∈ {SELF, INIT_PARAM, LOCAL,
#       UNKNOWN}.
#     - `is_return_safe_handle(source_expr, guarantors, init_params, …)`
#       — predicate used by the structural REFERENCE validator under
#       `context == "return"` to reject local-rooted handle returns.
#
#   For each `T x =@ source`, the walker classifies the binding's
#   guarantor: SELF when the source is rooted at SELF (`=@ SELF`,
#   `=@ .field`, `=@ .field.subfield`, or a method call with a SELF-
#   rooted receiver, or a transitive closure through a prior SELF-
#   classified VarRef); INIT_PARAM when the source is an INIT parameter
#   (V1 treats these as SELF-equivalent — the param lives for the call
#   frame which outlives the caller's expression); LOCAL otherwise.
#
#   Out of scope (deferred): outer-scope-capture detection (e.g.
#   `outerVar = handleLocal` where outerVar's scope strictly outlives
#   the guarantor's). Requires per-scope binding tracking; not on the
#   kernel-preview critical path.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   Guarantor kinds are plain strings (SELF, INIT_PARAM, LOCAL, UNKNOWN)
#   rather than an Enum so the values flow naturally into diagnostics.
#   Per-class `ref_methods` set drives Condition-3 classification (handle
#   sourced from a REFERENCE-returning method call).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   SELF / INIT_PARAM / LOCAL / UNKNOWN       — guarantor kind constants
#   analyze_program(program)                  — public entry
#   _walk_method(body, init_params, is_init, ref_methods)
#   _walk_block(stmts, guarantors, init_params, is_init, ref_methods)
#   _walk_stmt(stmt, guarantors, init_params, is_init, ref_methods)
#   _classify_source(source, guarantors, init_params, …)
#   _is_self_rooted(expr)                     — predicate: rooted at SELF
#   _merge_kinds(a, b)                        — join kinds at branch points
#   is_return_safe_handle(source_expr, guarantors, init_params, …)
# ─────────────────────────────────────────────────────────────────────────────
"""REFERENCE-handle lifetime analysis.

Phase 5 of the analyzer-pass implementation plan: track the lifetime
guarantor of every REFERENCE-bound local in each method body, and use
the result to detect "handle escape" patterns where a handle outlives
the entity it's anchored on.

Closes L-10.1. The pre-existing `_structural_validate` already accepts
the four spec-level Conditions for `=@` bindings (1: SELF-rooted; 2:
INIT param; 1e: V1 splice-pattern relaxation for any class-typed
local/param; 3: REFERENCE-returning method call). What was missing:
when a handle's source is a *local* var, returning that handle from
a `RETURNS REFERENCE T` method dangles — the local dies as the
method exits, but the caller still holds the raw pointer.

Implementation:
  - Per (class, method), walk the method body in source order.
  - For each `T x =@ source`, classify the binding's lifetime
    guarantor:
        SELF — source is rooted at SelfRef (e.g. `=@ SELF`,
               `=@ .field`, `=@ .field.subfield`).
        SELF — source is a method call with a SELF-rooted receiver.
        SELF — source is a VarRef whose previously-recorded guarantor
               is SELF (transitive closure for handle-to-handle binds).
        INIT_PARAM — source is an INIT parameter (V1: treated as SELF-
                     equivalent because params live for the call frame
                     which the caller's expression scope outlives).
        LOCAL — source is anything else (a local-rooted method call,
                a bare local VarRef, an unknown chain, etc.).
  - Result attached to `program.handle_guarantors` keyed by
    `(class_name, method_name)` mapping to `{handle_name: kind}`.
  - `_structural_validate` consumes this when `context == "return"` to
    reject local-rooted handle returns that the V1 splice-pattern
    relaxation would otherwise let through.

Out of scope (still deferred):
  - Outer-scope-capture detection (`outerVar = handleLocal` where
    outerVar's scope strictly outlives the guarantor's). Requires per-
    scope binding tracking; not on the kernel-preview critical path.
"""

from __future__ import annotations
from compiler.analyze.control_flow_scope import statement_blocks
from compiler.common.guarantor_key import guarantor_key  # noqa: F401 — moved to common/ in Phase 6 of 11

from typing import TYPE_CHECKING

from compiler.common.ast_nodes import (
    VarRef,
    VarDecl,
    AssignStmt,
    SelfRef,
    FieldAccess,
    MethodCallExpr,
    NoneLit,
    IndexExpr,
    MultiAssignStmt,
    IfStmt,
    PipeResultExpr,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

# {bind name: argument index} for every FOREIGN BIND that returns a REFERENCE and
# takes exactly one REFERENCE parameter: the result borrows from that argument, by
# the elision a REFERENCE-returning method has (one REFERENCE parameter names the
# source, E6049; Brian 2026-11-24, UNSAFE never discharges the claim itself). Set
# for the program being walked by `analyze_program`.
_FOREIGN_BORROW_ARGUMENT: dict[str, int] = {}


def foreign_borrow_arguments(program) -> dict[str, int]:
    """{bind name: index of its one REFERENCE parameter} for each FOREIGN BIND in
    `program` that returns a REFERENCE; a bind with none or several names no
    source, and is left out."""
    out: dict[str, int] = {}
    for fd in getattr(program, "foreigns", None) or []:
        if not (
            getattr(fd, "returns_is_reference", False)
            or getattr(fd, "returns_is_mutable_reference", False)
        ):
            continue
        borrowed = [
            i
            for i, p in enumerate(getattr(fd, "params", None) or [])
            if getattr(p, "is_reference", False) or getattr(p, "is_mutable_reference", False)
        ]
        if len(borrowed) == 1:
            out[fd.name] = borrowed[0]
    return out


# Guarantor kinds. Strings rather than an Enum so the values flow
# naturally into diagnostics.
SELF = "SELF"
INIT_PARAM = "INIT_PARAM"
LOCAL = "LOCAL"
UNKNOWN = "UNKNOWN"


def analyze_program(program: "Program") -> dict:
    """Walk every METHOD and INIT body in every class — by rule, not by
    omission: the table answers which handles a body may store into SELF's
    REFERENCE fields (`reference_fields`), and a CONVERSIONS operator has no
    SELF while CLEANUP stores nothing that outlives it; the table is also keyed
    for the EvIR by `MethodId`, which neither has. Return a dict
    keyed by `(class_name, method_name)` mapping to `{handle_name:
    kind}` where kind is SELF / INIT_PARAM / LOCAL / UNKNOWN.

    Side effect: also writes the result to `program.handle_guarantors`
    so downstream validators can read it without re-passing.
    """
    # KEYED BY THE DECLARATION OBJECT, not by `(class, method)` (2026-09-11,
    # closing the 2d guarantor debt). Envzn overloads by argument TYPE, so a name
    # key collides: 131 of 1,103 kernel entries could not be routed to a full
    # `MethodId` because `(class, method)` named more than one method, and
    # `facts_build` skipped them rather than guess. A declaration object IS one
    # method — there is nothing to disambiguate — and every consumer walks the same
    # `program.classes`, so it holds the same object this pass keyed on.
    #
    # It also retires a real defect: multiple INITs used to SHARE `(class, "INIT")`
    # and merge with "last writer wins", which silently bound one constructor's
    # guarantors to another. `DataValue.INIT` alone has four overloads.
    result: dict = {}
    _FOREIGN_BORROW_ARGUMENT.clear()
    _FOREIGN_BORROW_ARGUMENT.update(foreign_borrow_arguments(program))
    for c in program.classes:
        # Collect REFERENCE-returning method names for this class —
        # used by guarantor classification when source is a method
        # call (Condition 3).
        ref_methods = {m.name for m in c.methods if getattr(m, "returns_is_reference", False)}

        # INIT — singular plus extras.
        if c.init is not None:
            params = {p.name for p in c.init.params}
            guarantors = _walk_method(c.init.body, params, is_init=True, ref_methods=ref_methods)
            result[guarantor_key(c.name, c.init)] = guarantors
        for ii in getattr(c, "extra_inits", None) or []:
            params = {p.name for p in ii.params}
            guarantors = _walk_method(ii.body, params, is_init=True, ref_methods=ref_methods)
            # Each INIT keeps its OWN entry now. This used to merge every overload
            # onto one key with "last writer wins" — see the note on `result`.
            result[guarantor_key(c.name, ii)] = guarantors

        for m in c.methods:
            params = {p.name for p in m.params}
            guarantors = _walk_method(m.body, params, is_init=False, ref_methods=ref_methods)
            result[guarantor_key(c.name, m)] = guarantors

    program.handle_guarantors = result
    return result


def _walk_method(body: list, init_params: set, is_init: bool, ref_methods: set) -> dict[str, str]:
    """Walk a method body recursively; classify the guarantor of every
    `=@`-bound handle local. Returns `{handle_name: kind}` for every
    such local seen anywhere in the body (including inside branches —
    Phase 5 doesn't model branch-local scoping, so a handle declared
    inside an IF body is recorded at method scope. Sufficient for the
    RETURN-escape check; outer-scope-capture detection is deferred)."""
    guarantors: dict[str, str] = {}
    _walk_block(body, guarantors, init_params, is_init, ref_methods)
    return guarantors


def _walk_block(
    stmts: list, guarantors: dict, init_params: set, is_init: bool, ref_methods: set
) -> None:
    """Walk a statement block, classifying every handle binding it contains."""
    for s in stmts:
        _walk_stmt(s, guarantors, init_params, is_init, ref_methods)


def _walk_stmt(stmt, guarantors: dict, init_params: set, is_init: bool, ref_methods: set) -> None:
    """Visit one statement; classify any `=@` handle bindings.
    Recurses into block-bearing statements."""
    # `T x =@ source` — VarDecl with op="=@".
    if isinstance(stmt, VarDecl) and getattr(stmt, "op", "=") == "=@":
        if stmt.init is not None and not isinstance(stmt.init, NoneLit):
            kind = _classify_source(stmt.init, guarantors, init_params, is_init, ref_methods)
        else:
            # `REFERENCE T x = NONE` — nullptr handle; no source to
            # classify. Mark UNKNOWN so any subsequent rebind-or-RETURN
            # gets the appropriate diagnostic.
            kind = UNKNOWN
        guarantors[stmt.name] = kind
        return

    # `x =@ source` — AssignStmt with op="=@" (rebind).
    if isinstance(stmt, AssignStmt) and getattr(stmt, "op", "=") == "=@":
        # Skip chained-LHS — that writes to a field of x, not x itself.
        if not getattr(stmt, "chain", None) and isinstance(stmt.name, str):
            kind = _classify_source(stmt.expr, guarantors, init_params, is_init, ref_methods)
            # Rebind: take the more-restrictive of the prior and new
            # guarantors, since either path could be reached at RETURN
            # time. Order: LOCAL > UNKNOWN > INIT_PARAM > SELF.
            prior = guarantors.get(stmt.name)
            guarantors[stmt.name] = _merge_kinds(prior, kind)
        return

    # Per-slot multi-decl: `REFERENCE T? handle, STATUS s := recv->call(...)`.
    # The RHS is a single method call returning a tuple; each REFERENCE
    # slot inherits the call's lifetime classification (Phase 5 MVP:
    # all REFERENCE slots from the same method-call source share the
    # receiver's guarantor — sufficient for the kernel's dictionary /
    # set lookup-reference patterns). Non-REFERENCE slots (int32,
    # STATUS, etc.) need no guarantor entry.
    if isinstance(stmt, MultiAssignStmt):
        kind = _classify_source(stmt.rhs, guarantors, init_params, is_init, ref_methods)
        # E2067 follow-on: bare-name multi-assign `name1, name2 =@ recv->call(...)`
        # has no per-slot type info (first_type is a placeholder). The
        # operator alone tells us at least the first slot is REFERENCE
        # (the kernel only uses `=@` when the source method has a
        # REFERENCE position). Record guarantors for every name; non-
        # REFERENCE slots are simply not consulted by the escape check.
        if getattr(stmt, "first_is_existing", False):
            if getattr(stmt, "op", ":=") == "=@":
                guarantors[stmt.first_name] = kind
                for nm in stmt.extra_names:
                    guarantors[nm] = kind
            return
        first_type = getattr(stmt, "first_type", None)
        if getattr(first_type, "is_reference", False):
            guarantors[stmt.first_name] = kind
        for nm, tr in zip(stmt.extra_names, stmt.extra_types or []):
            if getattr(tr, "is_reference", False):
                guarantors[nm] = kind
        return

    # Block-bearing statements — recurse.
    # Every block the statement holds, in source order, derived from its
    # fields. The hand-listed descent this replaces never entered a VALUE MATCH
    # DEFAULT or a WHEN IMPLEMENTS arm, and walked an IF's ELSE before its THEN,
    # which decides the classification when both arms bind the same handle
    # (Phase 7 of 11, step 11).
    if isinstance(stmt, IfStmt):
        # A `$=` / `$RETURNED` read in a THEN body is the condition's pipe result:
        # it is guaranteed by what that call's REFERENCE is (gh #551 survey,
        # `value =@ $RETURNED` after `IF .data->peekLast() THEN`).
        for clause in [stmt.if_clause, *(stmt.elif_clauses or [])]:
            producer = clause.cond if isinstance(clause.cond, MethodCallExpr) else None
            _PRODUCERS.append(producer)
            try:
                _walk_block(clause.body or [], guarantors, init_params, is_init, ref_methods)
            finally:
                _PRODUCERS.pop()
        _PRODUCERS.append(None)
        try:
            _walk_block(stmt.else_body or [], guarantors, init_params, is_init, ref_methods)
        finally:
            _PRODUCERS.pop()
        return
    for block in statement_blocks(stmt):
        _walk_block(block, guarantors, init_params, is_init, ref_methods)


# The pipe call whose result a `$=` in the body being walked reads (None outside a
# THEN body, or under a condition that is not a call).
_PRODUCERS: list = []


# DEAD-CANDIDATE 2026-10-08 — the hand-listed descent replaced above.
#     for attr in ("body", "else_body", "none_body", "finally_body"):
#         block = getattr(stmt, attr, None)
#         if isinstance(block, list):
#             _walk_block(block, guarantors, init_params, is_init, ref_methods)
#     if hasattr(stmt, "if_clause") and stmt.if_clause is not None:
#         inner = getattr(stmt.if_clause, "body", None)
#         if inner:
#             _walk_block(inner, guarantors, init_params, is_init, ref_methods)
#     for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#         clauses = getattr(stmt, attr, None)
#         if clauses:
#             for cl in clauses:
#                 inner = getattr(cl, "body", None)
#                 if inner:
#                     _walk_block(inner, guarantors, init_params, is_init,
#                                   ref_methods)
#
#
# # ── Source classification ─────────────────────────────────────────────────


def _classify_source(
    source, guarantors: dict, init_params: set, is_init: bool, ref_methods: set
) -> str:
    """Map an `=@` source expression to its lifetime guarantor kind.

    The classification is conservative: anything we can't statically
    pin to SELF or an INIT param falls through to LOCAL or UNKNOWN.
    Conservative kinds bias toward rejecting unsafe RETURNs."""
    # SELF / .field / .field.x... — chain rooted at SelfRef.
    if _is_self_rooted(source):
        return SELF
    # `$=` / `$RETURNED` (or `$=[i]`): the pipe result of the THEN body's condition,
    # classified as that call is; outside one, nothing is known.
    if isinstance(source, IndexExpr) and isinstance(source.obj, PipeResultExpr):
        source = source.obj
    if isinstance(source, PipeResultExpr):
        producer = _PRODUCERS[-1] if _PRODUCERS else None
        if producer is None or source.kind != "slot":
            return UNKNOWN
        source = producer
    if isinstance(source, IndexExpr):
        # An element lives in its container (Bug #60, as `_is_self_rooted` reads it):
        # `b.data[i]` off a handle local is guaranteed by what guarantees `b`.
        return _classify_source(source.obj, guarantors, init_params, is_init, ref_methods)
    # Method call — receiver-driven.
    if (
        isinstance(source, MethodCallExpr)
        and isinstance(source.obj, VarRef)
        and source.obj.name == "FOREIGN"
        and source.method in _FOREIGN_BORROW_ARGUMENT
    ):
        # A FOREIGN BIND's REFERENCE result lives in its one REFERENCE argument
        # (`FOREIGN::ev_arr_at[T](.store, i, …)` is a cell `.store` owns), so it
        # is guaranteed by what guarantees that argument.
        args = list(getattr(source, "args", None) or [])
        index = _FOREIGN_BORROW_ARGUMENT[source.method]
        if index < len(args):
            return _classify_source(args[index], guarantors, init_params, is_init, ref_methods)
        return UNKNOWN
    if isinstance(source, MethodCallExpr):
        # Only Condition-3 calls produce a handle; other calls return
        # owning unique_ptrs (no `=@` would be valid, the structural
        # validator rejects). For Phase 5 we trust the structural check
        # and look at the receiver's guarantor.
        if _is_self_rooted(source.obj):
            return SELF
        if isinstance(source.obj, VarRef):
            recv_guarantor = guarantors.get(source.obj.name)
            if recv_guarantor is not None:
                return recv_guarantor
            # Receiver is not a tracked handle — assume LOCAL.
            return LOCAL
        # Complex receivers (chain, indexed) — unknown.
        return UNKNOWN
    # Bare VarRef — propagate the source's guarantor if known.
    if isinstance(source, VarRef):
        if is_init and source.name in init_params:
            return INIT_PARAM
        prior = guarantors.get(source.name)
        if prior is not None:
            return prior
        # Unknown class-typed local — treat as LOCAL for safety.
        return LOCAL
    # FieldAccess on a local (chained access through a local var) —
    # the field's lifetime is bounded by the local. Treat as LOCAL.
    if isinstance(source, FieldAccess):
        # If the chain bottoms out at SelfRef, it's already handled
        # above; this branch covers chains rooted at a local.
        # `cur: object` — the walk starts at a FieldAccess and descends to an
        # arbitrary node, and `FieldAccess.obj` is declared `object`. The
        # annotation states what the LOOP does; the isinstance guards below
        # are what narrow it back to a usable type.
        cur: object = source
        while isinstance(cur, FieldAccess):
            cur = cur.obj
        if isinstance(cur, VarRef):
            if is_init and cur.name in init_params:
                return INIT_PARAM
            # A hop off a handle local is guaranteed by what guarantees the local, as
            # a hop off SELF is by SELF (Condition 1c): `cursor =@ cursor.next` walks
            # storage the list owns.
            prior = guarantors.get(cur.name)
            if prior is not None:
                return prior
            return LOCAL
    return UNKNOWN


def _is_self_rooted(expr) -> bool:
    """True iff `expr` is SelfRef or a chain (FieldAccess /
    MethodCallExpr / IndexExpr) that bottoms out at SelfRef.

    Bug #60: IndexExpr is treated as ownership-reachable through its
    `obj` — `.field[i]`'s lifetime is bounded by `.field`'s, which is
    bounded by SELF's when the chain bottoms out at SelfRef."""
    cur = expr
    while True:
        if isinstance(cur, SelfRef):
            return True
        if isinstance(cur, FieldAccess):
            cur = cur.obj
            continue
        if isinstance(cur, MethodCallExpr):
            cur = cur.obj
            continue
        if isinstance(cur, IndexExpr):
            cur = cur.obj
            continue
        return False


def _merge_kinds(a: str | None, b: str) -> str:
    """When a handle is rebound, the resulting lifetime guarantor is
    the more-restrictive of the prior and new kinds. Restriction
    ordering: LOCAL > UNKNOWN > INIT_PARAM > SELF.

    A rebind that *adds* a LOCAL-anchored binding to a previously-SELF
    handle must be treated as LOCAL afterward (the handle could be
    pointing at the local at RETURN time)."""
    if a is None:
        return b
    order = {LOCAL: 3, UNKNOWN: 2, INIT_PARAM: 1, SELF: 0}
    if order.get(a, 2) >= order.get(b, 2):
        return a
    return b


# ── Lifetime check at RETURN sites ────────────────────────────────────────


def is_return_safe_handle(
    source_expr, guarantors: dict, init_params: set, is_init: bool, ref_methods: set
) -> bool:
    """Return True iff the RETURN expression can safely escape the
    method as a REFERENCE handle. Used by `_structural_validate` when
    `context == "return"` to gate Condition 1e's bare-VarRef relaxation.

    Safe kinds: SELF (caller's receiver outlives the call), INIT_PARAM
    (the param's lifetime extends to the call frame which outlives the
    return). Unsafe: LOCAL, UNKNOWN — both could dangle.
    """
    kind = _classify_source(source_expr, guarantors, init_params, is_init, ref_methods)
    return kind in (SELF, INIT_PARAM)
