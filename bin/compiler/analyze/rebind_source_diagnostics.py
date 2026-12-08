# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/rebind_source_diagnostics.py — `=@` non-class-source rejection
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.rebind_source_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Phase 2.5 of the Path-1A memory-model rework. Rejects `=@` rebind whose
#   RHS is a fundamentally non-class source — primitive literals, STATUS
#   values, enum cases, and boolean predicates cannot be observed via
#   REFERENCE, since they're pass-by-value types with no identity. The
#   conservative literal-shape floor here is paired with a typing-based
#   reject when `expr_types` is populated.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT body, finds top-level `=@`-shaped `VarDecl`
#   and `AssignStmt` sites, and routes each RHS through
#   `_check_rebind_source`. Two rejection paths:
#
#     - literal-shape: RHS is one of the `_NON_CLASS_LITERAL_TYPES` —
#       IntLit, BoolLit, FloatLit, CharLit, StatusLit, IsValidExpr.
#     - resolved-type: RHS's type in `program.expr_types` resolves to a
#       primitive name (per `primitives.is_primitive`).
#
#   Both fire E2075. StringLit is intentionally excluded — String is a
#   built-in value type and any REFERENCE-to-String literal is rejected
#   elsewhere by the type system. Subtler VarRef shapes whose declared
#   type is class-typed but logically wrong are left to other passes.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_rebind_sources(program)                  — public entry
#   _walk_stmts(stmts, expr_types, source_file)       — recursive walker
#   _walk_stmt(stmt, expr_types, source_file)         — per-stmt dispatch
#   _check_rebind_source(rhs, expr_types, ...)        — E2075 core
# ─────────────────────────────────────────────────────────────────────────────
"""Rebind-source diagnostics (E2075).

Phase 2.5 of the Path-1A memory-model rework. The constitution
(§Memory Model > REFERENCE) restricts `=@` to a narrow set of RHS
shapes — the source must be a class-typed handle, a REFERENCE-returning
method call, or an indexed access into an owning collection. Primitives,
STATUS values, enum cases, and other non-class sources cannot be
observed via REFERENCE — they're pass-by-value types.

This pass fires E2075 for the obvious literal-shape rejections (e.g.
`REFERENCE T? r =@ 42`) plus, when `expr_types` is populated, the
broader case where the RHS's resolved type is a primitive. Subtler
cases (VarRef whose declared type is class-typed but logically wrong)
are left to other passes — this is the conservative floor.
"""

from __future__ import annotations
from compiler.analyze.control_flow_scope import index_for, owned
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import (
    array_dims,
    head_name,
    is_dynamic_array,
    is_fixed_array,
    is_mutable_reference,
    is_ndarray,
    is_reference,
    is_sso_array,
)

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.common.ces import file_of
from compiler.common.ast_nodes import (
    IntLit,
    BoolLit,
    FloatLit,
    CharLit,
    StatusLit,
    IsValidExpr,
    IndexExpr,
    MultiIndexExpr,
)
from compiler.common.ast_nodes import ArrayCellExpr, FieldAccess, VarRef
# DEAD-CANDIDATE 2026-10-08 — used only by the retired walk(s) below: AssignStmt, VarDecl

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Expression node classes whose value is fundamentally non-class.
_NON_CLASS_LITERAL_TYPES = (
    IntLit,
    BoolLit,
    FloatLit,
    CharLit,
    StatusLit,
    IsValidExpr,
)
# StringLit is intentionally excluded — String is a built-in value type
# (per §Type System), so a REFERENCE to a String literal is rejected
# by the type system elsewhere; we don't fire here.


def diagnose_rebind_sources(program: "Program", index=None) -> None:
    """Every executable body (METHOD, INIT, extra INIT, CONVERSIONS operator,
    CLEANUP, and the lambdas in them); fire E2075 on `=@` whose RHS is a
    fundamentally non-class expression (primitive literal, STATUS, boolean
    predicate).

    The `=@` sites are read off the node index. The walk this replaced descended
    through `then_body`, `stmts`, `cases`, `arms` and `block` — fields no node
    has — so it never entered an IF, MATCH, RECOVER or WHEN arm, and it skipped
    operators and CLEANUP (Phase 7 of 11, step 11). Bug #193's rule stands: the
    file is the offending node's own, never the merged program's."""
    program_source = getattr(program, "source_file", "")
    index = index_for(program, index, program_source)
    expr_types = resolved_table(program, index) or {}
    for entry, _owner, _cls in owned(index, ("VarDecl", "AssignStmt")):
        stmt = entry.node
        if getattr(stmt, "op", None) != "=@":
            continue
        rhs = stmt.init if entry.kind == "VarDecl" else stmt.expr
        if _check_rebind_source(
            rhs, expr_types, entry.source_file or program_source, getattr(stmt, "line", 0)
        ):
            _vouch_not_a_value(program, stmt)


def _vouch_not_a_value(program, stmt) -> None:
    """REBIND_SOURCE_NOT_A_VALUE where E2075 judged the source (Phase 9 of 11, step 4)."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import REBIND_SOURCE_NOT_A_VALUE
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(REBIND_SOURCE_NOT_A_VALUE.name):
        vouch(program, stmt, REBIND_SOURCE_NOT_A_VALUE, "rebind_source")


# DEAD-CANDIDATE 2026-10-08 — replaced by the node-index walk above (Phase 7 of 11,
# step 11). Remove after a clean full-suite run.
#     """Walk every method / INIT body; fire E2075 on `=@` whose RHS is
#     a fundamentally non-class expression (primitive literal, STATUS,
#     boolean predicate)."""
#     expr_types = getattr(program, "expr_types", None) or {}
#     program_source = getattr(program, "source_file", "")
#     for c in program.classes:
#         # Bug #193: use the offending CLASS's own source_file, not the merged
#         # program-level one (empty/wrong for a multi-file module → the E2075
#         # span showed `:31:0` with no filename, misdirecting triage to the
#         # entry file). Mirrors the correct W10086 sibling in
#         # reference_field_diagnostics (`getattr(c, "source_file", "")`).
#         source_file = getattr(c, "source_file", "") or program_source
#         all_inits = []
#         if c.init is not None:
#             all_inits.append(c.init)
#         all_inits.extend(getattr(c, "extra_inits", []) or [])
#         for ii in all_inits:
#             _walk_stmts(ii.body, expr_types, source_file)
#         for m in c.methods:
#             _walk_stmts(m.body, expr_types, source_file)
#
#
# def _walk_stmts(stmts, expr_types, source_file) -> None:
#     """Recurse through a list of statements, checking every `=@` site."""
#     for s in stmts:
#         _walk_stmt(s, expr_types, source_file)
#
#
# def _walk_stmt(stmt, expr_types, source_file) -> None:
#     """Check `=@` RHS shape on `stmt` and recurse into nested statement blocks."""
#     # Top-level `=@` checks: VarDecl(op="=@") and AssignStmt(op="=@").
#     if isinstance(stmt, VarDecl) and getattr(stmt, "op", None) == "=@":
#         _check_rebind_source(stmt.init, expr_types, source_file,
#                               getattr(stmt, "line", 0))
#     if isinstance(stmt, AssignStmt) and getattr(stmt, "op", None) == "=@":
#         _check_rebind_source(stmt.expr, expr_types, source_file,
#                               getattr(stmt, "line", 0))
#     # Recurse into nested blocks.
#     for attr in ("body", "then_body", "else_body", "stmts", "cases",
#                  "arms", "block", "finally_body"):
#         items = getattr(stmt, attr, None)
#         if isinstance(items, list):
#             _walk_stmts(items, expr_types, source_file)


def _check_rebind_source(rhs, expr_types, source_file, line) -> bool:
    """Fire E2075 when `rhs` is a non-class literal or resolves to a primitive.
    True where it judged the source and found a place, or a value whose type it
    resolved to something a reference can observe."""
    if rhs is None:
        return False
    # Bug #192 (regression of #60): an indexed access into an owning collection
    # (`value =@ .data[i]`) is one of the three constitution-allowed `=@` source
    # shapes (§Memory Model > REFERENCE — alongside class handles and
    # REFERENCE-returning calls). This is a SHAPE check: an IndexExpr always
    # observes an element living in a collection's storage, so its shape is
    # observable even when the element type is a primitive (`int32[]` → `int32`,
    # which carries no `is_reference` flag and would otherwise trip the
    # primitive rejection below). Ownership-reachability of the indexed
    # collection is the lifetime pass's job (`_structural_validate`, #60), not
    # this shape gate — so exempt every indexed access here.
    if isinstance(rhs, (IndexExpr, MultiIndexExpr)):  # an N-D cell is the same place
        return True
    # A native array's slot (`_ev_getArrAt(store, i)`) is the kernel's own indexed
    # access: the same place, whatever the element type.
    if isinstance(rhs, ArrayCellExpr) and rhs.op == "get":
        return True
    # R27 (#76 §6.4.3, #331): a variable or a field is a place too, whatever its
    # type. I.I(c.ii) lists "a variable, a field, an indexed access, or a method
    # result that itself returns a reference" with no primitive exclusion; this
    # gate refused a primitive one, so every node-container iterator
    # (`value =@ cursor.value`, a `T` field) failed for `LinkedList[int64]`.
    if isinstance(rhs, (VarRef, FieldAccess)):
        return True
    # Literal-shape rejections — primitives, STATUS, predicates.
    if isinstance(rhs, _NON_CLASS_LITERAL_TYPES):
        if ces._ces:
            # `rhs` is the `=@` source being rejected.
            ces._ces.report_fatal(
                2075,
                file_of(rhs) or source_file,
                getattr(rhs, "line", 0) or line,
                getattr(rhs, "col", 0) or 0,
                at=rhs,
            )
        raise ValueError(
            f"line {line}: `=@` source is a non-class value (primitive "
            f"literal, STATUS, or boolean predicate). REFERENCE handles "
            f"observe class instances only. See E2075."
        )
    # Resolved-type rejections — when expr_types is populated, look up
    # the RHS's type and reject when it resolves to a primitive.
    # Bug #176: a method returning `REFERENCE T` (or an indexed access into
    # an owning collection) is an explicitly-valid `=@` source — the
    # constitution lists it alongside class handles. `expr_types` carries
    # `is_reference` on such a result even when its element is a primitive
    # and even when the array shape has been flattened (e.g.
    # `DynamicByteBuffer.data()` → `REFERENCE char8[512+]` typed as a bare
    # `char8` with `is_reference=True`, and the scalar `Array.mutableAt(i)`
    # → `MUTABLE REFERENCE int32`). So a reference-typed source — or any
    # array shape (`is_array` / `is_sso` / `fixed_dims`) — is observable and
    # must NOT trip the primitive rejection. Only a bare non-reference
    # primitive value (`=@ somePrimitiveLocal`) is rejected here.
    t = resolved_of(expr_types, rhs)
    # `is_ndarray` too (2026-09-23): `MUTABLE REFERENCE int32[,] gr =@ g` read a
    # primitive-element N-D array as "a primitive" and was rejected, while the
    # same borrow of a `String[,]` or an `int32[]` passed.
    _observable = (
        is_dynamic_array(t)
        or is_sso_array(t)
        or is_ndarray(t)
        or bool((array_dims(t) if is_fixed_array(t) else None))
        or is_reference(t)
        or is_mutable_reference(t)
    )
    t_name = head_name(t)
    if t is not None and t_name and not _observable:
        if primitives.is_primitive(t_name):
            if ces._ces:
                # `rhs` is the `=@` source being rejected.
                ces._ces.report_fatal(
                    2075,
                    file_of(rhs) or source_file,
                    getattr(rhs, "line", 0) or line,
                    getattr(rhs, "col", 0) or 0,
                    at=rhs,
                )
            raise ValueError(
                f"line {line}: `=@` source resolves to primitive type "
                f"`{head_name(t)}` — REFERENCE handles observe class instances "
                f"only. See E2075."
            )
    # Neither a place nor refused: judged only when its type resolved (to an array,
    # a REFERENCE, or a non-primitive the reference observes).
    return t is not None and (bool(t_name) or _observable)
