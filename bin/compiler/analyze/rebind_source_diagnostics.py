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
#   Part of the memory model. Rejects `=@` rebind whose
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
#   _check_rebind_source(rhs, expr_types, ...)        — E2075 core
# ─────────────────────────────────────────────────────────────────────────────
"""Rebind-source diagnostics (E2075).

Part of the memory model. The constitution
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
    """Does:    rejects a `=@` rebind whose source is a non-class value (a primitive literal,
             STATUS, a boolean predicate, or a value typed as a bare primitive), in every
             executable body: METHOD, INIT, extra INIT, CONVERSIONS operator, CLEANUP, and the
             lambdas in them.
    When:    the analyzer pipeline's rebind-source pass (pipeline_definition); also
             test_ownership_family_reach, test_rebind_place_r27, test_ownership_proofs and the
             obligation-applicability test.
    Expects: program: the analyzed Program; its resolved expression types are read when
             typing has run. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_not_a_value, for each `=@` whose source was
             judged sound.
    Fails:   does nothing for a program with no `=@` VarDecl or AssignStmt. With no typing,
             only the literal shapes are judged.
    Errors:  E2075 through _check_rebind_source; fatal, so the build fails.

    The `=@` sites are read off the node index. The walk this replaced descended through
    `then_body`, `stmts`, `cases`, `arms` and `block` — fields no node has — so it never
    entered an IF, MATCH, RECOVER or WHEN arm, and it skipped operators and CLEANUP. The
    file is the offending node's own, never the merged program's.
    """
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
    """Does:    vouches REBIND_SOURCE_NOT_A_VALUE on a `=@` statement whose source E2075
             judged.
    When:    diagnose_rebind_sources, when _check_rebind_source returns True.
    Expects: program: the Program, possibly carrying a verdict_ledger. stmt: the `=@` VarDecl
             or AssignStmt.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "rebind_source".
    Fails:   does nothing when there is no ledger, the statement has no entry, or the entry
             does not owe the claim.
    Errors:  none of its own; an error from vouch propagates.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import REBIND_SOURCE_NOT_A_VALUE
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(REBIND_SOURCE_NOT_A_VALUE.name):
        vouch(program, stmt, REBIND_SOURCE_NOT_A_VALUE, "rebind_source")


def _check_rebind_source(rhs, expr_types, source_file, line) -> bool:
    """Does:    judges one `=@` source: accepts a place, rejects a non-class literal or a value
             typed as a bare primitive.
    When:    diagnose_rebind_sources, for each `=@` VarDecl initialiser and AssignStmt value.
    Expects: rhs: the source expression, or None. expr_types: the resolved expression types
             (possibly empty). source_file: the fallback file. line: the statement's line.
    Returns: True for a place (an index or N-D index, a native array's `get` cell, a variable,
             a field), and for a value whose type resolved to something a reference can
             observe (an array shape, a REFERENCE or MUTABLE REFERENCE, a non-primitive);
             False for None and for a value whose type did not resolve.
    Mutates: nothing.
    Fails:   returns False, judging nothing, as above.
    Errors:  E2075 for a literal of a non-class shape (IntLit, BoolLit, FloatLit, CharLit,
             StatusLit, IsValidExpr) and for a non-reference, non-array value whose type is a
             primitive; fatal, so the build fails, anchored on `rhs` in its own file. With no
             CES engine, a ValueError.

    An indexed access into an owning collection
    (`value =@ .data[i]`) is one of the three constitution-allowed `=@` source shapes
    (§Memory Model > REFERENCE), even when the element type is a primitive; ownership
    reachability of the collection is the lifetime pass's job. A
    variable or a field is a place too, whatever its type (I.I(c.ii)), so node-container
    iterators over `LinkedList[int64]` pass. A REFERENCE-returning method result is
    a valid source even when its element is a primitive or its array shape was flattened
    (`DynamicByteBuffer.data()`, `Array.mutableAt(i)`). An N-D array of primitives is
    observable too. StringLit is not rejected here: the type system rejects a
    REFERENCE to a String literal elsewhere.
    """
    if rhs is None:
        return False
    # an indexed access into an owning collection
    # (`value =@ .data[i]`) is one of the three constitution-allowed `=@` source
    # shapes (§Memory Model > REFERENCE — alongside class handles and
    # REFERENCE-returning calls). This is a SHAPE check: an IndexExpr always
    # observes an element living in a collection's storage, so its shape is
    # observable even when the element type is a primitive (`int32[]` → `int32`,
    # which carries no `is_reference` flag and would otherwise trip the
    # primitive rejection below). Ownership-reachability of the indexed
    # collection is the lifetime pass's job (`_structural_validate`), not
    # this shape gate — so exempt every indexed access here.
    if isinstance(rhs, (IndexExpr, MultiIndexExpr)):  # an N-D cell is the same place
        return True
    # A native array's slot (`_ev_getArrAt(store, i)`) is the kernel's own indexed
    # access: the same place, whatever the element type.
    if isinstance(rhs, ArrayCellExpr) and rhs.op == "get":
        return True
    # A variable or a field is a place too, whatever its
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
    # a method returning `REFERENCE T` (or an indexed access into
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
    # `is_ndarray` too: `MUTABLE REFERENCE int32[,] gr =@ g` read a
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
