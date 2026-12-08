# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/index_guards.py — a native array's bounds, as EvIR
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A subscript stays an IR node (LOCKED);
# whether it is checked, and how, is decided here, once, for every backend:
#   · an unproven coordinate is an `IrIndexGuard` — IN_RANGE for a read, an in-place
#     write and every N-D or fixed cell; NON_NEGATIVE for the growing write `a[i] = v`;
#   · a proven one (loop elision, HOTLOOP) is the access itself, `IrProvenReadAt` /
#     `IrProvenWriteAt`, with no guard.
# The compiler's own loops say the same: a hoisted check is guards ahead of the loop
# (lower_stmt's `_hoisted_guards`), and the extents they count to are the array's own
# (lower_stmt's `_extent_of`) — a fixed array's constant, else the instance's
# `length()` / `dim(k)`.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir

_ONE_D = (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)
_N_D = (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY)


def array_type(t):
    """Does:    looks through a REFERENCE to the native or fixed array it names.
    When:    guarded_array and grows; lower_stmt's _extent_of, _lower_for_each_like and
             _lower_array_for_in.
    Expects: t: a ResolvedType, or None.
    Returns: the array type (`t`, or a REFERENCE's first argument) when it is a 1-D
             (ARRAY, SSO_ARRAY, FIXED_ARRAY) or N-D (NDARRAY, FIXED_NDARRAY) array.
    Mutates: nothing.
    Fails:   returns None for None and for every other kind.
    Errors:  never.
    """
    if t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.args[0]
    return t if t is not None and t.kind in _ONE_D + _N_D else None


def guarded_array(t, *, nd: bool) -> bool:
    """Does:    tests whether build_ir guards a subscript on this receiver: a native or fixed
             array (C's cells and a CONSTANT table included) of the subscript's own rank.
    When:    lower_expr's _lower_IndexExpr (nd=False) and _lower_MultiIndexExpr (nd=True),
             before wrapping each coordinate in a guard.
    Expects: t: the receiver's ResolvedType, or None. nd: True for an N-D subscript
             `a[i, j]`, False for a 1-D `a[i]`.
    Returns: True when array_type finds an array whose rank matches `nd`.
    Mutates: nothing.
    Fails:   returns False for a non-array receiver or a rank mismatch.
    Errors:  never.
    """
    a = array_type(t)
    return a is not None and (a.kind in _N_D) == nd


def grows(t) -> bool:
    """Does:    tests whether a subscript write on this receiver is the growing write: a
             runtime `T[]` (ARRAY or SSO_ARRAY), seen through a REFERENCE.
    When:    lower_stmt's _lower_IndexedAssignStmt, to lower a C3-fill write to a proven
             cell and to relax a growing write's guard to NON_NEGATIVE.
    Expects: t: the receiver's ResolvedType, or None.
    Returns: True for a runtime array; False for a fixed or N-D array.
    Mutates: nothing.
    Fails:   returns False for a non-array receiver.
    Errors:  never.
    """
    a = array_type(t)
    return a is not None and a.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY)


def guard(index, axis: int = 0, check=ir.GuardCheck.IN_RANGE, extent=None):
    """Does:    wraps one subscript coordinate in an IrIndexGuard, the bounds check every
             backend lowers.
    When:    lower_expr's _lower_IndexExpr and _lower_MultiIndexExpr, per unproven
             coordinate; lower_stmt's _hoisted_guards, for the checks hoisted ahead of a
             loop.
    Expects: index: the lowered coordinate expression. axis: its axis, 0 for a 1-D
             subscript. check: the GuardCheck, IN_RANGE by default. extent: the bound to
             check against, or None for the array's own.
    Returns: a new IrIndexGuard with the index's type and span (a default Span when the
             index has none).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ir.IrIndexGuard(
        index=index,
        axis=axis,
        extent=extent,
        check=check,
        type=getattr(index, "type", None),
        span=getattr(index, "span", ir.Span()),
    )
