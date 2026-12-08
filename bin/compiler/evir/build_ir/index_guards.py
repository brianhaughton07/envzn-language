# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/index_guards.py — a native array's bounds, as EvIR (#19)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A subscript stays an IR node (native-array-primitive-design §2, §19.2, LOCKED);
# whether it is checked, and how, is decided here, once, for every backend:
#   · an unproven coordinate is an `IrIndexGuard` — IN_RANGE for a read, an in-place
#     write and every N-D or fixed cell; NON_NEGATIVE for the growing write `a[i] = v`;
#   · a proven one (loop elision, HOTLOOP) is the access itself, `IrProvenReadAt` /
#     `IrProvenWriteAt`, with no guard.
# The compiler's own loops say the same: a hoisted check is guards ahead of the loop
# (`hoisted_guards`), and the extents they count to are the array's own
# (`extent_of`) — a fixed array's constant, else the instance's `length()` / `dim(k)`.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir

_ONE_D = (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)
_N_D = (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY)


def array_type(t):
    """`t` through a REFERENCE, when it is a native or fixed array; else None."""
    if t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.args[0]
    return t if t is not None and t.kind in _ONE_D + _N_D else None


def guarded_array(t, *, nd: bool) -> bool:
    """A receiver whose subscript build_ir guards: a native or fixed array (C's cells
    and a CONSTANT table included) of the subscript's own rank."""
    a = array_type(t)
    return a is not None and (a.kind in _N_D) == nd


def grows(t) -> bool:
    """A receiver whose subscript write is the growing write (a runtime `T[]`)."""
    a = array_type(t)
    return a is not None and a.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY)


def guard(index, axis: int = 0, check=ir.GuardCheck.IN_RANGE, extent=None):
    return ir.IrIndexGuard(
        index=index,
        axis=axis,
        extent=extent,
        check=check,
        type=getattr(index, "type", None),
        span=getattr(index, "span", ir.Span()),
    )
