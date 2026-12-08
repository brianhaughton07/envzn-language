# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_storage_cells.py — storage-cell READ transitions
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A read of a native-array element (`T[]`, `T[N]`, `T[N+]`) whose element is a
#   TYPE PARAMETER is made explicit as the existing `IrElementRef` transition —
#   the element itself, bounds-checked — instead of a bare `IrIndex`.
#
#   Why it has to be decided: inside a MODIFY method the array is non-const, and
#   a bare subscript there is the WRITE path. What it yields is the storage's
#   write proxy, not the element, and anything that deduces its argument's type
#   deduces the proxy: `_ev_borrow_of(.data[j])` became a `const _Ref*` (the
#   clang rejection in `OrderedArray.sort()`'s class arm), and `.data[j] <
#   .data[j - 1]` compared two proxies (ambiguous against every numeric `<`). A
#   concrete element type never needed this — it is cast past the proxy — but a
#   TYPE_PARAM has no concrete type to cast to until instantiation.
#
#   Three positions, all READS, and the one node shape `IrElementRef` already
#   has (a BORROW pointer to the element):
#     · a call RECEIVER              → normalize_receivers asks `storage_cell_ref`
#     · a method-call ARGUMENT        → `IrDeref(IrElementRef)` (this pass;
#                                       never a LAMBDA / FOREIGN call's)
#     · a value BINARY operand        → `IrDeref(IrElementRef)` (this pass)
#
#   A HOTLOOP-proven subscript (`IrProvenReadAt`) is left alone: its lowering
#   already reads the element through the const backing, and it must keep its
#   elided bounds check.
#
#   This decision used to live in the C++ emitter as `_is_storage_cell_read`;
#   the emitter-purity gate refused it, correctly — it is a shape decision, and
#   shape decisions are build_ir's (#48). No new node kind.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.common.resolved_type import TypeKind
from compiler.evir.ir_walker import map_exprs
from .normalize_value_derefs import _VALUE_OPS

if TYPE_CHECKING:
    from ..module import IrModule

_ARRAY_KINDS = (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)


def storage_cell_ref(e):
    """`IrElementRef` for an unproven read of a native-array element, or None.

    A REFERENCE-to-array receiver is dereferenced first, as the `=@` path does
    (`normalize_reference_sources._ref_source`)."""
    if not isinstance(e, ir.IrIndex):  # a proven cell (IrProvenReadAt) is left alone
        return None
    recv = e.obj
    ot = getattr(recv, "type", None)
    if ot is not None and ot.kind is TypeKind.REFERENCE:
        recv = ir.IrDeref(inner=recv, type=ot.inner, span=e.span)
        ot = ot.inner
    if ot is None or ot.kind not in _ARRAY_KINDS:
        return None
    return ir.IrElementRef(recv=recv, index=e.index, type=e.type, span=e.span)


def stored_inline(t) -> bool:
    """A native-array element stored INLINE as an object with members — a VALUE
    CLASS, a STRUCT, or a primitive backed by a value class (`number` → `Number`).
    Its non-const subscript is the write proxy, which has none of its members."""
    from compiler.common import primitives

    if t is None:
        return False
    if t.kind in (TypeKind.VALUE_CLASS, TypeKind.STRUCT):
        return True
    return (
        t.kind is TypeKind.PRIMITIVE
        and t.decl is not None
        and primitives.is_value_class_backed(t.decl.name)
    )


def _tp_cell_value(e):
    """A TYPE_PARAM storage-cell read in a value/argument position → the element.
    A VALUE CLASS element is the same cell — stored inline, read through the write
    proxy otherwise — and is what a TYPE_PARAM element becomes in a template
    instance (`OrderedArray[VPt]`, #76): the instance must read it as the generic did."""
    et = getattr(e, "type", None)
    if (
        isinstance(e, ir.IrIndex)
        and et is not None
        and et.kind in (TypeKind.TYPE_PARAM, TypeKind.VALUE_CLASS)
    ):
        ref = storage_cell_ref(e)
        if ref is not None:
            return ir.IrDeref(inner=ref, type=et, span=e.span)
    return e


# A lambda invoke (`pred(.data[i])`) and a FOREIGN bind pass their arguments
# through as VALUES — the lambda's `auto&&` parameter binds the storage element
# (the handle, for a class T), and the body then uses it as one (`c->value()`).
# Rewriting the argument to the dereferenced referent handed it a `Cell&` and
# broke exactly that (lambdaSmoke, 2026-09-23). Only a METHOD's type-parameter
# slot is a borrow (`_ev_borrow_t<T>`, gh #151), which is where the referent is
# right and the write proxy was the bug.
_PASS_THROUGH_KINDS = frozenset({ir.CallKind.LAMBDA, ir.CallKind.FOREIGN})


def _fn(node):
    if (
        isinstance(node, ir.IrCall)
        and node.args
        and getattr(node, "kind", None) not in _PASS_THROUGH_KINDS
    ):
        new = tuple(_tp_cell_value(a) for a in node.args)
        if any(a is not b for a, b in zip(new, node.args)):
            return dc.replace(node, args=new)
    elif isinstance(node, ir.IrBinary) and node.op in _VALUE_OPS:
        lo, ro = _tp_cell_value(node.left), _tp_cell_value(node.right)
        if lo is not node.left or ro is not node.right:
            return dc.replace(node, left=lo, right=ro)
    return node


def normalize_storage_cells(root: "IrModule") -> "IrModule":
    """Rewrite TYPE_PARAM storage-cell reads at argument and value-operand edges.
    Returns the module by identity where nothing matched."""
    return map_exprs(root, _fn)
