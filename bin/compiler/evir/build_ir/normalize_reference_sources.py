# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_reference_sources.py — inserts the
# REFERENCE-SOURCE transition node at every `=@` consumer edge.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A post-lowering NORMALIZATION pass (sibling of normalize_shapes.py) that inserts
# the REFERENCE-SOURCE transition node at every `=@` consumer edge — so the emitter
# stops DECIDING the reference-bind bridge (`_emit_reference_source`, now deleted)
# and just lowers what it is handed.
#
# The three edges, exactly the emitter's former `_emit_reference_source` call sites:
#   • IrLet(REFBIND).init        — `REFERENCE T x =@ source`
#   • IrAssign(REFBIND).value    — `x =@ source` / `.field =@ source` rebind
#   • IrReturn.value             — in a REFERENCE-returning method
# (the emitter inliner reuses the lowered IrReturn, so it is covered too.)
#
# `_ref_source` mirrors the old adapter's shape dispatch, producing NODES: existing
# transitions (IrGetPointee `.get()`, IrAddressOf `&`, IrElementRef `_ev_ref_of(
# recv.data()[i])`) plus three ref-source specials (IrRefOf `_ev_ref_of(x)`,
# IrPipeSlotRef `_EvGet<0>(x)`, IrMutRefCast `const_cast<…>(&x)`). Runs AFTER
# value_shape is stamped, so the value-ref-var vs `=@`-local split reads the field
# (VALUE_REF → const-strip address; BORROW → already a pointer). Byte-identical: each
# node emits the SAME C++ the inline branch produced.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.common.resolved_type import ValueShape, TypeKind, RefShape
from .drop_insertion import _rebuild_nested

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse

_ARRAY_KINDS = (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)


def _ref_shaped(t) -> bool:
    return t is not None and t.kind is TypeKind.REFERENCE


def _ref_source(src, u):
    """The `=@` reference-source shape dispatch, producing transition NODES — the
    exact branch order/conditions of the retired `_emit_reference_source`."""
    # Already-a-pointer producers → pass through (nullptr / this / ref-returning
    # call / mirror accessor / a `=@`-local BORROW).
    if isinstance(src, (ir.IrNone, ir.IrSelf)):
        return src
    if isinstance(src, ir.IrCall) and getattr(src, "returns_reference", False):
        return src
    if isinstance(src, ir.IrPipeRead):
        return (
            src
            if _ref_shaped(getattr(src, "type", None))
            else ir.IrAddressOf(inner=src, type=getattr(src, "type", None), span=src.span)
        )
    if isinstance(src, ir.IrProvenReadAt):
        # A proven cell keeps its proof through the rewrite (G3): the loop's hoisted
        # guard already covers it, so the borrow is the proven cell's own referent.
        return ir.IrRefOf(inner=src, type=src.type, span=src.span)
    if isinstance(src, ir.IrIndex):
        ot = getattr(src.obj, "type", None)
        recv = src.obj
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            recv = ir.IrDeref(inner=recv, type=ot.inner, span=src.span)
            ot = ot.inner
        if ot is not None and ot.kind in _ARRAY_KINDS:
            # The borrow keeps the subscript's own guard (#19).
            return ir.IrElementRef(recv=recv, index=src.index, type=src.type, span=src.span)
        if sq.is_array_subscript(src):
            return ir.IrPipeSlotRef(inner=src, type=src.type, span=src.span)
        if sq.is_mirror_ref_index(src, u):
            return src
        return ir.IrRefOf(inner=src, type=src.type, span=src.span)
    t = getattr(src, "type", None)
    if _ref_shaped(t):
        # VALUE_REF (`const T&` value-reference) needs its address, const-stripped;
        # a `=@` BORROW local is already a raw pointer → pass through.
        if getattr(src, "value_shape", None) is ValueShape.VALUE_REF:
            return ir.IrMutRefCast(inner=src, type=t, span=getattr(src, "span", ir.Span()))
        return src
    sp = getattr(src, "span", ir.Span())
    if t is not None and t.kind in _ARRAY_KINDS:
        return ir.IrAddressOf(inner=src, type=t, span=sp)
    if t is not None and not t.is_wrapper and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
        return ir.IrGetPointee(inner=src, type=t, span=sp)
    if t is not None and t.kind is TypeKind.TYPE_PARAM:
        return ir.IrRefOf(inner=src, type=t, span=sp)
    return ir.IrAddressOf(inner=src, type=t, span=sp)


def _shared_source(src):
    """The source of an SMR `=@` bind, as a new strong handle: `IrShared` over a
    BORROW of it. A `MUTABLE REFERENCE` parameter or `=@` local already is one;
    an owning handle (a SHARED CLASS owner, or another holder's SMR field) is
    bridged with `.get()` first, so `IrShared` has one input shape everywhere."""
    t = getattr(src, "type", None)
    inner = src
    if getattr(src, "value_shape", None) is ValueShape.OWNING:
        inner = ir.IrGetPointee(inner=src, type=t, span=getattr(src, "span", ir.Span()))
    ref_t = (
        t.inner
        if (
            t is not None and t.kind is TypeKind.REFERENCE and getattr(t, "inner", None) is not None
        )
        else t
    )
    return ir.IrShared(inner=inner, type=ref_t, span=getattr(src, "span", ir.Span()))


def _walk_body(body, ret_ref: bool, shared_fields, u):
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, ir.IrLet) and s.kind is ir.AssignKind.REFBIND and s.init is not None:
            s = dc.replace(s, init=_ref_source(s.init, u))
        elif isinstance(s, ir.IrAssign) and s.kind is ir.AssignKind.REFBIND:
            # A SHARED MUTABLE REFERENCE self-field `=@` takes a NEW STRONG
            # COUNT on the referent (shared-arc-design.md R3): `IrShared` over
            # a borrow of the source. Every other `=@` is a plain reference-
            # source edge.
            if s.self_root and s.name in shared_fields:
                s = dc.replace(s, value=_shared_source(s.value))
            else:
                s = dc.replace(s, value=_ref_source(s.value, u))
        elif isinstance(s, ir.IrReturn) and ret_ref and s.value is not None:
            s = dc.replace(s, value=_ref_source(s.value, u))
        out.append(_rebuild_nested(s, lambda b, _r: _walk_body(b, ret_ref, shared_fields, u)))
    return tuple(out)


def _ret_ref(m) -> bool:
    """Matches the emitter's `_cur_ret_reference` (decl_method.py:75/99): a MULTI-
    slot / pipe-return method (extra_returns) assembles `_EvMakeTuple`, NOT a
    reference-source — only a SINGLE-position REFERENCE return routes through it."""
    if getattr(m, "extra_returns", None):
        return False
    rt = getattr(m, "return_type", None)
    return (rt is not None and rt.kind is TypeKind.REFERENCE) or bool(
        getattr(m, "ref_return_positions", None) and m.ref_return_positions[0]
    )


def _shared_field_names(c) -> frozenset:
    return frozenset(f.name for f in c.fields if getattr(f, "ref_shape", None) is RefShape.SHARED)


def _map_method(m, shared_fields, u):
    body = getattr(m, "body", None)
    if body is None:
        return m
    return dc.replace(m, body=_walk_body(body, _ret_ref(m), shared_fields, u))


def normalize_reference_sources(root: "IrModule", u: "TypeUniverse") -> "IrModule":
    """Insert the reference-source transition at every `=@` / reference-return edge
    of every class + namespace method/init/cleanup body. INIT and cleanup bodies
    never return a reference (ret_ref=False); a SHARED self-field `=@` bind gets
    `IrShared` — a new strong count — instead of a reference-source."""
    new_classes = []
    for c in root.classes:
        sf = _shared_field_names(c)
        new_classes.append(
            dc.replace(
                c,
                init=(
                    dc.replace(c.init, body=_walk_body(c.init.body, False, sf, u))
                    if c.init is not None
                    else None
                ),
                extra_inits=tuple(
                    dc.replace(ii, body=_walk_body(ii.body, False, sf, u)) for ii in c.extra_inits
                ),
                methods=tuple(_map_method(m, sf, u) for m in c.methods),
                cleanup=_walk_body(c.cleanup, False, sf, u),
            )
        )
    if getattr(root, "namespaces", None):
        new_ns = tuple(
            dc.replace(ns, methods=tuple(_map_method(m, frozenset(), u) for m in ns.methods))
            for ns in root.namespaces
        )
        return dc.replace(root, classes=tuple(new_classes), namespaces=new_ns)
    return dc.replace(root, classes=tuple(new_classes))
