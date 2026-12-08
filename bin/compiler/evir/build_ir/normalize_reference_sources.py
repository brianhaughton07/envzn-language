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
    """Does:    tests whether a type is a REFERENCE.
    When:    _ref_source, on a pipe read's type and on a source's type.
    Expects: t: a ResolvedType, or None.
    Returns: True when `t` is a REFERENCE; False for None and every other kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return t is not None and t.kind is TypeKind.REFERENCE


def _ref_source(src, u):
    """Does:    dispatches an `=@` reference source on its shape and returns the transition node
             that borrows it, in the exact branch order and on the exact conditions of the
             retired emitter adapter `_emit_reference_source`.
    When:    _walk_body, at an IrLet REFBIND init, a non-SHARED IrAssign REFBIND value and a
             RETURN in a REFERENCE-returning method; lower_expr, borrowing a subscript operand of
             DUPLICATE the way `=@` does.
    Expects: src: the source expression, already stamped with its value_shape. u: the
             TypeUniverse, for the mirror-accessor test.
    Returns: `src` itself for an already-a-pointer producer (EMPTY, IrSelf, a reference-returning
             call, a REFERENCE-typed pipe read, a mirror accessor subscript, and any other
             REFERENCE-typed source that is not VALUE_REF, such as a BORROW `=@` local); an
             IrAddressOf for a pipe read of a value, an array, or any type not named here; an
             IrRefOf for a HOTLOOP-proven cell (its proof kept, G3), a TYPE_PARAM, or a subscript
             of anything else; an IrElementRef for a native-array element (seen through a
             REFERENCE receiver), which keeps the subscript's own guard; an IrPipeSlotRef
             for an Array-wrapper subscript; an IrMutRefCast for a VALUE_REF value-reference,
             whose address is const-stripped; an IrGetPointee for a bare CLASS or INTERFACE
             handle.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
            # The borrow keeps the subscript's own guard.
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
    """Does:    builds the source of an SMR `=@` bind as a new strong handle: an IrShared over a
             BORROW of it.
    When:    _walk_body, at a REFBIND assignment to a SHARED MUTABLE REFERENCE
             self-field.
    Expects: src: the source expression, stamped with its value_shape.
    Returns: an IrShared typed as the referent (a REFERENCE type is unwrapped to its inner). An
             OWNING source (a SHARED CLASS owner, or another holder's SMR field) is bridged with
             an IrGetPointee (`.get()`) first, so IrShared has one input shape everywhere; a
             `MUTABLE REFERENCE` parameter or `=@` local already is a borrow and is used as it
             is.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    inserts the reference-source transition at each `=@` and reference-return edge of
             one body and of every body nested in it.
    When:    normalize_reference_sources, on each INIT, extra INIT and CLEANUP body; _map_method,
             on a method body; itself, through _rebuild_nested.
    Expects: body: a tuple of IR statements, or None or empty. ret_ref: whether the enclosing
             method returns a single REFERENCE (_ret_ref). shared_fields: the names of the
             class's SHARED fields. u: the TypeUniverse.
    Returns: the rebuilt body as a tuple; a None or empty body as given.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, ir.IrLet) and s.kind is ir.AssignKind.REFBIND and s.init is not None:
            s = dc.replace(s, init=_ref_source(s.init, u))
        elif isinstance(s, ir.IrAssign) and s.kind is ir.AssignKind.REFBIND:
            # A SHARED MUTABLE REFERENCE self-field `=@` takes a NEW STRONG
            # COUNT on the referent: `IrShared` over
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
    """Does:    tests whether a method's RETURN goes through a reference-source; matches the
             emitter's `_cur_ret_reference` (set in cxx_emit/emitter/decl_method.py).
    When:    _map_method, once per method.
    Expects: m: an IR method.
    Returns: False for a MULTI-slot or pipe-return method (`extra_returns`), which assembles
             `_EvMakeTuple`, NOT a reference-source; otherwise True when the return type is a
             REFERENCE or the first `ref_return_positions` entry is set, so only a
             SINGLE-position REFERENCE return routes through it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(m, "extra_returns", None):
        return False
    rt = getattr(m, "return_type", None)
    return (rt is not None and rt.kind is TypeKind.REFERENCE) or bool(
        getattr(m, "ref_return_positions", None) and m.ref_return_positions[0]
    )


def _shared_field_names(c) -> frozenset:
    """Does:    collects the names of a class's SHARED fields.
    When:    normalize_reference_sources, once per class.
    Expects: c: an IrClass.
    Returns: a frozenset of the names of fields whose `ref_shape` is SHARED; empty when there are
             none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return frozenset(f.name for f in c.fields if getattr(f, "ref_shape", None) is RefShape.SHARED)


def _map_method(m, shared_fields, u):
    """Does:    walks one method's body with its own return context.
    When:    normalize_reference_sources, on each class and namespace method.
    Expects: m: an IR method. shared_fields: the class's SHARED field names (empty for a
             namespace). u: the TypeUniverse.
    Returns: a copy with the walked body; `m` itself when it has no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    body = getattr(m, "body", None)
    if body is None:
        return m
    return dc.replace(m, body=_walk_body(body, _ret_ref(m), shared_fields, u))


def normalize_reference_sources(root: "IrModule", u: "TypeUniverse") -> "IrModule":
    """Does:    inserts the reference-source transition at every `=@` and reference-return edge of
             every class and namespace method, INIT and CLEANUP body.
    When:    build_ir, after normalize_borrow_transitions and before normalize_value_derefs.
    Expects: root: the IrModule, value_shape already stamped. u: the TypeUniverse.
    Returns: a new module with every class, and every namespace when there are any, rebuilt. INIT
             and CLEANUP bodies never return a reference (ret_ref False); a SHARED self-field
             `=@` bind gets IrShared, a new strong count, instead of a reference-source.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
