# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_foreign_ops.py — how a FOREIGN call crosses to C
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Every decision about how a FOREIGN BIND call's arguments and result cross the
#   C ABI, made ONCE and stated on the EvIR:
#     - per binding, on `IrForeignBind`: the gh #412 array bounds and the
#       `count`-return fill rule (`bounds`, `fill_from_count`);
#     - per call, on `IrCall`: one `ForeignArgOp` per argument and the
#       `ForeignReturnOp` (`foreign_ops`, `foreign_return`).
#   Until 2026-11-02 the C++ emitter made each of these inline
#   (`cxx_emit/emitter/call_core._emit_foreign_call`, `call_args._emit_foreign_arg`,
#   `call_core._foreign_bounds_prologue`), so a second backend had to re-derive
#   them, and the bounds verdicts were computed twice (translate/
#   REQUEST_foreign_marshal_ops-DELIVERED.md; native-array-primitive-design §14.4, Phase 1).
#   The C++ emitter now reads these ops and decides nothing about a crossing.
#
#   The predicates and their ORDER are the emitter's, branch for branch: the C++
#   emitted from the ops is byte-identical to what the inline decisions emitted
#   (experiments/native-array-primitive/phase1/emit_diff.sh).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   normalize_foreign_ops(root)         — pass entry
#   foreign_bind_facts(fb)              — bounds + fill rule for one binding
#   arg_op(arg, param, c_type)          — one argument's crossing
#   return_op(fb, ops)                  — the result's crossing
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.evir.build_ir.normalize_foreign_ops — FOREIGN crossings, decided once."""

from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING

from compiler.common import foreign_bounds as fbounds
from compiler.common import primitives
from compiler.common.resolved_type import Adjective, RefShape, TypeKind
from compiler.evir import nodes as ir
from compiler.evir.ir_walker import map_exprs

if TYPE_CHECKING:
    from compiler.common.resolved_type import ResolvedType
    from compiler.evir.module import IrModule

_C_ABI_NAMES = frozenset(p.name for p in primitives.all_active() if p.kind == "c_abi")
_ARRAYS = (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
_BUFFER_ARRAYS = _ARRAYS + (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY)
_CHAR_FAMILY = frozenset({"char8", "char16", "char32", "binary"})
_CHECKED = {
    fbounds.BoundKind.BOUNDED: ir.ForeignBound.BOUNDED,
    fbounds.BoundKind.INT_BUFFER: ir.ForeignBound.INT_BUFFER,
    fbounds.BoundKind.C_STRING: ir.ForeignBound.C_STRING,
}
_UNIT = {fbounds.Unit.BYTES: ir.ForeignUnit.BYTES, fbounds.Unit.ELEMENTS: ir.ForeignUnit.ELEMENTS}


def _name(t: "ResolvedType | None") -> str | None:
    """The wrapper-peeled head decl name (the emitter's `_type_name`)."""
    if t is None:
        return None
    h = t.head
    return h.decl.name if h.decl is not None else None


def _shape(t: "ResolvedType | None") -> fbounds.Shape:
    """A parameter type's shape for the gh #412 rule."""
    if t is None:
        return fbounds.Shape.SCALAR
    if t.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY):
        return fbounds.Shape.OTHER_ARRAY
    if t.kind in _ARRAYS:
        return fbounds.Shape.ARRAY
    return fbounds.Shape.SCALAR


def _peel(e: ir.IrExpr) -> ir.IrExpr:
    while isinstance(e, ir.IrCoerce):
        e = e.value
    return e


def foreign_bind_facts(fb: ir.IrForeignBind) -> ir.IrForeignBind:
    """`fb` with its gh #412 bounds and its `count` fill rule stated."""
    params = [
        fbounds.BindParam(p.name, _name(p.type), _shape(p.type), bool(p.is_load)) for p in fb.params
    ]
    bounds = tuple(
        ir.ForeignArrayBound(
            index=v.index,
            kind=_CHECKED[v.kind],
            lengths=tuple(ir.ForeignLength(c.length_index, _UNIT[c.unit]) for c in v.lengths),
        )
        for v in fbounds.classify(params)
        if v.kind in _CHECKED
    )
    load_arrays = [
        i for i, bp in enumerate(params) if bp.is_load and bp.shape is fbounds.Shape.ARRAY
    ]
    fill = (
        len(load_arrays) == 1
        and fb.return_name == "count"
        and fbounds.is_integer_type(_name(fb.return_type))
    )
    if bounds == fb.bounds and fill == fb.fill_from_count:
        return fb
    return dc.replace(fb, bounds=bounds, fill_from_count=fill)


def _is_c_scalar(c_type: str | None) -> bool:
    """Does:    says whether the catalog's C type at a binding position is a scalar.
    When:    arg_op, deciding whether a FOREIGN_TYPE parameter takes the checked crossing.
    Expects: c_type: the catalog's C text for the position (`unsigned int`), or None.
    Returns: True for a scalar; False for a pointer, a function pointer, an aggregate, or
             None (no catalog).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not c_type:
        return False
    text = c_type.strip()
    return not ("*" in text or "(" in text or "[" in text or text.startswith(("struct ", "union ")))


def arg_op(a: ir.IrExpr, p: ir.IrParam | None, c_type: str | None) -> ir.ForeignArgOp:
    """How argument `a` crosses into parameter `p` (None past the binding's arity)."""
    pt = p.type if p is not None else None
    load = bool(p is not None and p.is_load)
    if p is not None and load and pt is not None and pt.kind is TypeKind.TYPE_PARAM:
        return ir.ForeignArgOp(ir.ForeignArg.LOAD_ELEMENT, c_type, writes=True)
    if (
        p is not None
        and pt is not None
        and pt.head.kind is TypeKind.TYPE_PARAM
        and p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
    ):
        return ir.ForeignArgOp(
            ir.ForeignArg.ELEMENT_REF, c_type, writes=p.ref_shape is RefShape.MUTABLE
        )
    if (
        p is not None
        and not load
        and pt is not None
        and pt.kind is TypeKind.TYPE_PARAM
        and p.ref_shape is RefShape.NONE
    ):
        # a generic bind's plain `T v`: OWN, so the value's bytes become C's (§2.1)
        return ir.ForeignArgOp(ir.ForeignArg.ELEMENT_MOVE, c_type)
    if (
        p is not None
        and load
        and pt is not None
        and _name(pt) in _C_ABI_NAMES
        and pt.kind not in _ARRAYS
    ):
        return ir.ForeignArgOp(ir.ForeignArg.LOAD_SCALAR, c_type, writes=True)
    if (
        p is not None
        and pt is not None
        and pt.head.kind is TypeKind.STRUCT
        and p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE)
    ):
        # a STRUCT by REFERENCE / MUTABLE REFERENCE: its address (§19.6 item 3)
        return ir.ForeignArgOp(
            ir.ForeignArg.STRUCT_PTR, c_type, writes=p.ref_shape is RefShape.MUTABLE
        )
    if p is not None and not load and pt is not None and _name(pt) in _C_ABI_NAMES:
        # A value already of that C type (`SIZE OF T`, `ALIGNMENT OF T`) is the C
        # value itself; only a conversion INTO a `C.*` width needs the range check.
        if isinstance(_peel(a), ir.IrLayoutOf) and _name(pt) == "C.size_t":
            return ir.ForeignArgOp(ir.ForeignArg.DIRECT, c_type)
        return ir.ForeignArgOp(ir.ForeignArg.C_ABI_CHECKED, c_type)
    if (
        p is not None
        and not load
        and pt is not None
        and pt.kind is TypeKind.FOREIGN_CONCRETE
        and _is_c_scalar(c_type)
        and getattr(a, "type", None) != pt
    ):
        # A FOREIGN_TYPE scalar (`Nfds` for `nfds_t`, foreign-scalar-type-design §4.1):
        # an Envzn integer reaches it on the I.D.x contract, range-checked against the
        # platform's width, never C++'s silent truncation. A value already of that
        # type passes as itself.
        return ir.ForeignArgOp(ir.ForeignArg.C_ABI_CHECKED, c_type)
    if p is not None and load and pt is not None and pt.kind is TypeKind.FOREIGN_CONCRETE:
        return ir.ForeignArgOp(ir.ForeignArg.LOAD_STRUCT, c_type, writes=True)
    at = getattr(a, "type", None)
    if (
        p is not None
        and pt is not None
        and (pt.kind is TypeKind.FOREIGN_OPAQUE or _name(pt) == "opaque")
        and at is not None
        and at.kind in _ARRAYS
        and _name(at) in _CHAR_FAMILY
    ):
        return ir.ForeignArgOp(
            ir.ForeignArg.OPAQUE_ARRAY, c_type, c_element=primitives.ffi_c_pointee(_name(at) or "")
        )
    peeled = _peel(a)
    if (
        isinstance(peeled, ir.IrVarRef)
        and peeled.binding is ir.Binding.CONSTANT
        and peeled.owner is None
    ):
        return ir.ForeignArgOp(ir.ForeignArg.C_CONSTANT, c_type)
    if pt is not None:
        if (
            pt.kind is TypeKind.PRIMITIVE
            and Adjective.UNSAFE in pt.adjectives
            and pt.decl is not None
            and pt.decl.name == "HANDLE"
        ):
            return ir.ForeignArgOp(ir.ForeignArg.HANDLE, c_type)
        if not pt.is_wrapper and pt.decl is not None and pt.decl.name == "String":
            return ir.ForeignArgOp(ir.ForeignArg.CSTRING, c_type, scope="call")
        if pt.kind in _BUFFER_ARRAYS and _name(pt) in primitives.FFI_BUFFER_ELEMS:
            return ir.ForeignArgOp(
                ir.ForeignArg.ARRAY_PTR,
                c_type,
                writes=load,
                c_element=primitives.ffi_c_pointee(_name(pt) or ""),
            )
        if pt.kind is TypeKind.ENUM:
            return ir.ForeignArgOp(ir.ForeignArg.ENUM_VALUE, c_type)
    return ir.ForeignArgOp(ir.ForeignArg.DIRECT, c_type)


def return_op(fb: ir.IrForeignBind, ops: tuple[ir.ForeignArgOp, ...]) -> ir.ForeignReturnOp:
    """How the call's result crosses back. The order is the emitter's."""
    rt = fb.return_type
    c = fb.c_return
    c_abi = rt is not None and _name(rt) in _C_ABI_NAMES and rt.kind not in _ARRAYS
    if rt is not None and rt.head.kind is TypeKind.TYPE_PARAM and fb.type_params:
        # a generic bind's own `T` (§2.1): a borrow of C's cell, or the T moved out
        if fb.returns_ref is not RefShape.NONE:
            return ir.ForeignReturnOp(
                ir.ForeignReturn.ELEMENT_REF, c, writes=fb.returns_ref is RefShape.MUTABLE
            )
        return ir.ForeignReturnOp(ir.ForeignReturn.ELEMENT_MOVE, c)
    if fb.sets_errno_sentinel is not None:
        return ir.ForeignReturnOp(ir.ForeignReturn.ERRNO_PIPE, c, checked=c_abi)
    if any(op.kind is ir.ForeignArg.LOAD_SCALAR for op in ops):
        # the LOAD write-back form returns the value as C gave it, checked if `C.*`
        return ir.ForeignReturnOp(
            ir.ForeignReturn.C_ABI_CHECKED if c_abi else ir.ForeignReturn.DIRECT, c
        )
    if rt is not None and not rt.is_wrapper and rt.decl is not None and rt.decl.name == "String":
        return ir.ForeignReturnOp(ir.ForeignReturn.CSTRING, c, freer=fb.owned_return)
    if rt is not None and rt.kind is TypeKind.ARRAY and _name(rt.inner) == "String":
        return ir.ForeignReturnOp(ir.ForeignReturn.CSTRING_ARRAY, c, freer=fb.owned_return)
    if rt is not None and fb.marshal_impl is not None:
        return ir.ForeignReturnOp(ir.ForeignReturn.CSTRING_DICT, c, freer=fb.owned_return)
    if c_abi:
        return ir.ForeignReturnOp(ir.ForeignReturn.C_ABI_CHECKED, c)
    if (
        rt is not None
        and not rt.is_wrapper
        and rt.kind is TypeKind.PRIMITIVE
        and rt.decl is not None
        and rt.decl.name == "binary"
    ):
        return ir.ForeignReturnOp(ir.ForeignReturn.OCTET, c)
    return ir.ForeignReturnOp(ir.ForeignReturn.DIRECT, c)


def stamp_call(e: ir.IrExpr, by_name: "dict[str, ir.IrForeignBind]") -> ir.IrExpr:
    """`e` with its crossings stated when it is a FOREIGN call, else `e` itself."""
    if not isinstance(e, ir.IrCall) or not e.is_foreign:
        return e
    fb = by_name.get(e.callee.name)
    params = fb.params if fb is not None else ()
    cps = fb.c_params if fb is not None else ()
    ops = tuple(
        arg_op(a, params[i] if i < len(params) else None, cps[i] if i < len(cps) else None)
        for i, a in enumerate(e.args)
    )
    ret = return_op(fb, ops) if fb is not None else ir.ForeignReturnOp(ir.ForeignReturn.DIRECT)
    facts = call_facts(fb, e) if fb is not None else ()
    if ops == e.foreign_ops and ret == e.foreign_return and facts == e.foreign_facts:
        return e
    return dc.replace(e, foreign_ops=ops, foreign_return=ret, foreign_facts=facts)


def call_facts(fb: ir.IrForeignBind, e: ir.IrCall) -> tuple[ir.ForeignFact, ...]:
    """A generic bind's compiler-filled arguments at one call, each fact's type the
    call's own `[T]` (a concrete type once the call sits in a template instance)."""
    if not fb.facts:
        return ()
    by_param = dict(zip(fb.type_params, e.type_args))
    return tuple(
        dc.replace(f, type=by_param.get(f.type.decl.name if f.type.decl else "", f.type))
        for f in fb.facts
    )


def normalize_foreign_ops(root: "IrModule") -> "IrModule":
    """State every FOREIGN crossing of `root` on its EvIR (see the header)."""
    binds = tuple(foreign_bind_facts(fb) for fb in root.foreign_binds)
    if any(b is not o for b, o in zip(binds, root.foreign_binds)):
        root = dc.replace(root, foreign_binds=binds)
    by_name = {fb.name: fb for fb in binds}
    return map_exprs(root, lambda e: stamp_call(e, by_name))
