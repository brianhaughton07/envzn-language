# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_receivers.py — inserts the RECEIVER
# shape-transition node at method-call receiver positions.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A post-lowering NORMALIZATION pass that inserts the RECEIVER shape-transition
# node at method-call receiver positions — so the emitter's `_recv_form` stops
# DECIDING how to reach `this` from a receiver of shape X and just lowers the
# wrapper it is handed (reading the wrapper node-kind for the `.`/`->` separator).
#
# `_recv_form` produces a (receiver-expr, separator) pair. Only three cases WRAP
# the receiver expression — the portable "how do I get a this-pointer" decision the
# LLVM backend must also rebuild:
#   • an Array-wrapper subscript receiver  → IrPipeSlotRef  (`_EvGet<0>(recv)`, `->`)
#   • a REFERENCE-to-ARRAY receiver        → IrDeref        (`(*recv)`, `.`)
#   • a TYPE_PARAM receiver                → IrRefOf        (`_ev_ref_of(recv)`, `->`)
# The bare-receiver cases (SINGLETON scope `::`, value-ref `.`, class/reference-
# class/foreign `->`/`.`) are C++ member-access SYNTAX — the LLVM backend never
# rebuilds `.` vs `->` (member access is a GEP on a pointer) — so they STAY in the
# emitter, exactly as the value-array `_Ref` static_cast does.
#
# Two `_recv_form` guards read emit-time state and are SKIPPED here (left to the
# emitter): `IrSelf` (its receiver depends on the FINAL-inline splice `_inline_recv`,
# an emit-time transform) and the force-const-ref value-reference (`_cur_ref_var_
# names`, which `param_value_shape` proved equals `value_shape is VALUE_REF`).
#
# POSITIONS: every receiver that reaches `_recv_form` — the METHOD-CALL receiver
# (`IrCall.recv`), the FIELD-access base (`IrFieldRead.obj`; its growable-cell
# `.at(i)` special-case is a value/struct-element subscript that `_wrap_receiver`
# naturally leaves bare, so `_field_recv_form` still routes it), the FOR-IN
# iterable (`IrLoop(FOR_IN).iterable`), and the SYNCHRONIZED mutex
# (`IrSynchronized.mutex` — always a class object, so wrapping is a no-op).
#
# The wrapper carries the RECEIVER's OWN type (not the deref'd/pointer type) so the
# ~5 other readers of `IrCall.recv` (the length/capacity/ND/isEmpty special-cases,
# which switch on `recv.type`) are unperturbed; the wrappers lower by a type-
# agnostic template, so emit is unaffected. Byte-identical: each wrapper emits the
# SAME C++ `_recv_form`'s inline branch produced.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.common.resolved_type import ValueShape, TypeKind
from compiler.evir.ir_walker import map_exprs
from .drop_insertion import _rebuild_nested

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse

_ARRAY_KINDS = (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
_SHAPE_WRAPPERS = (ir.IrDeref, ir.IrRefOf, ir.IrPipeSlotRef, ir.IrGetPointee, ir.IrAddressOf)


def _wrap_receiver(recv, u, method_call=False):
    """Does:    wraps a receiver in its shape-transition node (the three `_recv_form` wraps, plus
             the element cell), or returns it unchanged for every bare-receiver or emit-time
             case.
    When:    _fn, on a call's receiver and a field read's base; _walk_body, on a FOR-IN iterable
             and a SYNCHRONIZED mutex.
    Expects: recv: the receiver expression. u: the TypeUniverse (passed through, not read).
             method_call: True when `recv` is a method call's receiver.
    Returns: in order of the tests: `recv` itself when it is already a shape wrapper, an IrSelf,
             a SINGLETON var, or a VALUE_REF that is neither a type parameter nor a parametric
             value-class parameter; an IrPipeSlotRef for an Array-wrapper subscript; an IrDeref
             for a REFERENCE to an array; an IrRefOf for a VALUE_REF REFERENCE to a type
             parameter; for a TYPE_PARAM receiver, an IrElementRef when it is a native-array
             element, else an IrRefOf; an IrRefOf for a parametric VALUE CLASS parameter; an
             IrElementRef for an inline-stored, non-STRUCT element on a method call. Every
             wrapper carries the receiver's own type. Otherwise `recv` itself (class, foreign,
             value: bare).
    Mutates: nothing.
    Fails:   returns `recv` unchanged, as above.
    Errors:  never.
    """
    # Already a shape wrapper (a prior pass, or re-entry) — never double-wrap.
    if isinstance(recv, _SHAPE_WRAPPERS):
        return recv
    # Emit-time / bare-receiver cases handled by the emitter's `_recv_form`.
    if isinstance(recv, ir.IrSelf):
        return recv
    if isinstance(recv, ir.IrVarRef) and recv.binding is ir.Binding.SINGLETON:
        return recv  # namespace `::` / singleton `.`
    t = getattr(recv, "type", None)
    # Force-const-ref value-reference (`.`, the emitter's kept `_cur_ref_var_names`
    # check) — but EXCLUDING a type-param. VALUE_REF marks BOTH a `const T&` CLASS /
    # ref-array param (which IS a `.` value-reference, checked BEFORE the ref-array
    # wrap in `_recv_form`) AND a `const K&` TYPE_PARAM param (which is NOT — it
    # routes through `_ev_ref_of(key)->`, DefaultHasher.hash). The two share
    # value_shape but not the wrap; the type-param exclusion splits them.
    # The type-param exclusion covers BOTH spellings: a bare `K` param and a
    # `REFERENCE K` one (whose type is REFERENCE-wrapping-TYPE_PARAM). Both need
    # the `_ev_ref_of` wrap below, because K's C++ shape is only known at
    # instantiation — see the REFERENCE branch.
    _tp = t is not None and (
        t.kind is TypeKind.TYPE_PARAM
        or (
            t.kind is TypeKind.REFERENCE
            and t.inner is not None
            and t.inner.kind is TypeKind.TYPE_PARAM
        )
    )
    _pvc = (
        t is not None
        and t.kind is TypeKind.VALUE_CLASS
        and t.args
        and getattr(recv, "binding", None) is ir.Binding.PARAM
    )
    if getattr(recv, "value_shape", None) is ValueShape.VALUE_REF and not _tp and not _pvc:
        return recv
    sp = getattr(recv, "span", ir.Span())
    # Array-wrapper subscript → the pipe-XOR success slot pointer (`_EvGet<0>`).
    if sq.is_array_subscript(recv):
        return ir.IrPipeSlotRef(inner=recv, type=recv.type, span=sp)
    if t is None:
        return recv
    if t.kind is TypeKind.REFERENCE:
        inner = t.inner
        if inner is not None and inner.kind in _ARRAY_KINDS:
            return ir.IrDeref(inner=recv, type=t, span=sp)  # `(*recv).`
        # A REFERENCE-to-TYPE_PARAM has NO single C++ shape: at instantiation K
        # binds to `_ev_unique<X>` for a heap class but to the bare value for a
        # VALUE CLASS (Decimal128, DynamicString, DynamicByteBuffer). A bare `->`
        # is therefore right for only half the instantiations — clang rejects
        # "member reference type 'const Decimal128' is not a pointer" on the rest.
        # `_ev_ref_of` is the normalizer that erases the difference (it overloads
        # `const _ev_unique<T>&` → v.get() and `const T&` → &v), so wrap it exactly
        # as the bare TYPE_PARAM case below does. Same reasoning the VALUE_REF
        # exclusion above already records for `const K&` DefaultHasher.hash.
        # ...but ONLY for the `const K&` PARAM form (VALUE_REF). An `=@` borrow
        # local (`REFERENCE T elem =@ .data[i]`, Array.contains / SortedList) is
        # BORROW-shaped — already a raw `const T*` — so wrapping it would yield
        # `const T**` and clang rejects "base type 'const String *' is not a
        # structure or union". Same split when.py records: `_ev_ref_of` wants an
        # owning/value handle, never an already-raw borrow.
        if (
            inner is not None
            and inner.kind is TypeKind.TYPE_PARAM
            and getattr(recv, "value_shape", None) is ValueShape.VALUE_REF
        ):
            return ir.IrRefOf(inner=recv, type=t, span=sp)  # `_ev_ref_of(recv)->`
        return recv  # reference-class → `->`
    if t.kind is TypeKind.TYPE_PARAM:
        # A native-array element receiver (`.data[j]->isLessThan(…)`) is taken as
        # the element, never through the write proxy a non-const subscript yields.
        from .normalize_storage_cells import storage_cell_ref

        cell = storage_cell_ref(recv)
        if cell is not None:
            return cell  # `_ev_ref_of(recv.at(i))->`
        return ir.IrRefOf(inner=recv, type=t, span=sp)  # `_ev_ref_of(recv)->`
    # A PARAMETRIC VALUE-CLASS PARAM, for the same reason and by the same bridge.
    # Its param slot is now spelled `_ev_borrow_t<T>` (type_lowering) so that an
    # interface override matches its pure-virtual slot by construction — and that
    # trait is `const T*` at a non-blittable instantiation and `T` at a blittable
    # one. Neither `.` nor `->` is right for both, so route through `_ev_ref_of`,
    # which takes a value OR a handle and yields a pointer either way.
    #
    # Safe for the by-value instantiation too: `_ev_ref_of(T&)` is just `&x`.
    if (
        t.kind is TypeKind.VALUE_CLASS
        and t.args
        and getattr(recv, "binding", None) is ir.Binding.PARAM
    ):
        return ir.IrRefOf(inner=recv, type=t, span=sp)
    # A VALUE-CLASS element of a native array (or a value-class-backed primitive,
    # `number`) is stored inline, so the non-const subscript yields the write
    # PROXY (`_ValueArray<T>::_Ref`), which has none of the element's members.
    # Take the element itself, as the TYPE_PARAM case does — reached by
    # `OrderedArray[VPt]`'s `.data[j]->isLessThan(…)` once T is concrete. A METHOD
    # CALL only, and not on a STRUCT: a field read already
    # works through the proxy (`pts[1].a`), and the cell route would trade that
    # for a checked `.at()`.
    from .normalize_storage_cells import stored_inline

    if method_call and stored_inline(t) and t.kind is not TypeKind.STRUCT:
        from .normalize_storage_cells import storage_cell_ref

        cell = storage_cell_ref(recv)
        if cell is not None:
            return cell
    return recv  # class / foreign / value → bare


# ── expr-position receivers (call, field access) — reachable anywhere ─────────
def _fn(node, u):
    """Does:    wraps the receiver of a method call or the base of a field read.
    When:    map_exprs, bottom-up on every expression, from normalize_receivers.
    Expects: node: an IR expression. u: the TypeUniverse, handed on to _wrap_receiver.
    Returns: a copy of the IrCall with a wrapped `recv` (as a method call), or of the IrFieldRead
             with a wrapped `obj`; `node` itself when it is neither or nothing changed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(node, ir.IrCall) and node.recv is not None:
        w = _wrap_receiver(node.recv, u, method_call=True)
        if w is not node.recv:
            return dc.replace(node, recv=w)
    elif isinstance(node, ir.IrFieldRead) and node.obj is not None:
        w = _wrap_receiver(node.obj, u)
        if w is not node.obj:
            return dc.replace(node, obj=w)
    return node


# ── statement-position receivers (FOR-IN iterable, SYNCHRONIZED mutex) ────────
def _walk_body(body, u):
    """Does:    wraps the statement-position receivers in one body and every body nested in it: a
             FOR-IN loop's iterable and a SYNCHRONIZED block's mutex.
    When:    normalize_receivers, on each INIT, extra INIT, method and CLEANUP body; _map_method;
             itself, through _rebuild_nested.
    Expects: body: a tuple of IR statements, or None or empty. u: the TypeUniverse.
    Returns: the rebuilt body as a tuple; a None or empty body as given.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, ir.IrLoop) and s.form is ir.LoopForm.FOR_IN and s.iterable is not None:
            w = _wrap_receiver(s.iterable, u)
            if w is not s.iterable:
                s = dc.replace(s, iterable=w)
        elif isinstance(s, ir.IrSynchronized) and s.mutex is not None:
            w = _wrap_receiver(s.mutex, u)
            if w is not s.mutex:
                s = dc.replace(s, mutex=w)
        out.append(_rebuild_nested(s, lambda b, _r: _walk_body(b, u)))
    return tuple(out)


def _map_method(m, u):
    """Does:    walks one method's body for statement-position receivers.
    When:    normalize_receivers, on each class and namespace method.
    Expects: m: an IR method. u: the TypeUniverse.
    Returns: a copy with the walked body; `m` itself when it has no body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    body = getattr(m, "body", None)
    return m if body is None else dc.replace(m, body=_walk_body(body, u))


def normalize_receivers(root: "IrModule", u: "TypeUniverse") -> "IrModule":
    """Does:    inserts the receiver shape-transition at every receiver position: call, field,
             FOR-IN iterable and SYNCHRONIZED mutex.
    When:    build_ir, after normalize_value_derefs and before normalize_storage_cells.
    Expects: root: the IrModule. u: the TypeUniverse.
    Returns: a new module: map_exprs' result with every class, and every namespace when there are
             any, rebuilt with walked bodies. It is a new object even when no receiver needed a
             wrap; no wrapper is added there, so golden stays byte-identical.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The statement-position walk covers class INITs, extra INITs, methods and
    CLEANUP, and namespace methods; operators, helpers, structs and conversions are
    reached only by the expression-position walk.
    """
    root = map_exprs(root, lambda n: _fn(n, u))  # call + field receivers
    new_classes = []  # for-in / synchronized
    for c in root.classes:
        new_classes.append(
            dc.replace(
                c,
                init=(
                    dc.replace(c.init, body=_walk_body(c.init.body, u))
                    if c.init is not None
                    else None
                ),
                extra_inits=tuple(
                    dc.replace(ii, body=_walk_body(ii.body, u)) for ii in c.extra_inits
                ),
                methods=tuple(_map_method(m, u) for m in c.methods),
                cleanup=_walk_body(c.cleanup, u),
            )
        )
    if getattr(root, "namespaces", None):
        new_ns = tuple(
            dc.replace(ns, methods=tuple(_map_method(m, u) for m in ns.methods))
            for ns in root.namespaces
        )
        return dc.replace(root, classes=tuple(new_classes), namespaces=new_ns)
    return dc.replace(root, classes=tuple(new_classes))
