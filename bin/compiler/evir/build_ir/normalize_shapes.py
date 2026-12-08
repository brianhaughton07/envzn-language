# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_shapes.py — inserts representation-shape
# transition nodes at consumer edges.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A post-build_ir NORMALIZATION pass that inserts the representation-shape
# transition nodes (#1b-A) at CONSUMER edges, so the emitter stops DECIDING the
# bridge and just lowers what it is handed.
#
# It covers the borrow-argument positions of method calls and CREATEs (the CREATE
# against the class's INITs), plus three fixed-ABI borrow slots: a conversion
# source, a format call's handle and a set-algebra right operand. A named argument
# (`IrVarRef`, or an `IrFieldRead` for the array bridge) at a borrow parameter is
# wrapped by its shape
#   OWNING    → IrGetPointee   (lowers `x.get()`)
#   VALUE_REF → IrAddressOf    (lowers `&x`)
#   BORROW    → left as-is     (already a `const T*`)
# a temporary array at an IMMUT borrow slot takes IrRefOf, and a fixed array at a
# runtime-array REFERENCE slot takes IrArrayView. Every other shape is left to the
# emitter, which recognises a pre-transitioned arg and lowers it to the SAME C++
# its inline bridge produced, so the pass is byte-identical.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.common.instance_names import instance_template
from compiler.common.resolved_type import RefShape, ValueShape, TypeKind
from compiler.evir.value_shape import param_value_shape
from compiler.evir.ir_walker import map_exprs

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse

# VALUE_CLASS joined this set when the object->pointer bridge moved upstream: a
# NON-blittable value class (DynamicString / DynamicByteBuffer) borrows as
# `const T*`, so a bare value-class argument needs `&`.
# The ARRAY family, because `REFERENCE T[]` is in the pointer ABI:
# a `REFERENCE T[]` parameter is `const EvArray<T>*`, so an ARRAY argument is a
# borrow-consumer edge exactly as a class argument is.
_ARRAY_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)
_CLASS_REF_KINDS = (
    TypeKind.CLASS,
    TypeKind.INTERFACE,
    TypeKind.REFERENCE,
    TypeKind.VALUE_CLASS,
) + _ARRAY_KINDS


# The method/init index and overload resolution come from evir/shape_queries
# (`index_methods`, `resolve_params`, `resolve_init_params`), shared with verify.
# The index holds root FIRST then deps, so a same-name/same-signature collision
# (rare) prefers root's method.


def _borrows_by_value(at, u) -> bool:
    """Does:    tests whether a type BORROWS BY VALUE, that is, whether it is blittable.
    When:    normalize_borrow_transitions' `fn`, before taking the address of a bare value-class,
             struct or class value at a borrow slot.
    Expects: at: the argument's ResolvedType. u: the TypeUniverse, whose `blit_named` carries the
             ANALYZER's copyable axis (the single blittability authority) rather than re-deciding
             here.
    Returns: True when the copyable verdict for the type's head declaration is True; False when
             it is False or unknown, when the universe has no `blit_named`, when the head has no
             declaration, or when the lookup raises (unknown: keep today's behaviour).
    Mutates: nothing.
    Fails:   returns False, as above; an exception from the lookup is swallowed.
    Errors:  never.

    `_ev_borrow_t<T>` is `T` for a blittable type and `const T*` otherwise, so a
    blittable argument must NOT have its address taken: `contains((5 + 2im))`
    passes a `Complex` straight into a `Complex` slot. A NON-blittable value class
    (`DynamicString`, 512-byte SSO) borrows as a pointer and does need `&`.
    """
    named = getattr(u, "blit_named", None)
    head = at.head
    if named is None or head.decl is None:
        return False  # unknown → keep today's behaviour
    try:
        cop, _rel = named(head.decl.name, ())
    except Exception:
        return False
    return cop is True


_SET_OPS = frozenset({"|+|", "|&|", "|-|"})


def _owning_class_local(e):
    """Does:    finds an OWNING class or interface local: the one shape whose borrow is
             `<name>.get()`.
    When:    normalize_borrow_transitions' `fn`, at a conversion source, a format call's handle
             argument, a set-algebra right operand and a `REFERENCE T` type-parameter slot.
    Expects: e: an IR expression.
    Returns: `e` when it is an OWNING IrVarRef whose type is a bare (not wrapper) CLASS or
             INTERFACE; None otherwise.
    Mutates: nothing.
    Fails:   returns None, as above.
    Errors:  never.
    """
    t = getattr(e, "type", None)
    if (
        isinstance(e, ir.IrVarRef)
        and e.value_shape is ValueShape.OWNING
        and t is not None
        and not t.is_wrapper
        and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    ):
        return e
    return None


def normalize_borrow_transitions(root: "IrModule", deps, u: "TypeUniverse") -> "IrModule":
    """Does:    inserts the borrow transitions, IrGetPointee, IrAddressOf, IrRefOf and IrArrayView,
             at the borrow-argument positions of method calls and CREATEs (narrow #1b-B opt i),
             plus a conversion source, a format call's handle and a set-algebra right operand.
    When:    build_ir, after normalize_constant_args and before normalize_reference_sources.
    Expects: root: the IrModule. deps: the lowered dependency modules, indexed alongside root so
             a call to a DEP method resolves its params (else it would fall back to the emitter).
             u: the TypeUniverse.
    Returns: the (immutably) rewritten module; a no-op walk returns the module by identity, so
             golden stays byte-identical.
    Mutates: nothing.
    Fails:   never; an argument whose callee does not resolve is left for the emitter.
    Errors:  never.
    """
    idx = sq.index_methods((root, *(deps or ())))

    def fn(node):
        # The value-consuming operand derefs (UNARY / value-operand BINARY) live in
        # normalize_value_derefs — this pass owns the borrow-ARGUMENT
        # transitions at call and CREATE sites, and the three borrow slots below.
        # An `INTO`/`AS` SOURCE and a set-algebra RIGHT operand are borrow
        # slots with a fixed C++ ABI (a conversion's FROM param and
        # `unionWith(REFERENCE Set other)` are `T*`), so an owning local there
        # takes the same `.get()` bridge — decided here, not re-derived in
        # `_emit_conv_source` / `_emit_set_op`.
        """Does:    inserts the borrow transition at each argument of one call or CREATE, or at the
                 single borrow operand of a conversion, a format object or a set operation.
        When:    map_exprs, bottom-up on every expression of the module.
        Expects: node: an IR expression. It closes over the method index `idx` and the universe
                 `u`.
        Returns: a copy of the node with its bridged operand or arguments, or `node` itself when
                 nothing changed. A call whose receiver is a hand-written substrate array (any
                 array kind but ARRAY, SSO_ARRAY and NDARRAY, seen through a REFERENCE) keeps its
                 own C++ ABI and is never touched. Per argument, the first that applies: an
                 IrRefOf for a temporary array (call, CREATE or pipe read) at an IMMUT BORROW
                 slot; an IrArrayView for a fixed array at a runtime-array REFERENCE slot; an
                 IrAddressOf for a named value class at a concrete `REFERENCE V` VALUE
                 CLASS or INTERFACE slot; an IrGetPointee for an owning class local at a
                 `REFERENCE T` type-parameter slot; then, at a BORROW slot or a bare non-owning
                 type-parameter slot, an IrGetPointee for an OWNING var, an IrAddressOf
                 for a VALUE_REF var, an owned array, or a non-blittable VALUE CLASS, STRUCT or
                 CLASS var. An argument past the last parameter takes a variadic last parameter,
                 else is skipped.
        Mutates: nothing.
        Fails:   returns `node` unchanged when a call's or CREATE's parameters do not resolve.
        Errors:  never.
        """
        if isinstance(node, ir.IrConvert):
            v = _owning_class_local(node.value)
            return (
                dataclasses.replace(node, value=ir.IrGetPointee(inner=v, type=v.type, span=v.span))
                if v is not None
                else node
            )
        # A format call's handle argument is read as a BORROW (IrFormatObject: a
        # null test, then the object tested for Formattable), so an owning local
        # there takes the same `.get()` bridge — decided here, not re-derived in
        # the emitter's `_e_IrFormatObject`.
        if isinstance(node, ir.IrFormatObject) and node.tests_object:
            v = _owning_class_local(node.value)
            return (
                dataclasses.replace(node, value=ir.IrGetPointee(inner=v, type=v.type, span=v.span))
                if v is not None
                else node
            )
        if isinstance(node, ir.IrBinary) and node.op in _SET_OPS:
            v = _owning_class_local(node.right)
            return (
                dataclasses.replace(node, right=ir.IrGetPointee(inner=v, type=v.type, span=v.span))
                if v is not None
                else node
            )
        # CREATE arguments resolve against the class's INITs, the same resolver
        # `normalize_arg_ops` stamps `IrCreate.arg_ops` from.
        if isinstance(node, ir.IrCreate):
            if not node.args:
                return node
            params = sq.resolve_init_params(node, idx)
            if params is None:
                return node
        elif not isinstance(node, ir.IrCall):
            return node
        else:
            params = sq.resolve_params(node.callee, idx)
            if params is None:
                return node
        # A SUBSTRATE RECEIVER KEEPS ITS OWN C++ ABI. When the
        # receiver is a storage shorthand, the callee is a HAND-WRITTEN method on
        # `_ValueArray`/`_ObjectArray`/`_NdArray`, whose parameters are
        # `const _ObjectArray<…>&` — C++ references, not the pointers ENVZN's own
        # `REFERENCE T[]` parameters lower to. Inserting the address-of bridge
        # there emitted `sa.equals(&sb)` against `equals(const _ObjectArray<…>&)`.
        #
        # The pointer ABI is a fact about parameters WE declare. The substrate
        # predates it and is not ours to reinterpret, so no transition is
        # inserted for its calls at all.
        _rt = getattr(getattr(node, "recv", None), "type", None)
        if (
            _rt is not None
            and getattr(_rt, "kind", None) is TypeKind.REFERENCE
            and getattr(_rt, "inner", None) is not None
        ):
            _rt = _rt.inner
        if (
            _rt is not None
            and getattr(_rt, "kind", None) in _ARRAY_KINDS
            # A 1-D array's methods are NativeArray's own Envzn declarations, and
            # a `T[,]`'s NativeNdArray's, so the bridge applies as to any.
            and _rt.kind not in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.NDARRAY)
        ):
            return node
        new_args = list(node.args)
        changed = False
        for i, arg in enumerate(node.args):
            # VarRefs, plus FIELD READS for the array bridge only.
            # `needle.data` — a `binary[]` field handed to a `REFERENCE binary[]`
            # slot — is an IrFieldRead, so the VarRef-only narrowing skipped it and
            # the verifier refused the call. A field read is as much a NAMED LVALUE
            # as a var ref (`&needle->data` is exactly as safe as `&x`), which is
            # the property the restriction is actually protecting.
            #
            # `_is_varref` gates every PRE-EXISTING arm below so their behaviour is
            # bit-for-bit unchanged; only the new ARRAY arm accepts both. Widening
            # the others is defensible but is a separate, golden-visible change.
            _is_varref = isinstance(arg, ir.IrVarRef)
            # A TEMPORARY array (a call result) or a pipe slot (`$RETURNED` of
            # `file->read()`) handed to a `REFERENCE T[]` slot —
            # `rebuildAs(name, allRows())`, `parseBytes($RETURNED)` (Data).
            # `&tmp` is
            # ill-formed, but `_ev_ref_of(const T&)` binds the temporary and lends
            # its address for the full-expression, which is the whole call.
            if (
                not (_is_varref or isinstance(arg, ir.IrFieldRead))
                and isinstance(arg, (ir.IrCall, ir.IrCreate, ir.IrPipeRead))
                and getattr(arg, "value_shape", None) is ValueShape.VALUE
                and (_at := getattr(arg, "type", None)) is not None
                and _at.kind in _ARRAY_KINDS
            ):
                _pp = params[i] if i < len(params) else None
                if (
                    _pp is not None
                    and param_value_shape(_pp, u) is ValueShape.BORROW
                    and getattr(_pp, "ref_shape", None) is RefShape.IMMUT
                ):
                    new_args[i] = ir.IrRefOf(inner=arg, type=_pp.type, span=arg.span)
                    changed = True
                continue
            if not (_is_varref or isinstance(arg, ir.IrFieldRead)):
                continue
            if i < len(params):
                p = params[i]
            elif params and params[-1].variadic:
                p = params[-1]
            else:
                continue
            _psh = param_value_shape(p, u)
            _pt = getattr(p, "type", None)
            # A fixed array handed to a runtime-array REFERENCE slot (`REFERENCE T[]`,
            # `REFERENCE T[,]`) is borrowed as a view of its cells: it owns
            # nothing and cannot grow, so a REFERENCE slot is the one that may take it.
            _fa = getattr(arg, "type", None)
            if _fa is not None and _fa.kind is TypeKind.REFERENCE and _fa.args:
                _fa = _fa.args[0]
            _sl = (
                _pt.args[0]
                if (_pt is not None and _pt.kind is TypeKind.REFERENCE and _pt.args)
                else None
            )
            # The slot is the runtime array, spelled `T[]` / `T[,]` — or, inside the
            # native arrays' own bodies (`equals(REFERENCE NativeArray[T] other)`), the
            # instance itself.
            _tmpl = (
                instance_template(_sl.decl.name)
                if (_sl is not None and _sl.decl is not None)
                else None
            )
            if (
                _fa is not None
                and _sl is not None
                and (
                    (
                        _fa.kind is TypeKind.FIXED_ARRAY
                        and (
                            _sl.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY)
                            or _tmpl == ("ENVZN", "NativeArray")
                        )
                    )
                    or (
                        _fa.kind is TypeKind.FIXED_NDARRAY
                        and (_sl.kind is TypeKind.NDARRAY or _tmpl == ("ENVZN", "NativeNdArray"))
                    )
                )
            ):
                new_args[i] = ir.IrArrayView(cells=arg, type=_pt, span=arg.span)
                changed = True
                continue
            # A CONCRETE `REFERENCE V` / `MUTABLE REFERENCE V` over a VALUE CLASS is a
            # pointer slot whatever V's blittability (`lower_param`: `const V*`) —
            # blittable borrows-by-value is a fact of the TYPE-PARAMETER slot
            # (`_ev_borrow_t<T>`), not of this one. A named value-class argument
            # takes its address, at a CREATE as at a method call (`&v`) — or
            # `Mutex[VPt]`'s `INIT(REFERENCE T initial)` gets the object itself
            # (monoConcurrencySmoke).
            #
            # An INTERFACE slot is the same pointer: a value class borrowed through
            # a lens is lent by its address, the object whose tag the dispatcher
            # reads — or `show(c)` with `show(REFERENCE Area a)` hands clang the
            # object itself.
            if (
                _is_varref
                and _pt is not None
                and _pt.kind is TypeKind.REFERENCE
                and getattr(p, "ref_shape", None) in (RefShape.IMMUT, RefShape.MUTABLE)
                and getattr(_pt, "inner", None) is not None
                and _pt.inner.kind in (TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
                and (_at0 := getattr(arg, "type", None)) is not None
                and _at0.kind is TypeKind.VALUE_CLASS
                and getattr(arg, "value_shape", None) is not ValueShape.BORROW
            ):
                new_args[i] = ir.IrAddressOf(inner=arg, type=arg.type, span=arg.span)
                changed = True
                continue
            # A BARE non-owning TYPE_PARAM param lowers to `_ev_borrow_t<K>` — a
            # borrow — but `param_value_shape` reports VALUE for it, so the plain
            # BORROW gate skips it, and `pushBackCopy(d)` would hand a bare
            # `DynamicString` to a `const DynamicString*` slot.
            _tp_borrow = (
                _pt is not None
                and _pt.kind is TypeKind.TYPE_PARAM
                and not getattr(p, "owns", False)
                and getattr(p, "ref_shape", None) in (None, RefShape.NONE)
            )
            # A `REFERENCE T` param (`appendCopy(REFERENCE T
            # value)`, `lookup(REFERENCE K key)`) is the same `_ev_borrow_t<T>`
            # borrow, said out loud; its declared type is REFERENCE-wrapping-T.
            # Only an OWNING CONCRETE-CLASS local is bridged here (`.get()`): an
            # argument whose own type is still a type parameter, or a value, keeps
            # the emitter's `_ev_borrow_of` — its shape is decided per
            # instantiation, and `&key` on a `_ev_unique<String>` would be wrong.
            if (
                not _tp_borrow
                and _pt is not None
                and _pt.kind is TypeKind.REFERENCE
                and getattr(p, "ref_shape", None) is RefShape.IMMUT
                and getattr(_pt, "inner", None) is not None
                and _pt.inner.kind is TypeKind.TYPE_PARAM
            ):
                v = _owning_class_local(arg)
                if v is not None:
                    new_args[i] = ir.IrGetPointee(inner=v, type=v.type, span=v.span)
                    changed = True
                continue
            if _psh is not ValueShape.BORROW and not _tp_borrow:
                continue  # not a borrow consumer edge
            at = getattr(arg, "type", None)
            if not (at is None or at.kind in _CLASS_REF_KINDS):
                continue  # emitter's class/ref-arg guard
            sh = arg.value_shape
            if sh is ValueShape.OWNING and _is_varref:
                # Typed as its pointee: the bridge changes the C++ shape, not the
                # Envzn type, and a later pass (coerce's CREATE overload match)
                # reads the argument's type through it.
                new_args[i] = ir.IrGetPointee(inner=arg, type=arg.type, span=arg.span)
                changed = True
            elif sh is ValueShape.VALUE_REF and _is_varref:
                new_args[i] = ir.IrAddressOf(inner=arg, type=arg.type, span=arg.span)
                changed = True
            elif sh is ValueShape.VALUE and at is not None and at.kind in _ARRAY_KINDS:
                # An OWNED array (`needle.data`, a `binary[]` field) handed to a
                # `REFERENCE T[]` slot, which is now `const EvArray<T>*`. Its
                # borrow IS its address, same as the value-class case below.
                #
                # Tested on `at.kind`, NOT `at.head.kind`: `head` PEELS an array to
                # its element type, so an array argument reads as `binary` there
                # and would never match. Without this arm the verifier correctly
                # refuses the call — its argument to `find` "has representation
                # shape VALUE which cannot be lowered into the parameter's required
                # BORROW shape" (ByteBuffer.ev) — which is the analyzer doing
                # its job, and the reason this bridge belongs upstream of emit.
                #
                # Behind the switch gate a fixed `T[N]` handed to a `T[]` slot is
                # borrowed through a VIEW over its cells: the bridge is typed
                # as the SLOT, so the backend can tell it from a `REFERENCE T[N]` one.
                new_args[i] = ir.IrAddressOf(inner=arg, type=arg.type, span=arg.span)
                changed = True
            elif (
                sh is ValueShape.VALUE
                and _is_varref
                and at is not None
                and at.head.kind in (TypeKind.VALUE_CLASS, TypeKind.STRUCT, TypeKind.CLASS)
                and not _borrows_by_value(at, u)
            ):
                # A bare VALUE-CLASS / STRUCT value handed to a `const T*` borrow
                # slot: its borrow IS its address. Decided HERE rather than in the
                # emitter — "is this address safe to take" is a language-level
                # safety question, and the emitter must only materialize.
                #
                # The named-lvalue restriction is STRUCTURAL, not a predicate: this
                # loop only rewrites `IrVarRef` args, and a var ref is by
                # construction a named place that outlives the call. A temporary
                # (call result, CREATE, pipe read) is never an IrVarRef, so it can
                # never acquire an implicit `&` here.
                #
                # Only NON-blittable value classes reach this edge at all — a
                # blittable one borrows BY VALUE (`_ev_borrow_t<T>` == `T`), so its
                # param shape is not BORROW and the `continue` above skips it.
                new_args[i] = ir.IrAddressOf(inner=arg, type=arg.type, span=arg.span)
                changed = True
        return dataclasses.replace(node, args=tuple(new_args)) if changed else node

    return map_exprs(root, fn)
