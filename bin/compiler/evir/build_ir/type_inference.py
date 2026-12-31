# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/type_inference.py — TypeInferenceMixin: receiver/return/element
# type inference for lowering.
# NOTE (latent smell): build_ir re-derives some
# types the analyzer already knew (method return types, element types). Ideally
# these become AnalysisFacts the analyzer hands down, so build_ir stops
# recomputing. Isolated here to make that future migration a single-file change.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from compiler.common import primitives
from compiler.common.ces import CompilerInvariantError

from compiler.common.ast_nodes import TypeRef as _AstTypeRef
from compiler.common.instance_names import instance_template
from compiler.common.supertype_edges import class_interface_refs, parent_refs


from compiler.common.resolved_type import (
    INT64,
    ResolvedType,
    TypeKind,
)
from ..facts import MethodId


# The native array substrate's fixed-signature methods. They have no Envzn
# declaration to resolve against, but their C++ signature IS fixed — every
# index is an `int64_t` — so the call is as declared as a FOREIGN bind's, and
# coerce_pass should stamp its arguments rather than leave them to the emitter
# (`coerce.unslotted`). Same arity table as analyze/callsite_conformance.py's
# `_substrate_arity`: 1-D `remove(i)` / `swap(i, j)`; N-D `swap` takes one
# coordinate tuple per cell, 2 × rank indices.
_ARRAY_SUBSTRATE_KINDS = frozenset({TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY})
_ND_SUBSTRATE_KINDS = frozenset({TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY})
_ARRAY_SUBSTRATE_ARITY = {"remove": 1, "swap": 2}


def _substrate_params(recv_type, name):
    """Does:    gives the declared `int64` params of a fixed-signature native-array substrate
             method: 1-D `remove(i)` / `swap(i, j)`, N-D `swap` with 2 x rank indices.
    When:    substrate_method_id.
    Expects: recv_type: the receiver's ResolvedType, or None; any REFERENCE wrappers are
             peeled. name: the method name.
    Returns: a tuple of INT64, one per declared index; None for any other receiver or
             method, and for an N-D receiver with no dims.
    Mutates: nothing.
    Fails:   returns None when the call is not a substrate method.
    Errors:  never.
    """
    t = recv_type
    while t is not None and t.kind is TypeKind.REFERENCE:
        t = t.args[0] if t.args else None
    if t is None:
        return None
    if t.kind in _ARRAY_SUBSTRATE_KINDS and name in _ARRAY_SUBSTRATE_ARITY:
        return (INT64,) * _ARRAY_SUBSTRATE_ARITY[name]
    if t.kind in _ND_SUBSTRATE_KINDS and name == "swap" and t.dims:
        return (INT64,) * (2 * len(t.dims))
    return None


from .. import nodes as ir

from .support import (
    _COMPARISON_CONTRACT_METHODS,
    # DEAD-CANDIDATE 2026-12-03 — imported only by _cxx_method_return_type, retired below:
    # _CXX_BOOL_METHODS,
    # _CXX_RECEIVER_TYPES,
    # _CXX_VOID_METHODS,
)
from compiler.common.type_resolution import resolve_typeref

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Type-only base so mypy resolves the cross-mixin `self.*` surface this mixin
    # shares with its siblings via the composed `_Builder` (see _surface.py).
    # Runtime base stays `object` — MRO/behaviour/emit byte-identical.
    from ._surface import _BuilderSurface

    _MixinBase = _BuilderSurface
else:
    _MixinBase = object


# Iterator interfaces whose single `OF T` arg is the FOR-IN element type.
# Mirrors analyze/expr_typing._ITER_ELEMENT_IFACES — kept local to avoid an
# evir→analyze cross-phase import (this string helper is duplicated, not shared).
_ITER_ELEMENT_IFACES = frozenset(
    {
        "Iterator",
        "ReferenceIterator",
        "ValueIterator",
        "BidirectionalIterator",
        "RandomAccessIterator",
        "ObjectIterator",
    }
)


def _iter_iface_element_arg(reference) -> "_AstTypeRef | None":
    """Does:    reads the element type-arg of an EXTENDS/IMPLEMENTS edge ref that names an
             iterator interface: `ObjectIterator[Row]` -> `Row`.
    When:    TypeInferenceMixin._class_iterator_element, for each edge of a concrete
             iterator class.
    Expects: reference: an AST TypeRef for one supertype edge.
    Returns: the ref's first `params` entry.
    Mutates: nothing.
    Fails:   returns None for a ref that does not name an iterator interface, for one with
             no params, and for an instance edge (whose argument the ref's `origin` keeps).
    Errors:  never.
    """
    if getattr(reference, "origin", None) is not None or reference.name not in _ITER_ELEMENT_IFACES:
        return None
    params = list(getattr(reference, "params", None) or [])
    return params[0] if params else None


class TypeInferenceMixin(_MixinBase):
    def _element_type(self, iter_t):
        """Does:    finds, best effort, the element type FOR-IN yields over an iterable.
        When:    lower_stmt's _lower_for_each_like, binding the loop variable; tests
                 (test_ir_instance_inheritance).
        Expects: iter_t: the iterable's ResolvedType, or None.
        Returns: after peeling a REFERENCE (FOR/IN over a REFERENCE-returned collection,
                 `FOR x IN bag->ref()`): an array / fixed / SSO array's element;
                 a bare CLASS, VALUE_CLASS or INTERFACE's first type-arg (`Array[T]`, and
                 a `Dictionary[K, V, H]` interface's key); a template instance's
                 first `template_args` entry; else, for a class kind, its
                 `iterator()`'s element.
        Mutates: nothing.
        Fails:   returns None for None, for an unresolvable element, and for any other
                 kind.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
        if iter_t is None:
            return None
        if iter_t.kind is TypeKind.REFERENCE:
            iter_t = iter_t.inner
        if iter_t is None:
            return None
        if iter_t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            return iter_t.inner
        # INTERFACE too: a `Dictionary[K, V, H]` local is typed by the
        # interface, and FOR-IN over it yields its keys — the first argument, as
        # for every collection here. Missing, the loop variable was never bound as
        # a REFERENCE, so a read of a primitive key was not dereferenced.
        if (
            not iter_t.is_wrapper
            and iter_t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
            and iter_t.args
        ):
            return iter_t.args[0]
        # A template INSTANCE carries no args — they are in its name — but its
        # declaration keeps them as `template_args`: the same first-arg rule.
        if not iter_t.is_wrapper and iter_t.kind in (
            TypeKind.CLASS,
            TypeKind.VALUE_CLASS,
            TypeKind.INTERFACE,
        ):
            _d = self._class_decls.get(getattr(iter_t.head.decl, "name", None) or "")
            _targs = getattr(_d, "template_args", None) if _d is not None else None
            if _targs:
                return self._resolve_elem(_targs[0])
        # Fallback: a class exposing iterator() — derive from its iterator's
        # element type. Additive (only when nothing above matched).
        if iter_t.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE):
            return self._class_iterator_element(iter_t)
        return None

    def _class_iterator_element(self, iter_t):
        """Does:    finds the element type a class yields under FOR-IN from its `iterator()`
                 return: the iterator interface's `OF T`, read directly or one hop through
                 the concrete iterator class it names.
        When:    _element_type, as its last fallback for a class kind.
        Expects: iter_t: a CLASS, VALUE_CLASS or INTERFACE ResolvedType.
        Returns: the resolved element type: from a retargeted return's `origin`, from an
                 iterator-interface return's first param, or from the first iterator
                 interface the returned class implements or extends, a bare type-parameter
                 argument bound to the return type's matching argument.
        Mutates: nothing.
        Fails:   returns None when the class has no name or no `iterator()` with a return
                 type, when the returned class is unknown, or when no edge names an
                 iterator interface with an argument.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
        decl = getattr(iter_t.head, "decl", None)
        cname = getattr(decl, "name", None)
        if not cname:
            return None
        itm = (self._class_methods.get(cname, {}) or {}).get("iterator")
        rt = getattr(itm, "return_type", None) if itm is not None else None
        if rt is None:
            return None
        rtname = getattr(rt, "name", None)
        # A RETARGETED return names the instance; its origin is the authored use
        # `(template, args, namespace)` — read the interface and argument there.
        _origin = getattr(rt, "origin", None)
        if _origin is not None and _origin[0] in _ITER_ELEMENT_IFACES:
            return self._resolve_elem(list(_origin[1])[0]) if _origin[1] else None
        # Case 1: iterator() returns an iterator interface directly.
        if rtname in _ITER_ELEMENT_IFACES:
            params = getattr(rt, "params", None) or []
            return self._resolve_elem(params[0]) if params else None
        # Case 2: iterator() returns a concrete iterator class — read the
        # iterator interface it implements, substituting the iterator class's
        # own type params with the concrete args from the return type.
        itcls = self._class_decls.get(rtname)
        if itcls is None:
            return None
        tparams = list(getattr(itcls, "type_params", None) or [])
        rargs = list(getattr(rt, "params", None) or [])
        # IMPLEMENTS, then EXTENDS (a class's one parent, an interface's several).
        entries = class_interface_refs(itcls) + parent_refs(itcls)
        for entry in entries:
            elem = _iter_iface_element_arg(entry)
            if elem is None:
                continue
            # A bare type-parameter argument binds to the return type's argument.
            if (
                not elem.params
                and not elem.namespace
                and elem.name in tparams
                and len(tparams) == len(rargs)
            ):
                return self._resolve_elem(rargs[tparams.index(elem.name)])
            return self._resolve_elem(elem)
        return None

    def _resolve_elem(self, x):
        """Does:    resolves an element name or AST TypeRef to a ResolvedType via the universe.
        When:    _element_type and _class_iterator_element.
        Expects: x: a str type name, an AST TypeRef, or None.
        Returns: resolve_typeref's ResolvedType, read with the current type parameters and
                 constant owner; None for None.
        Mutates: nothing.
        Fails:   returns None for None.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
        if x is None:
            return None
        irt = _AstTypeRef(x) if isinstance(x, str) else x
        return resolve_typeref(
            irt, self.u, type_params=self._type_params, const_owner=self._const_owner
        )

    def _callee_returns_reference(self, owner, name) -> bool:
        """Does:    tests whether the resolved callee method RETURNS REFERENCE T or RETURNS
                 MUTABLE REFERENCE T (its result is a raw `const T*`/`T*`).
        When:    lower_expr's _lower_MethodCallExpr, for the value-context deref.
        Expects: owner: the callee's owner TypeId, or None. name: the method name.
        Returns: True when the owner's indexed method of that name is declared
                 `returns_is_reference` or `returns_is_mutable_reference`; False otherwise.
        Mutates: nothing.
        Fails:   returns False for no owner or an unindexed method.
        Errors:  never.

        The reliable signal bin uses for the value-context deref — the analyzer types
        some ref-returns as the referent, so the node flag (not the result type) is
        authoritative.
        """
        if owner is None:
            return False
        m = (self._class_methods.get(owner.name, {}) or {}).get(name)
        return bool(
            m
            and (
                getattr(m, "returns_is_reference", False)
                or getattr(m, "returns_is_mutable_reference", False)
            )
        )

    def _field_type_in_chain(self, cls_name, field):
        """Does:    finds the declared type of `field` on `cls_name` or any ancestor,
                 walking the EXTENDS chain (build_ir's `_class_fields` indexes own fields
                 only).
        When:    lower_expr's _lower_FieldAccess and lower_stmt's _build_lhs_chain; tests
                 (test_ir_instance_inheritance).
        Expects: cls_name: a class name, a value-class-backed primitive name, a FOREIGN
                 TYPE name, or None / "". field: the field name.
        Returns: the field's ResolvedType: a value-class-backed primitive is read through
                 its backing class, and a FOREIGN TYPE BIND struct member through
                 `_foreign_type_fields` first.
        Mutates: nothing.
        Fails:   returns None when no class on the chain declares the field; an EXTENDS
                 cycle ends the walk.
        Errors:  never.
        """
        # A value-class-backed primitive (number -> Number) exposes the backing
        # class's fields; resolve through it. (build_ir's own fallback path — the
        # analyzer's expr_typing does the same for class-method bodies, but a
        # CONVERSIONS-operator body's member access is resolved here.)
        if cls_name and primitives.is_value_class_backed(cls_name):
            cls_name = primitives.lower(cls_name) or cls_name
        # A FOREIGN_TYPE BIND struct member (`pfd.revents`, int16): its declared
        # type, so a WRITE through it states the destination's width on
        # `IrAssign.target_type` as a class member's does. The read path uses this
        # table too.
        ft = self._foreign_type_fields.get(cls_name, {}).get(field) if cls_name else None
        if ft is not None:
            return ft
        seen = set()
        name = cls_name
        while name and name not in seen:
            seen.add(name)
            ft = self._class_fields.get(name, {}).get(field)
            if ft is not None:
                return ft
            ci = self.u.class_of(name)
            name = ci.extends.name if (ci is not None and ci.extends is not None) else None
        return None

    # DEAD-CANDIDATE 2026-12-03 — _array_method_return_type and _cxx_method_return_type have no
    # caller in compiler/ or evc (only the retired test in test_int64_counts read the first).
    # Remove after a clean full run:
    # def _array_method_return_type(self, recv, name):
    #     """Does:    gives the return type of a method on a builtin array storage receiver
    #              (`T[]`, fixed `T[N]`, or SSO `T[N+]`).
    #     When:    tests (test_int64_counts) only.
    #     Expects: recv: the lowered receiver expression, or None. name: the method name.
    #     Returns: void for the mutators (`clear`, `append`, ..., `swap`); int64 for
    #              `length` / `capacity` / `size`; boolean for `isEmpty` / `contains`; the
    #              element type for `remove`, `pop*`, `peek*`, `first`, `last`; the array
    #              type for `clone`.
    #     Mutates: nothing.
    #     Fails:   returns None for no receiver, an untyped or non-array receiver, and an
    #              unknown method.
    #     Errors:  never.
    #
    #     build_ir's own fallback for the kernel's storage-backing calls
    #     (DynamicByteBuffer's `.data->appendRange(...)`, `.data->clear()`, …), which
    #     carry no class MethodDecl. Mirrors the analyzer's _array_method_return + the
    #     value-array surface.
    #     """
    #     if recv is None or recv.type is None:
    #         return None
    #     t = recv.type
    #     if t.kind not in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
    #         return None
    #     if name in (
    #         "clear",
    #         "append",
    #         "appendCopy",
    #         "appendRange",
    #         "prepend",
    #         "prependCopy",
    #         "insert",
    #         "insertAt",
    #         "insertCopy",
    #         "reserve",
    #         "copyTo",
    #         "convertFrom",
    #         "swap",
    #     ):
    #         return self._lit("void")
    #     if name in ("length", "capacity", "size"):
    #         return self._lit("int64")  # a count is int64
    #     if name in ("isEmpty", "contains"):
    #         return self._lit("boolean")
    #     if name in (
    #         "remove",
    #         "removeAt",
    #         "popLast",
    #         "popFirst",
    #         "peekLast",
    #         "peekFirst",
    #         "first",
    #         "last",
    #     ):
    #         return t.inner  # element type
    #     if name == "clone":
    #         return t
    #     return None
    #
    # def _cxx_method_return_type(self, recv, name):
    #     """Does:    gives the return type of a method on a `_cxx*` reserved-type receiver
    #              (`_cxxmutex`/`_cxxcondvar`: hand-written kernel structs with no Envzn
    #              MethodDecl).
    #     When:    no live caller in compiler/ or evc.
    #     Expects: recv: the lowered receiver expression, or None. name: the method name.
    #     Returns: void for lock/unlock/spawn/join/detach/notify*/wait/store; boolean for
    #              tryLock/isJoinable/compareExchange/waitFor (the support.py tables).
    #     Mutates: nothing.
    #     Fails:   returns None for no receiver, an untyped receiver, a receiver that is not
    #              a `_cxx*` type, and any other method.
    #     Errors:  never.
    #
    #     The surface is fixed by EV_concurrency.hpp. It closed RawThread's
    #     `.native->spawn(...)` etc.
    #     """
    #     if recv is None or recv.type is None:
    #         return None
    #     head = recv.type.head
    #     tn = head.decl.name if (head is not None and head.decl is not None) else None
    #     if tn not in _CXX_RECEIVER_TYPES:
    #         return None
    #     if name in _CXX_VOID_METHODS:
    #         return self._lit("void")
    #     if name in _CXX_BOOL_METHODS:
    #         return self._lit("boolean")
    #     return None

    def _method_return_type(self, owner, name) -> "ResolvedType | None":
        """Does:    resolves the callee's declared return type, looked up by name via
                 _class_methods (program + deps).
        When:    lower_expr's _lower_MethodCallExpr, as build_ir's own fallback when the
                 analyzer left the call untyped (the step-50 'crystallize' direction).
        Expects: owner: the callee's owner TypeId, or None. name: the method name.
        Returns: for a type parameter narrowed by `WHEN T IMPLEMENTS I`, the interface
                 method's return (the type parameter itself for a Self-returning method)
                 or boolean for a Comparable/Equatable contract predicate; otherwise the
                 return of the method found on the owner or, failing that, up its EXTENDS
                 chain; the owner class for an AUTO `clone()` with no RETURNS.
        Mutates: nothing.
        Fails:   returns None for no owner, a method found nowhere on the chain, and a
                 method with no return type.
        Errors:  none of its own; an error from resolve_typeref propagates.

        Generic-method type-param substitution is not yet applied — those stay
        untyped/DIFF.
        """
        if owner is None:
            return None
        # Type parameter narrowed by an enclosing `WHEN T IMPLEMENTS I` arm:
        # resolve the method against I's table. A Self-returning interface method
        # (declares `RETURNS I`, the Cloneable.clone() idiom) types covariantly as
        # the concrete type param T, not the interface.
        iface = self._tp_implements.get(owner.name)
        if iface is not None:
            im = (self._class_methods.get(iface, {}) or {}).get(name)
            irt = getattr(im, "return_type", None) if im is not None else None
            if irt is not None:
                if getattr(irt, "name", None) == iface:
                    return resolve_typeref(
                        _AstTypeRef(owner.name),
                        self.u,
                        type_params=self._type_params,
                        const_owner=self._const_owner,
                    )
                return resolve_typeref(
                    irt, self.u, type_params=self._type_params, const_owner=self._const_owner
                )
            # Method not on the narrowed interface: the Comparable/Equatable
            # contract additionally requires the isEqualTo/isLessThan-family
            # predicates (documented at interfaces.ev, provided by the concrete T
            # — NOT declared on the interface). All boolean. Scoped to the narrowed type-param
            # so it can't mis-type an unrelated user method of the same name.
            if name in _COMPARISON_CONTRACT_METHODS:
                return self._lit("boolean")
        m = (self._class_methods.get(owner.name, {}) or {}).get(name)
        # WALK THE EXTENDS CHAIN when the method is not declared on the owner
        # itself — `_field_type_in_chain` a few lines above already
        # does this for FIELDS; return types had no walk at all.
        #
        # `Stack[T] EXTENDS Array[T]` calling the inherited `remove`, whose
        # declared return is the PIPE-XOR `(T removed | STATUS status)`: unfound,
        # the call typed as a plain value and `value := remove(…)` emitted
        # `value = this->remove(…)` — assigning the whole tuple to the element
        # slot ("no viable overloaded '='"). A missing return type does not fail
        # loudly here; it quietly produces the wrong shape downstream.
        #
        # Bare names on the hop, for the reason this session has now met nine
        # times: `ci.extends.name` carries the parent's argument list.
        if m is None:
            _seen: set = {owner.name}
            _cur = owner.name
            while True:
                _ci = self.u.class_of(_cur)
                _ext = getattr(_ci, "extends", None) if _ci is not None else None
                if _ext is None:
                    break
                _cur = str(getattr(_ext, "name", _ext)).split("<", 1)[0].split("[", 1)[0].strip()
                if not _cur or _cur in _seen:
                    break
                _seen.add(_cur)
                m = (self._class_methods.get(_cur, {}) or {}).get(name)
                if m is not None:
                    break
        rt = getattr(m, "return_type", None) if m is not None else None
        # AUTO METHOD clone() carries no RETURNS clause (rt is None/void) but its
        # synthesised C++ signature returns the concrete class as a raw pointer
        # (`Cls*`); type the call as the owner class so the binding site re-wraps
        # the result into the owning handle.
        if (
            m is not None
            and getattr(m, "is_auto", False)
            and name == "clone"
            and (rt is None or getattr(rt, "name", None) in (None, "void"))
        ):
            return resolve_typeref(
                _AstTypeRef(owner.name),
                self.u,
                type_params=self._type_params,
                const_owner=self._const_owner,
            )
        if rt is None:
            return None
        return resolve_typeref(
            rt, self.u, type_params=self._type_params, const_owner=self._const_owner
        )

    def _operator_return_type(self, owner, op_method, right_type):
        """Does:    resolves the return type of the operator overload (`__op_plus__`,
                 `__op_minus__`, ...) whose single param type matches the right operand.
        When:    lower_expr's _lower_BinaryExpr.
        Expects: owner: the left operand's owner TypeId. op_method: the operator method
                 name. right_type: the right operand's ResolvedType, or None.
        Returns: the chosen overload's resolved return type; the first overload is chosen
                 when none matches the right operand's head name.
        Mutates: nothing.
        Fails:   returns None when the owner has no such overload or the chosen one has no
                 return type.
        Errors:  none of its own; an error from resolve_typeref propagates.

        Operators overload BY ARG TYPE (`DateTime - DateTime → TimeDuration` vs
        `DateTime - TimeDuration → DateTime`).
        """
        overloads = getattr(self, "_op_overloads", {}).get((owner.name, op_method))
        if not overloads:
            return None
        rname = None
        if (
            right_type is not None
            and right_type.head is not None
            and right_type.head.decl is not None
        ):
            rname = right_type.head.decl.name
        chosen = None
        for m in overloads:
            params = getattr(m, "params", []) or []
            if len(params) == 1 and getattr(params[0].type, "name", None) == rname:
                chosen = m
                break
        if chosen is None:
            chosen = overloads[0]
        rt = getattr(chosen, "return_type", None)
        return (
            resolve_typeref(
                rt, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
            if rt is not None
            else None
        )

    # DEAD-CANDIDATE 2026-12-03 — _index_element_type has no caller in compiler/, evc or tests.
    # Remove after a clean full run:
    # def _index_element_type(self, recv_t):
    #     """Does:    gives the element type of an indexed receiver.
    #     When:    no live caller in compiler/ or evc. It was build_ir's
    #              own fallback when the analyzer left the IndexExpr untyped (e.g. inside an
    #              unwalked WhenImplements body).
    #     Expects: recv_t: the receiver's ResolvedType, or None.
    #     Returns: an array kind's (1-D or N-D) element; char for String; for a wrapper
    #              class declaring `operator [] RETURNS T`, that T resolved.
    #     Mutates: nothing.
    #     Fails:   returns None for None and for any other receiver.
    #     Errors:  none of its own; an error from resolve_typeref propagates.
    #
    #     Mirrors expr_typing._resolve_index_type.
    #     """
    #     if recv_t is None:
    #         return None
    #     if recv_t.kind in (
    #         TypeKind.ARRAY,
    #         TypeKind.FIXED_ARRAY,
    #         TypeKind.SSO_ARRAY,
    #         TypeKind.NDARRAY,
    #         TypeKind.FIXED_NDARRAY,
    #     ):
    #         return recv_t.inner
    #     head = recv_t.head
    #     if (
    #         head is not None
    #         and head.kind is TypeKind.PRIMITIVE
    #         and head.decl is not None
    #         and head.decl.name == "String"
    #     ):
    #         return self._lit("char")
    #     # Wrapper class (Array[T], Dictionary[K,V], …) with operator[].
    #     decl = head.decl if head is not None else None
    #     if decl is not None:
    #         m = (self._class_methods.get(decl.name, {}) or {}).get("__op_index__")
    #         rt = getattr(m, "return_type", None) if m is not None else None
    #         if rt is not None:
    #             return resolve_typeref(
    #                 rt, self.u, type_params=self._type_params, const_owner=self._const_owner
    #             )
    #     return None

    # ── binding / container classification helpers ───────────────────────────
    def _resolve_varref(self, name):
        """Does:    classifies a bare name as (Binding, owner, type).
        When:    lower_expr's _lower_VarRef and lower_stmt's _lower_AssignStmt.
        Expects: name: a bare or `Enum::CASE` name.
        Returns: PARAM or LOCAL with the scope's type; CONSTANT or SELF_FIELD with the
                 class's decl and the field's type; SINGLETON with the singleton's or
                 namespace's TypeId and type; ENUM_CASE with the enum's TypeId and type,
                 for a qualified case `Color::RED` (the MATCH-arm pattern form) or a bare
                 case found in any enum.
        Mutates: nothing.
        Fails:   returns `(LOCAL, None, None)` for a name nothing classifies; the
                 caller's expr_types fallback types it.
        Errors:  never.

        Type comes from scope (where the analyzer got it too, via scope.lookup) — so
        it holds for synthetic refs not in expr_types.
        """
        if name in self._params:
            return ir.Binding.PARAM, None, self._scope.get(name)
        if name in self._scope:
            return ir.Binding.LOCAL, None, self._scope.get(name)
        if name in self._fields:
            owner = self._self_type.decl if self._self_type else None
            if name in getattr(self, "_const_field_names", ()):
                return ir.Binding.CONSTANT, owner, self._fields.get(name)
            return ir.Binding.SELF_FIELD, owner, self._fields.get(name)
        if self.u.is_singleton(self.u.type_id(name)) or self.u.is_namespace(self.u.type_id(name)):
            return ir.Binding.SINGLETON, self.u.type_id(name), self._lit(name)
        # Qualified enum case `Color::RED` (the MATCH-arm pattern form) → its enum.
        if "::" in name:
            enum_name = name.split("::", 1)[0]
            if self.u.is_enum(self.u.type_id(enum_name)):
                return ir.Binding.ENUM_CASE, self.u.type_id(enum_name), self._lit(enum_name)
        # Bare enum case `RED` — search the enums for a matching case.
        for tid, ei in self.u.enums.items():
            if name in ei.cases:
                return ir.Binding.ENUM_CASE, tid, self._lit(tid.name)
        return ir.Binding.LOCAL, None, None

    def _static_call_owner(self, obj):
        """Does:    finds the owner of a static call: the singleton or namespace class a
                 receiver names.
        When:    builder.recorded_static_owner, for a call the analyzer never saw.
        Expects: obj: the call's AST receiver, or None.
        Returns: the qualified TypeId when `obj` is a VarRef naming a singleton or
                 namespace (the call is static, recv None).
        Mutates: nothing.
        Fails:   returns None for any other receiver.
        Errors:  never.

        Handles a MODULE-QUALIFIED receiver `Json::Codec` (a single VarRef whose name
        carries the `::`): the registry is keyed by BARE name (type_resolution dedups
        bare+ns:: by bare name), so probe with the bare tail but RETURN the qualified
        TypeId so emit stays `Json::Codec::method`.
        """
        if type(obj).__name__ != "VarRef":
            return None
        bare = self.u.type_id(obj.qualified_name.rsplit("::", 1)[-1])
        if self.u.is_singleton(bare) or self.u.is_namespace(bare):
            return self.u.type_id(obj.qualified_name)
        return None

    # ── shared resolution helpers (relocated + upgraded) ─────────────────────
    def resolve_typeref(self, tref) -> ResolvedType:
        """Does:    resolves an AST TypeRef to a ResolvedType, ONCE, by delegating to the
                 module-level keystone fold with the enclosing class's type-params, so a
                 body reference to a bound `T` classifies TYPE_PARAM.
        When:    throughout build_ir: lower_expr, lower_stmt, debug_dump, and
                 _decl_param_types / _decl_return_types here.
        Expects: tref: an AST TypeRef.
        Returns: the ResolvedType.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from type_resolution.resolve_typeref
                 propagates.
        """
        return resolve_typeref(
            tref, self.u, type_params=self._type_params, const_owner=self._const_owner
        )

    def resolve_overload(self, recv_type, name, arg_types) -> MethodId:
        """Does:    builds the MethodId of a call from its receiver's type: peels the receiver
                 to its head's declaration and hands it to method_id, with no AST call.
        When:    no caller in the compiler (facts.py and indexers.py name it in prose).
        Expects: recv_type: the receiver's ResolvedType, or None for an owner-less call.
                 name: the method name. arg_types: the argument ResolvedTypes.
        Returns: method_id's MethodId.
        Mutates: nothing.
        Fails:   as method_id: an owner-less call or an undeclared method keeps the
                 argument types as its params.
        Errors:  CompilerInvariantError from method_id for an overloaded method, since no
                 recorded resolution is passed: a compiler bug, never a user error.

        History: shared with the analyzer (analyzer_support.resolve_overload). Called
        ONCE here; the emitter never calls it again. The text below describes the
        legacy matcher, since removed from method_id.

        Picks the overload whose DECLARED params match `arg_types`, and returns a
        MethodId carrying that callee's full signature — owner + name + declared
        param types + declared return type(s). An arity key is NOT identity: Envzn
        overloads by arg TYPE (`DynamicString.equals/1`, `Convert.toString/1`, …),
        so arity silently collides. See facts.MethodId.

        `recv_type` is the receiver's ResolvedType (or None for an owner-less call:
        a FOREIGN bind, a LAMBDA param, a free function — none of which overload, so
        the arg types stand in for the declared params there).
        """
        owner = None
        if recv_type is not None:
            head = getattr(recv_type, "head", None)
            owner = getattr(head, "decl", None) if head is not None else None
        return self.method_id(owner, name, arg_types)

    def substrate_method_id(self, owner, recv_type, name, arg_types):
        """Does:    builds the declared MethodId of a fixed-signature native-array substrate
                 call (`arr->remove(i)`, `arr->swap(i, j)`, N-D `grid->swap(...)`).
        When:    lower_expr's _lower_MethodCallExpr.
        Expects: owner: the callee's owner TypeId, or None. recv_type: the receiver's
                 ResolvedType. name: the method name. arg_types: the argument types.
        Returns: a MethodId with int64 params, no returns and params_declared True.
        Mutates: nothing.
        Fails:   returns None for any other call, or when the argument count differs from
                 the declared arity.
        Errors:  never.
        """
        sub = _substrate_params(recv_type, name)
        if sub is None or len(sub) != len(tuple(arg_types or ())):
            return None
        return MethodId(owner=owner, name=name, params=sub, returns=(), params_declared=True)

    def method_id(self, owner, name, arg_types, call=None) -> MethodId:
        """Does:    builds a call's MethodId (owner, name, param types, return types) from
                 the owner TypeId directly.
        When:    lower_expr's call lowerers (_lower_MethodCallExpr, _lower_FieldAccess,
                 _lower_BinaryExpr, _lower_UnaryExpr, _view_call) and resolve_overload; also
                 the synthetic calls build_ir fabricates (`isClose`, `closeTo`, operator
                 methods), where the owner class is already known and there is no receiver to
                 peel.
        Expects: owner: the owner TypeId, or None. name: the method name. arg_types: the
                 argument ResolvedTypes, or None. call: the AST call, or None.
        Returns: with an analyzer record of a method callee, its declaration (the
                 instance's copy, _instance_copy) with params_declared True. With no
                 owner: a FOREIGN BIND's declared params, a LAMBDA param's declared types
                 of matching arity, else the argument types. With an owner: the one
                 declaration's signature, or the argument types for a method the owner
                 does not declare.
        Mutates: nothing.
        Fails:   falls back to the argument types as the params, params_declared False,
                 when no declaration is found.
        Errors:  CompilerInvariantError when the owner declares `name` more than once and
                 the analyzer recorded no resolution: a compiler bug, never a user error.

        `call` is the AST call being lowered, when there is one: the overload the
        analyzer chose for it (`program.call_resolutions`) is the callee, and nothing is
        resolved a second time.
        """
        arg_types = tuple(arg_types or ())
        recorded = self.recorded_call(call)
        if (
            owner is not None
            and recorded is not None
            and recorded.decl is not None
            and recorded.callee_kind == "method"
        ):
            decl = self._instance_copy(owner, name, recorded.decl)
            return MethodId(
                owner=owner,
                name=name,
                params=self._decl_param_types(decl),
                returns=self._decl_return_types(decl),
                params_declared=True,
            )
        if owner is None:
            # No CLASS declaration to resolve against — but a FOREIGN BIND and a
            # LAMBDA-typed param each declare their OWN param types (about an eighth
            # of kernel calls are exactly these two shapes). Neither
            # overloads, so there is no candidate list to resolve against — just
            # the one declared signature, when there is one.
            fd = self._foreign_binds.get(name)
            if fd is not None:
                return MethodId(
                    owner=None,
                    name=name,
                    params=self._decl_param_types(fd),
                    returns=(),
                    params_declared=True,
                )
            lpt = getattr(self, "_lambda_param_types", None)
            declared = lpt.get(name) if lpt is not None else None
            if declared is not None and len(declared) == len(arg_types):
                return MethodId(
                    owner=None, name=name, params=declared, returns=(), params_declared=True
                )
            # Free function / bare `LAMBDA` with no inferred signature / an
            # arity mismatch against a declared lambda signature (should not
            # happen post-analyzer, but a fallback that trusts a mismatched
            # declaration is worse than one that admits it has none) — the arg
            # types ARE the signature.
            return MethodId(owner=None, name=name, params=arg_types, returns=())

        cands = (self._method_overloads.get(owner.name, {}) or {}).get(name) or []
        if not cands:
            # Not a declared method on this class (a kernel `_cxx*` builtin, a String
            # intrinsic, …). Keep the call-site types so identity is still complete.
            return MethodId(owner=owner, name=name, params=arg_types, returns=())

        # No record: a call build_ir writes for itself (a runtime `T[,]`'s `dim(axis)`
        # for an N-D loop's extent). Every call the source writes, and every operator,
        # has the analyzer's record. A method declared once has no overload
        # to choose: it is that declaration.
        if len(cands) == 1:
            decl = cands[0]
            return MethodId(
                owner=owner,
                name=name,
                params=self._decl_param_types(decl),
                returns=self._decl_return_types(decl),
                params_declared=True,
            )
        # Declared more than once, and no record of which: choosing here would be a
        # guess, the one the legacy matcher below made. The analyzer must record it.
        refusal = CompilerInvariantError(
            f"build_ir: a call to {owner.name}.{name}, which is overloaded "
            f"({len(cands)} declarations), has no recorded resolution; the analyzer "
            f"records the overload every call takes (program.call_resolutions)"
        )
        # The call, so the stage guard's E9039 names its line rather than `:0:0`.
        refusal.node = call
        raise refusal

    def _instance_copy(self, owner, name, decl):
        """Does:    finds `decl` as `owner` declares it: a template instance's substituted
                 copy of a generic declaration.
        When:    method_id, for a recorded method callee.
        Expects: owner: the owner TypeId. name: the method name. decl: the declaration the
                 analyzer recorded.
        Returns: `decl` when the owner indexes it itself; else the owner's one overload of
                 `name` that lines up with it (_lines_up); `decl` when none or several do.
        Mutates: nothing.
        Fails:   returns `decl` unchanged when no single copy is found.
        Errors:  never.

        The analyzer records the callee it resolved,
        which for a call on a template instance's receiver (`fs->append(d)`, `fs` a
        `float64[]`) is the GENERIC declaration — `append(T value)`. The instance
        `owner` (`NativeArray[float64]`) carries its own substituted copy,
        `append(float64 value)`, and that copy's parameter types are the ones the
        argument is widened to.

        The copy is the instance's one declaration of `name` whose parameters line up
        with `decl`'s: the same count and modes, each with the same type or one the
        template wrote as a type parameter. Not by origin nid: an instance is
        built from the template as its home module PUBLISHED it, a separate parse of
        the same source, so the two share no node. None found, or two: `decl` itself.
        """
        candidates = (self._method_overloads.get(owner.name, {}) or {}).get(name) or []
        if any(candidate is decl for candidate in candidates):
            return decl
        template = instance_template(owner.name)
        template_decl = self._class_decls.get(template[1]) if template is not None else None
        type_parameters = set(getattr(template_decl, "type_params", None) or ()) | set(
            getattr(decl, "type_params", None) or ()
        )
        copies = [
            candidate
            for candidate in candidates
            if self._lines_up(decl, candidate, type_parameters)
        ]
        return copies[0] if len(copies) == 1 else decl

    @staticmethod
    def _lines_up(generic, instance, type_parameters: set) -> bool:
        """Does:    tests whether `instance`'s parameters are `generic`'s with
                 `type_parameters` bound.
        When:    _instance_copy, for each of the owner's overloads.
        Expects: generic: the recorded (generic) declaration. instance: a candidate
                 declaration. type_parameters: the template's and the method's type
                 parameter names.
        Returns: True when the counts match and each pair has the same REFERENCE / MUTABLE
                 REFERENCE modes and either the same type name, a generic type that is a
                 type parameter, or an instance of the generic's template type; False
                 otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        generic_params = list(getattr(generic, "params", None) or [])
        instance_params = list(getattr(instance, "params", None) or [])
        if len(generic_params) != len(instance_params):
            return False
        for g, i in zip(generic_params, instance_params):
            if bool(getattr(g, "is_reference", False)) != bool(
                getattr(i, "is_reference", False)
            ) or bool(getattr(g, "is_mutable_reference", False)) != bool(
                getattr(i, "is_mutable_reference", False)
            ):
                return False
            g_name = getattr(getattr(g, "type", None), "name", None)
            i_name = getattr(getattr(i, "type", None), "name", None)
            if g_name == i_name or g_name in type_parameters:
                continue
            # A parameter typed by a template (`REFERENCE NativeArray[T] other`) is
            # typed by an instance of it in the copy (`ENVZN:NativeArray[binary]`).
            bound = instance_template(i_name or "")
            if bound is None or bound[1] != (g_name or "").rpartition(":")[2]:
                return False
        return True

    def _decl_param_types(self, decl) -> tuple:
        """Does:    folds the declared param types of `decl` to ResolvedTypes.
        When:    method_id, building a declared MethodId; debug_dump's _dd_declared_call.
        Expects: decl: a method, INIT or FOREIGN BIND declaration.
        Returns: a tuple, one ResolvedType per parameter (void for an untyped one); empty
                 for no parameters.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
        out = []
        for p in getattr(decl, "params", None) or []:
            pt = getattr(p, "type", None)
            out.append(self.resolve_typeref(pt) if pt is not None else self._lit("void"))
        return tuple(out)

    def _decl_return_types(self, decl) -> tuple:
        """Does:    folds the declared return type(s) of `decl` to ResolvedTypes: the primary
                 return plus any `extra_returns` (multi-/pipe-return slots).
        When:    method_id, building a declared MethodId; debug_dump's _dd_declared_call.
        Expects: decl: a method or INIT declaration.
        Returns: a tuple of ResolvedTypes; empty when there is no return type and no
                 typed extra return.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from resolve_typeref propagates.

        So a signature that differs ONLY in its returns is still a distinct identity
        (the return types are what make a .headers-vs-.evir drift fail AT THE SEAM).
        """
        out = []
        rt = getattr(decl, "return_type", None)
        if rt is not None:
            out.append(self.resolve_typeref(rt))
        for ex in getattr(decl, "extra_returns", None) or []:
            et = getattr(ex, "type", None)
            if et is not None:
                out.append(self.resolve_typeref(et))
        return tuple(out)
