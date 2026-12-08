# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/type_inference.py — TypeInferenceMixin — receiver/return/element type inference for lowering.
# NOTE (latent smell, flagged 2026-06-18 refactor): build_ir re-derives some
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

# DEAD-CANDIDATE 2026-11-18 Phase 9 of 11, step 1: the legacy overload matcher's imports (see method_id).
# from compiler.common.overload_resolution import resolve_overload as _resolve_overload
# from compiler.common.overload_resolution import resolve_overload_strict as _resolve_overload_strict
# from compiler.common.overload_resolution import Resolution as _Resolution
from compiler.common.ast_nodes import TypeRef as _AstTypeRef
from compiler.common.instance_names import instance_template
from compiler.common.supertype_edges import class_interface_refs, parent_refs


# DEAD-CANDIDATE 2026-11-02 Phase 8 of 11, steps 11–16: the overload matcher takes
# resolved types on both sides, so build_ir hands it the resolved types it holds
# instead of converting them back to TypeRefs; remove after a clean full run.
# def _ovl_typeref(t):
#     """A ResolvedType → AST-TypeRef shim for `analyzer_support.resolve_overload`,
#     which matches an overload by comparing param/arg `.name`. `head` peels every
#     wrapper (array / reference / optional) to the nominal head, so a `char8[]` arg
#     yields `char8` — exactly the `.name` its declared `char8[] data` param carries.
#     None ⇒ a wildcard slot (the resolver's `?`/None rule)."""
#     if t is None:
#         return None
#     h = getattr(t, "head", None)
#     d = getattr(h, "decl", None) if h is not None else None
#     return _AstTypeRef(d.name) if d is not None else None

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
    """Declared `int64` params of a fixed-signature substrate method, or None."""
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
    _CXX_BOOL_METHODS,
    _CXX_RECEIVER_TYPES,
    _CXX_VOID_METHODS,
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
    """Element type-arg of an EXTENDS/IMPLEMENTS edge ref naming an iterator
    interface, read from the ref's `params`: `ObjectIterator[Row]` → `Row`. None
    otherwise, or for an instance edge (whose argument the ref's `origin` keeps)."""
    if getattr(reference, "origin", None) is not None or reference.name not in _ITER_ELEMENT_IFACES:
        return None
    params = list(getattr(reference, "params", None) or [])
    return params[0] if params else None


class TypeInferenceMixin(_MixinBase):
    def _element_type(self, iter_t):
        """Best-effort element type of an iterable's ResolvedType — the wrapped
        element of an array/fixed/sbo, or the first type-arg of a collection
        WRAPPER class (`Array[T]`). Peels a REFERENCE wrapper first (FOR/IN over a
        REFERENCE-returned collection, `FOR x IN bag->ref()`, Bug #147). A class
        exposing `iterator()` resolves through its iterator's element type
        (Bug #331)."""
        if iter_t is None:
            return None
        if iter_t.kind is TypeKind.REFERENCE:
            iter_t = iter_t.inner
        if iter_t is None:
            return None
        if iter_t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            return iter_t.inner
        # INTERFACE too (gh #447): a `Dictionary[K, V, H]` local is typed by the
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
        # declaration keeps them as `template_args`: the same first-arg rule (#76).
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
        """Element type a class yields under FOR-IN, from its `iterator()`
        return: the iterator interface's `OF T`, read directly or one hop
        through the concrete iterator class it names (Bug #331)."""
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
        """A str element name or AST TypeRef → ResolvedType via the universe."""
        if x is None:
            return None
        irt = _AstTypeRef(x) if isinstance(x, str) else x
        return resolve_typeref(
            irt, self.u, type_params=self._type_params, const_owner=self._const_owner
        )

    def _callee_returns_reference(self, owner, name) -> bool:
        """Whether the resolved callee method RETURNS REFERENCE T (its result is a
        raw `const T*`/`T*`). The reliable signal bin uses for the value-context
        deref — the analyzer types some ref-returns as the referent, so the node
        flag (not the result type) is authoritative."""
        if owner is None:
            return False
        m = (self._class_methods.get(owner.name, {}) or {}).get(name)
        return bool(m and getattr(m, "returns_is_reference", False))

    def _field_type_in_chain(self, cls_name, field):
        """The declared type of `field` on `cls_name` or any ancestor — walks the
        EXTENDS chain (build_ir's `_class_fields` indexes own fields only)."""
        # A value-class-backed primitive (number -> Number) exposes the backing
        # class's fields; resolve through it. (build_ir's own fallback path — the
        # analyzer's expr_typing does the same for class-method bodies, but a
        # CONVERSIONS-operator body's member access is resolved here.)
        if cls_name and primitives.is_value_class_backed(cls_name):
            cls_name = primitives.lower(cls_name) or cls_name
        # A FOREIGN_TYPE BIND struct member (`pfd.revents`, int16): its declared
        # type, so a WRITE through it states the destination's width on
        # `IrAssign.target_type` as a class member's does (translate request
        # foreign_type_target_type). The read path already used this table.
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

    def _array_method_return_type(self, recv, name):
        """Return type of a method on a builtin array storage receiver (`T[]`,
        fixed `T[N]`, or SSO `T[N+]`) — build_ir's own fallback for the kernel's
        storage-backing calls (DynamicByteBuffer's `.data->appendRange(...)`,
        `.data->clear()`, …), which carry no class MethodDecl. Mirrors the
        analyzer's _array_method_return + the §10.1 value-array surface."""
        if recv is None or recv.type is None:
            return None
        t = recv.type
        if t.kind not in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            return None
        if name in (
            "clear",
            "append",
            "appendCopy",
            "appendRange",
            "prepend",
            "prependCopy",
            "insert",
            "insertAt",
            "insertCopy",
            "reserve",
            "copyTo",
            "convertFrom",
            "swap",
        ):
            return self._lit("void")
        if name in ("length", "capacity", "size"):
            return self._lit(
                "int64"
            )  # a count is int64 (#4; build_ir said int32 until Phase 4, 2026-09-08)
        if name in ("isEmpty", "contains"):
            return self._lit("boolean")
        if name in (
            "remove",
            "removeAt",
            "popLast",
            "popFirst",
            "peekLast",
            "peekFirst",
            "first",
            "last",
        ):
            return t.inner  # element type
        if name == "clone":
            return t
        return None

    def _cxx_method_return_type(self, recv, name):
        """Return type of a method on a `_cxx*` reserved-type receiver
        (`_cxxmutex`/`_cxxcondvar` — hand-written kernel structs (`_cxxrawthread` retired 2026-11-06),
        no Envzn MethodDecl). The surface is fixed by EV_concurrency.hpp:
        lock/unlock/spawn/join/detach/notify*/wait/store → void; tryLock/
        isJoinable/compareExchange/waitFor → boolean. Closes RawThread's
        `.native->spawn(...)` etc."""
        if recv is None or recv.type is None:
            return None
        head = recv.type.head
        tn = head.decl.name if (head is not None and head.decl is not None) else None
        if tn not in _CXX_RECEIVER_TYPES:
            return None
        if name in _CXX_VOID_METHODS:
            return self._lit("void")
        if name in _CXX_BOOL_METHODS:
            return self._lit("boolean")
        return None

    def _method_return_type(self, owner, name) -> "ResolvedType | None":
        """The resolved declared return type of the callee — build_ir's own
        overload-resolution fallback when the analyzer left the call untyped
        (the step-50 'crystallize' direction). Looked up via _class_methods
        (program + deps). Generic-method type-param substitution is not yet
        applied — those stay untyped/DIFF."""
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
            # — NOT declared on the interface; the first-gen emits them blindly
            # under `if constexpr`). All boolean. Scoped to the narrowed type-param
            # so it can't mis-type an unrelated user method of the same name.
            if name in _COMPARISON_CONTRACT_METHODS:
                return self._lit("boolean")
        m = (self._class_methods.get(owner.name, {}) or {}).get(name)
        # WALK THE EXTENDS CHAIN when the method is not declared on the owner
        # itself (2026-09-16) — `_field_type_in_chain` a few lines above already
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
        # the result into the owning handle. emit/emitter.py:7284.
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
        """Return type of the `__op_plus__`/`__op_minus__` overload whose single
        param type matches the right operand — operators overload BY ARG TYPE
        (`DateTime - DateTime → TimeDuration` vs `DateTime - TimeDuration →
        DateTime`). Falls back to the first overload if none matches by name."""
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

    def _index_element_type(self, recv_t):
        """Element type of an indexed receiver — build_ir's own fallback when the
        analyzer left the IndexExpr untyped (e.g. inside an unwalked WhenImplements
        body). `T[]`/fixed/sbo → element; String → char; a wrapper class declaring
        `operator [] RETURNS T` → its element. Mirrors expr_typing._resolve_index_type."""
        if recv_t is None:
            return None
        if recv_t.kind in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        ):
            return recv_t.inner
        head = recv_t.head
        if (
            head is not None
            and head.kind is TypeKind.PRIMITIVE
            and head.decl is not None
            and head.decl.name == "String"
        ):
            return self._lit("char")
        # Wrapper class (Array[T], Dictionary[K,V], …) with operator[].
        decl = head.decl if head is not None else None
        if decl is not None:
            m = (self._class_methods.get(decl.name, {}) or {}).get("__op_index__")
            rt = getattr(m, "return_type", None) if m is not None else None
            if rt is not None:
                return resolve_typeref(
                    rt, self.u, type_params=self._type_params, const_owner=self._const_owner
                )
        return None

    # ── binding / container classification helpers ───────────────────────────
    def _resolve_varref(self, name):
        """(Binding, owner, type) for a bare name. Type comes from scope (where
        the analyzer got it too, via scope.lookup) — robust for synthetic refs
        not in expr_types. SINGLETON refs type as the class instantiation;
        CONSTANT/ENUM_CASE refinement is later work (binding LOCAL, type via the
        caller's expr_types fallback)."""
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
        """If `obj` is a reference to a singleton/namespace class, return its
        TypeId (the call is static, recv None); else None. Handles a MODULE-
        QUALIFIED receiver `Json::Codec` (a single VarRef whose name carries the
        `::`): the registry is keyed by BARE name (type_resolution dedups
        bare+ns:: by bare name), so probe with the bare tail but RETURN the
        qualified TypeId so emit stays `Json::Codec::method` (Bug #249)."""
        if type(obj).__name__ != "VarRef":
            return None
        bare = self.u.type_id(obj.qualified_name.rsplit("::", 1)[-1])
        if self.u.is_singleton(bare) or self.u.is_namespace(bare):
            return self.u.type_id(obj.qualified_name)
        return None

    # ── shared resolution helpers (relocated + upgraded) ─────────────────────
    def resolve_typeref(self, tref) -> ResolvedType:
        """TypeRef → ResolvedType, ONCE (delegates to the module-level keystone
        fold, threading the enclosing class's type-params so a body reference to a
        bound `T` classifies TYPE_PARAM). The single most important relocation
        (IR_DESIGN §3)."""
        return resolve_typeref(
            tref, self.u, type_params=self._type_params, const_owner=self._const_owner
        )

    def resolve_overload(self, recv_type, name, arg_types) -> MethodId:
        """Shared with the analyzer (analyzer_support.resolve_overload). Called
        ONCE here; the emitter never calls it again.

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
        """The declared MethodId of a fixed-signature native-array substrate
        call (`arr->remove(i)`, `arr->swap(i, j)`, N-D `grid->swap(...)`), or
        None for anything else."""
        sub = _substrate_params(recv_type, name)
        if sub is None or len(sub) != len(tuple(arg_types or ())):
            return None
        return MethodId(owner=owner, name=name, params=sub, returns=(), params_declared=True)

    def method_id(self, owner, name, arg_types, call=None) -> MethodId:
        """`resolve_overload`'s core, taking the owner TypeId directly — for the
        synthetic calls build_ir fabricates (`isClose`, `closeTo`, operator methods),
        where the owner class is already known and there is no receiver to peel.

        `call` is the AST call being lowered, when there is one: the overload the
        analyzer chose for it (`program.call_resolutions`, Phase 8 of 11, step 17)
        is the callee, and nothing is resolved a second time (step 18)."""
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
            # LAMBDA-typed param each declare their OWN param types (2026-09-09
            # census: 12.4% of kernel calls are exactly these two shapes, and
            # `resolve_overload`'s docstring already says "the arg types stand
            # in" only because nothing here consulted the declaration). Neither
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
        # has the analyzer's record (Phase 9 of 11, step 1: 33 census targets, 0 calls
        # reach this point but those 42 `dim`s). A method declared once has no overload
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
        raise CompilerInvariantError(
            f"build_ir: a call to {owner.name}.{name}, which is overloaded "
            f"({len(cands)} declarations), has no recorded resolution; the analyzer "
            f"records the overload every call takes (program.call_resolutions)"
        )

        # DEAD-CANDIDATE 2026-11-18 Phase 9 of 11, step 1: the legacy overload matcher.
        # With the operator plan (1A) every call that reaches here is unrecorded only
        # because build_ir wrote it, and the one such call in the corpus is declared
        # once. Measured over all 33 fallback-census targets: 0 overloaded calls
        # reach it. Delete after the full suite is green.
        # # No record (a call the analyzer could not settle — an interface-instance
        # # receiver, a namespace static call — or one build_ir wrote): resolved here,
        # # as before. Live: Phase 8 left it, with the analyzer's call-site coverage
        # # as the follow-up that retires it (Brian, 2026-11-02).
        # # The matcher reads each argument's nominal head (wrappers peeled, as a
        # # `char8[]` argument meets its `char8[] data` parameter by `char8`).
        # ovl_args = [t.head if t is not None else None for t in arg_types]
        # decl = _resolve_overload(cands, ovl_args, self.resolve_typeref)
        # if decl is None:
        #     return MethodId(owner=owner, name=name, params=arg_types, returns=())
        # # `params_declared` must mean "this signature came from a real match",
        # # never "the legacy resolver produced SOME decl" — `_resolve_overload`
        # # falls back to `candidates[0]` (Bug #85) when no candidate's params
        # # actually fit, so on its own a non-None `decl` proves nothing. The
        # # STRICT resolver is consulted in parallel, over the same argument
        # # list, purely to classify that same `decl`: RESOLVED means a real
        # # match was found (unambiguously, or trivially for a single overload);
        # # NO_MATCH/AMBIGUOUS/WRONG_ARITY/UNDECIDABLE all mean the legacy pick
        # # is a guess. `decl` itself is always the legacy pick, unchanged, so
        # # `MethodId.params`, the emitter, and every other reader keep seeing
        # # exactly what they see today — only the trust flag moves. (2026-09-09,
        # # bisected from smokes/overloadInitSmoke: `take(1)` against
        # # `take(boolean)`/`take(number)` guessed the boolean overload and was
        # # stamped params_declared=True, letting coerce_pass retarget the call.)
        # # The call's own argument expressions, when there is a call: a literal is
        # # ranked by adoption, never by its default width, as the analyzer ranks it.
        # _strict, _res = _resolve_overload_strict(
        #     cands, ovl_args, list(getattr(call, "args", None) or []) if call is not None else None,
        #     resolve=self.resolve_typeref)
        # # When the strict resolver DECIDES, its declaration is the callee — never the
        # # legacy pick beside it. The two used to coincide whenever the strict one
        # # resolved; once it ranked a typed primitive's widenings (2026-11-13) it can
        # # resolve where the legacy matcher guessed `candidates[0]`, and stamping the
        # # guess as declared would trust the wrong overload.
        # if _res is _Resolution.RESOLVED and _strict is not None:
        #     decl = _strict
        # return MethodId(owner=owner, name=name,
        #                 params=self._decl_param_types(decl),
        #                 returns=self._decl_return_types(decl),
        #                 params_declared=(_res is _Resolution.RESOLVED))

    def _instance_copy(self, owner, name, decl):
        """`decl` as `owner` declares it. The analyzer records the callee it resolved,
        which for a call on a template instance's receiver (`fs->append(d)`, `fs` a
        `float64[]`) is the GENERIC declaration — `append(T value)`. The instance
        `owner` (`NativeArray[float64]`) carries its own substituted copy,
        `append(float64 value)`, and that copy's parameter types are the ones the
        argument is widened to.

        The copy is the instance's one declaration of `name` whose parameters line up
        with `decl`'s: the same count and modes, each with the same type or one the
        template wrote as a type parameter. Not by origin nid: an instance is built
        from the template as its home module PUBLISHED it, a separate parse of the
        same source, so the two share no node. None found, or two: `decl` itself."""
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
        """Whether `instance`'s parameters are `generic`'s with `type_parameters` bound."""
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
        """The declared param types of `decl`, folded to ResolvedType."""
        out = []
        for p in getattr(decl, "params", None) or []:
            pt = getattr(p, "type", None)
            out.append(self.resolve_typeref(pt) if pt is not None else self._lit("void"))
        return tuple(out)

    def _decl_return_types(self, decl) -> tuple:
        """The declared return type(s) of `decl` — the primary return plus any
        `extra_returns` (multi-/pipe-return slots), so a signature that differs ONLY
        in its returns is still a distinct identity (Brian, 2026-07-13: the return
        types are what make a .headers-vs-.evir drift fail AT THE SEAM)."""
        out = []
        rt = getattr(decl, "return_type", None)
        if rt is not None:
            out.append(self.resolve_typeref(rt))
        for ex in getattr(decl, "extra_returns", None) or []:
            et = getattr(ex, "type", None)
            if et is not None:
                out.append(self.resolve_typeref(et))
        return tuple(out)
