# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/type_lowering.py — ResolvedType → C++ type string.
# STEP 49a: landed. INERT until the IrEmitter (step 49b+) calls it and the evir
# backend (step 50) ships. Design: evir-step2-design/DESIGN.md §6.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# This is the ONE piece of the emitter that is PRESERVED as logic, not deleted
# (IR_DESIGN §5): bin/compiler/emit/type_lowering.py:296 `lower_storage` is
# ~all genuine `type → C++ string` work. The retarget is mechanical: its INPUT
# changes from `TypeRef` (flag-soup) to `ResolvedType` (structural wrapper tree),
# but the 20+ shape branches survive and the OUTPUT is byte-identical.
#
# Because ResolvedType already folded the flags into structure, the branch
# discrimination here is a clean `match` on `t.kind` (today it is an ordered
# sequence of `if t.is_sso … elif t.fixed_dims … elif t.namespace …` flag tests,
# type_lowering.py:345-505). Each arm below cites the bin/ line it reproduces and
# the EXACT C++ string it must emit (verified against the recon).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import primitives
from compiler.common.resolved_type import (
    ResolvedType,
    TypeKind,
    RefShape,
    Adjective,
    Dim,
    TypeId,
    ValueShape,
)

# DESIGN_QUEUE #48 #3: the param SHAPE is decided ONCE, upstream. This module
# renders that decision into C++; it no longer re-derives it. Emit -> build_ir
# is established (kernel_emit.py:45, driver/stage_guard.py).
from compiler.evir.value_shape import param_value_shape
from compiler.common.type_universe import TypeUniverse


_UNSAFE_PRIM_CPP = {
    "HANDLE": "void*",  # keep in sync with common/primitives.UNSAFE_PRIMITIVE_TYPES
    "MUTEX": "ENVZN::_UnsafeHandle<pthread_mutex_t>",
    "CONDVAR": "ENVZN::_UnsafeHandle<pthread_cond_t>",
}
_CXX_RESERVED_CPP = {
    "_cxxmutex": "ENVZN::_cxx_mutex",
    "_cxxcondvar": "ENVZN::_cxx_condvar",
    # DEAD-CANDIDATE 2026-11-06 — `_cxxrawthread` retired (RawThread holds an UNSAFE.HANDLE to a
    # C thread box; native-array-primitive-design §12.3, as built). Remove after a clean full run.
    # "_cxxrawthread": "ENVZN::_cxx_rawthread",
}


def native_array_instance(t: ResolvedType) -> str:
    """`T[]` / `T[N+]` IS `NativeArray[T]` (native-array-primitive-design §19.2):
    the C++ type is that instance's §9.1 identifier, in its home, the kernel."""
    return native_array_instance_of(t.inner)


def native_array_instance_of(elem: ResolvedType) -> str:
    """The `NativeArray[elem]` instance's C++ identifier."""
    from compiler.cxx_emit.names import instance_identifier

    return "ENVZN::" + instance_identifier(native_array_symbol(elem))


def native_nd_instance(t: ResolvedType) -> str:
    """A runtime-extent `T[,]` IS `NativeNdArray[T]` (§19.2), whatever its rank."""
    from compiler.cxx_emit.names import instance_identifier

    return "ENVZN::" + instance_identifier(native_array_symbol(t.inner, "NativeNdArray"))


def fixed_nd_cells(t: ResolvedType, u: "TypeUniverse") -> str:
    """A fixed `T[M,N]` is C's own array of its cells, inline — the one shape it shares
    with `T[N]` (§6): `Tc name[M*N…]`, flat and column-major, blittable and
    STRUCT-nestable when the element is. Its extents and strides are compile-time
    constants (`fixed_nd_extents`). `std::type_identity_t<Tc[n]> name` declares exactly
    `Tc name[n]`, as for `T[N]`."""
    return f"std::type_identity_t<{_array_elem(t.inner, u)}[{fixed_nd_count(t)}]>"


def fixed_nd_extents(t: ResolvedType) -> list[str]:
    """The extents of a fixed `T[M,N]`, one per axis, as C++ constant expressions:
    the literal, or the CONSTANT that names it (as `_dim_cpp` spells a `T[N]`'s)."""
    return [str(d.value) if d.value is not None else str(d.const_name) for d in t.dims]


def _const_product(terms: list[str]) -> str:
    """The product of constant expressions, folded to one integer when every term is
    a literal (the common case), else spelled as a C++ constant product."""
    if all(x.isdigit() for x in terms):
        n = 1
        for x in terms:
            n *= int(x)
        return str(n)
    return "(" + " * ".join(terms) + ")"


def fixed_nd_count(t: ResolvedType) -> str:
    """The cells of a fixed `T[M,N]`: its extents multiplied out."""
    return _const_product(fixed_nd_extents(t))


def fixed_nd_strides(t: ResolvedType) -> list[str]:
    """The column-major strides of a fixed `T[M,N]`: axis 0 contiguous, each stride
    the product of the extents below it."""
    ext = fixed_nd_extents(t)
    return [_const_product(ext[:k]) if k else "1" for k in range(len(ext))]


def native_array_symbol(elem: ResolvedType, template: str = "NativeArray") -> str:
    """`ENVZN:NativeArray[<elem>]`, the §9 symbol. An element that is itself an
    instance may already carry its C++ identifier as its name (the emitter's
    renamed view): it is read back to its symbol, never encoded twice."""
    from compiler.common.method_symbol import type_symbol
    from compiler.cxx_emit.names import symbol_of_identifier
    from compiler.common import primitives

    name = getattr(getattr(elem, "decl", None), "name", "") or ""
    inner = symbol_of_identifier(name) if name.startswith("_EV_I") else type_symbol(elem)
    if (
        getattr(elem, "kind", None) is TypeKind.PRIMITIVE
        and name in primitives.UNSAFE_PRIMITIVE_TYPES
        and Adjective.UNSAFE in (getattr(elem, "adjectives", None) or ())
    ):
        # `UNSAFE.HANDLE` is named whole, as the analyzer names the instance
        # (templates/names._arg): `NativeArray[UNSAFE.HANDLE]`.
        inner = f"UNSAFE.{name}"
    return f"ENVZN:{template}[{inner}]"


def _array_elem(inner: ResolvedType, u: TypeUniverse) -> str:
    """The C++ element type for an `EvArray<…>`. bin special-cases a `String`
    element to `_ev_unique<String>` (the four-form storage-uniformity convention,
    type_lowering.py:456); every other element mirrors its scalar storage. NOTE:
    that wrap is a DOUBLE indirection (unique_ptr<String>→String→ValueArray) since
    scalar String is already a by-value handle — flagged in
    evir-above-floor-candidates.md; mimicked here so the floor byte-matches bin."""
    if inner.decl is not None and not inner.is_wrapper and inner.decl.name == "String":
        return "_ev_unique<String>"
    return lower_storage(inner, u)


# The IMMUTABLE text pair: an owning HANDLE in STORAGE (`_ev_unique<T>` — a field,
# an array element, a by-value return), and a `const T*` BORROW as a parameter.
# The name says "handle ABI" for the storage half; the param half is the borrow.
#
# The param half flipped on 2026-08-10 (#292 completed by `a024d98e`): a non-owning
# String/ByteBuffer param is `const T*` at both sites below (line 345 for INIT,
# line 606 for a method), not the `const _ev_unique<T>&` this comment used to
# claim. Const is what makes the pair different from an ordinary class borrow
# (`T*`): the text types are immutable by convention and expose no MODIFY method,
# so the borrow can be read-only — which is what lets a read-only `=@` REFERENCE
# local bind to one. An owning param still means ownership TRANSFER and keeps the by-value
# handle; that exclusion is load-bearing, and dropping it silenced E3038 on
# `String` (gh #207).
#
# The consequence the old comment owned is now GONE: an `Array[String]` element
# reaches a `String` param with no clone, via the proxy bridge in
# `emitter/call_args.py:436` (`static_cast<const _ev_unique<T>&>(elem).get()`).
#
# The analyzer holds the same fact under a different name and a WIDER membership —
# `primitives.BORROW_PARAM_CLASS_NAMES` adds the DYNAMIC pair, which reaches its
# borrow form down another branch of this table. Read that set's comment before
# changing either: they went out of step for a month, and that WAS gh #207.
_HANDLE_ABI_CLASSES = frozenset({"String", "ByteBuffer"})


def is_handle_abi_class(t: ResolvedType) -> bool:
    return bool(t.decl is not None and not t.is_wrapper and t.decl.name in _HANDLE_ABI_CLASSES)


def lower_storage(t: ResolvedType, u: TypeUniverse) -> str:
    """ResolvedType → C++ storage type. Mirrors `lower_storage`
    (type_lowering.py:296). Recursive on the structural wrapper tree."""
    k = t.kind

    # ── structural wrappers ──────────────────────────────────────────────────
    if k == TypeKind.SSO_ARRAY:
        # `T[N+]` — GROWABLE with a STARTING SIZE of N (Brian, 2026-08-23). The
        # `+` is what says growable; `T[N]` without it is the fixed form below.
        #
        # It lowers to String's storage EXACTLY — a plain `EvArray<elem>`, no
        # second template argument and no inline region — and N is applied as a
        # starting size by the capacity constructor at the declaration site
        # (`_field_line`, `_s_IrLet`), which already carries `reserveExact`
        # semantics: capacity N+1, trigger at the whole capacity, so writes to
        # 0..N never reallocate.
        #
        # It USED to lower to `EvArray<elem, N>` — N INLINE slots inside the
        # owner. That is what `T[N]` still means and what `T[N+]` no longer does.
        return native_array_instance(t)
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
        # return f"ENVZN::EvArray<{_array_elem(t.inner, u)}>"
    if k == TypeKind.FIXED_ARRAY:
        # `T[N]` is C's own array of N cells, inline (§6):
        # `std::type_identity_t<Tc[N]> name` declares exactly `Tc name[N]`, so the
        # one `type name` spelling every declaration site uses still holds.
        return f"std::type_identity_t<{_array_elem(t.inner, u)}[{_dim_cpp(t.dims[0], u)}]>"
    # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
    # if k == TypeKind.FIXED_ARRAY:
    #     # `T[N]` — inline, fixed-capacity value array → EvArray<elem, N, _FIXED>.
    #     return (f"ENVZN::EvArray<{_array_elem(t.inner, u)}, "
    #             f"{_dim_cpp(t.dims[0], u)}, ENVZN::EvArrayMode::_FIXED>")
    if k == TypeKind.ARRAY:
        return native_array_instance(t)
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
        # return f"ENVZN::EvArray<{_array_elem(t.inner, u)}>"
    if k == TypeKind.NDARRAY:
        return native_nd_instance(t)
    if k == TypeKind.FIXED_NDARRAY:
        return fixed_nd_cells(t, u)
    # DEAD-CANDIDATE 2026-11-04 — flip 2 (native-array-primitive-design §19.3): the
    # N-D templates `_NdArray` / `_NdObjectArray` behind `EvNdArray`. Remove after a
    # clean full run:
    # if k == TypeKind.NDARRAY:
    #     # #31 runtime-shape dense N-D array → ENVZN::EvNdArray<elem, RANK,
    #     # _GROWABLE> (heap, holds a pointer). Rank is the axis count.
    #     #
    #     # Two dispatches ride this ONE selector, exactly as the 1-D `EvArray`
    #     # above: the COLUMN (blittable `_NdArray` vs owning `_NdObjectArray`) is
    #     # chosen by clang from `ev_is_blittable_v<elem>`, and the ROW (dynamic vs
    #     # fixed) by the Dims pack — EMPTY here, so this is the dynamic form.
    #     return (f"ENVZN::EvNdArray<{_array_elem(t.inner, u)}, {len(t.dims)}, "
    #             f"ENVZN::EvArrayMode::_GROWABLE>")
    # if k == TypeKind.FIXED_NDARRAY:
    #     # #31 compile-time fixed-shape dense N-D array → ENVZN::EvNdArray<elem,
    #     # RANK, _FIXED, d0, d1, …>. The COMPLETE literal-extent pack drives INLINE
    #     # storage (no heap, no pointer). Same selector as the dynamic form above —
    #     # there is no separate `*Fixed` TYPE; fixed-vs-dynamic is the flag + pack.
    #     # NOTE the inline storage is blittable / STRUCT-nestable (I.J.i(s)) only
    #     # when the ELEMENT is blittable; an object element owns its cells.
    #     extents = ", ".join(str(d.value) for d in t.dims)
    #     return (f"ENVZN::EvNdArray<{_array_elem(t.inner, u)}, {len(t.dims)}, "
    #             f"ENVZN::EvArrayMode::_FIXED, {extents}>")
    if k == TypeKind.OPTIONAL:
        return _lower_optional(t.inner, u)  # type_lowering.py:478
    if k == TypeKind.REFERENCE:
        return lower_reference(t, u)  # type_lowering.py:560

    # ── nominal heads ────────────────────────────────────────────────────────
    if k == TypeKind.PRIMITIVE:
        name = t.nominal.name
        if Adjective.UNSAFE in t.adjectives and name in _UNSAFE_PRIM_CPP:
            return _UNSAFE_PRIM_CPP[name]  # type_lowering.py:345
        cpp = primitives.lower(name)  # THE source of truth
        if cpp is None:
            # `lower()` is Optional where the old dict subscript was not: it
            # returns None for a name that is not an ACTIVE primitive. A
            # PRIMITIVE head that is not one is an upstream bug, never something
            # to lower, so fail loudly exactly as `_PRIM_CPP[name]` did rather
            # than let a None reach the emitted C++. driver/stage_guard.py turns this
            # into the located E9039 instead of a raw traceback.
            raise KeyError(f"no C++ lowering for primitive {name!r}")
        return cpp
    if k == TypeKind.VOID:
        return "void"  # type_lowering.py:432
    if k == TypeKind.STATUS:
        return "_EvStatus"  # type_lowering.py:491
    if k == TypeKind.STRUCT:
        return _qualified(t.nominal)  # bare value; type_lowering.py:505
    if k == TypeKind.ENUM:
        return _qualified(t.nominal)  # integer backing; :505
    if k == TypeKind.GROUP:
        return _group_cpp(t.nominal.name)  # EvGroup_<Name> / EvNumeric; :497/:170
    if k == TypeKind.VALUE_CLASS:
        # Bare value (no handle), WITH template args if the value class is generic.
        # Non-generic value classes (DynamicString/DynamicByteBuffer) render as the
        # plain qualified name unchanged; a generic VALUE CLASS (e.g.
        # CollisionNode[K,V]) must carry `<args>` so it is valid as a nested
        # template arg like `EvArray<CollisionNode<int32_t,int64_t>>`.
        return lower_class_name(t, u)
    if k in (TypeKind.CLASS, TypeKind.INTERFACE):
        return _owning_handle(t, u)  # _ev_unique<T> / _ev_shared<T>; :501
    if k == TypeKind.TYPE_PARAM:
        return t.nominal.name  # bare `T` inside a template body
    if k == TypeKind.FOREIGN_OPAQUE:
        return "void*"  # opaque newtype
    if k == TypeKind.FOREIGN_CONCRETE:
        # bind-spec §4.1 option 2: the bound C text is used VERBATIM — it carries
        # its own `*` for a pointer handle (`struct addrinfo *`) and none for a
        # value handle (`struct stat`). The emitter no longer auto-appends `*`.
        info = u.foreign_types[t.nominal]
        assert info.cpp_pointee is not None, (
            f"FOREIGN_TYPE {t.nominal.name} bound without a C++ pointee"
        )
        return info.cpp_pointee
    if k == TypeKind.CXX_RESERVED:
        return _cxx_reserved_cpp(t, u)
    if k == TypeKind.PIPE_XOR or k == TypeKind.MULTI:
        slots = ", ".join(lower_storage(s, u) for s in t.args)
        return f"_EvTuple<{slots}>"  # multi/pipe return tuple
    raise AssertionError(f"unhandled ResolvedType kind {k}")


def lower_reference(t: ResolvedType, u: TypeUniverse) -> str:
    """REFERENCE lowering (type_lowering.py:560). Under language 2.0 references
    are raw pointers to the bare class instance (NOT _ev_unique<T>*)."""
    referent = t.inner
    if t.ref_shape == RefShape.SHARED:
        # A SHARED MUTABLE REFERENCE is a strong co-owning handle
        # (shared-arc-design.md R3). Thread the referent's type-args (Bug #135):
        # `SHARED MUTABLE REFERENCE Channel[T]` → `_ev_shared<Channel<T>>`, not
        # bare `_ev_shared<Channel>` (clang: "use of class template 'Channel'
        # requires template arguments").
        return f"_ev_shared<{lower_class_name(referent.head, u)}>"
    if t.ref_shape == RefShape.WEAK:  # 1.x legacy
        return f"_ev_weak<{_qualified(referent.head.nominal)}>"
    const_kw = "const " if t.ref_shape == RefShape.IMMUT else ""
    # An ARRAY / storage referent (`REFERENCE T[]`) is a pointer to the WHOLE
    # container — `const EvArray<…>*` — NOT the element pointer. Guard this BEFORE
    # consulting `referent.head` (which peels an array to its element type-param
    # and would wrongly route `REFERENCE T[]` to `_ev_underlying_t<T>*`). Mirrors
    # bin's is_array_or_brace guard (emit/type_lowering.py:lower_reference).
    # The N-D kinds too (2026-09-23): without them `MUTABLE REFERENCE String[,] r
    # =@ s` fell through to `referent.head` and declared `String* r` — the element
    # pointer — so any use of `r` as the array was a clang error. The same
    # omission `ndRefParamSmoke` records for the parameter path.
    if referent.kind in (
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    ):
        return f"{const_kw}{lower_storage(referent, u)}*"
    head = referent.head
    if head.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS, TypeKind.STRUCT):
        # bin: type_lowering.py:639 → "{const}{ClassName}*" (bare class, not handle).
        # lower_class_name threads the template args (Bug #135) so a parametric
        # referent keeps them — `REFERENCE Array[int32]` → `const Array<int32_t>*`,
        # not `const Array*` (clang rejects the bare template name). Reduces to the
        # bare name for a non-parametric class.
        return f"{const_kw}{lower_class_name(head, u)}*"
    if head.kind == TypeKind.TYPE_PARAM:
        # bin: type_lowering.py:656  → peel the _ev_unique<> wrap at instantiation
        return f"{const_kw}_ev_underlying_t<{head.nominal.name}>*"
    # primitive / array referent: lower the inner then add `*`
    return f"{const_kw}{lower_storage(referent, u)}*"


# ── parameter DECLARATION CONTEXTS ────────────────────────────────────────────
# A parameter's C++ shape varies by WHERE it is declared: an ordinary method, a
# ctor (INIT), or an interface's pure-virtual slot. Those variations live here,
# beside the rule they are exceptions to, because this table is the single place
# a C++ parameter type is spelled. They used to be hand-rolled f-strings inside
# decl_init.py and decl_interface_enum.py, and the drift that invites is not
# hypothetical: f3ebbe3f fixed a owning INIT param whose copy of this logic had
# fallen out of step with the table, producing a signature that claimed a borrow
# over a body that const_cast the const away and moved out of it.
PARAM_METHOD = "method"
PARAM_INIT = "init"


def param_is_borrow_target(p, u: TypeUniverse) -> bool:
    """True when this param's lowered form is a BORROW — a `const T*` / `T*`
    pointer, or `_ev_borrow_t<K>` — so a call site must hand it a borrow rather
    than an owning value.

    Callers ASK the table instead of re-deriving the rule from param flags. That
    re-derivation is precisely what gh #151 was: `call_args` decided ownership
    from `pt.kind` while `type_lowering` decided the C++ shape, the two drifted,
    and every keyed dictionary operation paid a deep copy for it. A type-parameter
    param reaching the borrow trait (`_ev_borrow_t` / `_ev_mut_borrow_t`) is
    invisible to a flag check and obvious to this one."""
    try:
        decl, _ = lower_param(p, u)
    except NotImplementedError:
        return False
    return "_ev_borrow_t<" in decl or "_ev_mut_borrow_t<" in decl or "*" in decl


def lower_param_ctx(
    p, u: TypeUniverse, ctx: str = PARAM_METHOD
) -> tuple[str | None, bool, str | None]:
    """IrParam → (cpp_decl, is_ref_var, registration), context-aware.

    `cpp_decl` is None when `ctx` has no special form for this param — the caller
    should fall back to the METHOD form (and to whatever registrations its own
    `_param` applies). `registration` names the caller-side bookkeeping the shape
    implies — "borrowed" or "const_ref" — so the side effects stay with the
    emitter that owns those sets while the SPELLING stays here."""
    t = p.type

    if ctx is PARAM_INIT or ctx == PARAM_INIT:
        # An INIT param differs from a METHOD param for a plain (non-REFERENCE)
        # heap-class param only; everything else delegates. emit/emitter.py:
        # _emit_init_param (LOCKED 2026-05-12 §17).
        if (
            t is not None
            and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            and not t.is_wrapper
            and p.ref_shape is RefShape.NONE
            and not p.is_load
            and not p.variadic
        ):
            s = lower_storage(t, u)
            # An INIT param that owns is the owning handle by value: ownership
            # TRANSFER, so the signature says so (f3ebbe3f). Every plain
            # non-blittable parameter owns (param-modes Phase 2); a borrow is a
            # REFERENCE param, which takes the METHOD form below.
            if p.owns:
                return f"{s} {p.name}", False, None
        return None, False, None

    decl, is_ref_var = lower_param(p, u)
    return decl, is_ref_var, None


def lower_param(p, u: TypeUniverse) -> tuple[str, bool]:
    """IrParam → (cpp_decl, is_ref_var). Mirrors `lower_param`
    (type_lowering.py:660). `is_ref_var` means callers use `.` not `->` for the
    param's members.

    Faithful port of emit/type_lowering.py:lower_param (LOCKED 2026-05-12 §17),
    simplified because the ResolvedType already carries kind + wrapper shape, and
    `lower_storage` already yields the owning handle (`_ev_unique<T>`/`_ev_shared`)
    — so no is_heap_class/is_value_class predicates are needed.

    DEFERRED (raise, not silently wrong — the gap-finder surfaces them as the
    modules that use them): LOAD params and the non-by-value nominal kinds
    (GROUP / STATUS / LAMBDA / FOREIGN)."""
    t = p.type
    if p.is_load:
        raise NotImplementedError("LOAD param lowering: later")
    if p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE):
        # REFERENCE T / MUTABLE REFERENCE T param (Bug #126d): a by-(const-)
        # reference to the referent. The param type is a REFERENCE wrapper; lower
        # its referent and present `[const] X& name`. A class/interface referent
        # uses the bare class name (not the owning handle); an array the value-
        # array. is_ref_var (members via `.`) for class/array/value referents.
        inner = t.inner if t.kind is TypeKind.REFERENCE else t
        mut = p.ref_shape is RefShape.MUTABLE
        if inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
            # BORROW-ABI UNIFICATION (gh #151). A borrow of a heap class is a
            # POINTER, in every position:
            #
            #     f(String s)                  -> String*         (Bug #292)
            #     f(REFERENCE String s)        -> const String*   <- was const String&
            #     f(MUTABLE REFERENCE String s)-> String*         <- was const _ev_unique<String>&
            #     `=@` REFERENCE local         -> const String*   (already)
            #
            # `String s` and `MUTABLE REFERENCE String s` MEAN the same thing — a
            # borrow the callee may mutate — so lowering them to different C++ was
            # the defect. The old split also made params disagree with locals, which
            # is what forced adapters at every boundary between the two spellings
            # and, one layer down, made a borrow unable to reach a type-parameter
            # key at all without being cloned first.
            #
            # A pointer is what a borrow IS: it upcasts implicitly (derived* ->
            # base*, which an _ev_unique never does outside a MOVE ctor), and —
            # decisively — it keeps EMPTY representable as nullptr, so `IS VALID`
            # still works. A C++ reference cannot hold EMPTY, which is why the
            # reference spelling could never have been the uniform one.
            #
            # is_ref_var=False -> member access uses `->` for both forms.
            # #48 #3 DELEGATED. This read replaces `not u.is_heap_class(tid)`,
            # which `param_value_shape` (value_shape.py:337) already computes from
            # that same predicate: a non-heap referent keeps the by-value storage
            # shape bound by const-ref -> a handle -> OWNING; a heap referent is a
            # raw pointer -> BORROW. One decision, read here rather than remade.
            if param_value_shape(p, u) is ValueShape.OWNING:
                # A DEP/kernel wrapper class that is not handle-stored keeps the
                # by-value storage shape; there is no pointee to borrow.
                return f"const {lower_storage(inner, u)}& {p.name}", False
            cls = lower_class_name(inner, u)
            return (f"{cls}* {p.name}" if mut else f"const {cls}* {p.name}"), False
        elif inner.kind is TypeKind.VALUE_CLASS:
            # A VALUE CLASS borrow is `const T&` (or `T&` when MUTABLE), NOT a
            # pointer. This arm used to spell it `const T*` "like every other class
            # borrow", but a value class is the one class whose VALUE IS THE OBJECT
            # rather than a handle:
            #
            #   heap CLASS   — the value is already a handle/pointer → `const T*`
            #                  is pointer→pointer at the call site, nothing implicit
            #   VALUE CLASS  — the value IS the object → `const T*` forces the call
            #                  site to take its ADDRESS (`&abcDup`), manufacturing
            #                  the one conversion the shape rules forbid: a pointer
            #                  may deref into an object slot, but an object is never
            #                  silently converted into an object pointer.
            #
            # `const T&` removes the conversion entirely — an lvalue binds to a
            # const reference natively, takes no address, and cannot dangle the way
            # a raw pointer can. Borrowing (rather than by-value) is still clearly
            # right here: `DynamicByteBuffer` carries a `char8[512+]` inline SSO
            # buffer and is neither trivially copyable NOR trivially relocatable
            # (evir/blittability), so passing it by value into a read-only probe
            # like `equals`/`compareTo` would copy 512+ bytes and run a
            # self-pointer-fixing copy ctor.
            #
            # COST, accepted knowingly: `ref_var=True` means the receiver spells
            # `.` instead of `->` for value classes — the `.`/`->` split the pointer
            # spelling was introduced to remove. That is a consistency wart, not a
            # correctness one, and it is the smaller price.
            vc = lower_storage(inner, u)
            return (f"{vc}* {p.name}" if mut else f"const {vc}* {p.name}"), False
        elif inner.kind in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        ):
            # POINTER TO THE WHOLE CONTAINER (Brian, 2026-09-16) — the last arm
            # of the borrow-ABI unification (gh #151 / Bug #292).
            #
            # This was `const EvArray<T>& name` with ref_var=True, while
            # `lower_reference` — the STORAGE side, 200 lines up in this same file
            # — has always spelled the identical Envzn type `const EvArray<T>*`.
            # The unification converted this function's CLASS, INTERFACE and
            # TYPE_PARAM arms and left this one behind; nothing compared the two
            # functions, so the two spellings simply never met.
            #
            # They met when `BinaryWord` became the first type to hold a
            # `REFERENCE binary[]` FIELD *and* take a `REFERENCE binary[]` INIT
            # parameter: the field read handed a `const EvArray<binary>*` to a
            # `const EvArray<binary>&` slot, and clang answered "no known
            # conversion … dereference the argument with *".
            #
            # A POINTER TO THE CONTAINER, never to the elements: `const uint8**`
            # would address the element buffer and lose length/capacity — the
            # referent of `REFERENCE T[]` is the array object itself. Same
            # spelling `lower_reference` already produces, which is the point.
            #
            # ref_var=False, so the body reaches it with `->` / an explicit deref
            # like every other borrow. The previous comment here recorded that
            # NDARRAY was moved INTO this arm precisely to get ref_var=True, or
            # `_e_IrMultiIndex` emitted `(*m)(i, j)` against a reference; under the
            # pointer form that deref is now the CORRECT emit, so the multi-index
            # site is updated in step rather than worked around here.
            s = lower_storage(inner, u)
            return (f"{s}* {p.name}" if mut else f"const {s}* {p.name}"), False
        elif inner.kind is TypeKind.TYPE_PARAM and not mut:
            # gh #151 — `REFERENCE K` on a TYPE PARAMETER lowers to the BORROW
            # form, not `const K&`.
            #
            # This deliberately overturns the rule stated below ("a REFERENCE
            # PARAM is always a value reference"). `const K&` is a const ref to
            # the STORAGE shape, so at a heap-class instantiation it is
            # `const _ev_unique<C>&` — an owning handle. Nothing holding a plain
            # borrow (a concrete-class param, a `=@` local, a REFERENCE-returning
            # call) can satisfy that, so the emitter's only bridge was to CLONE
            # the argument — the deep copy Dictionary paid on every keyed
            # operation, and the reason gh #151 blocked the key-shape migration.
            #
            # `_ev_borrow_t<K>` (EV_handles.hpp) is `const C*` for a heap class —
            # the same ABI concrete classes already use (Bug #292) — and stays
            # `const K&` for primitives and VALUE CLASSes, so an int-keyed
            # dictionary does not regress to pointer passing. ref_var=False keeps
            # `->` for member access, which is correct for both forms.
            return f"_ev_borrow_t<{lower_storage(inner, u)}> {p.name}", False
        elif inner.kind is TypeKind.TYPE_PARAM:
            # `MUTABLE REFERENCE K` on a TYPE PARAMETER — the write twin of the arm
            # above (param-modes §4.2): `_ev_mut_borrow_t<K>` is `X*` at an object
            # instantiation and `K&` at a primitive. It was `K&`, which at
            # K = _ev_unique<X> bound the caller's owning HANDLE: the callee could
            # rebind or release it, more than "write" means, and an override's
            # concrete `MUTABLE REFERENCE X` (`X*`) could never match the slot.
            return f"_ev_mut_borrow_t<{lower_storage(inner, u)}> {p.name}", False
        else:
            # primitive / value-class referent → `const X&` borrow.
            # is_ref_var=False keeps `->` for a type-param `key->clone()` (operator->
            # on the handle at a class instantiation; method-access branch is
            # constexpr-discarded for a primitive K). A MUTABLE REFERENCE PARAM is
            # always a value reference (never a raw pointer) — the `*key` deref is
            # reserved for `=@` reference LOCALS (see _emit_call_arg /
            # _emit_value_operand, which gate the deref on a LOCAL binding).
            # A VALUE-CLASS-BACKED primitive (`decimal128` -> `Decimal128`) is the
            # same `const X&` of a C++ value class, so its members are reached with
            # `.` too: `key->hash()` on a `REFERENCE decimal128` was a clang error
            # in concrete code and in `DefaultHasher[decimal128]` (#76 Phase 6).
            from compiler.common import primitives as _prims

            base = lower_storage(inner, u)
            ref_var = inner.kind is TypeKind.VALUE_CLASS or (
                inner.kind is TypeKind.PRIMITIVE
                and inner.decl is not None
                and _prims.is_value_class_backed(inner.decl.name)
            )
        return (f"{base}& {p.name}" if mut else f"const {base}& {p.name}"), ref_var
    if p.ref_shape is not RefShape.NONE:
        raise NotImplementedError(f"REFERENCE param lowering ({p.ref_shape.name}): later")
    # variadic → the packed array build_ir builds (a move-only `opaque` tail by value).
    if p.variadic:
        if t.kind is TypeKind.PRIMITIVE and t.decl is not None and t.decl.name == "opaque":
            return f"{native_array_instance_of(t)} {p.name}", False
        # Any other `T...` receives build_ir's packed array (`IrArrayLit`, built in
        # the caller's expression), read in place: a borrowed array.
        return f"const {native_array_instance_of(t)}& {p.name}", False
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
        # return f"const ENVZN::EvArray<{lower_storage(t, u)}>& {p.name}", False
    # value-class (DynamicString / DynamicByteBuffer) — `T&`; an owning param is BY VALUE.
    #
    # AN OWNING PARAM USED TO SPELL `T&&` (changed 2026-09-16), and that made a concrete
    # value class unable to override a GENERIC move slot. The interface side
    # exempts an owning param from the borrow form and keeps it by value — `Dictionary`'s
    # `insert(K key, …)` instantiates as `insert(BinaryWord key, …)` — while
    # `StringKeyedDictionary`'s `insert(BinaryWord key, …)` emitted
    # `BinaryWord&&`. C++ does not treat `T&&` and `T` as the same parameter, so
    # the override silently became an overload: "non-virtual member function
    # marked 'override' hides virtual member function ... type mismatch at 1st
    # parameter ('BinaryWord' vs 'BinaryWord &&')".
    #
    # By value is what owning already means everywhere else, and for the same
    # reason String.ev gives for its literal ctor: a by-value parameter lets
    # C++17 guaranteed copy elision construct the caller's prvalue DIRECTLY into
    # it, so the transfer costs nothing and the signature still says "I take
    # this". Arrays (`char32[]`) and type parameters (`V`) both already spell
    # it that way; the concrete value class was the outlier.
    if t.kind is TypeKind.VALUE_CLASS:
        if p.owns:
            return f"{lower_storage(t, u)} {p.name}", False
        return f"{lower_storage(t, u)}& {p.name}", False
    # heap class / interface — owning by value; MODIFY `&` (the callee may rebind the
    # handle); a plain BORROW is a base POINTER.
    #
    # Bug #292. The borrow used to be `const _ev_unique<T>&` — an OWNING handle by
    # const-ref — which is a category error: a borrow does not own what it observes.
    # It made two legal programs uncompilable. A concrete `_ev_unique<PersonSink>`
    # could not be passed to a `Serializer` param (the only upcast on the handle is a
    # MOVE ctor, and a borrow must not move), and a borrowed element (`arr[i]`, a
    # REFERENCE local) could not be passed at all. Both emitted C++ clang rejects.
    #
    # `const T*` is what a borrow actually is. It upcasts implicitly (derived* →
    # base*), it binds a borrowed referent, and — decisively — it keeps EMPTY
    # representable as `nullptr`, so `IS VALID` still works and the memory-safety
    # floor is not traded for the convenience of a reference. The body is unchanged:
    # `p->m()` lowers the same through a pointer as through a handle.
    if t.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
        s = lower_storage(t, u)
        if p.owns:
            return f"{s} {p.name}", False
        # No MODIFY (`by_ref`) branch here: a MODIFY param reaches this function
        # as ref_shape=MUTABLE and is handled by the REFERENCE arm above. The
        # `by_ref` branch this arm used to carry was proven dead 2026-08-19 —
        # zero `byref=1` params across 397 targets (kernel + every smoke + every
        # benchmark + every workspace member), then commented out and put through
        # the full suite green before removal.
        # Borrow-ABI unification (object-shape-adapter-design.md §3-4): a BORROW of
        # ANY heap class — String/ByteBuffer included — is `T*`, the Bug #292 shape.
        # The old handle-ABI exemption (`const _ev_unique<T>&`) forced a borrowing
        # callee to demand an owning handle, which a REFERENCE-bound argument could
        # not produce (#291/#302). Ownership TRANSFER keeps the by-value handle (the
        # `owns` branch above); only the read-only borrow flips. The hand-written
        # glue that reads a borrowed String (`_cstr_from_string`/`_utf8_from_string`)
        # gained `const String*` overloads to match.
        # NOTE `T*`, not `const T*` for an ORDINARY class. The old `const
        # _ev_unique<T>&` was const on the HANDLE, not on the pointee —
        # `operator->()` hands back a non-const `T*` — so a borrowed param has always
        # been able to call the instance's MODIFY methods (`serialize(Serializer s)`
        # calls `s->putString(…)`). Constifying an ordinary borrow's pointee would be
        # a NEW restriction smuggled into a bug fix.
        #
        # EXCEPTION — a handle-ABI class (String / ByteBuffer) is IMMUTABLE by the
        # text-type convention (working-rule 3): it has NO MODIFY methods, so the
        # NOTE's worry cannot arise. Its borrow is therefore `const T*` — the design's
        # actual BORROW target (object-shape-adapter §5). This is what lets a READ-ONLY
        # `=@` REFERENCE local (`const String*`) bind to it: a plain `T*` borrow would
        # drop the const and clang rejects (#302 — a REFERENCE String fed to `INTO`).
        # An owning `.get()` (`String*`) and a value-reference `&name` still bind
        # (adding const is implicit); a mutable DynamicString is a distinct type,
        # unaffected.
        if is_handle_abi_class(t):
            return f"const {lower_class_name(t, u)}* {p.name}", False
        return f"{lower_class_name(t, u)}* {p.name}", False
    # `_cxx*` reserved types — always `&` (non-copyable members).
    if t.kind is TypeKind.CXX_RESERVED:
        return f"{lower_storage(t, u)}& {p.name}", False
    # array / ND-array — reference to the value container (never by-value);
    # MODIFY → non-const. An ND array (`_NdArray<T,RANK>`) is owning + contiguous
    # like the value array, so it follows the same const-ref param convention.
    if t.kind in (
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    ):
        # Bug #307 — an owning array param transfers OWNERSHIP of the value container:
        # lower it BY VALUE (not const-ref), so the caller's `std::move(arr)` binds and
        # a field-store moves the buffer — the element handles are std::move'd (O(1)),
        # never cloned. Without this branch the owning param dropped to `const EvArray&` (a
        # borrow), so the field-store copy-assigned and the object-array copy policy
        # cloned each element → `no member named 'clone'`, forcing Cloneable — which
        # owning exists to avoid. Mirrors the heap-class owning-by-value branch above.
        if p.owns:
            return f"{lower_storage(t, u)} {p.name}", True
        # No MODIFY (`by_ref`) branch here: a MODIFY param reaches this function
        # as ref_shape=MUTABLE and is handled by the REFERENCE arm above. The
        # `by_ref` branch this arm used to carry was proven dead 2026-08-19 —
        # zero `byref=1` params across 397 targets (kernel + every smoke + every
        # benchmark + every workspace member), then commented out and put through
        # the full suite green before removal.
        return f"const {lower_storage(t, u)}& {p.name}", True
    # primitive / struct / enum / optional / bare type-param — by-value or `&`.
    # A bare TYPE_PARAM `T` (non-REFERENCE — REFERENCE-T stubs above) takes the
    # first-gen's "everything else" path (emit/type_lowering.py:837): a class T
    # is move-only so the caller emits std::move at the call site, but the param
    # decl itself is by-value `T name` (the `owns` flag drives the call, not the
    # decl). MODIFY → `T& name`.
    # STATUS lowers to the `_EvStatus` value type — passed by value like a
    # primitive/enum (`&` under MODIFY). emit/type_lowering.py "everything-else" arm.
    # A GROUP lowers to `std::variant` (EvGroup_X): by value like the others (a
    # variant of owned members is move-only, so the caller emits std::move — the
    # `owns` flag drives the call, not the decl). MODIFY → `EvGroup_X& name`.
    if t.kind is TypeKind.TYPE_PARAM and not getattr(p, "owns", False):
        # gh #151 — a bare, non-owning type-param param is a READ-ONLY BORROW, so it
        # takes the borrow form like every other borrow. This is the third and last
        # path that lowers a bare `K key`; the pure-virtual slot already said
        # `_ev_borrow_t<K>`, and while this one
        # said by-value the caller handed over an owning value the callee could not
        # accept (`Dictionary.insertCopy`).
        #
        # It also removes the *Copy DOUBLE clone by construction. `insertCopy` /
        # `appendCopy` / `pushCopy` used to get `_ev_duplicate(x)` at the call site
        # AND clone again internally — measured at 2, 3, even 6 for Set.addCopy.
        # With a borrow there is nothing to duplicate at the call site; the
        # internal DUPLICATE is the single, intended copy.
        #
        # An owning param is untouched: ownership TRANSFER keeps the by-value slot below, which
        # is what `std::move` at the call site needs.
        return f"_ev_borrow_t<{lower_storage(t, u)}> {p.name}", False
    if t.kind in (
        TypeKind.PRIMITIVE,
        TypeKind.STRUCT,
        TypeKind.ENUM,
        TypeKind.OPTIONAL,
        TypeKind.TYPE_PARAM,
        TypeKind.STATUS,
        TypeKind.GROUP,
    ):
        # No MODIFY (`by_ref`) branch here: a MODIFY param reaches this function
        # as ref_shape=MUTABLE and is handled by the REFERENCE arm above. The
        # `by_ref` branch this arm used to carry was proven dead 2026-08-19 —
        # zero `byref=1` params across 397 targets (kernel + every smoke + every
        # benchmark + every workspace member), then commented out and put through
        # the full suite green before removal.
        return f"{lower_storage(t, u)} {p.name}", False
    # LAMBDA param (I.F.v / Bug #59) → C++20 abbreviated `auto name`. A non-
    # escaping V1 lambda is passed by value (the standard higher-order idiom);
    # the body invokes it via the bare-call path. It deliberately never reaches
    # `lower_storage` (TypeKind.LAMBDA has no storage form); codegen is `auto`-
    # deduced and the analyzer's §D inference does the signature checking.
    if t.kind is TypeKind.LAMBDA:
        return f"auto {p.name}", False
    # A typed C handle: the C pointer, by value, as it is stored. Only `opaque`'s
    # backing generics take one (`wrap[H](H value)`; E3037 confines it elsewhere).
    if t.kind in (TypeKind.FOREIGN_CONCRETE, TypeKind.FOREIGN_OPAQUE):
        return f"{lower_storage(t, u)} {p.name}", False
    raise NotImplementedError(f"param lowering for {t.kind}: later")


# ── helpers ──────────────────────────────────────────────────────────────────
def _lower_optional(inner: ResolvedType, u: TypeUniverse) -> str:
    head = inner.head
    if head.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
        return _owning_handle(inner, u)  # _ev_unique<Foo> (nullptr=NONE)
    if head.kind == TypeKind.TYPE_PARAM:
        return f"_ev_optional_t<{head.nominal.name}>"
    return f"std::optional<{lower_storage(inner, u)}>"  # prim/struct/enum


def _owning_handle(t: ResolvedType, u: TypeUniverse) -> str:
    """_ev_unique<T> vs _ev_shared<T> — the shared-eligible decision
    (type_lowering.py:283). With type-args if parametric."""
    owner = "_ev_shared" if u.is_shared_eligible(t.nominal) else "_ev_unique"
    if t.args:
        args = ", ".join(lower_storage(a, u) for a in t.args)
        return f"{owner}<{_qualified(t.nominal)}<{args}>>"
    return f"{owner}<{_qualified(t.nominal)}>"


def lower_class_name(t: ResolvedType, u: TypeUniverse) -> str:
    """Bare class name with template args (no handle) — for `new`/CREATE targets,
    catch types, etc. Mirrors lower_class_name (type_lowering.py:508)."""
    if t.args:
        args = ", ".join(lower_storage(a, u) for a in t.args)
        return f"{_qualified(t.nominal)}<{args}>"
    return _qualified(t.nominal)


def lower_base(t: ResolvedType, u: TypeUniverse) -> str:
    """An EXTENDS / IMPLEMENTS edge (`IrClass.extends_resolved`,
    `.implements_resolved`, `IrInterface.extends_resolved`) as the C++ base it
    names: `Comparable<Ranked>`, `Comparable<Crate<_ev_unique<Tag<int32_t>>>>`.

    A TOP-LEVEL argument that is a class, interface or value class is the bare
    class name (`lower_class_name`), because the base's own methods take `T other`
    as `const T*` and a concrete override spells its parameter the same way — so
    `T` must be the class, never its owning handle. Everything else, and every
    argument BELOW the top level, is `lower_storage`: inside `Crate[Tag[int32]]`,
    `Tag[int32]` is Crate's element, stored as `_ev_unique<Tag<int32_t>>`, which is
    exactly how a parameter of that type lowers. Using one lowering for both is
    what makes the override match (gh #325). The emitter used to rebuild this by
    re-splitting the fused C++-spelled string, which lowered only the top level
    and tore nested argument lists apart on their commas."""
    if not t.args:
        return _qualified(t.nominal)
    args = ", ".join(
        lower_class_name(a, u)
        if a.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS)
        else lower_storage(a, u)
        for a in t.args
    )
    return f"{_qualified(t.nominal)}<{args}>"


def _qualified(tid: TypeId) -> str:
    return f"{tid.namespace}::{tid.name}" if tid.namespace else tid.name


def _group_cpp(name: str) -> str:
    return "EvNumeric" if name == "Numeric" else f"EvGroup_{name}"  # type_lowering.py:170


def _dim_cpp(d: Dim, u: TypeUniverse) -> str:
    if d.value is not None:  # type_lowering.py:176
        return str(d.value)
    assert d.const_name is not None, "Dim carries neither value nor const_name"
    return d.const_name


def _cxx_reserved_cpp(t: ResolvedType, u: TypeUniverse) -> str:
    name = t.nominal.name
    if name == "_cxxsetiter" and t.args:
        return f"ENVZN::_cxx_setiter<{lower_storage(t.args[0], u)}>"
    if name == "_cxxmapiter" and len(t.args) == 2:
        return f"ENVZN::_cxx_mapiter<{lower_storage(t.args[0], u)}, {lower_storage(t.args[1], u)}>"
    return _CXX_RESERVED_CPP.get(name, name)


# ── Bug #293: the ALWAYS-PRESENT built-in value types ────────────────────────
# `String` and `ByteBuffer` are never EMPTY (I.D.vii.b) — a field of one is
# observably `""` from the moment the object exists (I.E.e.i), whether or not
# INIT assigned it. They lower to an owning handle, so the storage starts NULL
# (eagerly default-constructing every one costs a malloc per field per object,
# usually overwritten by the developer's own INIT). `_ev_lazy` materialises `""`
# on first READ instead: no allocation at construction, no allocation ever for a
# field that is never read, and a null test — not a crash — for one that is.
# A FUNCTION, not a module-level snapshot: the kernel inventory that answers
# this is published per build, after import, so binding the value at import
# time would freeze an empty set.
def _ALWAYS_PRESENT() -> frozenset:
    return primitives.always_present_type_names()


def is_lazy_always_present(t: ResolvedType) -> bool:
    """True for an OWNING field of an always-present built-in value type."""
    return bool(
        t is not None
        and t.kind is TypeKind.CLASS
        and t.ref_shape is RefShape.NONE
        and t.decl is not None
        and t.decl.name in _ALWAYS_PRESENT()
        and not t.args
    )


# gh #412: the C type a native array points at across a FOREIGN BIND. It lives in
# common/primitives, because the analyzer's C catalog check reads it too.
ffi_c_pointee = primitives.ffi_c_pointee
