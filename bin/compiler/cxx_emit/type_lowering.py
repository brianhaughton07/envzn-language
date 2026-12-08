# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/type_lowering.py — ResolvedType → C++ type string.
# The IrEmitter and node_lowering call it.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# This is genuine `type → C++ string` work. Its INPUT is `ResolvedType` (a
# structural wrapper tree) rather than `TypeRef` (flag-soup), and it has 20+
# shape branches.
#
# Because ResolvedType already folds the flags into structure, the branch
# discrimination here is a clean `match` on `t.kind`, not an ordered sequence of
# `if t.is_sso … elif t.fixed_dims … elif t.namespace …` flag tests. Each arm
# states the EXACT C++ string it must emit.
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

# The param SHAPE is decided ONCE, upstream. This module renders that decision
# into C++; it never re-derives it. cxx_emit importing
# evir is the established direction (emitter/call_args and node_lowering do too).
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
}


def native_array_instance(t: ResolvedType) -> str:
    """Does:    spells the C++ type of a `T[]` / `T[N+]`, which IS `NativeArray[T]`:
             that instance's C++ identifier, in
             its home, the kernel.
    When:    lower_storage, for ARRAY and SSO_ARRAY; emitter/expr_literal._e_IrArrayLit.
    Expects: t: an array ResolvedType; its `inner` is the element.
    Returns: `ENVZN::<instance identifier>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error naming the element's symbol propagates.
    """
    return native_array_instance_of(t.inner)


def native_array_instance_of(elem: ResolvedType) -> str:
    """Does:    spells the C++ identifier of the `NativeArray[elem]` instance.
    When:    native_array_instance; lower_param, for a variadic param's packed array; the
             emitter's array creation and call-argument code (emitter/expr_index_create,
             emitter/call_args).
    Expects: elem: the element's ResolvedType.
    Returns: `ENVZN::<instance identifier>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error naming the element's symbol propagates.
    """
    from compiler.cxx_emit.names import instance_identifier

    return "ENVZN::" + instance_identifier(native_array_symbol(elem))


def native_nd_instance(t: ResolvedType) -> str:
    """Does:    spells the C++ type of a runtime-extent `T[,]`, which IS `NativeNdArray[T]`,
             whatever its rank.
    When:    lower_storage, for NDARRAY; emitter/expr_index_create.
    Expects: t: an N-D array ResolvedType; its `inner` is the element.
    Returns: `ENVZN::<instance identifier>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error naming the element's symbol propagates.
    """
    from compiler.cxx_emit.names import instance_identifier

    return "ENVZN::" + instance_identifier(native_array_symbol(t.inner, "NativeNdArray"))


def fixed_nd_cells(t: ResolvedType, u: "TypeUniverse") -> str:
    """Does:    spells the C++ type of a fixed `T[M,N]`: C's own array of its cells, inline —
             the one shape it shares with `T[N]`.
    When:    lower_storage, for FIXED_NDARRAY.
    Expects: t: a fixed N-D array ResolvedType. u: the type universe, for the element.
    Returns: `std::type_identity_t<Tc[n]>`, which declares exactly `Tc name[n]`, as for
             `T[N]`; n is the cell count (fixed_nd_count).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error lowering the element propagates.

    The cells are flat and column-major, blittable and STRUCT-nestable when the element
    is. Its extents and strides are compile-time constants (`fixed_nd_extents`).
    """
    return f"std::type_identity_t<{_array_elem(t.inner, u)}[{fixed_nd_count(t)}]>"


def fixed_nd_extents(t: ResolvedType) -> list[str]:
    """Does:    lists the extents of a fixed `T[M,N]`, one per axis, as C++ constant
             expressions.
    When:    fixed_nd_count, fixed_nd_strides; emitter/expr_index_create.
    Expects: t: a fixed N-D array ResolvedType.
    Returns: per axis, the literal, or the CONSTANT that names it (as `_dim_cpp` spells
             a `T[N]`'s).
    Mutates: nothing.
    Fails:   never; an axis with neither gives the string "None".
    Errors:  never.
    """
    return [str(d.value) if d.value is not None else str(d.const_name) for d in t.dims]


def _const_product(terms: list[str]) -> str:
    """Does:    multiplies constant expressions.
    When:    fixed_nd_count and fixed_nd_strides.
    Expects: terms: C++ constant expressions, possibly empty.
    Returns: one integer as a string when every term is a literal (the common case, and
             "1" for no terms); else the C++ product `(a * b ...)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if all(x.isdigit() for x in terms):
        n = 1
        for x in terms:
            n *= int(x)
        return str(n)
    return "(" + " * ".join(terms) + ")"


def fixed_nd_count(t: ResolvedType) -> str:
    """Does:    counts the cells of a fixed `T[M,N]`: its extents multiplied out.
    When:    fixed_nd_cells; emitter/expr_index_create.
    Expects: t: a fixed N-D array ResolvedType.
    Returns: the count, folded to an integer when every extent is a literal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _const_product(fixed_nd_extents(t))


def fixed_nd_strides(t: ResolvedType) -> list[str]:
    """Does:    lists the column-major strides of a fixed `T[M,N]`: axis 0 contiguous, each
             stride the product of the extents below it.
    When:    emitter/expr_index_create, indexing and copying a fixed N-D array.
    Expects: t: a fixed N-D array ResolvedType.
    Returns: one C++ constant expression per axis, the first "1".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ext = fixed_nd_extents(t)
    return [_const_product(ext[:k]) if k else "1" for k in range(len(ext))]


def native_array_symbol(elem: ResolvedType, template: str = "NativeArray") -> str:
    """Does:    spells the symbol of a native-array instance: `ENVZN:NativeArray[<elem>]`.
    When:    native_array_instance_of and native_nd_instance; cxx_emit/instances
             ._native_array_fields.
    Expects: elem: the element's ResolvedType. template: "NativeArray" or
             "NativeNdArray".
    Returns: the symbol. An element that is itself an instance may already carry its
             C++ identifier (`_EV_I...`) as its name (the emitter's renamed view): it is
             read back to its symbol, never encoded twice. An `UNSAFE` handle primitive
             is named whole, `UNSAFE.HANDLE`, as the analyzer names the instance
             (templates/names._arg).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from type_symbol propagates.
    """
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
    """Does:    spells the C++ element type of an array.
    When:    lower_storage and fixed_nd_cells; the emitter's indexing, literal, call and
             assignment code (emitter/expr_index_create, call_args, call_core,
             expr_literal, stmt_assign).
    Expects: inner: the element's ResolvedType. u: the type universe.
    Returns: `_ev_unique<String>` for a bare `String` element, else the element's
             storage type (lower_storage).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from lower_storage propagates.

    A `String` element is `_ev_unique<String>` (the four-form storage-uniformity
    convention). NOTE: that wrap is a DOUBLE indirection (unique_ptr<String>→String→
    ValueArray), since scalar String is already a by-value handle; it is kept so the
    output stays byte-identical.
    """
    if inner.decl is not None and not inner.is_wrapper and inner.decl.name == "String":
        return "_ev_unique<String>"
    return lower_storage(inner, u)


# The IMMUTABLE text pair: an owning HANDLE in STORAGE (`_ev_unique<T>` — a field,
# an array element, a by-value return), and a `const T*` BORROW as a parameter.
# The name says "handle ABI" for the storage half; the param half is the borrow.
#
# A non-owning String/ByteBuffer param is `const T*` at both sites below (the INIT arm and
# the method arm), not `const _ev_unique<T>&`. Const is what makes the pair different from
# an ordinary class borrow (`T*`): the text types are immutable by convention and expose
# no MODIFY method, so the borrow can be read-only — which is what lets a read-only `=@`
# REFERENCE local bind to one. An owning param still means ownership TRANSFER and keeps
# the by-value handle; that exclusion is load-bearing, and dropping it would silence E3038 on
# `String`.
#
# So an `Array[String]` element reaches a `String` param with no clone, via the proxy bridge in
# `emitter/call_args.py`.
#
# The analyzer holds the same fact under a different name and a WIDER membership —
# `primitives.BORROW_PARAM_CLASS_NAMES` adds the DYNAMIC pair, which reaches its
# borrow form down another branch of this table. Read that set's comment before
# changing either: the two going out of step is a real defect.
_HANDLE_ABI_CLASSES = frozenset({"String", "ByteBuffer"})


def is_handle_abi_class(t: ResolvedType) -> bool:
    """Does:    tests whether a type is one of the immutable text pair, `String` or
             `ByteBuffer`, bare.
    When:    lower_param, choosing a `const T*` borrow; emitter/call_args._emit_borrow_arg
             and emitter/stmt_control.
    Expects: t: a ResolvedType.
    Returns: True for a bare String or ByteBuffer; False for any wrapper (array,
             REFERENCE, ...) and every other type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(t.decl is not None and not t.is_wrapper and t.decl.name in _HANDLE_ABI_CLASSES)


def lower_storage(t: ResolvedType, u: TypeUniverse) -> str:
    """Does:    lowers a ResolvedType to its C++ storage type, recursively on the structural
             wrapper tree.
    When:    everywhere the emitter spells a field, local, element or return type
             (cxx_emit/node_lowering, emitter/shell and the expression and statement
             mixins); every lowering in this file.
    Expects: t: the ResolvedType. u: the type universe (shared-eligibility, foreign
             types).
    Returns: the C++ type: a native-array instance for `T[]`, `T[N+]` and `T[,]`; C's
             inline array for `T[N]` and `T[M,N]`; the owning handle for a class or
             interface; the bare (template-argument-carrying) name for a value class;
             `_EvStatus`, `EvGroup_<Name>` / `EvNumeric`, `void*`, the bound C text of a
             FOREIGN_TYPE, `_EvTuple<...>` for a multi or pipe return, and so on.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  KeyError for a PRIMITIVE head that is not an active primitive, or a FOREIGN
             type the universe does not know; AssertionError for a FOREIGN_TYPE bound
             without a C++ pointee and for an unhandled kind (a LAMBDA has no storage
             form). Each is a compiler bug, never a user error; driver/stage_guard
             reports it as the located E9039.

    `T[N+]` is GROWABLE with a STARTING SIZE of N: it lowers to
    String's storage exactly, and N is applied as a starting size by the capacity
    constructor at the declaration site. `T[N]` without the `+` is the fixed, inline form.
    """
    k = t.kind

    # ── structural wrappers ──────────────────────────────────────────────────
    if k == TypeKind.SSO_ARRAY:
        # `T[N+]` — GROWABLE with a STARTING SIZE of N. The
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
    if k == TypeKind.FIXED_ARRAY:
        # `T[N]` is C's own array of N cells, inline:
        # `std::type_identity_t<Tc[N]> name` declares exactly `Tc name[N]`, so the
        # one `type name` spelling every declaration site uses still holds.
        return f"std::type_identity_t<{_array_elem(t.inner, u)}[{_dim_cpp(t.dims[0], u)}]>"
    if k == TypeKind.ARRAY:
        return native_array_instance(t)
    if k == TypeKind.NDARRAY:
        return native_nd_instance(t)
    if k == TypeKind.FIXED_NDARRAY:
        return fixed_nd_cells(t, u)
    if k == TypeKind.OPTIONAL:
        return _lower_optional(t.inner, u)
    if k == TypeKind.REFERENCE:
        return lower_reference(t, u)

    # ── nominal heads ────────────────────────────────────────────────────────
    if k == TypeKind.PRIMITIVE:
        name = t.nominal.name
        if Adjective.UNSAFE in t.adjectives and name in _UNSAFE_PRIM_CPP:
            return _UNSAFE_PRIM_CPP[name]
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
        return "void"
    if k == TypeKind.STATUS:
        return "_EvStatus"
    if k == TypeKind.STRUCT:
        return _qualified(t.nominal, u)  # bare value
    if k == TypeKind.ENUM:
        return _qualified(t.nominal, u)  # integer backing; :505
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
        # The bound C text is used VERBATIM — it carries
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
    """Does:    lowers a REFERENCE type to C++: a raw pointer to the bare referent, never
             `_ev_unique<T>*`.
    When:    lower_storage, for a REFERENCE-kind type.
    Expects: t: the REFERENCE ResolvedType; its `inner` is the referent. u: the type
             universe.
    Returns: `_ev_shared<Class<args>>` for a SHARED reference (a strong co-owning handle,
             type args threaded); `_ev_weak<Name>`
             for WEAK; otherwise a pointer, `const` for a read-only reference: to the
             WHOLE container for an array referent (`const EvArray<...>*`, never the
             element), to the bare class name with its type arguments for a class,
             interface, value class or struct, `_ev_underlying_t<T>*` for a type
             parameter, and to the storage type for anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from lower_storage propagates.

    The array guard runs BEFORE `referent.head`, which peels an array to its element and
    would route `REFERENCE T[]` to `_ev_underlying_t<T>*`. The N-D kinds are there too:
    without them `MUTABLE REFERENCE String[,] r =@ s` would declare `String* r`.
    """
    referent = t.inner
    if t.ref_shape == RefShape.SHARED:
        # A SHARED MUTABLE REFERENCE is a strong co-owning handle.
        # Thread the referent's type-args:
        # `SHARED MUTABLE REFERENCE Channel[T]` → `_ev_shared<Channel<T>>`, not
        # bare `_ev_shared<Channel>` (clang: "use of class template 'Channel'
        # requires template arguments").
        return f"_ev_shared<{lower_class_name(referent.head, u)}>"
    if t.ref_shape == RefShape.WEAK:  # 1.x legacy
        return f"_ev_weak<{_qualified(referent.head.nominal, u)}>"
    const_kw = "const " if t.ref_shape == RefShape.IMMUT else ""
    # An ARRAY / storage referent (`REFERENCE T[]`) is a pointer to the WHOLE
    # container — `const EvArray<…>*` — NOT the element pointer. Guard this BEFORE
    # consulting `referent.head` (which peels an array to its element type-param
    # and would wrongly route `REFERENCE T[]` to `_ev_underlying_t<T>*`).
    # The N-D kinds too: without them `MUTABLE REFERENCE String[,] r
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
        # → "{const}{ClassName}*" (bare class, not handle).
        # lower_class_name threads the template args so a parametric
        # referent keeps them — `REFERENCE Array[int32]` → `const Array<int32_t>*`,
        # not `const Array*` (clang rejects the bare template name). Reduces to the
        # bare name for a non-parametric class.
        return f"{const_kw}{lower_class_name(head, u)}*"
    if head.kind == TypeKind.TYPE_PARAM:
        # → peel the _ev_unique<> wrap at instantiation
        return f"{const_kw}_ev_underlying_t<{head.nominal.name}>*"
    # primitive / array referent: lower the inner then add `*`
    return f"{const_kw}{lower_storage(referent, u)}*"


# ── parameter DECLARATION CONTEXTS ────────────────────────────────────────────
# A parameter's C++ shape varies by WHERE it is declared: an ordinary method, a
# ctor (INIT), or an interface's pure-virtual slot. Those variations live here,
# beside the rule they are exceptions to, because this table is the single place
# a C++ parameter type is spelled. Hand-rolled f-strings in the declaration
# emitters would drift: an owning INIT param whose copy of this logic fell out of
# step with the table would produce a signature that claims a borrow over a body
# that const_casts the const away and moves out of it.
PARAM_METHOD = "method"
PARAM_INIT = "init"


def param_is_borrow_target(p, u: TypeUniverse) -> bool:
    """Does:    tests whether a param's lowered form is a BORROW — a `const T*` / `T*`
             pointer, or `_ev_borrow_t<K>` / `_ev_mut_borrow_t<K>` — so a call site must
             hand it a borrow rather than an owning value.
    When:    emitter/call_args, passing it to evir/arg_ops as `is_borrow_target`;
             tests/test_arg_ops_upstream.py.
    Expects: p: an IrParam. u: the type universe.
    Returns: True when the lowered declaration holds a borrow trait or any `*`; False
             otherwise.
    Mutates: nothing.
    Fails:   returns False when lower_param raises NotImplementedError (a LOAD param, an
             unsupported shape).
    Errors:  none of its own; any other error from lower_param propagates.

    Callers ASK the table instead of re-deriving the rule from param flags. That
    re-derivation is a known defect: `call_args` deciding ownership from `pt.kind`
    while `type_lowering` decides the C++ shape lets the two drift, and every keyed
    dictionary operation then pays a deep copy for it. A type-parameter
    param reaching the borrow trait (`_ev_borrow_t` / `_ev_mut_borrow_t`) is
    invisible to a flag check and obvious to this one.
    """
    try:
        decl, _ = lower_param(p, u)
    except NotImplementedError:
        return False
    return "_ev_borrow_t<" in decl or "_ev_mut_borrow_t<" in decl or "*" in decl


def lower_param_ctx(
    p, u: TypeUniverse, ctx: str = PARAM_METHOD
) -> tuple[str | None, bool, str | None]:
    """Does:    lowers an IrParam to its C++ declaration for one declaration context: an
             ordinary method or an INIT.
    When:    emitter/decl_init, spelling each INIT parameter (ctx PARAM_INIT).
    Expects: p: the IrParam. u: the type universe. ctx: PARAM_METHOD or PARAM_INIT.
    Returns: `(cpp_decl, is_ref_var, registration)`; registration is always None. For
             PARAM_INIT, an owning plain heap-class or interface param (no wrapper, no
             REFERENCE, not LOAD, not variadic) is the owning handle by value —
             ownership TRANSFER; every other INIT param gives
             `(None, False, None)`, and the caller falls back to the METHOD form. For
             PARAM_METHOD, lower_param's pair.
    Mutates: nothing.
    Fails:   returns a None cpp_decl when the INIT context has no special form.
    Errors:  none of its own; NotImplementedError and errors from lower_param and
             lower_storage propagate.
    """
    t = p.type

    if ctx is PARAM_INIT or ctx == PARAM_INIT:
        # An INIT param differs from a METHOD param for a plain (non-REFERENCE)
        # heap-class param only; everything else delegates.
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
            # TRANSFER, so the signature says so. Every plain
            # non-blittable parameter owns; a borrow is a
            # REFERENCE param, which takes the METHOD form below.
            if p.owns:
                return f"{s} {p.name}", False, None
        return None, False, None

    decl, is_ref_var = lower_param(p, u)
    return decl, is_ref_var, None


def lower_param(p, u: TypeUniverse) -> tuple[str, bool]:
    """Does:    lowers an IrParam to its C++ declaration, `<type> <name>`, by its REFERENCE
             shape, ownership and kind.
    When:    emitter/decl_method, spelling each method parameter; lower_param_ctx;
             param_is_borrow_target; tests/test_evir_type_lowering.py and
             tests/test_lower_param_value_backed_ref.py.
    Expects: p: the IrParam (`type`, `name`, `ref_shape`, `owns`, `is_load`,
             `variadic`). u: the type universe.
    Returns: `(cpp_decl, is_ref_var)`; is_ref_var means callers use `.` not `->` for the
             param's members, and is True only for a plain array param and for a
             REFERENCE to a value-class-backed primitive. In short: a REFERENCE to a heap
             class is `[const] T*` (`const T&` of the storage when its value shape is
             OWNING), to a value class or array a pointer to it, to a type parameter
             `_ev_borrow_t<K>` / `_ev_mut_borrow_t<K>`, to anything else `[const] X&`; a
             variadic is its packed native array (by value for `opaque`, else const&); an
             owning value class, heap class or array is by value, and so is a plain
             blittable value class (a copy); a non-owning heap class is `T*` (`const T*`
             for String / ByteBuffer), a non-owning array `const X&`, a non-owning bare type parameter `_ev_borrow_t`;
             a `_cxx*` reserved type is `&`; a LAMBDA is `auto`; every other kind is by
             value.
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  NotImplementedError for a LOAD param, a REFERENCE shape other than plain,
             IMMUT or MUTABLE, and a kind with no param form (deferred, not silently
             wrong). Errors from lower_storage propagate.

    No is_heap_class/is_value_class predicates are needed: the ResolvedType already
    carries kind + wrapper shape, and `lower_storage` already yields the owning handle
    (`_ev_unique<T>`/`_ev_shared`). The rationale for each arm is in the comments beside
    it.
    """
    t = p.type
    if p.is_load:
        raise NotImplementedError("LOAD param lowering: later")
    if p.ref_shape in (RefShape.IMMUT, RefShape.MUTABLE):
        # REFERENCE T / MUTABLE REFERENCE T param: a by-(const-)
        # reference to the referent. The param type is a REFERENCE wrapper; lower
        # its referent and present `[const] X& name`. A class/interface referent
        # uses the bare class name (not the owning handle); an array the value-
        # array. is_ref_var (members via `.`) for class/array/value referents.
        inner = t.inner if t.kind is TypeKind.REFERENCE else t
        mut = p.ref_shape is RefShape.MUTABLE
        if inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
            # BORROW-ABI UNIFICATION. A borrow of a heap class is a
            # POINTER, in every position:
            #
            #     f(String s)                  -> String*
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
            # DELEGATED. `value_shape.param_value_shape` computes this from
            # `u.is_heap_class(tid)`: a non-heap referent keeps the by-value storage
            # shape bound by const-ref -> a handle -> OWNING; a heap referent is a
            # raw pointer -> BORROW. One decision, read here rather than remade.
            if param_value_shape(p, u) is ValueShape.OWNING:
                # A DEP/kernel wrapper class that is not handle-stored keeps the
                # by-value storage shape; there is no pointee to borrow.
                return f"const {lower_storage(inner, u)}& {p.name}", False
            cls = lower_class_name(inner, u)
            return (f"{cls}* {p.name}" if mut else f"const {cls}* {p.name}"), False
        elif inner.kind is TypeKind.VALUE_CLASS:
            # A VALUE CLASS borrows by pointer, like every class: `const T*`, or `T*` when
            # MUTABLE. The type-parameter borrow trait (`_ev_borrow_t`) picks pointer or
            # reference with `std::is_class_v`, at an interface slot where the class may
            # still be incomplete (`Money IMPLEMENTS Equatable OF Money`), so a concrete
            # value-class param spells the pointer too and an override matches its slot.
            # A value class is an inheritance leaf (E1132), so the pointer loses nothing;
            # a temporary argument is borrowed through `_ev_borrow_of(v)`.
            vc = lower_storage(inner, u)
            return (f"{vc}* {p.name}" if mut else f"const {vc}* {p.name}"), False
        elif inner.kind in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        ):
            # POINTER TO THE WHOLE CONTAINER — the last arm
            # of the borrow-ABI unification.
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
            # `REFERENCE K` on a TYPE PARAMETER lowers to the BORROW
            # form, not `const K&`.
            #
            # This deliberately overturns the rule stated below ("a REFERENCE
            # PARAM is always a value reference"). `const K&` is a const ref to
            # the STORAGE shape, so at a heap-class instantiation it is
            # `const _ev_unique<C>&` — an owning handle. Nothing holding a plain
            # borrow (a concrete-class param, a `=@` local, a REFERENCE-returning
            # call) can satisfy that, so the emitter's only bridge would be to
            # CLONE the argument — a deep copy on every keyed Dictionary operation.
            #
            # `_ev_borrow_t<K>` (EV_handles.hpp) is `const C*` for a heap class —
            # the same ABI concrete classes already use — and stays
            # `const K&` for primitives and VALUE CLASSes, so an int-keyed
            # dictionary does not regress to pointer passing. ref_var=False keeps
            # `->` for member access, which is correct for both forms.
            return f"_ev_borrow_t<{lower_storage(inner, u)}> {p.name}", False
        elif inner.kind is TypeKind.TYPE_PARAM:
            # `MUTABLE REFERENCE K` on a TYPE PARAMETER — the write twin of the arm
            # above: `_ev_mut_borrow_t<K>` is `X*` at an object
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
            # in concrete code and in `DefaultHasher[decimal128]`.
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
    # value class — BY VALUE, owning or not. An owning (non-blittable) one is moved in; a
    # blittable one is a copy, which nobody else can observe, exactly as for a primitive
    # or a blittable struct. A `T&` here would be an implied MUTABLE REFERENCE: the
    # callee's writes would land in the caller's variable, and a temporary or a field
    # read through a const `_self` could not be passed at all.
    #
    # AN OWNING PARAM USED TO SPELL `T&&`, and that made a concrete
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
        return f"{lower_storage(t, u)} {p.name}", False
    # heap class / interface — owning by value; MODIFY `&` (the callee may rebind the
    # handle); a plain BORROW is a base POINTER.
    #
    # The borrow is not `const _ev_unique<T>&` — an OWNING handle by const-ref —
    # which is a category error: a borrow does not own what it observes. That form
    # makes two legal programs uncompilable. A concrete `_ev_unique<PersonSink>`
    # cannot be passed to a `Serializer` param (the only upcast on the handle is a
    # MOVE ctor, and a borrow must not move), and a borrowed element (`arr[i]`, a
    # REFERENCE local) cannot be passed at all. Both emit C++ clang rejects.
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
        # `by_ref` branch this arm once carried was proven dead —
        # zero `byref=1` params across 397 targets (kernel + every smoke + every
        # benchmark + every workspace member), then commented out and put through
        # the full suite green before removal.
        # Borrow-ABI unification: a BORROW of ANY heap class — String/ByteBuffer
        # included — is a pointer. A handle-ABI exemption (`const _ev_unique<T>&`)
        # would force a borrowing callee to demand an owning handle, which a
        # REFERENCE-bound argument cannot produce. Ownership TRANSFER keeps the
        # by-value handle (the `owns` branch above). The hand-written glue that reads
        # a borrowed String (`_cstr_from_string`/`_utf8_from_string`) has
        # `const String*` overloads to match.
        # NOTE `T*`, not `const T*` for an ORDINARY class. A `const
        # _ev_unique<T>&` would be const on the HANDLE, not on the pointee —
        # `operator->()` hands back a non-const `T*` — so a borrowed param can call the
        # instance's MODIFY methods (`serialize(Serializer s)` calls
        # `s->putString(…)`). Constifying an ordinary borrow's pointee would be a NEW
        # restriction.
        #
        # EXCEPTION — a handle-ABI class (String / ByteBuffer) is IMMUTABLE by the
        # text-type convention: it has NO MODIFY methods, so the NOTE's worry cannot
        # arise. Its borrow is therefore `const T*`. This is what lets a READ-ONLY
        # `=@` REFERENCE local (`const String*`) bind to it: a plain `T*` borrow would
        # drop the const and clang rejects it (a REFERENCE String fed to `INTO`). An
        # owning `.get()` (`String*`) and a value-reference `&name` still bind (adding
        # const is implicit); a mutable DynamicString is a distinct type, unaffected.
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
        # An owning array param transfers OWNERSHIP of the value container:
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
        # `by_ref` branch this arm once carried was proven dead —
        # zero `byref=1` params across 397 targets (kernel + every smoke + every
        # benchmark + every workspace member), then commented out and put through
        # the full suite green before removal.
        return f"const {lower_storage(t, u)}& {p.name}", True
    # primitive / struct / enum / optional / bare type-param — by-value or `&`.
    # A bare TYPE_PARAM `T` (non-REFERENCE — REFERENCE-T stubs above) takes the
    # "everything else" path: a class T
    # is move-only so the caller emits std::move at the call site, but the param
    # decl itself is by-value `T name` (the `owns` flag drives the call, not the
    # decl). MODIFY → `T& name`.
    # STATUS lowers to the `_EvStatus` value type — passed by value like a
    # primitive/enum (`&` under MODIFY): the "everything-else" arm.
    # A GROUP lowers to `std::variant` (EvGroup_X): by value like the others (a
    # variant of owned members is move-only, so the caller emits std::move — the
    # `owns` flag drives the call, not the decl). MODIFY → `EvGroup_X& name`.
    if t.kind is TypeKind.TYPE_PARAM and not getattr(p, "owns", False):
        # A bare, non-owning type-param param is a READ-ONLY BORROW, so it
        # takes the borrow form like every other borrow. This is the third and last
        # path that lowers a bare `K key`; the pure-virtual slot already said
        # `_ev_borrow_t<K>`, and a by-value form here would have the caller hand
        # over an owning value the callee cannot accept (`Dictionary.insertCopy`).
        #
        # It also removes the *Copy DOUBLE clone by construction. `insertCopy` /
        # `appendCopy` / `pushCopy` would otherwise get `_ev_duplicate(x)` at the call
        # site AND clone again internally. With a borrow there is nothing to duplicate
        # at the call site; the internal DUPLICATE is the single, intended copy.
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
        # `by_ref` branch this arm once carried was proven dead —
        # zero `byref=1` params across 397 targets (kernel + every smoke + every
        # benchmark + every workspace member), then commented out and put through
        # the full suite green before removal.
        return f"{lower_storage(t, u)} {p.name}", False
    # LAMBDA param (I.F.v) → C++20 abbreviated `auto name`. A non-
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
    """Does:    lowers an EMPTY-able (OPTIONAL) type to C++.
    When:    lower_storage, for an OPTIONAL-kind type.
    Expects: inner: the wrapped ResolvedType. u: the type universe.
    Returns: the owning handle for a class or interface (nullptr is EMPTY);
             `_ev_optional_t<T>` for a type parameter; `std::optional<storage>` for a
             primitive, struct or enum.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from lower_storage propagates.
    """
    head = inner.head
    if head.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
        return _owning_handle(inner, u)  # _ev_unique<Foo> (nullptr=NONE)
    if head.kind == TypeKind.TYPE_PARAM:
        return f"_ev_optional_t<{head.nominal.name}>"
    return f"std::optional<{lower_storage(inner, u)}>"  # prim/struct/enum


def _owning_handle(t: ResolvedType, u: TypeUniverse) -> str:
    """Does:    spells the owning handle of a heap class or interface: `_ev_shared<T>` for a
             shared-eligible class, else `_ev_unique<T>`, with type arguments if
             parametric.
    When:    lower_storage, for CLASS and INTERFACE; _lower_optional.
    Expects: t: the class or interface ResolvedType. u: the type universe, which answers
             shared-eligibility.
    Returns: the handle type; each type argument is lowered with lower_storage.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from lower_storage propagates.
    """
    owner = "_ev_shared" if u.is_shared_eligible(t.nominal) else "_ev_unique"
    if t.args:
        args = ", ".join(lower_storage(a, u) for a in t.args)
        return f"{owner}<{_qualified(t.nominal, u)}<{args}>>"
    return f"{owner}<{_qualified(t.nominal, u)}>"


def lower_class_name(t: ResolvedType, u: TypeUniverse) -> str:
    """Does:    spells a bare class name with its template arguments, no handle.
    When:    lower_storage, for a value class; lower_reference, lower_param, lower_base;
             the emitter's `new`/CREATE targets, catch types, returns and operators
             (emitter/call_core, decl_class, decl_method, expr_operator, reference,
             stmt_return).
    Expects: t: the class ResolvedType. u: the type universe.
    Returns: `Name<args>`, each argument lowered with lower_storage; the qualified name
             alone when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from lower_storage propagates.
    """
    if t.args:
        args = ", ".join(lower_storage(a, u) for a in t.args)
        return f"{_qualified(t.nominal, u)}<{args}>"
    return _qualified(t.nominal, u)


def lower_base(t: ResolvedType, u: TypeUniverse) -> str:
    """Does:    spells an EXTENDS / IMPLEMENTS edge (`IrClass.extends_resolved`,
             `.implements_resolved`, `IrInterface.extends_resolved`) as the C++ base it
             names: `Comparable<Ranked>`, `Comparable<Crate<_ev_unique<Tag<int32_t>>>>`.
    When:    emitter/decl_class and emitter/decl_interface_enum, writing base lists and
             lens tables; emitter/expr_index_create and emitter/stmt_assign.
    Expects: t: the edge's ResolvedType. u: the type universe.
    Returns: the qualified name, with `<args>` when it has type arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from lower_storage propagates.

    A TOP-LEVEL argument that is a class, interface or value class is the bare
    class name (`lower_class_name`), because the base's own methods take `T other`
    as `const T*` and a concrete override spells its parameter the same way — so
    `T` must be the class, never its owning handle. Everything else, and every
    argument BELOW the top level, is `lower_storage`: inside `Crate[Tag[int32]]`,
    `Tag[int32]` is Crate's element, stored as `_ev_unique<Tag<int32_t>>`, which is
    exactly how a parameter of that type lowers. Using one lowering for both is
    what makes the override match. The emitter used to rebuild this by
    re-splitting the fused C++-spelled string, which lowered only the top level
    and tore nested argument lists apart on their commas.
    """
    if not t.args:
        return _qualified(t.nominal, u)
    args = ", ".join(
        lower_class_name(a, u)
        if a.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS)
        else lower_storage(a, u)
        for a in t.args
    )
    return f"{_qualified(t.nominal, u)}<{args}>"


# Modules whose types are never written with a module qualifier: the kernel (in scope
# everywhere through `using namespace ENVZN`), the language and template markers, and
# FOREIGN handles; None and "" mean no module was recorded.
_UNQUALIFIED_MODULES = frozenset({None, "", "ENVZN", "<language>", "<template>", "FOREIGN"})


def cxx_qualifier(tid: TypeId, u: TypeUniverse) -> "str | None":
    """Does:    gives the C++ qualifier a TypeId needs where `u`'s code is emitted.
    When:    _qualified; the emitter's _spelled (call_args) and enum-case references
             (expr_ref).
    Expects: tid: the TypeId. u: the universe of the unit being emitted, whose
             `home_module` is the namespace that unit renders in.
    Returns: `module` for a type of another, non-kernel module; then `::` and the
             declared NAMESPACE / CONVERSIONS host when `tid.namespace` names one; None
             when neither applies.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The qualifier is derived from the declaration's own identity: `namespace` is never
    a copy of the module, so a module-qualified reference and its declaration carry
    the same TypeId and are spelled alike.
    """
    parts: list[str] = []
    module = tid.module
    if module and module not in _UNQUALIFIED_MODULES and module != getattr(u, "home_module", ""):
        parts.append(module)
    if tid.namespace:
        parts.append(tid.namespace)
    return "::".join(parts) if parts else None


def _qualified(tid: TypeId, u: TypeUniverse) -> str:
    """Does:    spells a TypeId as C++: `module::Name`, `Host::Name`, or the bare name.
    When:    lower_storage, _owning_handle, lower_class_name, lower_base, lower_reference;
             emitter/stmt_control, for error and singleton types.
    Expects: tid: the TypeId. u: the universe of the unit being emitted.
    Returns: the name, qualified by cxx_qualifier when it gives one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    q = cxx_qualifier(tid, u)
    return f"{q}::{tid.name}" if q else tid.name


def _group_cpp(name: str) -> str:
    """Does:    spells a GROUP's C++ type.
    When:    lower_storage, for GROUP; emitter/decl_interface_enum, declaring the
             group's `std::variant`.
    Expects: name: the GROUP's name.
    Returns: `EvNumeric` for `Numeric`, else `EvGroup_<name>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "EvNumeric" if name == "Numeric" else f"EvGroup_{name}"


def _dim_cpp(d: Dim, u: TypeUniverse) -> str:
    """Does:    spells one array extent as a C++ constant expression.
    When:    lower_storage, for `T[N]`; emitter/decl_class and emitter/stmt_assign.
    Expects: d: the Dim. u: the type universe (unused).
    Returns: the literal extent, or the CONSTANT that names it.
    Mutates: nothing.
    Fails:   never.
    Errors:  AssertionError when the Dim carries neither a value nor a constant name: a
             compiler bug, never a user error.
    """
    if d.value is not None:
        return str(d.value)
    assert d.const_name is not None, "Dim carries neither value nor const_name"
    return d.const_name


def _cxx_reserved_cpp(t: ResolvedType, u: TypeUniverse) -> str:
    """Does:    spells a `_cxx*` reserved type (a kernel-internal C++ helper type).
    When:    lower_storage, for CXX_RESERVED.
    Expects: t: the reserved ResolvedType. u: the type universe, for type arguments.
    Returns: `ENVZN::_cxx_setiter<T>` for `_cxxsetiter` with an argument,
             `ENVZN::_cxx_mapiter<K, V>` for `_cxxmapiter` with two; otherwise the
             mutex/condvar entry of the fixed table, or the name itself when it has none.
    Mutates: nothing.
    Fails:   never; an unknown name is returned unchanged.
    Errors:  none of its own; an error from lower_storage propagates.
    """
    name = t.nominal.name
    if name == "_cxxsetiter" and t.args:
        return f"ENVZN::_cxx_setiter<{lower_storage(t.args[0], u)}>"
    if name == "_cxxmapiter" and len(t.args) == 2:
        return f"ENVZN::_cxx_mapiter<{lower_storage(t.args[0], u)}, {lower_storage(t.args[1], u)}>"
    return _CXX_RESERVED_CPP.get(name, name)


# ── the ALWAYS-PRESENT built-in value types ───────────────────────────────────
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
    """Does:    lists the always-present built-in value types (`String`, `ByteBuffer`, ...)
             by name.
    When:    is_lazy_always_present, on every call.
    Expects: nothing.
    Returns: the names, from primitives.always_present_type_names().
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A FUNCTION, not a module-level snapshot: the kernel inventory that answers this is
    published per build, after import, so binding the value at import time would freeze
    an empty set.
    """
    return primitives.always_present_type_names()


def is_lazy_always_present(t: ResolvedType) -> bool:
    """Does:    tests whether a type is an OWNING field of an always-present built-in value
             type, the kind `_ev_lazy` materialises as `""` on first read.
    When:    emitter/decl_class, declaring a field; emitter/expr_ref, reading one.
    Expects: t: a ResolvedType, or None.
    Returns: True for a bare, non-parametric, non-REFERENCE CLASS whose name is
             always-present; False otherwise, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        t is not None
        and t.kind is TypeKind.CLASS
        and t.ref_shape is RefShape.NONE
        and t.decl is not None
        and t.decl.name in _ALWAYS_PRESENT()
        and not t.args
    )


# the C type a native array points at across a FOREIGN BIND. It lives in
# common/primitives, because the analyzer's C catalog check reads it too.
ffi_c_pointee = primitives.ffi_c_pointee
