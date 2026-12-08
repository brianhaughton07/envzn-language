# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/expr_index_create.py — ExprIndexCreateMixin — CREATE / subscript emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.cxx_emit import names as nm
from compiler.cxx_emit import type_lowering as tl
from compiler.common.resolved_type import RefShape, TypeKind, ValueShape
from compiler.evir import shape_queries as sq
from compiler.evir import nodes as ir
from compiler.cxx_emit.emitter.constant_tables import is_c_cells


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class ExprIndexCreateMixin(_MixinBase):
    def _e_IrIdentityThroughLens(self, e):
        """Does:    emits the lens's static Identity re-named from the object's tag
                 (`ENVZN::_ev_identity_through`, EV_helpers.hpp).
        When:    emit_expr, through node_lowering's IrIdentityThroughLens delegate.
        Expects: e: an IrIdentityThroughLens whose subject build_ir stamped OWNING
                 (`_ev_unique<T>`) or BORROW (`T*`).
        Returns: the call text, reading the tag through the subject's pointer (`.get()` of an
                 owning handle). Every lens is the object's own address, its first word the
                 tag.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when the subject's value shape is neither OWNING nor BORROW: a
                 compiler bug, never a user error.
        """
        lens = tl.lower_base(e.lens, self.u)
        # An object through a class or interface lens: build_ir stamped it OWNING
        # (`_ev_unique<T>`, its pointer is `.get()`) or BORROW (`T*`). Every lens is
        # the object's own address, its first word the tag.
        shape = getattr(e.subject, "value_shape", None)
        assert shape in (ValueShape.OWNING, ValueShape.BORROW), (shape, e.subject)
        ptr = self.emit_expr(e.subject)
        if shape is ValueShape.OWNING:
            ptr = f"({ptr}).get()"
        return (
            f"ENVZN::_ev_identity_through({self.emit_expr(e.static)}, "
            f"::ev_tag_of({ptr}), &{lens}::_ev_type)"
        )

    def _e_IrStaticValue(self, e):
        """Does:    emits a value built once and read by reference as the
                 call of its accessor, `ENVZN::_ev_static_<key>()`, which returns `const T&`.
        When:    emit_expr, through node_lowering's IrStaticValue delegate.
        Expects: e: an IrStaticValue with a key, a type and a value.
        Returns: the accessor call.
        Mutates: on the first use of a key in this emission, records `(storage type, value
                 text)` in `_static_values`, which the file assembly reads.
        Fails:   never.
        Errors:  none of its own; an error emitting the value propagates.

        The recorded definition is a function-local `static const T`, built on first call, and
        the file assembly (`static_value_block`) places every recorded definition at namespace
        scope before the first declaration that could use one. Each definition sits under an
        `EV_STATIC_<key>` guard, so a header and a source that both carry it, or a dependency's
        header and this file, define it once per translation unit; being `inline`, the linker
        keeps one per image. It lives in `namespace ENVZN` because both sides of a module
        boundary must name the same function, and the type it holds is a kernel type.
        """
        if e.key not in self._static_values:
            from compiler.cxx_emit import type_lowering as tl

            t = tl.lower_storage(e.type, self.u)
            self._static_values[e.key] = (t, self.emit_expr(e.value))
        return f"ENVZN::_ev_static_{e.key}()"

    def _e_IrFormatObject(self, e):
        """Does:    emits the FormatArgument of a handle: null is
                 ABSENT, an object whose class implements Formattable is FORMATTABLE (borrowed
                 as Formattable), anything else UNKNOWN.
        When:    emit_expr, through node_lowering's IrFormatObject delegate.
        Expects: e: an IrFormatObject naming the FormatArgument type, its kind enum, the
                 Formattable interface and the value.
        Returns: `FA(ABSENT)` for a NONE literal; `FA(UNKNOWN)` for an array (never null, never
                 Formattable); a null test for a FOREIGN_TYPE value (`tests_object` false);
                 else an immediately-invoked lambda over the borrowed pointer that tests null,
                 then, for a class or interface, the object's tag against Formattable at run
                 time, or, for a value class whose lens closure holds Formattable, returns it
                 as Formattable outright.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the value propagates.

        An OBJECT (class or interface held) is asked through its tag, since a lens
        may hold any class; the lens is the object's own address, so the borrow is a cast
        through `void*`. A VALUE CLASS has no tag and no subclass, so whether it is Formattable
        is a compile-time fact. The RTTI test (`dynamic_cast` guarded by `is_polymorphic_v`)
        it replaced is gone.
        """
        from .call_args import _spelled

        fa = self._ty(e.type)
        k = self._ty(e.kind_enum)
        v = e.value
        if isinstance(v, ir.IrNone):
            return f"{fa}({k}::ABSENT)"
        vt = getattr(v, "type", None)
        inner = vt.inner if (vt is not None and vt.kind is TypeKind.REFERENCE) else vt
        if inner is not None and inner.kind in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        ):
            return f"{fa}({k}::UNKNOWN)"  # an array is never null, and never Formattable
        if not e.tests_object:
            # A FOREIGN_TYPE value: the C pointer itself, compared and never borrowed.
            return f"(({self.emit_expr(v)}) == nullptr ? {fa}({k}::ABSENT) : {fa}({k}::UNKNOWN))"
        ptr = self._emit_borrow_arg(v)
        f = _spelled(e.formattable.decl, self.u)
        # An OBJECT (class or interface held) is asked through its tag, at
        # run time, since a lens may hold any class; the lens is the object's own
        # address, so the borrow is a cast through `void*`. A VALUE CLASS has no tag
        # and no subclass: whether it is Formattable is a compile-time fact, its
        # lens closure. Anything else is UNKNOWN, as before.
        if inner is not None and inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
            test = (
                f"if (::ev_is(::ev_tag_of(__ev_p), &{f}::_ev_type)) {{ return {fa}("
                f"static_cast<const {f}*>(static_cast<const void*>(__ev_p))); }} "
            )
        elif (
            inner is not None
            and inner.kind is TypeKind.VALUE_CLASS
            and self._value_class_has_lens(inner, e.formattable.decl)
        ):
            test = f"return {fa}(static_cast<const {f}*>(__ev_p)); "
        else:
            test = ""
        return (
            f"([&](const auto* __ev_p) -> {fa} {{ "
            f"if (__ev_p == nullptr) {{ return {fa}({k}::ABSENT); }} "
            f"{test}return {fa}({k}::UNKNOWN); }})({ptr})"
        )

    def _value_class_has_lens(self, t, iface_tid) -> bool:
        """Does:    tests whether value class `t` implements `iface_tid`, by its stamped lens
                 closure.
        When:    _e_IrFormatObject, for a value-class value.
        Expects: t: a value class's ResolvedType. iface_tid: the interface's TypeId.
        Returns: True when the closure holds the interface's symbol, else False.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when the class is not in this build's world or has no lens
                 closure: a compiler bug, never a user error.
        """
        from compiler.common.method_symbol import type_owner_symbol, type_symbol

        cls = self._class_node(t.decl) if t.decl is not None else None
        assert cls is not None and cls.lens_closure is not None, f"value class {t} not in the world"
        want = type_owner_symbol(iface_tid)
        return any(type_symbol(e) == want for e in cls.lens_closure)

    def _array_alloc_args(self, args) -> str:
        """Does:    shapes the arguments of an array allocation for the native array's three INITs.
        When:    _e_IrCreate (the expression form) and _s_IrLet (the declaration form).
        Expects: args: the CREATE's argument IR expressions.
        Returns: the arguments joined by ", ": `CREATE(n)` passes the capacity as
                 `int64_t(n)`, so a literal `0` cannot also read as the copy INIT's null
                 pointer; an array argument passes as itself.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        `CREATE(source)` never arrives here: build_ir lowers the copy as `DUPLICATE source`
        (the element-wise copy the native array's copying INIT also makes), so the array arm
        is not reached.
        """
        arrays = (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)

        def is_source(a) -> bool:
            """Does:    tests whether an allocation argument is a source array to copy.
            When:    one, for each argument.
            Expects: a: an argument IR expression.
            Returns: True when its type, or the first type argument of a REFERENCE, is a 1-D or
                     fixed array; else False.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            t = getattr(a, "type", None)
            if t is not None and t.kind is TypeKind.REFERENCE and t.args:
                t = t.args[0]
            return t is not None and t.kind in arrays

        def one(a) -> str:
            """Does:    emits one allocation argument.
            When:    _array_alloc_args, for each argument.
            Expects: a: an argument IR expression.
            Returns: the array as emitted for a source array (not reached, as build_ir lowers a
                     copy as DUPLICATE); else `int64_t(<arg>)`.
            Mutates: nothing.
            Fails:   never.
            Errors:  none of its own; an error emitting the argument propagates.
            """
            if is_source(a):
                return self.emit_expr(a)  # build_ir lowers a copy as DUPLICATE; not reached
            return f"int64_t({self.emit_expr(a)})"

        return ", ".join(one(a) for a in args)

    def _e_IrCreate(self, e):
        """Does:    emits `CREATE T(args)`: a value array through its own constructor, a struct or
                 value class as `T(args)`, a heap class or interface through
                 `make_ev_unique` / `make_ev_shared`.
        When:    emit_expr, through node_lowering's IrCreate delegate.
        Expects: e: an IrCreate with its class, resolved type, type arguments and `arg_ops`.
        Returns: the C++ expression. A value array: `Arr(<capacity or source>)`. A
                 `CREATE String("literal")`: the literal itself. A type parameter:
                 `ENVZN::_ev_construct<H>(args)`. A struct or value class:
                 its namespace-qualified value constructor. A heap class or interface:
                 `make_ev_shared<T>` for a shared-eligible class, else `make_ev_unique<T>`. Any
                 other dependency type: a value constructor.
        Mutates: nothing of its own; the argument emitter may.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        Each argument takes the ownership op normalize_arg_ops stamped (`arg_ops`) against the
        resolved INIT parameter. When several INITs share the arity, each primitive argument is
        pinned to its resolved parameter type, so the choice is Envzn's, not clang's ranking.
        A dependency class is namespace-qualified; a kernel class is not.
        """
        # CREATE T(args): struct / value-class → plain `T(args)` value ctor;
        # heap class / interface → `make_ev_unique<T>(args)` (or make_ev_shared
        # for a shared-eligible T). DEFERRED (surface as
        # DIFF, not silently wrong): boundary-POD aggregate-init `T{args}`, and
        # the std::move/clone arg shaping for owned class-handle args into ctors
        # (the common primitive/literal-arg case emits plainly here).
        # A was-shortcut CREATE whose resolved type is a value-array
        # (`arr = CREATE(n)` in expression position) constructs the EvArray with
        # the capacity hint — `EvArray<char8_t>(n)` — NOT the element type's ctor
        # (`char8(n)`, which clang rejects). Mirrors the VarDecl storage-capacity
        # path (_s_IrLet); covers the assignment form the declaration path missed.
        if e.type is not None and e.type.kind in (
            TypeKind.ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.FIXED_ARRAY,
        ):
            arr_t = self._ty(e.type)
            # A REFERENCE-returning call in this VALUE slot derefs, as it does
            # in `_s_IrLet` and the assignment arm. Array CREATE emits its args
            # through a bare `emit_expr` — no param to consult — so
            # `CREATE(other->data())`, where `data()` RETURNS REFERENCE binary[],
            # handed the constructor a `const EvArray<binary>*` and clang
            # rejected the functional-style cast. Same deref, third context.
            # ...AND A REFERENCE *BINDING* DEREFS FOR THE SAME REASON.
            # The test was `_returns_ref_value` alone — a reference-returning CALL —
            # which missed the other two producers of the identical C++ pointer: a
            # `REFERENCE T[]` PARAMETER and a `=@`-bound REFERENCE LOCAL. Both became
            # pointers when `REFERENCE T[]` joined the borrow ABI, so
            # `INIT(REFERENCE char32[] origin) { .data := CREATE(origin) }` emitted
            # `EvArray<char32_t>(origin)` — a functional-style cast from a pointer.
            # Keyed on the ARG's REFERENCE type rather than on how it was produced,
            # so all three sources answer alike.
            return f"{arr_t}({self._array_alloc_args(e.args)})"
        name = e.cls.name
        # `CREATE String(<string literal>)` double-constructs. The literal
        # ARG already lowers to a full String handle — `make_ev_unique<String>(
        # _ValueArray<char32_t>{...})` — and the general heap-class path below wraps
        # it in ANOTHER `make_ev_unique<String>(...)`. A String built from a single
        # string literal IS that literal, so emit it directly and drop the redundant
        # outer construction. (`String s = "hello"` and `CREATE String("hello")` now
        # lower identically.)
        if name == "String" and len(e.args) == 1 and isinstance(e.args[0], ir.IrStringLit):
            return self.emit_expr(e.args[0])
        type_args = ""
        if e.type_args:
            type_args = "<" + ", ".join(self._ty(t) for t in e.type_args) + ">"
        # CREATE args shaped by the resolved INIT params
        # (_emit_call_arg_with_param): an owning move-only lvalue transfers into the
        # ctor → std::move, but ONLY when the target init param TAKES ownership
        # (owns) or its shape is unknown (struct/dep — keep the prior transfer).
        # A resolved NON-move (borrow) init param suppresses the move (no
        # owning-local-into-borrow over-move, e.g. make_ev_unique<File>(path)).
        iparams = self._init_params(e)
        # When several same-arity inits exist, the C++ constructor is ambiguous
        # and C++'s ranking (int->bool beats int->Number) can pick a DIFFERENT init than
        # Envzn resolved. Pin each primitive arg to its resolved param type so the choice
        # is ours, not clang's. Unambiguous CREATEs emit byte-identically.
        _pin = self._init_needs_pin(e)
        # `IrCreate.arg_ops` carries the stamped per-argument ownership op — the
        # portable decision `normalize_arg_ops` makes, which `_emit_create_arg`
        # used to re-derive here in the backend.
        _ops = getattr(e, "arg_ops", ()) or ()

        def _carg(i, a):
            """Does:    emits one CREATE argument for its INIT parameter.
            When:    _e_IrCreate, for each argument.
            Expects: i: the argument's position. a: the argument IR expression.
            Returns: _emit_create_arg's text for the argument, its parameter and its stamped op,
                     pinned to the parameter's type when the INIT is ambiguous.
            Mutates: nothing of its own.
            Fails:   never.
            Errors:  none of its own; an error emitting the argument propagates.
            """
            _p = iparams[i] if (iparams is not None and i < len(iparams)) else None
            _op = _ops[i] if i < len(_ops) else None
            out = self._emit_create_arg(a, _p, _op)
            if _pin and iparams is not None and i < len(iparams):
                out = self._pin_create_arg(out, iparams[i], a)
            return out

        args = ", ".join(_carg(i, a) for i, a in enumerate(e.args))
        cls = e.cls
        # `CREATE H()` where H is a TYPE PARAMETER. A type param binds to the
        # STORAGE SHAPE, not the class — for a regular class H is `_ev_unique<X>`, so a
        # plain `H(args)` calls the HANDLE's default constructor and yields the EMPTY
        # handle: no object is allocated, and the first call through it dereferences null
        # and SEGFAULTS. Every step is well-typed, so it compiled and linked cleanly,
        # which is what made it dangerous. `_ev_construct<H>` builds the OBJECT and
        # re-wraps it in whatever shape H actually is, so one lowering is correct for both
        # value-classes (H is the class) and handle-backed classes (H is _ev_unique<X>).
        #
        # The IR says when H is a type parameter: build_ir stamps the node's type
        # TYPE_PARAM. A METHOD type parameter (`METHOD make[T](...)`) is never
        # in `_cur_class_tparams`, so keying on that name list alone sent its
        # `CREATE T()` down the plain `T()` path and built the empty handle again.
        # The name test stays for a class parameter whose node a path
        # leaves unstamped.
        if name in (getattr(self, "_cur_class_tparams", ()) or ()) or (
            e.type is not None and e.type.kind is TypeKind.TYPE_PARAM
        ):
            return f"ENVZN::_ev_construct<{name}>({args})"
        # Namespace-qualify an explicit-dep class (`make_ev_unique<evTest::
        # TestRunner>()`) but NOT the kernel (`make_ev_unique<AtomicInt32>` bare).
        ns = tl.cxx_qualifier(cls, self.u) or self._wrap_namespace(
            name, include_kernel=False, module=cls.module
        )
        qname = f"{ns}::{name}" if ns else name
        if cls in self.u.structs or self.u.is_value_class(cls):
            return f"{qname}{type_args}({args})"
        # Heap class / interface — local universe OR a dep class (the universe
        # holds only local types, so a dep class falls here via its resolved
        # CLASS/INTERFACE kind).
        is_heap = (
            cls in self.u.classes
            or cls in self.u.interfaces
            or (
                e.type is not None
                and not e.type.is_wrapper
                and e.type.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            )
        )
        if is_heap:
            factory = "make_ev_shared" if self.u.is_shared_eligible(cls) else "make_ev_unique"
            return f"{factory}<{qname}{type_args}>({args})"
        return f"{qname}{type_args}({args})"  # struct/value-class dep / unknown → value ctor

    # ── the ARRAY STORAGE SEAM ────────────────────────────────────────────────
    # Every site that needs a value array's raw backing goes through these two,
    # so the spelling lives in ONE place. Today they emit `.data()` — the
    # accessor the hand-written `_ValueArray` template has to expose, because an
    # opaque C++ type gives the emitter no other way in.
    #
    # After the veneer swap that accessor GOES AWAY and is not replaced: a
    # veneer's storage IS its own synthesized fields, so the emitter writes
    # `(heap ? (T*)heap : _inl())` itself and the language stops handing out a
    # pointer to its internals. Flipping these two functions is that change; the
    # ~6 call sites do not move.
    def _arr_slot(self, recv: str, idx: str, elem=None) -> str:
        """Does:    spells one element of an array's backing, unchecked (no bounds branch).
        When:    _e_IrProvenReadAt, for a proven 1-D cell.
        Expects: recv: the array's C++ text. idx: the index's C++ text. elem: the element type
                 for a native array, or None (C's cells, or any other array).
        Returns: the native cell's proven form for a native array; else
                 `ENVZN::_ev_proven_at(recv, idx)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Routed through `ENVZN::_ev_proven_at` rather than spelled as `recv.data()[i]`. In an
        ordinary build the two are identical — the helper inlines to exactly that expression
        — but it gives every unchecked backing access a RUNTIME ORACLE: under
        `-DEV_VERIFY_ELISION` it re-evaluates `0 <= i < recv.length()` and counts violations
        (EV_numeric.hpp). That is the only way to catch an in-range claim that was wrong; a
        wrong one is an out-of-bounds READ — a memory-safety breach, not a wrong number — and
        no other gate can see it, because the emitted C++ stays perfectly valid.

        It was written for five call sites, not all of them analyzer PROOFS: HOTLOOP's proven
        subscript, FOR-IN iteration where the iterator already bounds the range
        (stmt_control), an element borrow `=@ arr[i]`, and the indexed-assign path. The oracle
        covered all of them — a structural guarantee was no more verified than an analyzer one
        until then. Today build_ir states every proven cell, and its one caller is
        _e_IrProvenReadAt.
        """
        if elem is not None:
            return self._native_cell(recv, idx, elem, "proven")
        return f"ENVZN::_ev_proven_at({recv}, {idx})"

    def _arr_base(self, recv: str, *, mutable: bool = False, elem=None) -> str:
        """Does:    spells an array's backing pointer itself, for bulk memory ops (memcpy) and
                 pointer arithmetic.
        When:    _base_of (call_core), for the memory intrinsics.
        Expects: recv: the array's C++ text. mutable: True for the writable accessor. elem: the
                 element type of a native array, or None.
        Returns: a native array's store block cast to its slot type; else `recv.data()`, or
                 `recv.mutable_data()` when `mutable`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if elem is not None:
            return f"static_cast<{tl._array_elem(elem, self.u)}*>(({recv}).store.data)"
        return f"{recv}.{'mutable_data' if mutable else 'data'}()"

    # ── A native array's per-site sequences ──────────────────────────────────────
    # `T[]` IS `NativeArray[T]`: its methods are Envzn, and what stays an IR node is
    # what each backend lowers in place over the store — the checked read, the
    # growing write, the proven cells. `Tc` is the slot type.
    def _native_elem(self, t):
        """Does:    finds the element of a native 1-D array type, through one REFERENCE.
        When:    the native-array sites across the emitter: _e_IrIndex, _storage_cell, the
                 proven cells, _s_IrAssign and _s_IrIndexAssign, the FOREIGN call paths and
                 memory intrinsics in call_core and call_args, _e_IrArrayLit, _e_IrFieldRead.
        Expects: t: a ResolvedType, or None.
        Returns: the element type of a `T[]` or SSO array; None for None and any other type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is None:
            return None
        if t.kind is TypeKind.REFERENCE:
            t = t.inner
        if t is not None and t.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
            return t.inner
        return None

    def _native_cell(self, recv: str, idx: str, elem, how: str) -> str:
        """Does:    spells one slot of a native array as an lvalue, by how the access was decided.
        When:    _e_IrIndex, _storage_cell, _arr_slot, _e_IrProvenWriteAt, _e_growable_cell_at,
                 and the FOREIGN call paths in call_core.
        Expects: recv: the array's C++ text. idx: the index's C++ text. elem: the element type.
                 how: "checked", "grow", "proven" or "write".
        Returns: the slot expression. "checked" (and any `how` not named here): 0 <= i <
                 length, else IndexOutOfBoundsError (I.J.i(f)). "grow": the growing write:
                 grow past `growAt` through the floor (an error past the size ceiling),
                 construct the slots up to `i` when the slot type needs constructing, and the
                 length becomes the high-water mark. "proven": `_ev_arr_proven_at`, since loop
                 elision proved `i` in range. "write": `_ev_arr_write_proven_at`, since C3-fill
                 proved `i` below capacity.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the element type propagates.
        """
        tc = tl._array_elem(elem, self.u)
        if how == "proven":
            return f"(*static_cast<{tc}*>(ENVZN::_ev_arr_proven_at(&({recv}).store, {idx}, sizeof({tc}))))"
        if how == "write":
            return f"(*static_cast<{tc}*>(ENVZN::_ev_arr_write_proven_at(&({recv}).store, {idx}, sizeof({tc}))))"
        if how == "grow":
            return (
                f"(*[&]() {{ auto&& _a = {recv}; const int64_t _i = {idx}; "
                f"if (_i < 0) {{ ENVZN::_value_array_throw_oob(_i, _a.store.length); }} "
                f"if (_i >= _a.store.growAt && ::ev_arr_grow_to_fit(&_a.store, _i + 1, "
                f"sizeof({tc}), alignof({tc})) < 0) {{ "
                f'ENVZN::_ev_math_throw("a native array cannot grow past the size ceiling"); }} '
                f"if constexpr (ENVZN::_ev_constructs_slot_v<{tc}>) {{ "
                f"for (int64_t _k = _a.store.length; _k <= _i; ++_k) {{ "
                f"::new ((void*)(static_cast<{tc}*>(_a.store.data) + _k)) {tc}(); }} }} "
                f"if (_i >= _a.store.length) {{ _a.store.length = _i + 1; }} "
                f"return static_cast<{tc}*>(_a.store.data) + _i; }}())"
            )
        return (
            f"(*[&]() {{ auto&& _a = {recv}; const int64_t _i = {idx}; "
            f"if (_i < 0 || _i >= _a.store.length) {{ "
            f"ENVZN::_value_array_throw_oob(_i, _a.store.length); }} "
            f"return static_cast<{tc}*>(_a.store.data) + _i; }}())"
        )

    def _e_IrElementRef(self, e):
        """Does:    emits a storage-array cell as a BORROW referent pointer: `_ev_ref_of(<cell>)`.
        When:    emit_expr, through node_lowering's IrElementRef delegate.
        Expects: e: an IrElementRef with its receiver and index.
        Returns: the `_ev_ref_of` call over _storage_cell's checked cell. A proven borrow is
                 `IrRefOf(IrProvenReadAt)`, never this node.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the receiver or index propagates.

        Taken through `_storage_cell`, the bounds-checked cell, not through `_arr_slot`, the
        UNCHECKED backing read, which this used on the stated ground that an element borrow is
        a structural guarantee. It is not: nothing proves the index of
        `REFERENCE T x =@ arr[k]` or `DUPLICATE arr[k]` in range, and with `k` past the end
        both read off the end of the buffer (a clean build, then exit 139).
        """
        # A proven borrow is `IrRefOf(IrProvenReadAt)`, never this node.
        return "_ev_ref_of(" + self._storage_cell(e.recv, e.index) + ")"

    def _storage_cell(self, recv_node, index_node) -> str:
        """Does:    spells one storage-array element as a checked lvalue, for a borrow.
        When:    _e_IrElementRef.
        Expects: recv_node: the array IR expression. index_node: the index, guarded or not.
        Returns: _c_cell's checked cell for C's cells (`T[N]`, a CONSTANT table); a native
                 array's checked cell; else `recv.at(i)`. A REFERENCE receiver is dereferenced
                 unless it is a value-reference variable.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the receiver or index propagates.

        Why not `recv[i]`: on a non-const array the subscript returned the `_Ref` WRITE PROXY,
        not the element, so anything that takes the element's address or deduces its type —
        `_ev_ref_of`, `_ev_borrow_of` — got the proxy instead (`_ev_borrow_t<…_ObjectArray…
        ::_Ref>`: the clang rejection in `OrderedArray.sort()`'s class arm). `at(i)` returns
        the element itself, keeps the receiver's constness (so a `MUTABLE REFERENCE` of a
        value-class cell stays writable), and is bounds-checked.
        """
        recv = self.emit_expr(recv_node)
        ot = getattr(recv_node, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            is_value_ref = (
                isinstance(recv_node, ir.IrVarRef)
                and nm.cxx_spelling(recv_node) in self._cur_ref_var_names
            )
            if not is_value_ref:
                recv = f"(*{recv})"
        idx = self.emit_expr(ir.unguarded(index_node))
        if is_c_cells(
            recv_node, getattr(self, "_cur_const_tables", ()), getattr(self, "_cur_owner", None)
        ):
            # `T[N]` is C's array of its cells: no `.at`, the checked cell.
            return self._c_cell(recv, idx)
        elem = self._native_elem(ot)
        if elem is not None:
            return self._native_cell(recv, idx, elem, "checked")
        return f"{recv}.at({idx})"

    @staticmethod
    def _c_cell(recv: str, idx: str) -> str:
        """Does:    spells one cell of a C array (`T[N]`, a CONSTANT table) as an lvalue, checked
                 against the array's extent.
        When:    _e_IrIndex and _storage_cell.
        Expects: recv: the array's C++ text. idx: the index's C++ text.
        Returns: an immediately-invoked lambda that throws through
                 `ENVZN::_value_array_throw_oob` out of range, dereferenced.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            f"(*[&]() {{ auto&& _c = {recv}; const int64_t _i = {idx}; "
            f"constexpr int64_t _n = (int64_t)std::extent_v<std::remove_reference_t<decltype(_c)>>; "
            f"if (_i < 0 || _i >= _n) {{ ENVZN::_value_array_throw_oob(_i, _n); }} "
            f"return &_c[_i]; }}())"
        )

    def _e_IrIndex(self, e, want_ptr: bool = False):
        """Does:    emits a subscript `recv[idx]`: a native array's checked cell or growing write, a
                 C array's checked cell, an `Array` wrapper's element or its pipe-XOR
                 `subscript()`, or a class's `__op_index__`.
        When:    emit_expr, through node_lowering's IrIndex delegate; _slot_ptr (want_ptr);
                 _subscript_deep_copy and _s_IrIndexAssign_body; tests/test_cxx_instances.py.
        Expects: e: an IrIndex. want_ptr: True to have an `Array` wrapper's value read return
                 the element pointer rather than the element.
        Returns: when this subscript is a native growing write's target, the marker
                 _s_IrIndexAssign set, in place of any text. Otherwise, a REFERENCE receiver
                 dereferenced first (not a value-reference variable or a reference to a
                 class): for `Array` or a subclass, `__op_index__` dereferenced for a value
                 read or `subscript(i)` whole for a pipe read; for String,
                 StringView, ByteBuffer or a class with `operator []`, `__op_index__`; for
                 C's cells, the checked cell; for a native array, the checked cell, or the
                 growing write when its guard is NON_NEGATIVE; for a STRUCT's `T[N]` field, a
                 checked cell; else a bare `recv[idx]`.
        Mutates: clears `_native_write_target`, so a subscript nested in this one reads; clears
                 `_native_grow_marker` when it hands the marker back.
        Fails:   never.
        Errors:  NotImplementedError for a native array subscript with no guard; an error
                 emitting the receiver or index propagates.
        """
        # `recv[idx]` — value/fixed/sbo array → bare `[idx]`; a class receiver
        # with `operator[]` (String/StringView/ByteBuffer or any __op_index__
        # class) → `recv{sep}__op_index__(idx)`; the Array wrapper →
        # `recv{sep}subscript(idx)`. (Multi-dim /
        # pipe-on-subscript / `(*X)`-strip carve-outs deferred → DIFF.)
        # This subscript alone is the write target; one nested in it reads.
        write_target = getattr(self, "_native_write_target", False)
        self._native_write_target = False
        marker = getattr(self, "_native_grow_marker", None)
        if write_target and marker:
            # The growing write is built by _s_IrIndexAssign around the value.
            self._native_grow_marker = None
            return marker
        recv = self.emit_expr(e.obj)
        idx = self.emit_expr(ir.unguarded(e.index))
        ot = getattr(e.obj, "type", None)
        # a REFERENCE-to-array/class receiver derefs before subscripting:
        # `(*got)[0]`. Peel the wrapper for the routing too. EXCEPT a value-
        # reference param (MUTABLE REFERENCE T[] → C++ `EvArray<T>&`, in
        # _cur_ref_var_names) is already value-form — subscript `buf[i]` directly.
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            is_value_ref = (
                isinstance(e.obj, ir.IrVarRef) and nm.cxx_spelling(e.obj) in self._cur_ref_var_names
            )
            inner = ot.inner
            # A REFERENCE-to-CLASS (Array/String wrapper) field is a raw pointer —
            # `recv->subscript(idx)` directly (the CLASS branch's `->` sep). Only a
            # REFERENCE-to-value-array/storage derefs `(*recv)[i]`.
            ref_to_class = inner is not None and inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            if not is_value_ref and not ref_to_class:
                recv = f"(*{recv})"
            ot = inner
        if (
            ot is not None
            and not ot.is_wrapper
            and ot.decl is not None
            and ot.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
        ):
            sep = self._receiver_sep(e.obj)
            nm_ = ot.decl.name
            # `Array` OR A SUBCLASS. The second of two places that
            # spelled this as `== "Array"` — `shape_queries.is_array_wrapper_index`
            # was the first, and fixing one alone changes nothing, because the
            # pipe temp for `IF arr[i] THEN` renders its subject through THIS
            # function. `OrderedArray[int32]` emitted `scores[2]` against an
            # `_ev_unique<OrderedArray<int32_t>>`, which has no `operator[]`;
            # the bounds-checked `subscript()` it inherits is what was wanted.
            if sq._is_array_wrapper_class(nm_):
                # The bounds-checked pipe-XOR `(REFERENCE T | STATUS)` →
                # `_EvTuple<const T*, _EvStatus>`. Returned WHOLE so a piped
                # subscript (`IF arr[i] THEN`, the pipe temp + STATUS slot) works;
                # the success-slot extraction (`_EvGet<0>`) for a value/reference
                # CONSUMPTION (call-arg, `=@`, member access) happens at each of
                # those sites — _e_IrIndex can't tell pipe from
                # value here.
                # Only a PIPE consumer reads that STATUS. A value read
                # takes the panicking `operator []` — the same `T*` / `const T*`
                # as the success slot, with the I.J.i(f) IndexOutOfBoundsError
                # where `subscript()` would hand back a null slot nobody checks.
                # The ELEMENT, as an lvalue like a value-array `recv[i]` — so a
                # comparison or an arithmetic operand reads the value, never the
                # address (`a[0] != b[0]` compared two pointers when this was the
                # bare pointer). `_slot_ptr` asks for the pointer itself.
                if not getattr(e, "pipe", False):
                    ptr = self._named_member_call(ot.decl, "__op_index__", recv, sep, idx, 1)
                    return ptr if want_ptr else f"(*{ptr})"
                return self._named_member_call(ot.decl, "subscript", recv, sep, idx, 1)
            if nm_ in ("String", "StringView", "ByteBuffer") or self._has_op_index(ot.decl.name):
                return self._named_member_call(ot.decl, "__op_index__", recv, sep, idx, 1)
        if is_c_cells(
            e.obj, getattr(self, "_cur_const_tables", ()), getattr(self, "_cur_owner", None)
        ):
            # A CONSTANT table or a fixed `T[N]` is C's array of its cells: its guard
            # is checked here against its extent (a proven cell is IrProvenReadAt).
            return self._c_cell(recv, self.emit_expr(ir.unguarded(e.index)))
        # A native array's coordinate carries build_ir's guard: IN_RANGE is the
        # checked cell, NON_NEGATIVE the growing write's (a write target only).
        elem = self._native_elem(ot)
        if elem is not None:
            g = e.index if isinstance(e.index, ir.IrIndexGuard) else None
            if g is None:
                raise NotImplementedError("a native array subscript with no guard")
            grow = g.check is ir.GuardCheck.NON_NEGATIVE
            return self._native_cell(
                recv, self.emit_expr(g.index), elem, "grow" if grow else "checked"
            )
        if (
            ot is not None
            and ot.kind is TypeKind.FIXED_ARRAY
            and isinstance(e.obj, ir.IrFieldRead)
            and getattr(getattr(e.obj.obj, "type", None), "kind", None) is TypeKind.STRUCT
        ):
            # A STRUCT's `T[N]` field is C's inline array when the STRUCT crosses to C
            # (EV_cstructs.h, 6a′), which carries no bounds check: check it here. The
            # C++ form keeps its checked operator[] (the `else` arm, unchanged).
            return (
                f"(*[&]() {{ auto&& _c = {recv}; const int64_t _i = {idx}; "
                f"if constexpr (std::is_array_v<std::remove_reference_t<decltype(_c)>>) {{ "
                f"constexpr int64_t _n = (int64_t)std::extent_v<std::remove_reference_t<decltype(_c)>>; "
                f"if (_i < 0 || _i >= _n) {{ ENVZN::_value_array_throw_oob(_i, _n); }} }} "
                f"return &_c[_i]; }}())"
            )
        return f"{recv}[{idx}]"

    def _e_IrLayoutOf(self, e):
        """Does:    emits `SIZE OF T` / `ALIGNMENT OF T`: C++ measures the slot type itself, so the
                 number is clang's own layout of what the array stores.
        When:    emit_expr, through node_lowering's IrLayoutOf delegate.
        Expects: e: an IrLayoutOf whose kind is "size" or the alignment kind.
        Returns: `sizeof(<slot type>)` for "size", else `alignof(<slot type>)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the type propagates.
        """
        op = "sizeof" if e.kind == "size" else "alignof"
        return f"{op}({tl._array_elem(e.of_type, self.u)})"

    def _e_IrArrayCell(self, e):
        """Does:    emits one slot of a native array's store, `static_cast<Tc*>(store.data)[i]`, Tc
                 the slot type, read, written or taken.
        When:    emit_expr, through node_lowering's IrArrayCell delegate.
        Expects: e: an IrArrayCell whose op is "get", "set" or "take".
        Returns: `get` (and any other op): that lvalue. `set`: a move-assignment into it, which
                 drops the old value (an all-zero slot drops as nothing); a slot at or past
                 the length is CONSTRUCTED instead when the slot type needs it; an N-D store's
                 cell is always assigned. `take`: the slot exchanged for an empty `Tc{}`,
                 yielding the old value.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.

        A slot past the length holds the floor's zero bytes, which are EMPTY for every element
        but a C++ class with a vtable or a value class held by value: that slot is not yet a
        value of it, so it is constructed, and only a live one assigned
        (I.J.vi). An N-D store has no length, so for now its cell is assigned (the TODO in
        the body).
        """
        tc = tl._array_elem(e.elem, self.u)
        slot = f"static_cast<{tc}*>(({self.emit_expr(e.store)}).data)[{self.emit_expr(e.index)}]"
        st = getattr(getattr(e.store, "type", None), "decl", None)
        if e.op == "set" and getattr(st, "name", None) == "EvNdArr":
            # TODO: an N-D store has no length — every cell is allocated (and
            # zeroed) up front — so it has no boundary between constructed and
            # unconstructed cells, and a polymorphic by-value element has no
            # place to be constructed. For now the N-D cell is assigned, not
            # constructed as in the 1-D rule below.
            return f"({slot} = {self.emit_expr(e.value)})"
        if e.op == "set":
            # A slot past the length holds the floor's zero bytes, which are EMPTY
            # for every element but a C++ class with a vtable or a value class held
            # by value: that slot is not yet a value of it, so it is CONSTRUCTED, and
            # only a live one assigned (I.J.vi).
            return (
                f"([&](auto&& _ev_v) -> {tc}& {{ auto& _ev_s = ({self.emit_expr(e.store)}); "
                f"const int64_t _ev_i = {self.emit_expr(e.index)}; "
                f"{tc}* _ev_c = static_cast<{tc}*>(_ev_s.data) + _ev_i; "
                f"if constexpr (ENVZN::_ev_constructs_slot_v<{tc}>) {{ if (_ev_i >= _ev_s.length) "
                f"{{ return *::new ((void*)_ev_c) {tc}(std::forward<decltype(_ev_v)>(_ev_v)); }} }} "
                f"return *_ev_c = std::forward<decltype(_ev_v)>(_ev_v); }}({self.emit_expr(e.value)}))"
            )
        if e.op == "take":
            # `type_identity_t`: `void*{}` is not C++ (a functional cast names no pointer)
            return f"std::exchange({slot}, std::type_identity_t<{tc}>{{}})"
        return f"({slot})"

    def _slot_ptr(self, e) -> str:
        """Does:    spells the element POINTER of a pipe-producing expression.
        When:    node_lowering's IrPipeSlotRef delegate, _emit_borrow_arg, _argop_materialize
                 and _subscript_deep_copy.
        Expects: e: a pipe-producing IR expression.
        Returns: `_EvGet<0>(<e>)`, the success slot of its tuple; but for an Array-wrapper
                 subscript in value position, _e_IrIndex's pointer, which already IS the
                 pointer (`operator []`).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting `e` propagates.
        """
        if sq.is_value_subscript(e):
            return self._e_IrIndex(e, want_ptr=True)
        return f"_EvGet<0>({self.emit_expr(e)})"

    # ── A fixed `T[M,N]`: C's array of its cells, its shape the type's own ──
    # No store to ask: the extents and strides are compile-time constants, so the
    # shape queries fold to integers, and fill, copy and the cell-wise operators are
    # one counted loop over the flat, column-major cells.
    # DEAD-CANDIDATE 2026-12-03 — _fixed_nd_type and _fixed_nd_strides have no caller in
    # compiler/, evc or tests; callers use type_lowering.fixed_nd_strides directly.
    # Remove after a clean full run:
    # @staticmethod
    # def _fixed_nd_type(t):
    #     """Does:    finds the FIXED_NDARRAY type of `t`, through one REFERENCE.
    #     When:    no caller in the compiler or its tests today; its callers were the fixed N-D
    #              helpers retired with the view switch.
    #     Expects: t: a ResolvedType, or None.
    #     Returns: the fixed N-D array type; None for anything else.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     if t is not None and t.kind is TypeKind.REFERENCE and t.inner is not None:
    #         t = t.inner
    #     return t if (t is not None and t.kind is TypeKind.FIXED_NDARRAY) else None
    #
    # @staticmethod
    # def _fixed_nd_strides(t) -> list:
    #     """Does:    gives the column-major strides of a fixed `T[M,N]`: axis 0 contiguous.
    #     When:    no caller in the compiler or its tests today; _e_IrMultiIndex and
    #              _e_IrProvenReadAt call type_lowering.fixed_nd_strides directly.
    #     Expects: t: a FIXED_NDARRAY type.
    #     Returns: type_lowering.fixed_nd_strides's strides.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     return tl.fixed_nd_strides(t)

    def _e_IrMultiIndex(self, e):
        """Does:    emits an N-D subscript `a[i, j, …]` as the cell at the column-major
                 offset, each coordinate checked against its own extent.
        When:    emit_expr, through node_lowering's IrMultiIndex delegate; _subscript_deep_copy
                 and _s_IrIndexAssign_body. One accessor serves read and write.
        Expects: e: an IrMultiIndex whose coordinates carry build_ir's guards.
        Returns: an immediately-invoked lambda, dereferenced: for a fixed `T[M,N]` (C's cells)
                 over constant extents and strides; for a runtime `T[,]` (NativeNdArray)
                 over the store's `dims` and `strides`. Out of range throws through
                 `_value_array_throw_oob`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the receiver or a coordinate propagates.
        """
        # `a[i, j, …]`: each coordinate carries build_ir's guard and is
        # checked against its own extent; the cell is the column-major offset. A
        # REFERENCE-to-ND receiver derefs first. One accessor serves read and write.
        recv = self._nd_recv(e.obj)
        coords = ", ".join(
            f"static_cast<int64_t>({self.emit_expr(ir.unguarded(ix))})" for ix in e.indices
        )
        rank = len(e.indices)
        ot = getattr(e.obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE and ot.args:
            ot = ot.inner
        if ot is not None and ot.kind is TypeKind.FIXED_NDARRAY:
            # A fixed `T[M,N]` is C's cells: the extents and strides are
            # constants, and every coordinate is checked against its extent.
            ext = tl.fixed_nd_extents(ot)
            strides = tl.fixed_nd_strides(ot)
            return (
                f"(*[&]() {{ auto&& _a = {recv}; const int64_t _c[] = {{{coords}}}; "
                f"static constexpr int64_t _d[] = {{{', '.join(map(str, ext))}}}; "
                f"static constexpr int64_t _s[] = {{{', '.join(map(str, strides))}}}; "
                f"int64_t _o = 0; for (int _k = 0; _k < {rank}; ++_k) {{ "
                f"if (_c[_k] < 0 || _c[_k] >= _d[_k]) ENVZN::_value_array_throw_oob(_c[_k], _d[_k]); "
                f"_o += _c[_k] * _s[_k]; }} return &_a[_o]; }}())"
            )
        tc = tl._array_elem(ot.inner, self.u) if ot is not None else "auto"
        # A runtime-extent `T[,]` is NativeNdArray[T]: each coordinate is
        # checked against its extent, and the cell is the column-major offset.
        return (
            f"(*[&]() {{ auto&& _a = {recv}; const int64_t _c[] = {{{coords}}}; "
            f"int64_t _o = 0; for (int _k = 0; _k < {rank}; ++_k) {{ "
            f"if (_c[_k] < 0 || _c[_k] >= _a.store.dims[_k]) "
            f"ENVZN::_value_array_throw_oob(_c[_k], _a.store.dims[_k]); "
            f"_o += _c[_k] * _a.store.strides[_k]; }} "
            f"return static_cast<{tc}*>(_a.store.data) + _o; }}())"
        )

    # ── the bounds build_ir states ───────────────────────────────────────────────
    def _e_IrIndexGuard(self, e):
        """Does:    emits a standalone guard (a hoisted check): the coordinate against its stated
                 extent, raising through `_value_array_throw_oob` (try-panic-recover N4).
        When:    emit_expr, through node_lowering's IrIndexGuard delegate. A subscript's own
                 guard is lowered by its access, never here.
        Expects: e: an IrIndexGuard with an index, an extent and a check.
        Returns: an immediately-invoked lambda yielding the coordinate; NON_NEGATIVE tests only
                 `_i < 0`, every other check tests both ends.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError when the guard names no extent; an error emitting an
                 operand propagates.
        """
        if e.extent is None:
            raise NotImplementedError("an IrIndexGuard outside its subscript names no extent")
        lo = "_i < 0" if e.check is ir.GuardCheck.NON_NEGATIVE else "_i < 0 || _i >= _n"
        return (
            f"([&]() {{ const int64_t _i = {self.emit_expr(e.index)}, "
            f"_n = {self.emit_expr(e.extent)}; "
            f"if ({lo}) {{ ENVZN::_value_array_throw_oob(_i, _n); }} return _i; }}())"
        )

    def _e_IrProvenReadAt(self, e):
        """Does:    emits a proven cell, read in place with no bounds branch; each form
                 re-checks under -DEV_VERIFY_ELISION.
        When:    emit_expr, through node_lowering's IrProvenReadAt delegate; _subscript_deep_copy
                 and _s_IrIndexAssign_body (a proven in-range overwrite).
        Expects: e: an IrProvenReadAt with its receiver and coordinates.
        Returns: for a fixed N-D array, `_ev_proven_at` at the constant-stride offset; for a
                 runtime N-D array, the store's `_ev_ndarr_proven_at`; for a 1-D array,
                 _arr_slot: C's cells through `_ev_proven_at`, a native array through
                 `_ev_arr_proven_at`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.
        """
        ot = getattr(e.obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE and ot.args:
            ot = ot.inner
        if len(e.indices) > 1 or (
            ot is not None and ot.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY)
        ):
            recv = self._nd_recv(e.obj)
            coords = ", ".join(f"static_cast<int64_t>({self.emit_expr(ix)})" for ix in e.indices)
            rank = len(e.indices)
            if ot is not None and ot.kind is TypeKind.FIXED_NDARRAY:
                strides = tl.fixed_nd_strides(ot)
                off = " + ".join(f"_c[{k}] * {st}" for k, st in enumerate(strides))
                return (
                    f"(*[&]() {{ auto&& _a = {recv}; const int64_t _c[] = {{{coords}}}; "
                    f"return &ENVZN::_ev_proven_at(_a, {off}); }}())"
                )
            tc = tl._array_elem(ot.inner, self.u) if ot is not None else "auto"
            return (
                f"(*[&]() {{ auto&& _a = {recv}; const int64_t _c[] = {{{coords}}}; "
                f"return static_cast<{tc}*>(ENVZN::_ev_ndarr_proven_at(&_a.store, _c, {rank}, "
                f"sizeof({tc}))); }}())"
            )
        recv = self._array_operand(e.obj)
        idx = self.emit_expr(e.indices[0])
        if is_c_cells(
            e.obj, getattr(self, "_cur_const_tables", ()), getattr(self, "_cur_owner", None)
        ):
            return self._arr_slot(recv, idx)
        return self._arr_slot(recv, idx, self._native_elem(ot))

    def _e_IrProvenWriteAt(self, e):
        """Does:    emits the C3-fill cell: `_ev_arr_write_proven_at`, no grow.
        When:    emit_expr, through node_lowering's IrProvenWriteAt delegate (the target of
                 _s_IrIndexAssign_body's C3-fill write).
        Expects: e: an IrProvenWriteAt on a native array.
        Returns: the native cell's "write" form, an lvalue.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.
        """
        return self._native_cell(
            self._array_operand(e.obj),
            self.emit_expr(e.index),
            self._native_elem(e.obj.type),
            "write",
        )

    def _array_operand(self, obj) -> str:
        """Does:    spells a 1-D array receiver as a VALUE expression.
        When:    _e_IrProvenReadAt and _e_IrProvenWriteAt.
        Expects: obj: the array IR expression.
        Returns: its C++ text; a REFERENCE local is dereferenced, a value-reference parameter
                 is already value-form (as `_e_IrIndex` routes).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting `obj` propagates.
        """
        recv = self.emit_expr(obj)
        ot = getattr(obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            is_value_ref = (
                isinstance(obj, ir.IrVarRef) and nm.cxx_spelling(obj) in self._cur_ref_var_names
            )
            if not is_value_ref:
                recv = f"(*{recv})"
        return recv

    def _nd_recv(self, obj) -> str:
        """Does:    spells an N-D receiver as a VALUE expression, shared by the subscript, the
                 proven cell and the array view, so they cannot disagree about when to deref.
        When:    _e_IrMultiIndex, _e_IrProvenReadAt and _e_IrArrayView.
        Expects: obj: the array IR expression.
        Returns: its C++ text; a REFERENCE local (`=@`) is dereferenced, a value-reference
                 parameter (`MUTABLE REFERENCE T[,]`) is already value-form and is not.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting `obj` propagates.
        """
        recv = self.emit_expr(obj)
        ot = getattr(obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            # Same carve-out the 1-D path above applies, and for the same reason:
            # a REFERENCE *local* (`=@`) is pointer-shaped and must deref, but a
            # reference PARAM (`MUTABLE REFERENCE T[,]` → C++ `EvNdArray<…>&`) is
            # already value-form. Derefing it emits `(*m)(i, j)` against a
            # reference — "indirection requires pointer operand" from clang.
            # `_cur_ref_var_names` is how the 1-D path tells the two apart; this
            # path never got the distinction, which made MUTABLE REFERENCE on an
            # N-D param unusable even once the parser allowed it.
            is_value_ref = (
                isinstance(obj, ir.IrVarRef) and nm.cxx_spelling(obj) in self._cur_ref_var_names
            )
            if not is_value_ref:
                recv = f"(*{recv})"
        return recv

    def _e_IrNdAlloc(self, e):
        """Does:    emits an implicit dense N-D allocation.
        When:    emit_expr, through node_lowering's IrNdAlloc delegate.
        Expects: e: an IrNdAlloc with its type and any extents.
        Returns: `T{}` for a fixed `T[M,N]` (the cells inline, every one zero: EMPTY);
                 for a runtime `T[m, n]`, NativeNdArray[T] built from its extents as int64;
                 for a bare `T[,]`, the empty array of its rank (_nd_empty).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an extent propagates.
        """
        # Implicit dense N-D construction. The runtime form passes its extents
        # to the heap ctor; the fixed form carries its extents in the TYPE
        # (`EvNdArray<elem, RANK, _FIXED, d0, d1, …>`), so it default-constructs
        # (inline storage, no args). Element-agnostic: the selector picks the
        # blittable or object backing, and construction is identical either way.
        cpp_ty = self._ty(e.type)
        if e.type is not None and e.type.kind is TypeKind.FIXED_NDARRAY:
            return f"{cpp_ty}{{}}"  # the cells inline, every one zero (EMPTY)
        # A runtime-extent `T[m, n]` is `NativeNdArray[T]` built from its extents, an
        # `int64[]` (the language's extent width). A bare `T[,]` states none, and
        # is the empty array of its type's rank: every extent zero.
        if not e.dims:
            return self._nd_empty(e.type)
        return self._nd_from_extents(
            e.type, [f"static_cast<int64_t>({self.emit_expr(d)})" for d in e.dims]
        )

    def _nd_from_extents(self, t, extents: list) -> str:
        """Does:    builds a runtime `T[,]` by NativeNdArray[T]'s INIT from `extents`.
        When:    _e_IrNdAlloc and _nd_empty.
        Expects: t: the N-D array type. extents: C++ int64 expressions, one per axis.
        Returns: an immediately-invoked lambda holding the extents as a `NativeArray[int64]`
                 for the length of the INIT, which borrows it.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        from compiler.cxx_emit.names import instance_identifier
        from .expr_literal import native_array_literal

        ext = "ENVZN::" + instance_identifier("ENVZN:NativeArray[int64]")
        lit = native_array_literal(ext, "int64_t", extents)
        return f"([&]() {{ auto _ev_ext = {lit}; return {self._ty(t)}(&_ev_ext); }}())"

    def _nd_empty(self, t) -> str:
        """Does:    builds the empty runtime `T[,]` of `t`'s rank: what a declaration or a field
                 with no extents holds until it is assigned (the old template's default).
        When:    _e_IrNdAlloc, and decl_init (_ctor_field_inits, _emit_init_link).
        Expects: t: the N-D array type.
        Returns: _nd_from_extents with one zero extent per axis, at least one.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._nd_from_extents(t, ["int64_t(0)"] * max(1, len(t.dims)))

    def _e_IrArrayView(self, e):
        """Does:    emits a fixed array's cells as a native array: a descriptor naming
                 the cells, with the extents of their type, as a temporary of the full
                 expression, read through the instance's pointer.
        When:    emit_expr, through node_lowering's IrArrayView delegate. build_ir decided it;
                 this only builds it.
        Expects: e: an IrArrayView whose cells are a fixed N-D or a fixed 1-D array, and whose
                 type is a REFERENCE of the instance.
        Returns: a `reinterpret_cast` to the instance's pointer (`const` unless the reference
                 is MUTABLE) over an `::EvNdArr` or `::EvArr` descriptor.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the cells propagates.

        It owns nothing — a REFERENCE runs no CLEANUP — and E2172 refuses every growth method
        on a fixed array, so it never frees or grows the cells.
        """
        ref = e.type
        mutable = ref is not None and ref.ref_shape is RefShape.MUTABLE
        ct = getattr(e.cells, "type", None)
        if ct is not None and ct.kind is TypeKind.REFERENCE and ct.args:
            ct = ct.args[0]
        cells = self._nd_recv(e.cells)
        # the instance is the cells' element's — whether the slot spelled it `T[,]` or,
        # inside the native arrays' bodies, as the instance itself
        if ct is not None and ct.kind is TypeKind.FIXED_NDARRAY:
            inst = tl.native_nd_instance(ct)
            ext, strides = tl.fixed_nd_extents(ct), tl.fixed_nd_strides(ct)
            desc = (
                f"::EvNdArr{{(void*)&({cells})[0], {tl.fixed_nd_count(ct)}, {len(ext)}, "
                f"{{{', '.join(ext)}}}, {{{', '.join(strides)}}}}}"
            )
            struct = "::EvNdArr"
        else:
            inst = tl.native_array_instance_of(ct.inner)
            n = "(int64_t)std::extent_v<std::remove_reference_t<decltype(" + cells + ")>>"
            desc = f"::EvArr{{(void*)&({cells})[0], {n}, {n}, {n}}}"
            struct = "::EvArr"
        held = f"static_cast<const {struct}&>({desc})"
        if mutable:
            return f"reinterpret_cast<{inst}*>(&const_cast<{struct}&>({held}))"
        return f"reinterpret_cast<const {inst}*>(&{held})"

    # DEAD-CANDIDATE 2026-12-04 — IrNdWiden has no producer: build_ir lowers a widen to the
    # view's clone(). Remove after a clean full run:
    # def _e_IrNdWiden(self, e):
    #     """Does:    refuses an IrNdWiden: the fixed-to-runtime widening is no longer lowered
    #              here.
    #     When:    emit_expr, through node_lowering's IrNdWiden delegate; build_ir builds no such
    #              node since the view switch, which lowers the widen to the view's `clone()`.
    #     Expects: e: an IrNdWiden.
    #     Returns: nothing; it always raises.
    #     Mutates: nothing.
    #     Fails:   never quietly.
    #     Errors:  NotImplementedError, always. The code after the raise is unreachable.
    #     """
    #     # Fixed→spine widening: materialize a runtime spine from a fixed-shape
    #     # array. Both are dense and column-major, so the transcription is flat.
    #     #
    #     # This USED to be a hand-emitted lambda doing a raw `memcpy` over the two
    #     # `.data()` buffers. That was correct only for a blittable element: for an
    #     # owning handle it bit-copied the pointers while the source stayed alive and
    #     # destructed, so both arrays freed the same control block (ASan: heap-use-
    #     # after-free, kernel_probe/ndUnifyProbe/probe04.cpp).
    #     #
    #     # The transcription now belongs to the KERNEL — a converting constructor on
    #     # the dynamic form taking the fixed form, transcribing ELEMENT-WISE. One ctor
    #     # serves both columns of the 2x2 (for a blittable element the loop is a copy
    #     # the optimiser folds back into a memcpy), so the emitter just names the
    #     # target type and hands it the source. Relocate the cost inward.
    #     #
    #     # The dynamic form is `NativeNdArray[T]`, which has no converting
    #     # INIT, and the fixed form is C's array of its cells. So the widen builds the
    #     # instance from the fixed form's constant extents (its INIT zeroes every cell,
    #     # EMPTY) and copies the cells across element-wise, owning (`_ev_array_copy_elem`),
    #     # flat and column-major on both sides.
    #     raise NotImplementedError("IrNdWiden: build_ir lowers a widen to the view's clone()")
    #     # POSSIBLE DEAD-CANDIDATE — unreachable: everything below the raise never runs, and
    #     # build_ir builds no IrNdWiden (it lowers a widen to the view's `clone()`).
    #     from compiler.cxx_emit.names import instance_identifier
    #     from .expr_literal import native_array_literal
    #
    #     spine_ty = self._ty(e.type)
    #     src_t = e.value.type
    #     tc = tl._array_elem(src_t.inner, self.u)
    #     ext = "ENVZN::" + instance_identifier("ENVZN:NativeArray[int64]")
    #     lit = native_array_literal(
    #         ext, "int64_t", [f"static_cast<int64_t>({d})" for d in tl.fixed_nd_extents(src_t)]
    #     )
    #     # The source is read by cell (`_fixed_nd_cell`): a named fixed array, or a
    #     # clone or a cell-wise operator of one, which is never a C value of its own.
    #     return (
    #         f"([&]() {{ auto _ev_ext = {lit}; {spine_ty} _ev_w(&_ev_ext); "
    #         f"for (int64_t _k = 0; _k < {tl.fixed_nd_count(src_t)}; ++_k) "
    #         f"static_cast<{tc}*>(_ev_w.store.data)[_k] = "
    #         f"ENVZN::_ev_array_copy_elem({self._fixed_nd_cell(e.value, '_k')}); "
    #         f"return _ev_w; }}())"
    #     )

    def _has_op_index(self, class_name: str) -> bool:
        """Does:    tests whether a class declares `OPERATOR []`.
        When:    _e_IrIndex, choosing `__op_index__` for a class receiver.
        Expects: class_name: the class's name, or a renamed instance's identifier
                 (`_EV_IM3mda6ColumnA5int64E`).
        Returns: the class's `has_op_index`; for a renamed instance, which is not in the
                 universe, its template's; False when neither is known.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        ci = self.u.class_of(class_name)
        if ci is None:
            # A renamed instance (`_EV_IM3mda6ColumnA5int64E`) is not in the
            # universe; its template is, and the operator is the template's.
            ci = self.u.class_of(sq.template_name_of(class_name))
        return bool(ci and getattr(ci, "has_op_index", False))
