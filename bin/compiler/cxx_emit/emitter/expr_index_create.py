# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/expr_index_create.py — ExprIndexCreateMixin — CREATE / subscript / opaque-op emit.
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
        """Q20: the lens's static Identity, re-named from the object's tag
        (`ENVZN::_ev_identity_through`, EV_helpers.hpp). LENS_LOWERING_DESIGN §2.8."""
        lens = tl.lower_base(e.lens, self.u)
        # An object through a class or interface lens: build_ir stamped it OWNING
        # (`_ev_unique<T>`, its pointer is `.get()`) or BORROW (`T*`). Every lens is
        # the object's own address, its first word the tag (Phase 2).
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
        """A value built once and read by reference (serde design §4.2 A13): the call of
        its accessor, `ENVZN::_ev_static_<key>()`, which returns `const T&`.

        The first use of a key in this emission records the accessor's definition —
        a function-local `static const T`, built on first call — and the file assembly
        (`static_value_block`) places every recorded definition at namespace scope
        before the first declaration that could use one. Each definition sits under an
        `EV_STATIC_<key>` guard, so a header and a source that both carry it, or a
        dependency's header and this file, define it once per translation unit; being
        `inline`, the linker keeps one per image. It lives in `namespace ENVZN` because
        both sides of a module boundary must name the same function, and the type it
        holds is a kernel type."""
        if e.key not in self._static_values:
            from compiler.cxx_emit import type_lowering as tl

            t = tl.lower_storage(e.type, self.u)
            self._static_values[e.key] = (t, self.emit_expr(e.value))
        return f"ENVZN::_ev_static_{e.key}()"

    def _e_IrFormatObject(self, e):
        """IrFormatObject → the FormatArgument of a handle (format-argument-design
        §4). Null → ABSENT; an object whose class implements Formattable →
        FORMATTABLE, borrowing it as Formattable; anything else → UNKNOWN. The
        object test is a `dynamic_cast` on the object, guarded by
        `is_polymorphic_v` (a class with no virtual member can implement no
        interface, so it is UNKNOWN without a cast)."""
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
        f = _spelled(e.formattable.decl)
        # Phase 2: an OBJECT (class or interface held) is asked through its tag, at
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
        # DEAD-CANDIDATE 2026-11-09 — the RTTI test, replaced by the tag (Phase 2).
        # Remove after a clean full-suite run:
        #     return (f"([&](const auto* __ev_p) -> {fa} {{ "
        #             f"if (__ev_p == nullptr) {{ return {fa}({k}::ABSENT); }} "
        #             f"if constexpr (std::is_polymorphic_v<std::remove_cv_t<std::remove_pointer_t<decltype(__ev_p)>>>) {{ "
        #             f"if (const {f}* __ev_f = dynamic_cast<const {f}*>(__ev_p)) {{ return {fa}(__ev_f); }} }} "
        #             f"return {fa}({k}::UNKNOWN); }})({ptr})")

    def _value_class_has_lens(self, t, iface_tid) -> bool:
        """Does value class `t` implement `iface_tid`? Its stamped lens closure says."""
        from compiler.common.method_symbol import type_owner_symbol, type_symbol

        cls = self._class_node(t.decl) if t.decl is not None else None
        assert cls is not None and cls.lens_closure is not None, f"value class {t} not in the world"
        want = type_owner_symbol(iface_tid)
        return any(type_symbol(e) == want for e in cls.lens_closure)

    def _array_alloc_args(self, args) -> str:
        """The arguments of an array allocation, shaped for the native array's three
        INITs (gh #529): `CREATE(n)` passes the capacity as an int64_t, so a literal
        `0` cannot also read as the copy INIT's null pointer; `CREATE(source)` never
        arrives here: build_ir lowers the copy as `DUPLICATE source` (the element-wise
        copy the native array's copying INIT also makes). Shared by the
        expression form here and the declaration form (`_s_IrLet`)."""
        arrays = (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)

        def is_source(a) -> bool:
            t = getattr(a, "type", None)
            if t is not None and t.kind is TypeKind.REFERENCE and t.args:
                t = t.args[0]
            return t is not None and t.kind in arrays

        def one(a) -> str:
            if is_source(a):
                return self.emit_expr(a)  # build_ir lowers a copy as DUPLICATE; not reached
            return f"int64_t({self.emit_expr(a)})"

        return ", ".join(one(a) for a in args)

    def _e_IrCreate(self, e):
        # CREATE T(args): struct / value-class → plain `T(args)` value ctor;
        # heap class / interface → `make_ev_unique<T>(args)` (or make_ev_shared
        # for a shared-eligible T). emit/emitter.py:4042. DEFERRED (surface as
        # DIFF, not silently wrong): boundary-POD aggregate-init `T{args}`, and
        # the std::move/clone arg shaping for owned class-handle args into ctors
        # (the common primitive/literal-arg case emits plainly here).
        # Bug #201: a was-shortcut CREATE whose resolved type is a value-array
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
            # ...AND A REFERENCE *BINDING* DEREFS FOR THE SAME REASON (2026-09-16).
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
        # Bug #312: `CREATE String(<string literal>)` double-constructs. The literal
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
        # CREATE args shaped by the resolved INIT params (bin _emit_CreateExpr →
        # _emit_call_arg_with_param): an owning move-only lvalue transfers into the
        # ctor → std::move, but ONLY when the target init param TAKES ownership
        # (owns) or its shape is unknown (struct/dep — keep the prior transfer).
        # A resolved NON-move (borrow) init param suppresses the move (fixes the
        # owning-local-into-borrow over-move, e.g. make_ev_unique<File>(path)).
        iparams = self._init_params(e)
        # Bug #85: when several same-arity inits exist, the C++ constructor is ambiguous
        # and C++'s ranking (int->bool beats int->Number) can pick a DIFFERENT init than
        # Envzn resolved. Pin each primitive arg to its resolved param type so the choice
        # is ours, not clang's. Unambiguous CREATEs emit byte-identically.
        _pin = self._init_needs_pin(e)
        # `IrCreate.arg_ops` carries the stamped per-argument ownership op — the
        # portable decision `normalize_arg_ops` makes, which `_emit_create_arg`
        # used to re-derive here in the backend.
        _ops = getattr(e, "arg_ops", ()) or ()

        def _carg(i, a):
            _p = iparams[i] if (iparams is not None and i < len(iparams)) else None
            _op = _ops[i] if i < len(_ops) else None
            out = self._emit_create_arg(a, _p, _op)
            if _pin and iparams is not None and i < len(iparams):
                out = self._pin_create_arg(out, iparams[i], a)
            return out

        args = ", ".join(_carg(i, a) for i, a in enumerate(e.args))
        cls = e.cls
        # Bug #284: `CREATE H()` where H is a TYPE PARAMETER. A type param binds to the
        # STORAGE SHAPE, not the class — for a regular class H is `_ev_unique<X>`, so a
        # plain `H(args)` calls the HANDLE's default constructor and yields the EMPTY
        # handle: no object is allocated, and the first call through it dereferences null
        # and SEGFAULTS. Every step is well-typed, so it compiled and linked cleanly,
        # which is what made it dangerous. `_ev_construct<H>` builds the OBJECT and
        # re-wraps it in whatever shape H actually is, so one lowering is correct for both
        # value-classes (H is the class) and handle-backed classes (H is _ev_unique<X>).
        #
        # The IR says when H is a type parameter: build_ir stamps the node's type
        # TYPE_PARAM. A METHOD type parameter (#84, `METHOD make[T](...)`) is never
        # in `_cur_class_tparams`, so keying on that name list alone sent its
        # `CREATE T()` down the plain `T()` path and built the empty handle again
        # (gh #365). The name test stays for a class parameter whose node a path
        # leaves unstamped.
        if name in (getattr(self, "_cur_class_tparams", ()) or ()) or (
            e.type is not None and e.type.kind is TypeKind.TYPE_PARAM
        ):
            return f"ENVZN::_ev_construct<{name}>({args})"
        # Namespace-qualify an explicit-dep class (`make_ev_unique<evTest::
        # TestRunner>()`) but NOT the kernel (`make_ev_unique<AtomicInt32>` bare).
        ns = cls.namespace or self._wrap_namespace(name, include_kernel=False, module=cls.module)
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
        """One element of a value array's backing, unchecked (no bounds branch).

        Routed through `ENVZN::_ev_proven_at` rather than spelled as
        `recv.data()[i]` directly. In an ordinary build the two are identical —
        the helper inlines to exactly that expression — but it gives every
        unchecked backing access a RUNTIME ORACLE: under `-DEV_VERIFY_ELISION` it
        re-evaluates `0 <= i < recv.length()` and counts violations
        (EV_numeric.hpp). That is the only way to catch an in-range claim that
        was wrong; a wrong one is an out-of-bounds READ — a memory-safety breach,
        not a wrong number — and no other gate can see it, because the emitted
        C++ stays perfectly valid.

        NOT all five call sites are analyzer PROOFS, and the name should not be
        read that way. They are the places the emitter reaches the backing store
        directly, on different grounds: HOTLOOP's proven subscript (line ~275),
        FOR-IN iteration where the iterator already bounds the range
        (stmt_control), an element borrow `=@ arr[i]`, and the indexed-assign
        path. The oracle covers all of them, which is the point — a structural
        guarantee was no more verified than an analyzer one until now."""
        if elem is not None:
            return self._native_cell(recv, idx, elem, "proven")
        return f"ENVZN::_ev_proven_at({recv}, {idx})"

    def _arr_base(self, recv: str, *, mutable: bool = False, elem=None) -> str:
        """The backing pointer itself — for bulk memory ops (memcpy) and for
        pointer arithmetic. `mutable` picks the writable accessor. A native array
        (`elem` given, switch gate) is its store's block, typed as its slots."""
        if elem is not None:
            return f"static_cast<{tl._array_elem(elem, self.u)}*>(({recv}).store.data)"
        return f"{recv}.{'mutable_data' if mutable else 'data'}()"

    # ── A native array's per-site sequences (native-array-primitive-design §19.2) ──
    # `T[]` IS `NativeArray[T]`: its methods are Envzn, and what stays an IR node is
    # what each backend lowers in place over the store — the checked read, the
    # growing write, the proven cells of §2.2. `Tc` is the slot type.
    def _native_elem(self, t):
        """The element of a native 1-D array type (through a REFERENCE), or None."""
        if t is None:
            return None
        if t.kind is TypeKind.REFERENCE:
            t = t.inner
        if t is not None and t.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
            return t.inner
        return None

    def _native_cell(self, recv: str, idx: str, elem, how: str) -> str:
        """One slot of a native array, as an lvalue.
        checked   0 <= i < length, else IndexOutOfBoundsError (I.J.i(f))
        grow      the growing write: grow past `growAt` through the floor, and
                  the length becomes the high-water mark. The slots between the
                  old length and `i` are already EMPTY (§7), so none is filled
        proven    `_ev_arr_proven_at` — loop elision proved `i` in range
        write     `_ev_arr_write_proven_at` — C3-fill proved `i` below capacity"""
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
        """Storage-array cell → BORROW referent pointer: `_ev_ref_of(<cell>)`.

        Taken through `_storage_cell` (the bounds-checked `at(i)`), not through
        `_arr_slot`, the UNCHECKED backing read, which this used on the stated
        ground that an element borrow is a structural guarantee. It is not:
        nothing proves the index of `REFERENCE T x =@ arr[k]` or `DUPLICATE
        arr[k]` in range, and with `k` past the end both read off the end of the
        buffer — measured 2026-09-23, a clean build and exit 139. HOTLOOP's
        proven subscript and FOR-IN iteration reach the backing through
        `_arr_slot` and keep their elision; this node is neither."""
        # A proven borrow is `IrRefOf(IrProvenReadAt)` (#19), never this node.
        return "_ev_ref_of(" + self._storage_cell(e.recv, e.index) + ")"

    def _storage_cell(self, recv_node, index_node) -> str:
        """One storage-array element as an lvalue, for a borrow: `recv.at(i)`.

        Why not `recv[i]`: on a non-const array the subscript returns the `_Ref`
        WRITE PROXY, not the element, so anything that takes the element's
        address or deduces its type — `_ev_ref_of`, `_ev_borrow_of` — gets the
        proxy instead (`_ev_borrow_t<…_ObjectArray…::_Ref>`: the clang rejection
        in `OrderedArray.sort()`'s class arm). `at(i)` is the one accessor on
        every native array that returns the element itself, keeps the receiver's
        constness (so a `MUTABLE REFERENCE` of a value-class cell stays
        writable), and is bounds-checked."""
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
        """One cell of a C array (`T[N]`, a CONSTANT table) as an lvalue, checked
        against the array's extent."""
        return (
            f"(*[&]() {{ auto&& _c = {recv}; const int64_t _i = {idx}; "
            f"constexpr int64_t _n = (int64_t)std::extent_v<std::remove_reference_t<decltype(_c)>>; "
            f"if (_i < 0 || _i >= _n) {{ ENVZN::_value_array_throw_oob(_i, _n); }} "
            f"return &_c[_i]; }}())"
        )

    def _e_IrIndex(self, e, want_ptr: bool = False):
        # `recv[idx]` — value/fixed/sbo array → bare `[idx]`; a class receiver
        # with `operator[]` (String/StringView/ByteBuffer or any __op_index__
        # class) → `recv{sep}__op_index__(idx)`; the Array wrapper →
        # `recv{sep}subscript(idx)`. emit/emitter.py:_emit_IndexExpr. (Multi-dim /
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
            # REFERENCE-to-value-array/storage derefs `(*recv)[i]`. emit/emitter.py.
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
            # `Array` OR A SUBCLASS (2026-09-16). The second of two places that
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
                # those sites (Bug #150 port) — _e_IrIndex can't tell pipe from
                # value here.
                # gh #487: only a PIPE consumer reads that STATUS. A value read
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
        # A native array's coordinate carries build_ir's guard (#19): IN_RANGE is the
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
        """`SIZE OF T` / `ALIGNMENT OF T`: C++ measures the slot type itself, so the
        number is clang's own layout of what the array stores."""
        op = "sizeof" if e.kind == "size" else "alignof"
        return f"{op}({tl._array_elem(e.of_type, self.u)})"

    def _e_IrArrayCell(self, e):
        """A slot of a native array's store, `static_cast<Tc*>(store.data)[i]`, Tc the
        slot type. `get` is that lvalue; `set` move-assigns into it, which drops the
        old value (an all-zero slot drops as nothing); `take` exchanges it for an
        empty `Tc{}` and yields the old value."""
        tc = tl._array_elem(e.elem, self.u)
        slot = f"static_cast<{tc}*>(({self.emit_expr(e.store)}).data)[{self.emit_expr(e.index)}]"
        st = getattr(getattr(e.store, "type", None), "decl", None)
        if e.op == "set" and getattr(st, "name", None) == "EvNdArr":
            # TODO(flip 2): an N-D store has no length — every cell is allocated (and
            # zeroed) up front — so it has no boundary between constructed and
            # unconstructed cells, and a polymorphic by-value element (§14.2c) has no
            # place to be constructed. Until flip 2 decides it, the N-D cell is assigned,
            # as it was before the 1-D rule below.
            return f"({slot} = {self.emit_expr(e.value)})"
        if e.op == "set":
            # A slot past the length holds the floor's zero bytes, which are EMPTY
            # for every element but a C++ class with a vtable or a value class held
            # by value: that slot is not yet a value of it, so it is CONSTRUCTED, and
            # only a live one assigned (native-array-primitive-design §5
            # zero_is_empty, §14.2c, I.J.vi).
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
        """The element POINTER of a pipe-producing expression: `_EvGet<0>(…)` of
        its tuple — except an Array-wrapper subscript in value position, which
        already IS the pointer (`operator []`, gh #487)."""
        if sq.is_value_subscript(e):
            return self._e_IrIndex(e, want_ptr=True)
        return f"_EvGet<0>({self.emit_expr(e)})"

    # ── A fixed `T[M,N]`: C's array of its cells, its shape the type's own (§6) ──
    # No store to ask: the extents and strides are compile-time constants, so the
    # shape queries fold to integers, and fill, copy and the cell-wise operators are
    # one counted loop over the flat, column-major cells.
    @staticmethod
    def _fixed_nd_type(t):
        """The FIXED_NDARRAY type of `t` (through a REFERENCE), or None."""
        if t is not None and t.kind is TypeKind.REFERENCE and t.inner is not None:
            t = t.inner
        return t if (t is not None and t.kind is TypeKind.FIXED_NDARRAY) else None

    @staticmethod
    def _fixed_nd_strides(t) -> list:
        """The column-major strides of a fixed `T[M,N]`: axis 0 contiguous."""
        return tl.fixed_nd_strides(t)

    # DEAD-CANDIDATE 2026-11-05 — #19: the compiler's own loops and hoisted checks read
    # their extents from EvIR (build_ir's `_extent_of`), so no emitter computes one.
    # Remove after a clean full run:
    # def _fixed_nd_axis(self, table: list, axis) -> str:
    #     """`dim(k)` / `stride(k)` of a fixed array: the constant, or (for a computed
    #     `k`) a checked read of the constant table."""
    #     rank = len(table)
    #     if isinstance(axis, ir.IrIntLit) and 0 <= axis.value < rank:
    #         return f"((int64_t){table[axis.value]})"
    #     vals = ", ".join(table)
    #     return (f"([&]() {{ static constexpr int64_t _t[] = {{{vals}}}; "
    #             f"int64_t _k = {self.emit_expr(axis)}; "
    #             f"if (_k < 0 || _k >= {rank}) ENVZN::_value_array_throw_oob(_k, {rank}); "
    #             f"return _t[_k]; }}())")

    # def _nd_extent(self, obj, axis) -> str:
    #     """The extent of axis `axis` (an IR expression) of an N-D receiver, for the
    #     compiler's own loops and guards (FOR-IN, the A2-nd hoist): a fixed array's
    #     constant, or the runtime array's store field — read in place, as the
    #     subscript reads it (§19.2), not through `dim(k)`, which the instance need not
    #     carry when nothing in the program calls it."""
    #     ft = self._fixed_nd_type(getattr(obj, "type", None))
    #     if ft is not None:
    #         return self._fixed_nd_axis(tl.fixed_nd_extents(ft), axis)
    #     return f"((int64_t)({self._nd_recv(obj)}).store.dims[{self.emit_expr(axis)}])"

    # DEAD-CANDIDATE 2026-11-05 — the view switch (native-array-primitive-design §19.13):
    # build_ir routes a fixed array's methods and operators through an IrArrayView to
    # the native arrays' own bodies, so no emitter lowers them. Remove after a clean
    # full run:
    # def _fixed_nd_offset(self, t, coords: list) -> str:
    #     """The checked, column-major offset of one cell of a fixed array."""
    #     ext = tl.fixed_nd_extents(t)
    #     cs = ", ".join(f"static_cast<int64_t>({self.emit_expr(c)})" for c in coords)
    #     return (f"[&]() {{ const int64_t _c[] = {{{cs}}}; "
    #             f"static constexpr int64_t _d[] = {{{', '.join(map(str, ext))}}}; "
    #             f"static constexpr int64_t _s[] = {{{', '.join(self._fixed_nd_strides(t))}}}; "
    #             f"int64_t _o = 0; for (int _k = 0; _k < {len(ext)}; ++_k) {{ "
    #             f"if (_c[_k] < 0 || _c[_k] >= _d[_k]) ENVZN::_value_array_throw_oob(_c[_k], _d[_k]); "
    #             f"_o += _c[_k] * _s[_k]; }} return _o; }}()")

    # DEAD-CANDIDATE 2026-11-05 — the view switch (native-array-primitive-design §19.13):
    # build_ir routes a fixed array's methods and operators through an IrArrayView to
    # the native arrays' own bodies, so no emitter lowers them. Remove after a clean
    # full run:
    # def _fixed_nd_cell(self, e, k: str) -> str:
    #     """Cell `k` of a fixed-N-D value: a cell-wise operator applies to each cell,
    #     a copy (`DUPLICATE`, `clone()`) reads the cell it copies, and a scalar operand
    #     is itself."""
    #     if self._fixed_nd_type(getattr(e, "type", None)) is None:
    #         return f"({self.emit_expr(e)})"
    #     if isinstance(e, ir.IrBinary):
    #         return f"({self._fixed_nd_cell(e.left, k)} {e.op} {self._fixed_nd_cell(e.right, k)})"
    #     if isinstance(e, ir.IrDuplicate):
    #         return self._fixed_nd_cell(e.value, k)
    #     if (isinstance(e, ir.IrCall) and e.recv is not None and not e.args
    #             and e.callee.name == "clone"
    #             and self._fixed_nd_type(getattr(e.recv, "type", None)) is not None):
    #         return self._fixed_nd_cell(e.recv, k)
    #     return f"({self._nd_recv(e)})[{k}]"

    # DEAD-CANDIDATE 2026-11-05 — the view switch (native-array-primitive-design §19.13):
    # build_ir routes a fixed array's methods and operators through an IrArrayView to
    # the native arrays' own bodies, so no emitter lowers them. Remove after a clean
    # full run:
    # def _fixed_nd_store(self, pad: str, dest: str, value, t) -> str:
    #     """Every cell of the fixed array `dest` from `value`, an owning copy per cell."""
    #     return (f"{pad}for (int64_t _k = 0; _k < {tl.fixed_nd_count(t)}; ++_k) "
    #             f"{dest}[_k] = ENVZN::_ev_array_copy_elem({self._fixed_nd_cell(value, '_k')});")

    # DEAD-CANDIDATE 2026-11-05 — the view switch (native-array-primitive-design §19.13):
    # build_ir routes a fixed array's methods and operators through an IrArrayView to
    # the native arrays' own bodies, so no emitter lowers them. Remove after a clean
    # full run:
    # def _fixed_nd_method(self, e, t) -> str:
    #     """A fixed array's methods (§2.1): the shape queries are constants; `fill`
    #     and `swap` work on the cells in place. `reshapeTo` is E2172 on a fixed array."""
    #     name = e.callee.name
    #     if name == "rank":
    #         return f"((int64_t){len(t.dims)})"
    #     if name == "count":
    #         return f"((int64_t){tl.fixed_nd_count(t)})"
    #     if name == "isContiguous":
    #         return "true"
    #     if name == "dim":
    #         return self._fixed_nd_axis(tl.fixed_nd_extents(t), e.args[0])
    #     if name == "stride":
    #         return self._fixed_nd_axis(self._fixed_nd_strides(t), e.args[0])
    #     cells = self._nd_recv(e.recv)
    #     if name == "fill":
    #         return (f"([&]() {{ const auto& _v = {self.emit_expr(e.args[0])}; "
    #                 f"for (int64_t _k = 0; _k < {tl.fixed_nd_count(t)}; ++_k) "
    #                 f"({cells})[_k] = ENVZN::_ev_array_copy_elem(_v); }}())")
    #     if name == "swap":
    #         r = len(t.dims)
    #         a, b = self._fixed_nd_offset(t, e.args[:r]), self._fixed_nd_offset(t, e.args[r:])
    #         return (f"([&]() {{ auto& _a = {cells}; int64_t _x = {a}, _y = {b}; "
    #                 f"auto _t = std::move(_a[_x]); _a[_x] = std::move(_a[_y]); "
    #                 f"_a[_y] = std::move(_t); }}())")
    #     raise NotImplementedError(f"fixed N-D method {name!r} outside a declaration")

    def _e_IrMultiIndex(self, e):
        # #31 `a[i, j, …]`: each coordinate carries build_ir's guard (#19) and is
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
            # A fixed `T[M,N]` is C's cells (§6): the extents and strides are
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
        # A runtime-extent `T[,]` is NativeNdArray[T] (§19.2): each coordinate is
        # checked against its extent, and the cell is the column-major offset.
        return (
            f"(*[&]() {{ auto&& _a = {recv}; const int64_t _c[] = {{{coords}}}; "
            f"int64_t _o = 0; for (int _k = 0; _k < {rank}; ++_k) {{ "
            f"if (_c[_k] < 0 || _c[_k] >= _a.store.dims[_k]) "
            f"ENVZN::_value_array_throw_oob(_c[_k], _a.store.dims[_k]); "
            f"_o += _c[_k] * _a.store.strides[_k]; }} "
            f"return static_cast<{tc}*>(_a.store.data) + _o; }}())"
        )

    # ── #19: the bounds build_ir states (native-array-primitive-design §19.13) ────
    def _e_IrIndexGuard(self, e):
        """A standalone guard (a hoisted check): the coordinate against its stated
        extent, raising through `_value_array_throw_oob` (try-panic-recover N4). A
        subscript's own guard is lowered by its access, never here."""
        if e.extent is None:
            raise NotImplementedError("an IrIndexGuard outside its subscript names no extent")
        lo = "_i < 0" if e.check is ir.GuardCheck.NON_NEGATIVE else "_i < 0 || _i >= _n"
        return (
            f"([&]() {{ const int64_t _i = {self.emit_expr(e.index)}, "
            f"_n = {self.emit_expr(e.extent)}; "
            f"if ({lo}) {{ ENVZN::_value_array_throw_oob(_i, _n); }} return _i; }}())"
        )

    def _e_IrProvenReadAt(self, e):
        """A proven cell (§2.2): the store's `_ev_arr_proven_at` / `_ev_ndarr_proven_at`,
        or C's cells through `_ev_proven_at`; each re-checks under -DEV_VERIFY_ELISION."""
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
        """The C3-fill cell (§2.2): `_ev_arr_write_proven_at`, no grow."""
        return self._native_cell(
            self._array_operand(e.obj),
            self.emit_expr(e.index),
            self._native_elem(e.obj.type),
            "write",
        )

    def _array_operand(self, obj) -> str:
        """A 1-D array receiver as a VALUE expression: a REFERENCE local derefs, a
        value-reference parameter is already value-form (as `_e_IrIndex` routes)."""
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
        """An N-D receiver as a VALUE expression — shared by the subscript and the
        proven cell, so the two cannot disagree about when to deref."""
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
        # #31 implicit dense N-D construction. The runtime form passes its extents
        # to the heap ctor; the fixed form carries its extents in the TYPE
        # (`EvNdArray<elem, RANK, _FIXED, d0, d1, …>`), so it default-constructs
        # (inline storage, no args). Element-agnostic: the selector picks the
        # blittable or object backing, and construction is identical either way.
        cpp_ty = self._ty(e.type)
        if e.type is not None and e.type.kind is TypeKind.FIXED_NDARRAY:
            return f"{cpp_ty}{{}}"  # the cells inline, every one zero (EMPTY; §6, §7)
        # A runtime-extent `T[m, n]` is `NativeNdArray[T]` built from its extents, an
        # `int64[]` (the language's extent width; §19.2). A bare `T[,]` states none, and
        # is the empty array of its type's rank: every extent zero.
        if not e.dims:
            return self._nd_empty(e.type)
        return self._nd_from_extents(
            e.type, [f"static_cast<int64_t>({self.emit_expr(d)})" for d in e.dims]
        )

    def _nd_from_extents(self, t, extents: list) -> str:
        """A runtime `T[,]` built by NativeNdArray[T]'s INIT from `extents` (C++ int64
        expressions): the extents array lives in the lambda for the length of the
        INIT, which borrows it."""
        from compiler.cxx_emit.names import instance_identifier
        from .expr_literal import native_array_literal

        ext = "ENVZN::" + instance_identifier("ENVZN:NativeArray[int64]")
        lit = native_array_literal(ext, "int64_t", extents)
        return f"([&]() {{ auto _ev_ext = {lit}; return {self._ty(t)}(&_ev_ext); }}())"

    def _nd_empty(self, t) -> str:
        """The empty runtime `T[,]` of `t`'s rank — what a declaration or a field with
        no extents holds until it is assigned (the old template's default)."""
        return self._nd_from_extents(t, ["int64_t(0)"] * max(1, len(t.dims)))
        # DEAD-CANDIDATE 2026-11-04 — flip 2: the N-D template took its extents as
        # arguments. Remove after a clean full run:
        # dims = ", ".join(self.emit_expr(d) for d in e.dims)
        # return f"{cpp_ty}({dims})"

    def _e_IrArrayView(self, e):
        """A fixed array's cells as a native array (§3, §19.2): a descriptor naming the
        cells, with the extents of their type, as a temporary of the full expression,
        read through the instance's pointer. It owns nothing — a REFERENCE runs no
        CLEANUP — and E2172 refuses every growth method on a fixed array, so it never
        frees or grows the cells. build_ir decided it; this only builds it."""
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

    def _e_IrNdWiden(self, e):
        # #31 fixed→spine widening: materialize a runtime spine from a fixed-shape
        # array. Both are dense and column-major, so the transcription is flat.
        #
        # This USED to be a hand-emitted lambda doing a raw `memcpy` over the two
        # `.data()` buffers. That was correct only for a blittable element: for an
        # owning handle it bit-copied the pointers while the source stayed alive and
        # destructed, so both arrays freed the same control block (ASan: heap-use-
        # after-free, kernel_probe/ndUnifyProbe/probe04.cpp).
        #
        # The transcription now belongs to the KERNEL — a converting constructor on
        # the dynamic form taking the fixed form, transcribing ELEMENT-WISE. One ctor
        # serves both columns of the 2x2 (for a blittable element the loop is a copy
        # the optimiser folds back into a memcpy), so the emitter just names the
        # target type and hands it the source. Relocate the cost inward.
        #
        # Flip 2 (§19): the dynamic form is `NativeNdArray[T]`, which has no converting
        # INIT, and the fixed form is C's array of its cells. So the widen builds the
        # instance from the fixed form's constant extents (its INIT zeroes every cell,
        # EMPTY) and copies the cells across element-wise, owning (`_ev_array_copy_elem`),
        # flat and column-major on both sides.
        # DEAD-CANDIDATE 2026-11-05 — the view switch: build_ir lowers the widen to the
        # view's `clone()`, so no IrNdWiden is built. Remove after a clean full run.
        raise NotImplementedError("IrNdWiden: build_ir lowers a widen to the view's clone()")
        from compiler.cxx_emit.names import instance_identifier
        from .expr_literal import native_array_literal

        spine_ty = self._ty(e.type)
        src_t = e.value.type
        tc = tl._array_elem(src_t.inner, self.u)
        ext = "ENVZN::" + instance_identifier("ENVZN:NativeArray[int64]")
        lit = native_array_literal(
            ext, "int64_t", [f"static_cast<int64_t>({d})" for d in tl.fixed_nd_extents(src_t)]
        )
        # The source is read by cell (`_fixed_nd_cell`): a named fixed array, or a
        # clone or a cell-wise operator of one, which is never a C value of its own.
        return (
            f"([&]() {{ auto _ev_ext = {lit}; {spine_ty} _ev_w(&_ev_ext); "
            f"for (int64_t _k = 0; _k < {tl.fixed_nd_count(src_t)}; ++_k) "
            f"static_cast<{tc}*>(_ev_w.store.data)[_k] = "
            f"ENVZN::_ev_array_copy_elem({self._fixed_nd_cell(e.value, '_k')}); "
            f"return _ev_w; }}())"
        )
        # DEAD-CANDIDATE 2026-11-04 — flip 2: the kernel's converting ctor went with
        # EV_ndarray.hpp. Remove after a clean full run:
        # spine_ty = self._ty(e.type)
        # return f"{spine_ty}({self.emit_expr(e.value)})"

    def _has_op_index(self, class_name: str) -> bool:
        ci = self.u.class_of(class_name)
        if ci is None:
            # A renamed instance (`_EV_IM3mda6ColumnA5int64E`) is not in the
            # universe; its template is, and the operator is the template's.
            ci = self.u.class_of(sq.template_name_of(class_name))
        return bool(ci and getattr(ci, "has_op_index", False))

    # DEAD-CANDIDATE 2026-10-29 — IrOpaqueOp is no longer built (build_ir/lower_expr.py: an
    # `opaque[T]->…` call is an ordinary call of its Opaque instance), and the
    # `_opq_wrap` / `_opq_unwrap` helpers it named went with the parked
    # kernel/native/EV_opaque.hpp. Remove after a clean full run.
    # def _e_IrOpaqueOp(self, e):
    #     # V1 Part G static dispatch on `opaque[T]`: wrap → `_opq_wrap<T>(arg)`
    #     # (an owning class VarRef arg is std::move'd); unwrap → `_opq_unwrap_class<T>`
    #     # for a class/interface T (lands as `_ev_unique<T>`), else `_opq_unwrap<T>`.
    #     # emit/emitter.py:2942.
    #     T = e.type_arg
    #     # A FOREIGN_TYPE T (I.D.v (c)) is spelled as its C pointee (`sqlite3 *`),
    #     # the same tag `_opq_peek` / the auto-wrap at an UNSAFE assignment use, so
    #     # an explicit and an implicit box of one handle agree.
    #     ft_cpp = None
    #     if T is not None and T.kind in (TypeKind.FOREIGN_CONCRETE, TypeKind.FOREIGN_OPAQUE):
    #         info = self.u.foreign_types.get(T.decl)
    #         ft_cpp = info.cpp_pointee if info is not None else self._ty(T)
    #     if e.op == "wrap":
    #         a = e.arg
    #         if (isinstance(a, ir.IrVarRef) and a.type is not None
    #                 and a.type.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    #                 and not a.type.is_wrapper
    #                 and nm.cxx_spelling(a) not in self._cur_ref_var_names):
    #             arg = f"std::move({nm.cxx_spelling(a)})"
    #         else:
    #             arg = self.emit_expr(a) if a is not None else ""
    #         return f"_opq_wrap<{ft_cpp or self._ty(T)}>({arg})"
    #     if e.op == "unwrap":
    #         arg = self.emit_expr(e.arg) if e.arg is not None else ""
    #         if T.kind in (TypeKind.CLASS, TypeKind.INTERFACE) and T.decl is not None:
    #             return f"_opq_unwrap_class<{T.decl.name}>({arg})"
    #         return f"_opq_unwrap<{ft_cpp or self._ty(T)}>({arg})"
    #     raise NotImplementedError(f"opaque op {e.op}: later")
