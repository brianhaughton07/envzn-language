# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/call_core.py — CallCoreMixin — method-call lowering core (_e_IrCall, raw call emit).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import foreign_bounds as _fbounds
from compiler.common import primitives
from compiler.common.resolved_type import Adjective, TypeKind, ValueShape

# Receiver kinds whose methods are the hand-written C++ substrate, not Envzn
# declarations — see the `_substrate_recv` note in `_emit_args`.
_ARRAY_RECV_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)
from compiler.evir import flatten as _flatten
from compiler.evir import nodes as ir
from compiler.cxx_emit.emitter.constant_tables import is_c_cells
from compiler.cxx_emit import fallback_census as _census

# The C-ABI boundary types. A `LOAD C.size_t n` is an IN/OUT scalar: the
# emitter declares a temp of the C type seeded from the caller's value, passes
# `&temp`, then writes the result back into the caller's variable. Derived from
# primitives.py's `c_abi` kind — never hand-listed.
_C_ABI_NAMES = frozenset(p.name for p in primitives.all_active() if p.kind == "c_abi")


def _c_abi_canon(c_cpp: str) -> str:
    """Does:    names the Envzn-side type a `C.*` value becomes when it enters Envzn
             storage: the widest fixed-width primitive of the same signedness, decided
             by the C type itself.
    When:    _emit_foreign_call, for a `C.*` return value (plain, SETS_ERRNO, and the
             LOAD-temp form).
    Expects: c_cpp: the C type's C++ spelling.
    Returns: `std::conditional_t<std::is_signed_v<C>, int64_t, uint64_t>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Decided BY THE C TYPE ITSELF rather than by a Python table keyed on the four
    names: a table is a keep-in-sync obligation and `std::is_signed_v` cannot
    drift from the platform's actual `ssize_t`. I.D.x forbids the C width from entering
    Envzn storage at all, so the value has to land in a fixed-width primitive here,
    and the widest one is the only choice that cannot itself narrow.
    """
    return f"std::conditional_t<std::is_signed_v<{c_cpp}>, int64_t, uint64_t>"


def _c_abi_checked(value_cpp: str, dst_cpp: str, what: str) -> str:
    """Does:    builds a CHECKED conversion across the C-ABI boundary (I.D.x), either
             direction: a lambda that casts, then raises MathError on a sign
             reinterpretation or a failed round trip.
    When:    _emit_foreign_call, for all four crossings (a by-value argument, a `LOAD`
             out-param's seed, its write-back, and the return value); and
             _c_abi_cell_value (stmt_assign.py), for an array element.
    Expects: value_cpp: the C++ value. dst_cpp: the destination C++ type, which may be
             a `std::conditional_t<…>`. what: the label the error message names.
    Returns: `([&]{ … return _c; }())`, which calls `_ev_math_throw` with
             "<what>: a negative value cannot cross into an unsigned C type",
             "<what>: value too large for the signed destination" or
             "<what> out of range for the C type".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    ONE builder for all four crossings, because they are the same question and
    three hand-written copies is how they come to have three answers.

    Two tests, and the second is why this function exists. The ROUND TRIP (cast
    down, cast back, require equality) catches width loss. It does NOT catch a
    SIGN REINTERPRETATION, and measurement said so:
    `static_cast<int32_t>(static_cast<size_t>(-1)) == -1`, so a negative length
    sailed through the guard and reached C as SIZE_MAX — the defect recorded at
    Networking/src/Socket.ev:36-39. The two `if constexpr` blocks add exactly that
    missing test, one per direction, and each is instantiated ONLY when the
    signedness actually differs — so the comparison is never the `unsigned < 0`
    that clang would (rightly) call tautological.
    """
    # `using _D` rather than the type spelled inline four times: the destination
    # can be a `std::conditional_t<…>` (see `_c_abi_canon`), and four copies of
    # that turn one conversion into a 700-character line nobody can read in a
    # diff or a clang error.
    return (
        f"([&]{{ auto _v = {value_cpp}; using _D = {dst_cpp}; "
        f"_D _c = static_cast<_D>(_v); "
        f"if constexpr (std::is_signed_v<decltype(_v)> && !std::is_signed_v<_D>) "
        f"{{ if (_v < decltype(_v){{}}) "
        f'ENVZN::_ev_math_throw("{what}: a negative value cannot cross into an '
        f'unsigned C type"); }} '
        f"if constexpr (!std::is_signed_v<decltype(_v)> && std::is_signed_v<_D>) "
        f"{{ if (_c < _D{{}}) "
        f'ENVZN::_ev_math_throw("{what}: value too large for the signed '
        f'destination"); }} '
        f"if (static_cast<decltype(_v)>(_c) != _v) "
        f'ENVZN::_ev_math_throw("{what} out of range for the C type"); '
        f"return _c; }}())"
    )


from compiler.evir import shape_queries as sq


def _bounds_shape(t) -> "_fbounds.Shape":
    """Does:    classifies an EvIR parameter type's shape for the FOREIGN bounds rule;
             the emitter-side twin of `foreign_bind_diagnostics._bind_params`.
    When:    _foreign_bounds_prologue, building each BindParam.
    Expects: t: the parameter's ResolvedType, or None.
    Returns: Shape.OTHER_ARRAY for an N-D array, Shape.ARRAY for an array, fixed
             array or SSO array, Shape.SCALAR otherwise and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return _fbounds.Shape.SCALAR
    if t.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY):
        return _fbounds.Shape.OTHER_ARRAY
    if t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
        return _fbounds.Shape.ARRAY
    return _fbounds.Shape.SCALAR


from compiler.cxx_emit import type_lowering as tl
from compiler.cxx_emit import names as nm
from compiler.cxx_emit.emitter import dispatch


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


# The kernel WRAPPER-COLLECTION classes (the `Collectors` GROUP in
# `kernel/src/interfaces.ev`). Only these have the map/filter/clone-style
# methods whose STRUCTURAL-array return must be re-adopted into the receiver's owning
# handle; a plain parametric USER class (`Holder[T].idx() RETURNS int32[]`) returns a
# value-array BY VALUE and must NOT be re-wrapped. Mirrors
# `analyze/expr_diagnostics._COLLECTION_CLASS_NAMES` (canonical source is the GROUP).


def _wrapper_collections() -> frozenset:
    """Does:    lists the kernel WRAPPER-COLLECTION classes, `GROUP Collectors`, read from
             the kernel rather than hand-copied.
    When:    _e_IrCall, deciding whether an array-modelled return re-adopts into the
             receiver's collection handle.
    Expects: nothing.
    Returns: the members as a frozenset; empty when no kernel inventory is active.
    Mutates: nothing.
    Fails:   returns an empty set when the inventory cannot answer.
    Errors:  never.
    """
    from compiler.common.kernel_inventory import active_group

    return active_group("Collectors")


class CallCoreMixin(_MixinBase):
    def _e_IrCall(self, e):
        """Does:    lowers a call in expression position, adopting a raw class-shaped result
                 into its owning handle.
        When:    lower_node's IrCall row, through emit_expr.
        Expects: e: the IrCall.
        Returns: the C++ text, the first that applies: a System bulk-memory intrinsic;
                 `clone()` / `loaded()` on an `opaque`, as the Opaque's own method; a
                 FINAL-class inline splice; String `isEmpty()` parenthesized;
                 `length()` / `capacity()` on an array (a CONSTANT table's
                 `std::extent_v`, a native array's `store` count); otherwise
                 _emit_call_raw's call. A generic bind's element return is left as is. A
                 class-shaped result _call_result_is_adopted approves is wrapped in
                 `_ev_unique<T>(…)`, namespace-qualified for a dep type. A `clone()`, or
                 an array-modelled return of a non-self call on a parametric kernel
                 wrapper collection, is re-adopted into the
                 receiver's class unless that class is array backing.
        Mutates: nothing of its own; the callees may (the inline splice, the FOREIGN
                 argument overrides).
        Fails:   never.
        Errors:  none of its own; an error from the lowering it chooses propagates.
        """
        # No String `format(...)` call reaches here: the format rewrite
        # (analyze/format_calls) sends every one to `Formatter.format`. String's OWN
        # `format` body forwards to `formatWith` as a self-call, a plain method call.
        mi = self._maybe_memory_intrinsic(e)
        if mi is not None:
            return mi
        # `loaded()` / `clone()` on an `opaque`: the backing PRIMITIVE `Opaque`'s own
        # methods. `opaque` is move-only, so its
        # `clone()` is the one way to copy it.
        rt = getattr(e.recv, "type", None) if e.recv is not None else None
        if (
            rt is not None
            and rt.kind is TypeKind.PRIMITIVE
            and not rt.is_wrapper
            and rt.decl is not None
            and rt.decl.name == "opaque"
            and not e.args
            and e.callee.name in ("clone", "loaded")
        ):
            recv = self.emit_expr(e.recv)
            # A borrowed opaque — a `REFERENCE opaque` parameter, or an `opaque[]`
            # element build_ir lent as `_ev_ref_of(…)` — is a pointer to the Opaque.
            if getattr(e.recv, "value_shape", None) is ValueShape.BORROW:
                return self._call_by_name("ENVZN:Opaque", e.callee.name, recv, "->", "", 0)
            # An `opaque[]` element read in place is the array's write proxy, not the
            # value: read the `Opaque` it holds (`_Ref::operator const T&`) first.
            if isinstance(e.recv, (ir.IrIndex, ir.IrProvenReadAt)):
                recv = f"static_cast<const ENVZN::Opaque&>({recv})"
            return self._call_by_name("ENVZN:Opaque", e.callee.name, recv, ".", "", 0)
        # FINAL-class method inline splice — a stmt-expr value usable in
        # expression position.
        sp = self._maybe_inline(e, has_value=True)
        if sp is not None:
            return sp
        # String.isEmpty() has a parenthesized fast-path: `(recv->isEmpty())`.
        if (
            e.callee.name == "isEmpty"
            and not e.args
            and e.recv is not None
            and self._is_string(e.recv)
        ):
            recv_str, sep = self._recv_form(e.recv)
            return f"({self._call_by_name(self._receiver_class_start(e.recv), 'isEmpty', recv_str, sep, '', 0)})"
        # `arr->length()` / `arr->capacity()` on a `T[]` STORAGE array — the
        # count/capacity accessors, reachable as method calls (same value as the
        # `.length`/`.capacity` field form). Parenthesized like the field form.
        if e.callee.name in ("length", "capacity") and not e.args and e.recv is not None:
            rt = getattr(e.recv, "type", None)
            rt = rt.inner if (rt is not None and rt.kind is TypeKind.REFERENCE) else rt
            if (
                rt is not None
                and rt.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)
                and is_c_cells(
                    e.recv,
                    getattr(self, "_cur_const_tables", ()),
                    getattr(self, "_cur_owner", None),
                )
            ):
                # A CONSTANT table's cell count.
                return (
                    f"((int64_t)std::extent_v<std::remove_reference_t<"
                    f"decltype({self.emit_expr(e.recv)})>>)"
                )
            if rt is not None and rt.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
                recv_str, sep = self._recv_form(e.recv)
                if self._native_elem(rt) is not None:
                    return f"({recv_str}{sep}store.{e.callee.name})"
                return f"({recv_str}{sep}{e.callee.name}())"
        raw = self._emit_call_raw(e)
        # A class-shaped-return method emits a raw `T*`; re-wrap into the owning
        # handle so `:=` ownership works uniformly.
        # [flagged: the release/re-wrap dance is under above-floor review]
        if (
            e.is_foreign
            and e.foreign_return is not None
            and e.foreign_return.kind
            in (ir.ForeignReturn.ELEMENT_MOVE, ir.ForeignReturn.ELEMENT_REF)
        ):
            # a generic bind's own `T` arrives in its storage form already — the
            # slot's bytes or a borrow of them — never a raw `T*` to adopt
            return raw
        if sq.is_class_shaped(e.type):
            if not self._call_result_is_adopted(e):
                return raw
            base = tl.lower_class_name(e.type, self.u)
            # Namespace-qualify the OUTER wrap class when it lives in a dep
            # module — `_ev_unique<ENVZN::Deque<…>>`.
            # (A type of another module is already qualified by lower_class_name.)
            if e.type.decl is not None and tl.cxx_qualifier(e.type.decl, self.u) is None:
                ns = self._wrap_namespace(e.type.decl.name, module=e.type.decl.module)
                if ns:
                    base = f"{ns}::{base}"
            return f"_ev_unique<{base}>({raw})"
        # A method returning a WRAPPER collection (Array/Set/Dict) returns a raw
        # `T*` that must be re-adopted into the owning handle — but the return type
        # is modelled ARRAY-kind (decl=None), so is_class_shaped misses it. The
        # RECEIVER carries the real wrapper class, so build the wrap from it:
        # `_ev_unique<ENVZN::Array<…>>(more->map(…))`. Without it a raw `Array*` →
        # `_ev_unique<Array<…>>` fails clang (not implicit).
        # Generalized from clone-only to ANY method whose
        # return is modelled ARRAY-kind on a PARAMETRIC wrapper-collection receiver
        # — map/filter/clone all return the receiver's collection type. A non-
        # parametric receiver (`String->split()→String[]`) is excluded: String has
        # no type-args, so its structural-array return stays correctly unwrapped.
        _wrap_collection = e.callee.name == "clone"
        if (
            not _wrap_collection
            and e.recv is not None
            and e.type is not None
            and e.type.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.FIXED_ARRAY)
        ):
            _rrt = getattr(e.recv, "type", None)
            if _rrt is not None and _rrt.kind is TypeKind.REFERENCE:
                _rrt = _rrt.inner
            # "Is the receiver a PARAMETRIC class?" alone is true of ANY generic user
            # class, not just the wrapper collections described above. Inside
            # `CLASS Bag[V]`, a plain SELF-method call returning an array
            # (`int32[] items = build()`) would be re-adopted into the ENCLOSING class:
            #     EvArray<int32_t> items = _ev_unique<Bag<V>>(build());
            # — clang-rejecting C++, which appears only once the template is
            # INSTANTIATED, at the first consumer.
            #
            # A call on SELF is NEVER one of these re-adopting collection methods (map /
            # filter / clone are called on a collection you hold, not on `this`), so
            # SELF is excluded, while `nums->map(...)` stays wrapped.
            #
            # A NON-self call on a generic USER class whose method returns a value-array
            # (`Holder[T].idx() RETURNS int32[]`, `Column[T].sortedIndices()`) would
            # likewise re-adopt the by-value `EvArray` into the receiver's handle —
            #     EvArray<int32_t> xs = _ev_unique<Holder<int64_t>>(h->idx());
            # — clang-rejecting C++. The map/filter/clone case this block exists for is
            # exclusive to the kernel WRAPPER collections (their nominal-collection return
            # is caught by the class-shaped block above; only a genuine collection receiver
            # ever needs this structural-array re-adoption), so gate on that: a user class
            # returning a value-array returns it BY VALUE, no re-wrap.
            if (
                _rrt is not None
                and _rrt.decl is not None
                and _rrt.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS)
                and getattr(_rrt, "args", None)
                and _rrt.decl.name in _wrapper_collections()
                and not isinstance(e.recv, ir.IrSelf)
            ):
                _wrap_collection = True
        if _wrap_collection and e.recv is not None:
            rt = getattr(e.recv, "type", None)
            if rt is not None and rt.kind is TypeKind.REFERENCE:
                rt = rt.inner
            # A native array's `clone()` returns the array BY VALUE
            # (shape_queries.is_array_backing), so there is no handle to re-adopt it into.
            if (
                rt is not None
                and rt.decl is not None
                and rt.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS)
                and not sq.is_array_backing(rt)
            ):
                base = tl.lower_class_name(rt, self.u)
                if tl.cxx_qualifier(rt.decl, self.u) is None:
                    ns = self._wrap_namespace(rt.decl.name, module=rt.decl.module)
                    if ns:
                        base = f"{ns}::{base}"
                return f"_ev_unique<{base}>({raw})"
        return raw

    def _maybe_memory_intrinsic(self, e):
        """Does:    recognizes the System bulk-memory intrinsics `memoryCompare`,
                 `memoryCopy` and `memoryWord` (System.ev) and lowers them inline, never
                 as a real method call or FOREIGN.
        When:    _e_IrCall (expression path) and _s_IrExprStmt (stmt_return.py, a void
                 `memoryCopy` statement), so neither escapes to a real call.
        Expects: e: an IR expression.
        Returns: _emit_memory_intrinsic's text when `e` is an IrCall of one of those
                 names whose owner's last `::` segment is `System`; None otherwise.
        Mutates: nothing.
        Fails:   returns None when `e` is not one of them.
        Errors:  none of its own; an error from _emit_memory_intrinsic propagates.

        `System` is reserved and non-shadowable (I.D.ix), so the owner name is a
        definitive tag. The emitted form is equivalent to the element-wise semantic
        body: the same result and safety, N per-element checks hoisted into one range
        check per run.
        """
        if (
            isinstance(e, ir.IrCall)
            and e.callee.name in ("memoryCompare", "memoryCopy", "memoryWord")
            and e.callee.owner is not None
            and e.callee.owner.name.rsplit("::", 1)[-1] == "System"
        ):
            return self._emit_memory_intrinsic(e)
        return None

    def _emit_memory_intrinsic(self, e):
        """Does:    lowers a System memory intrinsic to one bounds-checked inline operation:
                 `memoryWord` to an 8-byte native-endian load, `memoryCompare` to
                 `std::memcmp` normalized to -1/0/1, `memoryCopy` to `std::memcpy`.
        When:    _maybe_memory_intrinsic.
        Expects: e: the intrinsic's IrCall, with its arguments in System.ev's order.
        Returns: an immediately-invoked lambda. Each array argument is bound once to a
                 `const auto&` (`auto&` for the copy destination) through _arr_ref_expr,
                 so any argument shape works with single evaluation; each range is
                 checked once against the array's length, raising through
                 `ENVZN::_value_array_throw_oob`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        The once-per-call range check hoists the N per-element bounds checks the
        semantic body emits, and returns exactly what System.ev's element-wise body
        would. `memoryWord`'s byte order is native: it is for hashing, where only
        consistency matters.
        """
        if e.callee.name == "memoryWord":
            # `System->memoryWord(a, off)` → one native-endian 8-byte load from
            # a.data()+off, bounds-checked once (off+8 <= a.length). std::memcpy
            # into a uint64 is the portable unaligned-load idiom (clang folds it
            # to a single load); byte order is native (L1 is for hashing, where
            # only consistency matters).
            a, off = e.args[0], e.args[1]
            ae = self._arr_ref_expr(a)
            la = self._len_of("_a", a)
            ao = self.emit_expr(off)
            return (
                f"([&]() -> uint64_t {{ "
                f"const auto& _a = {ae}; int64_t _wo = {ao}; "
                f"{self._run_check('_wo', '8', la)}"
                f"uint64_t _w; std::memcpy(&_w, {self._base_of('_a', a)} + _wo, 8); return _w; }}())"
            )
        nn = self.emit_expr(e.args[4])
        if e.callee.name == "memoryCompare":
            a, a_off, b, b_off, _ = e.args
            ae, be = self._arr_ref_expr(a), self._arr_ref_expr(b)
            la, lb = self._len_of("_a", a), self._len_of("_b", b)
            ao, bo = self.emit_expr(a_off), self.emit_expr(b_off)
            return (
                f"([&]() -> int32_t {{ "
                f"const auto& _a = {ae}; const auto& _b = {be}; "
                f"int64_t _ao = {ao}, _bo = {bo}, _n = {nn}; "
                f"{self._run_check('_ao', '_n', la)}{self._run_check('_bo', '_n', lb)}"
                f"int _r = std::memcmp({self._base_of('_a', a)} + _ao, "
                f"{self._base_of('_b', b)} + _bo, static_cast<size_t>(_n)); "
                f"return _r < 0 ? -1 : (_r > 0 ? 1 : 0); }}())"
            )
        # memoryCopy — in-place, the destination range must already be live
        # (dstOff+n <= dst.length); one std::memcpy, non-overlapping runs.
        dst, d_off, src, s_off, _ = e.args
        de, se = self._arr_ref_expr(dst), self._arr_ref_expr(src)
        ld, ls = self._len_of("_d", dst), self._len_of("_s", src)
        do, so = self.emit_expr(d_off), self.emit_expr(s_off)
        return (
            f"([&]() -> void {{ "
            f"auto& _d = {de}; const auto& _s = {se}; "
            f"int64_t _do = {do}, _so = {so}, _n = {nn}; "
            f"{self._run_check('_do', '_n', ld)}{self._run_check('_so', '_n', ls)}"
            f"std::memcpy({self._base_of('_d', dst, mutable=True)} + _do, "
            f"{self._base_of('_s', src)} + _so, static_cast<size_t>(_n)); }}())"
        )

    @staticmethod
    def _run_check(off: str, n: str, length: str) -> str:
        """Does:    spells the one range check of a memory intrinsic's run `[off, off + n)`
                 against an array's length, in int64 and without forming `off + n`, so no
                 offset or count can wrap past the check.
        When:    _emit_memory_intrinsic, once per array argument.
        Expects: off, n: C++ int64_t locals (or an int64 literal for n). length: the
                 array's length as an int64 C++ expression (_len_of).
        Returns: one C++ `if` statement raising through `ENVZN::_value_array_throw_oob`
                 with the first index the element-wise body would refuse: n when n is
                 negative, off when off lies outside [0, length], else length.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            f"if ({n} < 0 || {off} < 0 || {off} > {length} - {n}) "
            f"ENVZN::_value_array_throw_oob({n} < 0 ? {n} : "
            f"(({off} < 0 || {off} > {length}) ? {off} : {length}), {length}); "
        )

    def _is_cells(self, arg) -> bool:
        """Does:    tests whether an argument is C's own array of cells: a fixed `T[N]` or a
                 CONSTANT table.
        When:    _len_of and _base_of.
        Expects: arg: an IR expression. The emitter's current CONSTANT tables and owner
                 are read when set.
        Returns: is_c_cells's answer, True or False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return is_c_cells(
            arg, getattr(self, "_cur_const_tables", ()), getattr(self, "_cur_owner", None)
        )

    @staticmethod
    def _bound_array(arg):
        """Does:    finds the array a memory intrinsic binds: _arr_ref_expr reads through a
                 REFERENCE bridge (IrAddressOf) and through a fixed array's view
                 (IrArrayView), so the length and base are the inner array's, and a fixed
                 array's are its C cells'.
        When:    _len_of, _base_of and _arr_ref_expr.
        Expects: arg: the argument's IR expression.
        Returns: the IrAddressOf's inner expression, an IrArrayView's cells, or `arg` itself.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A view is a descriptor built as a temporary of its full expression; a reference
        bound to it inside the intrinsic's lambda would outlive it, so the lambda binds
        the cells the view names instead.
        """
        if isinstance(arg, ir.IrAddressOf):
            arg = arg.inner
        return arg.cells if isinstance(arg, ir.IrArrayView) else arg

    def _len_of(self, local: str, arg) -> str:
        """Does:    spells the length of an array bound to a local.
        When:    _emit_memory_intrinsic, for each array argument.
        Expects: local: the C++ local the array is bound to. arg: the argument's IR
                 expression.
        Returns: C cells' `std::extent_v` as int64_t; a native array's `store.length`;
                 otherwise `<local>.length()`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        arg = self._bound_array(arg)
        t = getattr(arg, "type", None)
        if self._is_cells(arg):
            return f"((int64_t)std::extent_v<std::remove_cvref_t<decltype({local})>>)"
        return f"{local}.store.length" if self._native_elem(t) is not None else f"{local}.length()"

    def _base_of(self, local: str, arg, *, mutable: bool = False) -> str:
        """Does:    spells the first slot of an array bound to a local, for a bulk memory op.
        When:    _emit_memory_intrinsic, for each array argument.
        Expects: local: the C++ local. arg: the argument's IR expression. mutable: True
                 for the copy destination.
        Returns: `(&<local>[0])` for C cells; otherwise _arr_base's spelling for the
                 array's element.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        arg = self._bound_array(arg)
        if self._is_cells(arg):
            return f"(&{local}[0])"
        return self._arr_base(
            local, mutable=mutable, elem=self._native_elem(getattr(arg, "type", None))
        )

    def _arr_ref_expr(self, arg) -> str:
        """Does:    emits an array argument as a reference a `const auto&` can bind: a
                 POINTER-shaped REFERENCE (a reference-returning call such as
                 `bb->data()`, or a raw reference pointer) is dereferenced `(*expr)`.
        When:    _emit_memory_intrinsic, for each array argument.
        Expects: arg: the argument's IR expression.
        Returns: the C++ text; a value-reference param (in self._cur_ref_var_names) and a
                 plain value array stay as emitted. An IrAddressOf bridge is read through
                 to its inner array first, and a fixed array's view (IrArrayView) to its C
                 cells, spelled as a value by _nd_recv.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.

        AN `IrAddressOf` BRIDGE IS UNDONE HERE. Since `REFERENCE T[]`
        joined the pointer ABI, `normalize_borrow_transitions` wraps an owned array
        argument in IrAddressOf so an ordinary call receives `&x`. These intrinsics
        splice a lambda that binds `const auto& _a` and reaches it with `.`, so they
        want the VALUE; `IrAddressOf(inner=x)` means "x's address", so `inner` is x,
        and the bridge decision stays upstream.
        """
        # AN `IrAddressOf` BRIDGE IS UNDONE HERE. Since `REFERENCE T[]`
        # joined the pointer ABI, `normalize_borrow_transitions` wraps an owned array
        # argument in IrAddressOf so an ordinary call receives `&x`. These intrinsics
        # are not ordinary calls: they splice a lambda that binds `const auto& _a`
        # and reaches it with `.`, so they want the VALUE, not its address. Reading
        # through the wrapper is exact — `IrAddressOf(inner=x)` means "x's address",
        # so `inner` is x — and keeps the bridge decision upstream where it belongs
        # rather than suppressing it for these call sites.
        if isinstance(arg, ir.IrAddressOf):
            arg = arg.inner
        if isinstance(arg, ir.IrArrayView):
            return self._nd_recv(arg.cells)
        s = self.emit_expr(arg)
        t = getattr(arg, "type", None)
        is_ref = (t is not None and t.kind is TypeKind.REFERENCE) or getattr(
            arg, "returns_reference", False
        )
        # A value-reference PARAM (`REFERENCE char8[]` → C++ `const EvArray&`,
        # tracked in _cur_ref_var_names) is already a reference — reach it
        # directly. Only a POINTER-shaped REFERENCE (a reference-returning call
        # like `bb->data()`, or a raw ref pointer) derefs. Mirrors _e_IrIndex.
        is_value_ref = (
            isinstance(arg, ir.IrVarRef)
            and (nm.cxx_spelling(arg) if getattr(arg, "name", None) else None)
            in self._cur_ref_var_names
        )
        return f"(*({s}))" if (is_ref and not is_value_ref) else s

    def _emit_call_raw(self, e):
        """Does:    emits the bare call `recv.m(args)` / `Owner::m(args)` / `m(args)`, WITHOUT
                 the class-shaped-return owning-handle wrap. A FOREIGN BIND call is
                 wrapped in its FOREIGN bounds checks.
        When:    _e_IrCall; _s_IrReturn and _s_IrExprStmt (stmt_return.py),
                 _s_IrMultiAssign (stmt_assign.py) and _emit_pipe_call (pipe.py), where
                 the result is a tuple or is discarded rather than an owning handle.
        Expects: e: the IrCall.
        Returns: the call text. For a FOREIGN BIND: _emit_foreign_call's call, bare when
                 _foreign_bounds_prologue has nothing to check or fill, else inside a
                 lambda that runs the checks first and, when there is a fill step,
                 holds the result as `_fill` and runs that step before returning it.
                 Every other call: _emit_call_raw_nonforeign's.
        Mutates: self._foreign_arg_override, extended with the prologue's argument locals
                 while the FOREIGN call is lowered and restored afterwards (saved, not
                 cleared, so a FOREIGN call nested in another's argument keeps the
                 outer overrides).
        Fails:   never.
        Errors:  NotImplementedError ("FINAL inline splice: later 49d") for an inline
                 candidate: a compiler bug, never a user error.
        """
        if e.is_inline_candidate:
            raise NotImplementedError("FINAL inline splice: later 49d")
        name = nm.cpp_method_name(e.callee.name)
        # FOREIGN BIND: a bare C symbol called via FOREIGN::name(...). build_ir
        # routes it recv=None / owner=None; emit with a global-scope `::` and cast
        # each UNSAFE.HANDLE arg to void*.
        if e.is_foreign:
            # The arrays this binding bounds are checked BEFORE the
            # C call, each argument evaluated once (see `_foreign_bounds_prologue`).
            # The prologue installs the argument overrides the lowering below
            # reads; they live exactly as long as this one call's lowering.
            pre, bound, post = self._foreign_bounds_prologue(e, self._foreign_binds.get(name))
            if not pre and not post:
                return self._emit_foreign_call(e, name)
            # Saved and restored, not cleared: a FOREIGN call nested inside
            # another's argument must not drop the outer call's overrides.
            saved = self._foreign_arg_override
            self._foreign_arg_override = saved + bound
            try:
                inner = self._emit_foreign_call(e, name)
            finally:
                self._foreign_arg_override = saved
            if post:
                # The count step reads the call's result, so the result is held.
                return (
                    f"([&]() {{ {' '.join(pre)} auto _fill = {inner}; "
                    f"{' '.join(post)} return _fill; }}())"
                )
            return f"([&]() -> decltype(auto) {{ {' '.join(pre)} return {inner}; }}())"
        return self._emit_call_raw_nonforeign(e, name)

    def _emit_foreign_call(self, e, name):
        """Does:    lowers a FOREIGN BIND call itself: `(::name)(args)` with every boundary
                 conversion, the `LOAD` temps, and the SETS_ERRNO and owned-return
                 wrappers. Split out of _emit_call_raw so the bounds-check
                 lambda can wrap it.
        When:    _emit_call_raw.
        Expects: e: the FOREIGN IrCall; `e.foreign_ops` and `e.foreign_return` carry the
                 crossings normalize_foreign_ops decided. name: the C symbol.
        Returns: the C++ text. Each argument by its op: a C-ABI `LOAD` scalar through a
                 seeded temp written back on every exit; a by-value C-ABI argument
                 checked (_c_abi_checked); a `LOAD` FOREIGN struct as `&h`; a
                 generic bind's plain `T v` moved into raw storage; a char-family array
                 passed as `void*`; otherwise _emit_foreign_arg. A generic bind's
                 compiler-filled facts are spliced in at their C positions. The result:
                 a generic bind's element moved out or referenced; SETS_ERRNO as a
                 `(value, STATUS)` tuple, FAILURE(strerror, errno) on the sentinel; a C
                 string as a String (null to EMPTY), freed when the bind owns it; a
                 NULL-terminated string array as a `String[]`; a string dictionary
                 through _emit_foreign_dict_return; a `C.*` return checked into its
                 widest primitive; `RETURNS binary` cast to `binary`; else the bare call.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        The parentheses in `(::name)` keep a C function-like macro of the same name
        (macOS's `sigaddset` & co.) from expanding; the `::` keeps a sibling method of
        that name out of reach (evir/nodes.py, IrCall.is_foreign). A SETS_ERRNO LOAD
        binding (`pread`/`recv` used as a pipe) also has to set the buffer length.
        I.D.x: a `C.*` RETURN may not enter Envzn storage at its C width;
        before the checked return, `int32 got = FOREIGN::recv(...)` emitted
        `int32_t got = <ssize_t expr>` with no guard (Socket.ev:31-40).
        """
        fb = self._foreign_binds.get(name)
        fparams = fb.params if fb is not None else ()
        rt = fb.return_type if fb is not None else None
        # LOAD value-array OUT-param (`read(fd, LOAD buf, cap)`): C writes raw
        # bytes into a buffer, so allocate a temp C array, pass it, then copy
        # the written bytes back into the EvArray and update its length — a bare
        # `buf.mutable_data()` writes into the storage but leaves length=0, so
        # downstream `buf[i]` reads throw out-of-range (the EvArray subscript
        # bounds-checks against length). This is needed
        # for BOTH plain and SETS_ERRNO binds — a SETS_ERRNO LOAD binding
        # (`pread`/`recv` used as a pipe) ALSO has to set the buffer length
        # (or `File.readAt` reads `scratch[i]` after a `pread` that left
        # length 0 → uncaught throw). The errno-tuple wrap is layered on top.
        temp_specs = []  # (tname, elt_cpp, buf_expr)
        c_specs = []  # (tname, c_cpp, var_expr, env_cpp) — scalar LOAD
        # DEAD-CANDIDATE 2026-12-03 — nothing appends to h_specs: analyze/opaque_calls
        # rewrites a LOAD into an opaque through a typed local, so it is always empty.
        # Remove after a clean full run:
        # h_specs = []  # (tname, pointee_cpp, opaque_field) — LOAD handle into opaque
        mv_specs = []  # (tname, elem_cpp, value_expr) — a generic bind's plain `T v`
        fargs_list = []
        # Each argument's crossing is DECIDED in `evir/build_ir/normalize_foreign_ops`
        # and read here from `e.foreign_ops`; this loop spells it.
        ops = e.foreign_ops
        for i, a in enumerate(e.args):
            p = fparams[i] if i < len(fparams) else None
            op = ops[i] if i < len(ops) else None
            kind = op.kind if op is not None else ir.ForeignArg.DIRECT
            if kind is ir.ForeignArg.LOAD_SCALAR and p is not None and p.type is not None:
                # C-ABI SCALAR out-param (`LOAD C.size_t siglen` →
                # `size_t *`). IN/OUT, not write-only: EVP_DigestSign reads
                # *siglen as the buffer capacity AND writes the length back,
                # so the temp is SEEDED from the caller's value. `LOAD` adds
                # no return slot (the `pread` precedent) — the result is
                # written straight back into the caller's variable, which
                # E2102 already guarantees is a named one.
                tname = f"_ct_{i}"
                c_cpp = self._ty(p.type)
                at = getattr(a, "type", None)
                env_cpp = self._ty(at) if at is not None else "uint64_t"
                c_specs.append((tname, c_cpp, self.emit_expr(a), env_cpp))
                fargs_list.append(f"&{tname}")
            elif kind is ir.ForeignArg.C_ABI_CHECKED and p is not None and p.type is not None:
                # I.D.x: a BY-VALUE C-ABI arg is checked on the same
                # contract as the LOAD form above. Without this the arg
                # rides C++'s implicit integer conversion, which truncates
                # silently — the exact hazard the family exists to remove.
                c_cpp = self._ty(p.type)
                fargs_list.append(_c_abi_checked(self.emit_expr(a), c_cpp, "C-ABI argument"))
            elif kind is ir.ForeignArg.LOAD_STRUCT:
                # A `LOAD <FOREIGN_TYPE>`
                # out-param passes `&handle` uniformly — the C function writes
                # through it. The handle's storage shape sets the depth: a
                # value handle (`struct stat`) → `&h` = `T*` (caller-allocated,
                # stat); a pointer handle (`struct addrinfo *`) → `&h` = `T**`
                # (callee-allocated, getaddrinfo).
                at = getattr(a, "type", None)
                fargs_list.append(f"&{self.emit_expr(a)}")
            elif kind is ir.ForeignArg.ELEMENT_MOVE:
                # A generic bind's plain `T v`: the value is moved into raw
                # storage, where no destructor runs on it, and C takes its bytes.
                tname = f"_mv_{i}"
                av = self._peel_coerce(a)
                v = self.emit_expr(av)
                # A VALUE CLASS element from an adopted call result arrives as the
                # `_ev_unique<T>` the call was adopted into, and `T(std::move(handle))`
                # is ambiguous (the handle converts to both `T&&` and `const T&`).
                # Move the object out of it, as _argop_materialize does for a by-value
                # parameter. Hidden while elementCopy was inlined; `--no-inline` shows it
                # (NativeArray[FormatArgument].appendAll).
                et = e.type_args[0] if e.type_args else None
                if (
                    et is not None
                    and et.kind is TypeKind.VALUE_CLASS
                    and isinstance(av, ir.IrCall)
                    and self._call_result_is_adopted(av)
                ):
                    v = f"*{v}"
                mv_specs.append((tname, self._foreign_elem_cpp(e), v))
                fargs_list.append(f"static_cast<const void*>({tname})")
            elif kind is ir.ForeignArg.OPAQUE_ARRAY:
                # An `opaque` (void*) param receiving a char-family value-array
                # passes the array's data pointer cast to void* — the generic-
                # void*-that-means-char* case (SNI hostname into SSL_ctrl).
                if self._native_elem(getattr(a, "type", None)) is not None:
                    fargs_list.append(f"(void*)(({self.emit_expr(a)}).store.data)")
                else:
                    fargs_list.append(f"(void*)(({self.emit_expr(a)}).data())")
            else:
                fargs_list.append(self._emit_foreign_arg(a, p, op))
        # `(::name)(args)`, not `::name(args)`: a C function-like macro of the
        # same name (macOS's `sigaddset` & co.) expands only when its name is
        # followed directly by `(`, so the parentheses send the call to the
        # real function. The `::` keeps a sibling method of that name out of
        # reach (evir/nodes.py, IrCall.is_foreign).
        if e.foreign_facts:
            # a generic bind's compiler-filled arguments, at their C positions
            explicit, spliced = iter(fargs_list), []
            facts = {f.pos: f for f in e.foreign_facts}
            for i in range(len(fargs_list) + len(facts)):
                spliced.extend(
                    self._foreign_fact_args(facts[i]) if i in facts else [next(explicit)]
                )
            fargs_list = spliced
        erop = e.foreign_return
        if erop is not None and erop.kind is ir.ForeignReturn.ELEMENT_MOVE:
            fargs_list.append("static_cast<void*>(_ev_out)")  # `RETURNS T`: trailing out
        call = f"(::{name})({', '.join(fargs_list)})"
        if erop is not None and erop.kind in (
            ir.ForeignReturn.ELEMENT_REF,
            ir.ForeignReturn.ELEMENT_MOVE,
        ):
            # A generic bind's own `T`. Nothing else of the general path applies:
            # its arguments are a STRUCT's address, `C.*` widths and elements.
            tc = self._foreign_elem_cpp(e)
            pre = " ".join(
                f"alignas({t}) unsigned char {n}[sizeof({t})]; "
                f"::new (static_cast<void*>({n})) {t}(std::move({v}));"
                for n, t, v in mv_specs
            )
            if erop.kind is ir.ForeignReturn.ELEMENT_REF:
                # A REFERENCE T is a pointer to the referent: through an owning
                # handle's `get()` for a class slot (`_ev_ref_of`), the slot itself
                # for a value. An UNSAFE handle slot IS a pointer, which
                # `_ev_ref_of` would take for an already-made borrow, so its
                # address is spelled directly.
                cv = "" if erop.writes else "const "
                et = e.type_args[0]
                if et.kind is TypeKind.PRIMITIVE and Adjective.UNSAFE in et.adjectives:
                    ref = f"static_cast<{cv}{tc}*>({call})"
                else:
                    ref = f"ENVZN::_ev_ref_of(*static_cast<{cv}{tc}*>({call}))"
                return f"([&]() {{ {pre} return {ref}; }}())" if pre else ref
            return (
                f"([&]() -> {tc} {{ {pre} alignas({tc}) unsigned char _ev_out[sizeof({tc})]; "
                f"{call}; {tc}* _ev_p = std::launder(reinterpret_cast<{tc}*>(_ev_out)); "
                f"{tc} _ev_r = std::move(*_ev_p); std::destroy_at(_ev_p); return _ev_r; }}())"
            )
        if mv_specs:
            pre = " ".join(
                f"alignas({t}) unsigned char {n}[sizeof({t})]; "
                f"::new (static_cast<void*>({n})) {t}(std::move({v}));"
                for n, t, v in mv_specs
            )
            call = f"([&]() {{ {pre} return {call}; }}())"
        # The result's crossing is DECIDED in `normalize_foreign_ops.return_op` and read
        # from `e.foreign_return`.
        rop = e.foreign_return
        rkind = rop.kind if rop is not None else ir.ForeignReturn.DIRECT
        sets_errno = rkind is ir.ForeignReturn.ERRNO_PIPE and fb is not None
        # I.D.x: a `C.*` RETURN may not enter Envzn storage at its C width —
        # the value lands in the widest fixed-width primitive of the same
        # signedness, through the same checked conversion the argument
        # direction uses. Before this, `int32 got = FOREIGN::recv(...)`
        # emitted `int32_t got = <ssize_t expr>` with no guard at all: the
        # promise that an out-of-range inbound value "raises MathError rather
        # than truncating" was honoured OUTBOUND only. (Measured in
        # Networking's emitted C++, and recorded at Socket.ev:31-40.)
        rt_is_c_abi = (
            rop.checked
            if sets_errno and rop is not None
            else rkind is ir.ForeignReturn.C_ABI_CHECKED
        )
        # DEAD-CANDIDATE 2026-12-03 — h_specs (retired above) was always empty, so its arm
        # never held. Remove after a clean full run:
        # if temp_specs or c_specs or h_specs:
        if temp_specs or c_specs:
            # Build the alloc / copy-back / free fragments shared by both the
            # plain and errno forms. Copy-back (which sets length) runs only on
            # a successful read (`_r > 0`).
            pre, post, free, wb = [], [], [], []
            for tname, elt_cpp, buf in temp_specs:
                cap = f"{tname}_cap"
                pre.append(
                    f"int32_t {cap} = ({buf}).capacity(); "
                    f"{elt_cpp}* {tname} = new {elt_cpp}[{cap}];"
                )
                post.append(
                    f"{{ int32_t _copy = (_r > {cap}) ? {cap} : "
                    f"static_cast<int32_t>(_r); ({buf}).clear(); "
                    f"for (int32_t _i = 0; _i < _copy; ++_i) {{ "
                    f"({buf})[({buf}).length()] = {tname}[_i]; }} }}"
                )
                free.append(f"delete[] {tname};")
            # Seed each C-ABI temp BEFORE the call (the param is in/out —
            # EVP_DigestSign reads *siglen as the buffer capacity), and write
            # it back on EVERY exit path. `wb` is spliced everywhere `free`
            # is, because `free` already has exactly that property. On the
            # errno failure arm the C function may not have written the
            # out-param — the temp still holds the seeded inbound value, so
            # the write-back is a no-op there rather than garbage.
            for tname, c_cpp, var, env_cpp in c_specs:
                # I.D.x: the inbound conversion is CHECKED, not silent. A
                # value outside the platform's range for the C type raises
                # MathError (I.F.ii(a.iii)) rather than truncating — a
                # silently narrowed `size_t` is the wrapped-size defect the
                # memory-safety floor forbids. Round-trip compare: cast
                # down, cast back, require equality. On LP64 both are 64-bit
                # so this folds away; it earns its keep on a target where
                # they differ, which is the whole reason this family exists.
                pre.append(
                    f"{c_cpp} {tname} = {_c_abi_checked(var, c_cpp, 'C-ABI out-param seed')};"
                )
                # I.D.x on the INBOUND half: the write-back was a bare
                # static_cast, so whatever C wrote into the temp entered Envzn
                # storage unchecked — the seed was guarded and its own result
                # was not.
                wb.append(f"{var} = {_c_abi_checked(tname, env_cpp, 'C-ABI out-param result')};")
            # A handle out-param seeds EMPTY (out-only, like a fresh typed
            # local) and boxes into its `opaque` field on every exit path.
            # Splice as a PRE-JOINED string, empty when there is no
            # write-back. A bare f"{' '.join(wb)} " would emit a stray space
            # into every existing LOAD-buffer call and break golden for
            # bindings this feature does not touch.
            wb_s = (" ".join(wb) + " ") if wb else ""
            if sets_errno:
                # Combined: temp-buffer length-copyback + the (value, STATUS)
                # errno-tuple wrap. On the sentinel, FAILURE(strerror, errno) and
                # skip the copy-back; otherwise copy back (set length) + SUCCESS.
                rt_cpp = self._ty(rt) if rt is not None else "int32_t"
                out_cpp = _c_abi_canon(rt_cpp) if rt_is_c_abi else rt_cpp
                val = _c_abi_checked("_r", out_cpp, "C-ABI return value") if rt_is_c_abi else "_r"
                sentinel = self._errno_sentinel(fb)
                return (
                    f"([&]() -> _EvTuple<{out_cpp}, _EvStatus> {{ "
                    f"{' '.join(pre)} {rt_cpp} _r = {call}; "
                    f"if (_r == {sentinel}) {{ int _e = errno; {' '.join(free)} "
                    f"{wb_s}"
                    f"return {{{val}, _STATUS_FAILURE(std::strerror(_e), _e)}}; }} "
                    f"if (_r > 0) {{ {' '.join(post)} }} {' '.join(free)} "
                    f"{wb_s}"
                    f"return {{{val}, _STATUS_SUCCESS()}}; }}())"
                )
            r_cpp = self._ty(rt) if rt is not None else "int32_t"
            out_cpp = _c_abi_canon(r_cpp) if rt_is_c_abi else r_cpp
            val = _c_abi_checked("_r", out_cpp, "C-ABI return value") if rt_is_c_abi else "_r"
            return (
                f"([&]() -> {out_cpp} {{ {' '.join(pre)} {r_cpp} _r = {call};"
                f" if (_r > 0) {{ {' '.join(post)} }} {' '.join(free)} "
                f"{wb_s}"
                f"return {val}; }}())"
            )
        # SETS_ERRNO → `(value, STATUS)` tuple, FAILURE(strerror, errno) on the
        # sentinel.
        if sets_errno:
            rt_cpp = self._ty(rt)
            out_cpp = _c_abi_canon(rt_cpp) if rt_is_c_abi else rt_cpp
            val = _c_abi_checked("_r", out_cpp, "C-ABI return value") if rt_is_c_abi else "_r"
            sentinel = self._errno_sentinel(fb)
            return (
                f"([&]() -> _EvTuple<{out_cpp}, _EvStatus> {{ auto _r = {call}; "
                f"if (_r == {sentinel}) {{ int _e = errno; return "
                f"{{{val}, _STATUS_FAILURE(std::strerror(_e), _e)}}; }} "
                f"return {{{val}, _STATUS_SUCCESS()}}; }}())"
            )
        # String return: UTF-8 `const char*` → fresh String, null → EMPTY.
        # Caller-owned ($* / $(freer)) frees the raw pointer.
        if rkind is ir.ForeignReturn.CSTRING and fb is not None:
            if fb.owned_return is None:
                return (
                    f"([&]() -> _ev_unique<String> {{ const char* _r = {call}; "
                    f"return _r ? ENVZN::_string_from_utf8(_r) "
                    f": make_ev_unique<String>(); }}())"
                )
            freer = "::free" if fb.owned_return == "free" else fb.owned_return
            return (
                f"([&]() -> _ev_unique<String> {{ const char* _r = {call}; "
                f"if (!_r) return make_ev_unique<String>(); "
                f"auto _s = ENVZN::_string_from_utf8(_r); "
                f"{freer}((void*)_r); return _s; }}())"
            )
        # String[] return: a NULL-terminated `const char**` → an EvArray of
        # String (the array-at-the-boundary form — foreignSurfaceSmoke / the
        # Regex deferral). Each C string is wrapped via _string_from_utf8 and
        # move-appended through the _ObjectArray HWM proxy (`_out[len] = …`).
        if rkind is ir.ForeignReturn.CSTRING_ARRAY and rt is not None and fb is not None:
            arr_ty = self._ty(rt)
            return (
                f"([&]() -> {arr_ty} {{ const char** _r = {call}; "
                f"{arr_ty} _out; if (_r) {{ for (int _i = 0; _r[_i]; ++_i) {{ "
                + (
                    f"{self._native_cell('_out', '_out.store.length', self._native_elem(rt), 'grow')} = "
                    if self._native_elem(rt) is not None
                    else "_out[_out.length()] = "
                )
                + f"ENVZN::_string_from_utf8(_r[_i]); }} "
                f"{self._free_c_string_array(fb)}}} "
                f"return _out; }}())"
            )
        # DEAD-CANDIDATE 2026-12-12 — a FOREIGN Dictionary return is expanded into ordinary
        # statements by analyze/foreign_marshal.py (I.N(h.xi)), so `marshal_impl` is never
        # stamped; remove after a clean full-suite run.
        # # Dictionary[String, String, H] return: a NULL-terminated `const char**`
        # # of alternating key,value,...,NULL → a Dictionary handle (the
        # # dictionary-at-the-boundary form). Build a ChainedHashDictionary and
        # # insert each decoded pair; the concrete handle upcasts to the
        # # Dictionary interface return type.
        # if rkind is ir.ForeignReturn.CSTRING_DICT and rt is not None and fb is not None:
        #     return self._emit_foreign_dict_return(
        #         rt, fb.marshal_impl, call, self._free_c_string_array(fb)
        #     )
        if rt_is_c_abi:
            return _c_abi_checked(call, _c_abi_canon(self._ty(rt)), "C-ABI return value")
        # A bind declaring `RETURNS binary` receives a C `uint8_t` — C has no
        # octet type, so the value arrives as a plain byte and has to be made
        # into one on the way in. This is the inbound twin of the `LOAD
        # binary[]` -> `void*` rule: the boundary is exactly where the octet's
        # identity is handed over and taken back.
        if rkind is ir.ForeignReturn.OCTET:
            return f"static_cast<binary>({call})"
        return call

    def _foreign_elem_cpp(self, e) -> str:
        """Does:    names the C++ slot type of a generic bind call's `[T]`: the instance's
                 own element once the call sits in a template instance.
        When:    _emit_foreign_call, for an element argument or an element return.
        Expects: e: the generic bind's IrCall, with at least one type argument.
        Returns: the element's C++ type.
        Mutates: nothing.
        Fails:   never.
        Errors:  IndexError when the call has no type argument: a compiler bug, never a
                 user error.
        """
        return tl._array_elem(e.type_args[0], self.u)

    def _errno_sentinel(self, fb) -> str:
        """Does:    emits the value a SETS_ERRNO result is compared with.
        When:    _emit_foreign_call, for a SETS_ERRNO binding.
        Expects: fb: the binding; its `sets_errno_sentinel` is set.
        Returns: `nullptr` for `SETS_ERRNO(EMPTY)` on a pointer return;
                 otherwise the emitted integer literal.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the sentinel propagates.
        """
        if isinstance(fb.sets_errno_sentinel, ir.IrEmpty):
            return "nullptr"
        return self.emit_expr(fb.sets_errno_sentinel)

    def _foreign_bounds_prologue(
        self, e, fb
    ) -> tuple[list[str], tuple[tuple[object, str], ...], list[str]]:
        """Does:    lowers the runtime half of the FOREIGN array-bounds rule: the
                 checks run BEFORE the C call, and the fill step that sets a `LOAD`
                 array's length.
        When:    _emit_call_raw, for every FOREIGN BIND call.
        Expects: e: the FOREIGN IrCall. fb: its binding, or None. The verdicts are read off
                 `fb.bounds` and `fb.fill_from_count`, decided once by
                 normalize_foreign_ops.foreign_bind_facts.
        Returns: (pre, bound, post): the statements run before the call; the (IR node,
                 local) pairs the argument lowering emits in place of each bound
                 argument, matched by identity; and the statements run after it against
                 its result `_fill`. ([], (), []) when there is no binding or nothing to
                 check or fill.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        `compiler/common/foreign_bounds.classify` decides, from the binding alone, how
        C knows where each 1-D native array ends (the analyzer reports its UNBOUNDED
        verdict as E2154, so none reaches here). This lowers the three checkable
        verdicts into statements run inside the call's own lambda:

          BOUNDED     0 <= L <= count   (ELEMENTS)
                      0 <= L <= count * sizeof(C element)   (BYTES)
          INT_BUFFER  count >= 1
          C_STRING    a 0 element occurs within length()

        `count` is `length()` for a read parameter and `capacity()` under LOAD (what C
        may write into). A failure raises IndexOutOfBoundsError through the kernel's
        `_value_array_throw_oob(requested, available)`. A negative length is tested
        only for a signed C type: an unsigned `C.size_t` already raises MathError
        through the I.D.x checked conversion.

        EACH ARGUMENT IS EVALUATED EXACTLY ONCE. Every checked array and every
        by-value length is bound to a local here, in parameter order. A `LOAD` length
        (an in/out C-ABI scalar) is NOT bound: its write-back must reach the caller's
        own variable, and E2102 guarantees it is a plain name, whose second read has
        no effect.

        THE FILL STEP (translate request load_fill_count, option C). A `LOAD` array is
        written by C straight into its own storage, so afterwards its length must say
        how many elements C wrote:
          * a binding whose return is named `count`, with exactly one `LOAD` array:
            after the call the length is set to that count, converted to the unit of
            the array's bound and clamped to the bound;
          * any other bounded `LOAD` array: before the call (after the checks) the
            array grows to its bound, never shrinks, each added
            slot zeroed, so C fills it and a C failure leaves zeros rather than stale
            bytes.
        """
        if fb is None:
            return [], (), []
        fparams = fb.params
        params = [
            _fbounds.BindParam(
                p.name,
                self._type_name(p.type),
                _bounds_shape(p.type),
                bool(getattr(p, "is_load", False)),
            )
            for p in fparams
        ]
        # The verdicts are DECIDED once, from the binding, in `normalize_foreign_ops.
        # foreign_bind_facts` (`fb.bounds`, `fb.fill_from_count`),
        # which the analyzer's E2154 check classifies identically.
        verdicts = [
            v
            for v in fb.bounds
            if v.index < len(e.args) and all(c.index < len(e.args) for c in v.lengths)
        ]
        load_arrays = [
            i
            for i, bp in enumerate(params)
            if bp.is_load and bp.shape is _fbounds.Shape.ARRAY and i < len(e.args)
        ]
        counted = fb.fill_from_count and len(load_arrays) == 1
        filled = {
            v.index: v
            for v in verdicts
            if v.index in load_arrays and v.kind is ir.ForeignBound.BOUNDED
        }
        if not verdicts and not counted:
            return [], (), []
        array_ix = {v.index for v in verdicts} | (set(load_arrays) if counted else set())
        length_ix = {c.index for v in verdicts for c in v.lengths}
        pre: list[str] = []
        bound: list[tuple[object, str]] = []
        arrays: dict[int, tuple[str, str]] = {}  # index -> (local, op)
        native_ix: set[int] = set()  # the native arrays among them
        lengths: dict[int, str] = {}  # index -> C++ text of L
        for i in sorted(array_ix | length_ix):
            a = e.args[i]
            if i in array_ix:
                arg_cpp, op = self._foreign_array_operand(a)
                local = f"_fb{i}"
                pre.append(f"auto&& {local} = ({arg_cpp});")
                arrays[i] = (local, op)
                if self._native_elem(getattr(self._peel_coerce(a), "type", None)) is not None:
                    native_ix.add(i)
                bound.append((a, local))
            elif params[i].is_load:
                lengths[i] = f"({self.emit_expr(a)})"
            else:
                local = f"_fl{i}"
                pre.append(f"auto {local} = ({self.emit_expr(a)});")
                lengths[i] = local
                bound.append((a, local))
        for v in verdicts:
            local, op = arrays[v.index]
            _cnt = "capacity" if params[v.index].is_load else "length"
            count = f"{local}{op}store.{_cnt}" if v.index in native_ix else f"{local}{op}{_cnt}()"
            if v.kind is ir.ForeignBound.INT_BUFFER:
                pre.append(f"if ({count} < 1) ENVZN::_value_array_throw_oob(0, 0);")
            elif v.kind is ir.ForeignBound.C_STRING:
                n = f"{local}{op}store.length" if v.index in native_ix else f"{local}{op}length()"
                data = f"{local}{op}store.data" if v.index in native_ix else f"{local}{op}data()"
                pre.append(
                    f"if ({n} == 0 || std::memchr({data}, 0, "
                    f"static_cast<size_t>({n})) == nullptr) "
                    f"ENVZN::_value_array_throw_oob({n}, {n});"
                )
            else:
                for c in v.lengths:
                    avail = f"static_cast<int64_t>({count})"
                    if c.unit is ir.ForeignUnit.BYTES:
                        pointee = tl.ffi_c_pointee(params[v.index].element or "")
                        avail = f"({avail} * static_cast<int64_t>(sizeof({pointee})))"
                    L = lengths[c.index]
                    # `L < 0`. For a length bound as an UNSIGNED C-ABI type
                    # (`C.size_t`) the I.D.x checked conversion already raises
                    # MathError on a negative value, and it is the more precise
                    # verdict (a sign that cannot cross), so the test is gated
                    # on the C type's own signedness — the same `is_signed_v`
                    # question `_c_abi_checked` asks, never a list of names.
                    lt = fparams[c.index].type
                    neg = f"std::cmp_less({L}, 0)"
                    if self._type_name(lt) in _C_ABI_NAMES:
                        neg = f"(std::is_signed_v<{self._ty(lt)}> && {neg})"
                    pre.append(
                        f"if ({neg} || "
                        f"std::cmp_greater({L}, {avail})) "
                        f"ENVZN::_value_array_throw_oob("
                        f"static_cast<int64_t>({L}), {avail});"
                    )
        post: list[str] = []
        for i in load_arrays:
            if i not in arrays:
                continue
            local, op = arrays[i]
            arr = f"(*{local})" if op == "->" else local
            fv = filled.get(i)
            per: str | None = None  # elements in the bound, C++ text
            unit_div = ""
            if fv is not None and fv.lengths:
                c = fv.lengths[0]
                per = f"static_cast<int64_t>({lengths[c.index]})"
                if c.unit is ir.ForeignUnit.BYTES:
                    pointee = tl.ffi_c_pointee(params[i].element or "")
                    unit_div = f" / static_cast<int64_t>(sizeof({pointee}))"
                    per = f"({per}{unit_div})"
            if counted:
                result = "_EvGet<0>(_fill)" if fb.sets_errno_sentinel is not None else "_fill"
                got = f"(static_cast<int64_t>({result}){unit_div})"
                if per is not None:
                    got = f"std::min<int64_t>({got}, {per})"
                if i in native_ix:
                    post.append(f"ENVZN::_ev_arr_set_filled(&{arr}.store, {got});")
                else:
                    post.append(f"{arr}._ev_set_filled({got});")
            elif per is not None:
                # Grow to the bound, never shrink: C fills
                # exactly the bound, so elements past it keep the caller's values
                # and only the elements the growth adds start at zero.
                if i in native_ix:
                    # The growing write of the last cell in the bound: every cell
                    # it adds is EMPTY, so C sees zeros past the old length.
                    elem = self._native_elem(getattr(self._peel_coerce(e.args[i]), "type", None))
                    tc = tl._array_elem(elem, self.u)
                    cell = self._native_cell(arr, "_fn - 1", elem, "grow")
                    pre.append(
                        f"{{ int64_t _fn = {per}; "
                        f"if ({arr}.store.length < _fn) {cell} = std::type_identity_t<{tc}>{{}}; }}"
                    )
                else:
                    pre.append(
                        f"{{ int64_t _fn = {per}; "
                        f"if (static_cast<int64_t>({arr}.length()) < _fn) {arr}[_fn - 1] = "
                        f"std::remove_cvref_t<decltype(*{arr}.data())>{{}}; }}"
                    )
        return pre, tuple(bound), post

    def _emit_call_raw_nonforeign(self, e, name: str) -> str:
        """Does:    emits the bare call for every call that is not a FOREIGN BIND, with its
                 call-site type arguments spelled explicitly (I.K.vi.f.i).
        When:    _emit_call_raw.
        Expects: e: the IrCall; `e.kind` says which receiverless call it is. name: the
                 callee's C++ method name.
        Returns: the call text. Receiverless: a self or lambda call through the self
                 door (_self_call, the sibling's free function when there is one, bound
                 to the splice receiver inside a FINAL-inline splice), a lambda bare; a
                 NAMESPACE's static `Owner::m(args)`; a SINGLETON's free function on its
                 instance; otherwise `Owner::m(args)`, the owner module-qualified by
                 _owner_cxx. On SELF: a SUPER call reaches the parent's body (its
                 free-function copy or SUPER helper, else _super_call with the body
                 name for a dispatched method); a plain self call goes through the door.
                 On any other receiver: the free function (or dispatcher) on the
                 receiver, an interface lens's dispatcher, or `recv<sep>m(args)`.
        Mutates: the fallback census, noting `call_kind.no_owner` for a call with no
                 kind and no owner (unreachable in a well-formed module).
        Fails:   never.
        Errors:  none of its own; an error emitting a receiver or argument propagates.

        The owner's C++ spelling comes from PROVENANCE, not the NAME: a cross-module owner
        spelled by its bare tail (`SpecialFunctions::logGamma`) is undeclared in the
        consumer. A self call is qualified with `this->` ALWAYS: two-phase lookup does not find an
        inherited member of a dependent base (`CLASS Stack[T] EXTENDS Array[T]`)
        through an unqualified name. A lambda stays bare, and so does a NAMESPACE,
        whose methods are static and have no `this`.
        """
        args = self._emit_args(e)
        # 3C — call-site TYPE ARGUMENTS (I.K.vi.f.i). `IrCall.type_args` has been
        # carried, fully-resolved, since abbf23cb and read by nobody; this is its
        # first consumer. They must be emitted EXPLICITLY: a generic method's `T`
        # commonly appears only in the RETURN type (`Codec.parse[T](String)
        # RETURNS (T | STATUS)`), so C++ cannot deduce it from the arguments.
        _targs = ""
        if getattr(e, "type_args", None):
            _targs = "<" + ", ".join(self._ty(t) for t in e.type_args) + ">"
        name = f"{name}{_targs}"
        if e.recv is None:
            # build_ir routes implicit-self + lambda + free-function + singleton +
            # namespace receivers here (recv None). WHICH of those it is comes from
            # the stamped `kind` — NOT from `owner is None`.
            #
            # That nullability test is what this fix removed. `(recv=None,
            # owner=None)` meant implicit-self OR free function OR lambda, so
            # `_lower_CallStmt` had to leave the owner None to land in the
            # implicit-self branch — which made the callee unresolvable and blinded
            # every build_ir pass to those calls. See nodes.CallKind.
            owner_tid = e.callee.owner
            if e.kind in (ir.CallKind.SELF, ir.CallKind.LAMBDA):
                # Implicit-self sibling call (or a lambda-local invoke). Inside a
                # FINAL-inline splice the implicit `this` is the OUTER class, so a
                # sibling method of the inlined class must bind to the splice
                # receiver.
                _spliced = e.kind is ir.CallKind.SELF and self._splice_self_method(e.callee.name)
                _start = (
                    self._inline_self_class
                    if _spliced and self._inline_self_class is not None
                    else self._cur_class
                )
                _fn = (
                    self._free_callee(e, start=_start)
                    if e.kind is ir.CallKind.SELF and _start is not None
                    else None
                )
                if _fn is not None:
                    # The sibling's free function (or dispatcher) on SELF.
                    raw = self._self_call(name, args, spliced=_spliced, fn=_fn + _targs)
                elif _spliced:
                    raw = self._self_call(name, args, spliced=True)
                elif e.kind is ir.CallKind.SELF:
                    # `this->`, ALWAYS.
                    #
                    # A bare call resolves only while the class has no DEPENDENT
                    # base. With templated inheritance (`CLASS Stack[T] EXTENDS
                    # Array[T]`), C++ two-phase lookup does not find inherited
                    # members through an unqualified name, and `append(value)` in
                    # Stack.push would be `error: explicit qualification required to
                    # use member 'append' from dependent base class`.
                    #
                    # UNIFORM rather than conditional: the emitter qualifies
                    # inherited FIELDS this way (`this->length`) too. Qualifying only
                    # the inherited-and-templated case would leave the next shape to
                    # rediscover the failure; `this->`
                    # is correct for every self-call a non-static member body can
                    # make, so making it unconditional removes the failure class.
                    #
                    # LAMBDA stays bare — a lambda-local invoke is not a member,
                    # and `this->` would not resolve.
                    #
                    # AND A NAMESPACE STAYS BARE TOO. A NAMESPACE's methods emit
                    # as STATIC functions, where `this` does not exist at all —
                    # `return (this->isAlpha(c) || this->isDigit(c))` in
                    # CharClassifier drew `invalid use of 'this' outside of a
                    # non-static member function`. `_cur_class_name` is exactly
                    # this distinction already: decl_class sets it, decl_namespace
                    # sets it to None. Not a narrowing of the rule — `this` has to
                    # exist before it can be written.
                    raw = self._self_call(name, args)
                else:
                    raw = f"{name}({args})"
            elif owner_tid is None:
                # No kind and no owner. The CallKind invariant rejects UNSET, so
                # this is unreachable in a well-formed module — counted so that
                # claim is MEASURED rather than asserted in a comment. A non-zero
                # count here means a call reached emit without a kind.
                _census.note("call_kind.no_owner")
                raw = f"{name}({args})"
            # The C++ spelling of the owner comes from PROVENANCE, not from the
            # NAME. The TypeId is a real identity, so its bare tail
            # (`SpecialFunctions::logGamma`) would be undeclared in a consumer;
            # `_owner_cxx` qualifies it to its module.
            elif self.u.is_namespace(owner_tid):
                raw = f"{self._owner_cxx(owner_tid)}::{name}({args})"  # NAMESPACE static
            elif self.u.is_singleton(owner_tid):
                # A SINGLETON's method is a free function on its instance.
                _fn = self._free_callee(e, start=owner_tid)
                raw = (
                    self._free_call(_fn + _targs, f"&{self._owner_cxx(owner_tid)}", args)
                    if _fn is not None
                    else f"{self._owner_cxx(owner_tid)}.{name}({args})"
                )
            else:
                raw = f"{self._owner_cxx(owner_tid)}::{name}({args})"
        elif isinstance(e.recv, ir.IrSelf):
            if getattr(e, "is_super", False):
                # SUPER->m(args): a qualified static call to the direct parent's
                # version — `this->Parent::m(args)`. The callee owner is the parent
                # class (build_ir resolved it against the parent). Bare `this->` is
                # correct even inside a subclass method that overrides `m` (the
                # qualification bypasses the override, reaching the base version).
                parent = e.callee.owner.name if e.callee.owner is not None else ""
                # A dispatched method's entry would dispatch again, back to this
                # override; SUPER means the parent's BODY, `_ev_<m>`.
                # The parent's body is its free function, called on SELF.
                _hit = self._class_method_target(e)
                _host = self._cur_class
                if _hit is not None and _host is not None and _flatten.has_free_functions(_hit[0]):
                    # The parent body a SUPER call reaches is kept in this class
                    # as its SUPER helper.
                    from compiler.evir.flatten import flat_plan as _fp

                    _sym = dispatch.owner_symbol(_hit[0])
                    _winner = any(
                        dispatch.owner_symbol(self._flat_world()[f.owner]) == _sym
                        and f.method.name == _hit[1].name
                        and dispatch.slot_key(f.method) == dispatch.slot_key(_hit[1])
                        for f in _fp(_host, self._flat_world()).methods
                    )
                    # The parent body is still the class's own for that slot (no
                    # override replaced it): the class's copy. Else its SUPER helper.
                    _fn = (
                        dispatch.function_name(dispatch.owner_symbol(_host), _hit[1])
                        if _winner
                        else dispatch.super_helper_name(dispatch.owner_symbol(_host), _sym, _hit[1])
                    )
                    raw = self._self_call(name, args, fn=_fn + _targs)
                    return raw
                target = self._callee_method(e)
                if target is not None and (
                    target.is_override
                    or target.is_abstract
                    or getattr(target, "is_base_virtual", False)
                ):
                    name = dispatch.body_name(name)
                raw = self._super_call(parent, name, args)
            else:
                # implicit-self call: `this->` out-of-line; splice-recv-bound in a
                # splice. THE SECOND of the two implicit-self paths — this one
                # carries an `IrSelf` RECEIVER, where the branch above carries
                # `recv=None` and a stamped `CallKind.SELF`. Qualifying only the
                # first left `append(value)` in Stack.push still bare, because an
                # inherited sibling call arrives down THIS path; both must agree.
                # `this->` only where `this` exists — see the NAMESPACE note on
                # the recv=None path above; the door spells both.
                _spliced = self._inline_recv is not None
                _start = (
                    self._inline_self_class
                    if _spliced and self._inline_self_class is not None
                    else self._cur_class
                )
                _fn = self._free_callee(e, start=_start) if _start is not None else None
                if _fn is not None:
                    raw = self._self_call(name, args, spliced=_spliced, fn=_fn + _targs)
                else:
                    raw = self._self_call(name, args, spliced=_spliced)
        else:
            recv_str, sep = self._recv_form(e.recv)
            _fn = None
            if sep in ("->", ".") and self._is_class_receiver(e.recv):
                _fn = self._free_callee(e, start=self._receiver_class_start(e.recv))
            elif (
                sep in ("->", ".")
                and e.callee.owner is not None
                and self._class_node(e.callee.owner) is not None
            ):
                # A receiver narrowed by `WHEN x IS C` keeps its lens type; the
                # callee's owner is the class the call resolved on.
                _fn = self._free_callee(e)
            elif sep in ("->", ".") and self._class_node(self._narrowed_bound(e.recv)) is not None:
                _fn = self._free_callee(e, start=self._narrowed_bound(e.recv))
            _ic = None
            if _fn is None and sep in ("->", ".") and not _targs:
                _it = e.recv.type.inner if e.recv.type.kind is TypeKind.REFERENCE else e.recv.type
                if (
                    _it.kind is TypeKind.INTERFACE
                    or self._iface_node(e.callee.owner) is not None
                    or self._iface_node(self._narrowed_bound(e.recv)) is not None
                ):
                    # A call through an interface lens is its dispatcher.
                    _ic = self._iface_call(e, recv_str, args)
            if _fn is not None:
                # `recv->m(args)` is `m`'s free function (or dispatcher) on recv.
                raw = self._free_call(_fn + _targs, self._free_recv(recv_str), args)
            elif _ic is not None:
                raw = _ic
            else:
                raw = f"{recv_str}{sep}{name}({args})"
        return raw

    def _emit_args(self, e) -> str:
        """Does:    emits a method call's argument list, each argument shaped for its
                 parameter.
        When:    _emit_call_raw_nonforeign, and _emit_pipe_call (pipe.py).
        Expects: e: the IrCall; `e.arg_ops` may carry build_ir-stamped ownership ops.
        Returns: the comma-joined argument text; "" for no arguments. Each argument goes
                 through _emit_method_call_arg with its parameter and op, wrapped in
                 `_ev_as_lens` when a class passes to a lens-typed pointer parameter
                 (X25), and pinned to its resolved type when the overload is ambiguous.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        A CALL ON A TYPE-PARAMETER RECEIVER BORROWS ITS ARGS.
        `.key->equals(other.key)` inside `WHEN K IMPLEMENTS Equatable[K]` has owner
        `K`: the callee is not resolvable until instantiation, so no params are known,
        and the args were emitted RAW. Whatever interface K satisfies, a bare
        type-parameter param on it is a BORROW, so such an argument goes through
        `_ev_borrow_of` (BORROW_OF), or the proxy-aware BORROW for a subscript of a
        concrete class element. Only when nothing is stamped and nothing resolved: a
        real param or a stamped op always wins.

        A SUBSTRATE CALL KEEPS ITS OWN C++ ABI. On an N-D or fixed array
        receiver the callee is a hand-written C++ method taking a C++ reference, so
        the address-of bridge must not fire (`sa.equals(&sb)` was refused); an
        unstated or ADDRESS_OF op becomes PASS. A 1-D array's methods are
        NativeArray's own, declared in Envzn. build_ir packs a variadic tail.
        """
        params = self._callee_params(e)
        # Pin an ambiguous overload's args to their RESOLVED param
        # type so C++ cannot re-resolve the call to a different overload than Envzn did.
        # Only fires on the numeric-vs-boolean conflict — every other call emits unchanged.
        _pin = self._call_needs_pin(e)
        # A CALL ON A TYPE-PARAMETER RECEIVER BORROWS ITS ARGS.
        #
        # `.key->equals(other.key)` inside `WHEN K IMPLEMENTS Equatable[K]` has
        # owner `K`: the callee is not resolvable until instantiation, so
        # `_callee_params` returns None and the args were emitted RAW — handing a
        # `const _ev_unique<String>` to a `const String*` slot.
        #
        # But the param SHAPE is knowable even though the param is not. Whatever
        # interface K turns out to satisfy, a bare type-parameter param on it is
        # spelled `_ev_borrow_t<T>` (type_lowering's REFERENCE arm), i.e. a
        # BORROW. So every such argument goes through
        # `_ev_borrow_of`, whose `if constexpr` picks `.get()` for a handle
        # instantiation and passes a primitive / VALUE CLASS through untouched —
        # the same bridge the classifier already uses for type-param ARGS, applied
        # now on the strength of the RECEIVER.
        #
        # Only when nothing is stamped and nothing resolved: a real param or a
        # build_ir-stamped op always wins.
        # BOTH SPELLINGS, for the reason `normalize_receivers` states about its own
        # `_tp` test: a bare `K` receiver and a `REFERENCE K` one (whose type is
        # REFERENCE-wrapping-TYPE_PARAM) are the same unresolvable-until-
        # instantiation case. `OrderedArray.equals` reaches it as
        # `REFERENCE T one =@ other.data[index]` then `one->equals(...)`.
        _rt = getattr(e.recv, "type", None)
        _tp_recv = (
            params is None
            and _rt is not None
            and (
                _rt.kind is TypeKind.TYPE_PARAM
                or (
                    _rt.kind is TypeKind.REFERENCE
                    and getattr(_rt, "inner", None) is not None
                    and _rt.inner.kind is TypeKind.TYPE_PARAM
                )
            )
        )

        def _borrowable(a) -> bool:
            """Does:    tests whether an argument to a type-parameter receiver can take the
                     `_ev_borrow_of` bridge.
            When:    _emit_args's `arg`, on a type-parameter receiver with no stamped op.
            Expects: a: the argument's IR expression.
            Returns: True for a variable or field read whose type is a type parameter, a
                     class, an interface or a REFERENCE (a `=@` local is already a raw borrow
                     pointer, which `_ev_borrow_of` passes straight back); else False.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            _at = getattr(a, "type", None)
            return (
                isinstance(a, (ir.IrVarRef, ir.IrFieldRead))
                and _at is not None
                and _at.kind
                in (
                    TypeKind.TYPE_PARAM,
                    TypeKind.CLASS,
                    TypeKind.INTERFACE,
                    # A `=@` REFERENCE LOCAL is ALREADY a raw
                    # borrow pointer. Omitted here it fell to
                    # `_emit_call_arg`'s deref-by-default, which
                    # emitted `(*b_key)` — a `const String` into a
                    # `const String*` slot. `_ev_borrow_of` passes
                    # a pointer straight back (neither an owning
                    # handle nor a class value), so the same
                    # bridge answers this shape too.
                    TypeKind.REFERENCE,
                )
            )

        # A SUBSTRATE CALL KEEPS ITS OWN C++ ABI. When the receiver
        # is a storage shorthand (`T[]`, `T[N]`, `T[N+]`, N-D), the callee is a
        # HAND-WRITTEN method on `_ValueArray`/`_ObjectArray`/`_NdArray`, and
        # those take `const _ObjectArray<…>&` — a C++ reference, not the pointer
        # our own `REFERENCE T[]` parameters lower to.
        #
        # So the address-of bridge must not fire here: `sa->equals(sb)` on two
        # `String[]` locals emitted `sa.equals(&sb)` and clang refused it
        # ("could not match '_ObjectArray<…>' against 'EvArray<…>*'"). The
        # pointer ABI is a fact about ENVZN-declared parameters; the substrate
        # predates it and is not ours to reinterpret.
        _rt_arr = getattr(e.recv, "type", None)
        # Both spellings: a bare `T[]` receiver and a `REFERENCE T[]` one.
        if (
            _rt_arr is not None
            and getattr(_rt_arr, "kind", None) is TypeKind.REFERENCE
            and getattr(_rt_arr, "inner", None) is not None
        ):
            _rt_arr = _rt_arr.inner
        _substrate_recv = (
            _rt_arr is not None
            and getattr(_rt_arr, "kind", None) in _ARRAY_RECV_KINDS
            # A 1-D array's methods are NativeArray's own, declared
            # in Envzn.
            and getattr(_rt_arr, "kind", None) not in (TypeKind.ARRAY, TypeKind.SSO_ARRAY)
        )

        def arg(i, a):
            """Does:    emits one argument of the call, choosing its ownership op and shaping it
                     for its parameter.
            When:    _emit_args, for each argument in order.
            Expects: i: the argument's index. a: its IR expression.
            Returns: _emit_method_call_arg's text for the op: the stamped op, PASS on a
                     substrate receiver, BORROW_OF or BORROW on a type-parameter receiver;
                     wrapped in `_ev_as_lens` for a lens widening onto a pointer parameter,
                     and pinned through _pin_create_arg when the call needs pinning.
            Mutates: nothing.
            Fails:   never.
            Errors:  none of its own; an error emitting the argument propagates.
            """
            p = params[i] if (params is not None and i < len(params)) else None
            _op = e.arg_ops[i] if i < len(e.arg_ops) else None  # the stamped op
            if _substrate_recv and _op in (None, "", "ADDRESS_OF"):
                _op = "PASS"
            if _tp_recv and not _op and _borrowable(a):
                _op = "BORROW_OF"
            elif (
                _tp_recv
                and not _op
                # A TYPE_PARAM storage cell arrives as `IrDeref(IrElementRef)`:
                # build_ir's normalize_storage_cells already took it as the
                # element (never the write proxy), so it borrows like any
                # other subscript read here.
                and (
                    isinstance(a, (ir.IrIndex, ir.IrProvenReadAt))
                    or (isinstance(a, ir.IrDeref) and isinstance(a.inner, ir.IrElementRef))
                )
                and (_et := getattr(a, "type", None)) is not None
                and _et.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.TYPE_PARAM)
            ):
                # A SUBSCRIPT needs the proxy-aware bridge, not `_ev_borrow_of`:
                # an object array's `operator[]` yields a `_Ref` PROXY, and
                # `_ev_borrow_of` would deduce T as the proxy. BORROW routes to
                # `_emit_borrow_arg`'s IrIndex arm, which converts the proxy to the
                # element handle and then takes its pointee.
                # A TYPE_PARAM element (`Array[T]`'s own backing, where T is
                # `_ev_unique<DataValue>` at this instantiation) cannot pick
                # between `.get()` and pass-through at emit time — that is the
                # `_ev_borrow_of` if-constexpr case. A CONCRETE class element
                # takes the proxy-aware BORROW bridge.
                _op = "BORROW_OF" if _et.kind is TypeKind.TYPE_PARAM else "BORROW"
            src = self._emit_method_call_arg(a, p, _op)
            # A class object passed to a lens-typed pointer parameter (an
            # interface, a parent class): no C++ base relates them (X25).
            if (
                p is not None
                and (
                    self._lens_widens(p.type, getattr(a, "type", None))
                    or self._narrowed_arg_widens(p.type, a)
                )
                and self._param_type(p).endswith("*")
            ):
                src = f"ENVZN::_ev_as_lens({src})"
            return self._pin_create_arg(src, p, a) if (_pin and p is not None) else src

        return ", ".join(arg(i, a) for i, a in enumerate(e.args))

    def _owner_cxx(self, tid) -> str:
        """Does:    spells a call owner in C++: module-qualified for a dependency, bare
                 otherwise.
        When:    _emit_call_raw_nonforeign, for a NAMESPACE, SINGLETON or static owner.
        Expects: tid: the owner's TypeId.
        Returns: `<module>::<name>` when the owner's module is neither the kernel
                 (`ENVZN`) nor this module; otherwise the bare name.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A dep's namespace/singleton lives inside its own C++ namespace, so a consumer
        must say `AdvancedMath::SpecialFunctions`. The KERNEL stays bare — it is in
        scope via `using namespace ENVZN` — matching `_wrap_namespace`'s rule, and a
        LOCAL owner is bare because a module's own name wins. It reads `.module`
        (identity) rather than re-splitting `.name`: after 2c the name is the bare head
        and the qualifier is a separate, structured field.
        """
        mod = getattr(tid, "module", None)
        if mod and mod != "ENVZN" and mod != self.ir.root.name:
            return f"{mod}::{tid.name}"
        return tid.name

    def _call_owner_class(self, e):
        """Does:    finds the class a call dispatches on, for callee-param and owning-flag
                 resolution.
        When:    _callee_method, _callee_decl_return_is_type_param and _call_needs_pin
                 (call_args.py); tests/test_arg_ops_upstream.py.
        Expects: e: the IrCall.
        Returns: the owner's symbol (_owner_symbol_of) for a static owner, else for the
                 receiver's nominal type. None for a LAMBDA or FOREIGN call
                 (`ir._KINDS_NO_OWNER`), whose kind says it has no owner. For an
                 owner-less receiverless call, the qualified enclosing class (None
                 outside a class); otherwise None.
        Mutates: the fallback census, noting `call_owner.cur_class` when it falls back to
                 the enclosing class.
        Fails:   returns None when no owner can be found.
        Errors:  never.

        Without the enclosing-class fallback the callee's params are invisible, so a
        forwarded owning param emitted a copy into a deleted `_ev_unique` ctor for
        owning-handle elements (Bug E). SELF calls now carry a real owner (CallKind),
        so the fallback should be rare; the census keeps "should be" honest.
        """
        if e.callee.owner is not None:
            return self._owner_symbol_of(e.callee.owner)
        # A LAMBDA or FOREIGN call has no owner, and its kind says so
        # (`nodes._KINDS_NO_OWNER`). Reading the kind is not a fallback: borrowing
        # the enclosing class here re-derived an owner the IR states is absent, and
        # would hand `func(x)` the parameters of a same-named method of that class.
        if e.kind in ir._KINDS_NO_OWNER:
            return None
        t = getattr(e.recv, "type", None)
        if t is not None and t.decl is not None:
            return self._owner_symbol_of(t.decl)
        if e.recv is None and not getattr(e, "is_foreign", False):
            # Owner-less receiverless call: fall back to the class being emitted.
            # SELF calls now carry a real owner (CallKind), so this should be rare;
            # counted to keep "should be" honest.
            _census.note("call_owner.cur_class")
            return self._qual(self._cur_class) if self._cur_class is not None else None
        return None

    def _free_c_string_array(self, fb) -> str:
        """Does:    builds the frees a `$*` / `$(freer)` binding owes a NULL-terminated
                 `const char**` result: each element string, then the array.
        When:    _emit_foreign_call, for a String[] return and a dictionary return.
        Expects: fb: the binding; `owned_return` names its freer, or is None.
        Returns: the free loop text, run after every element is copied, with `::free` for
                 `free`; "" when the binding does not own the result.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A separate pass over every non-null entry, so an unpaired trailing key of a
        Dictionary result is freed too.
        """
        if fb.owned_return is None:
            return ""
        freer = "::free" if fb.owned_return == "free" else fb.owned_return
        return f"for (int _j = 0; _r[_j]; ++_j) {{ {freer}((void*)_r[_j]); }} {freer}((void*)_r); "

    # DEAD-CANDIDATE 2026-12-12 — a FOREIGN Dictionary return is expanded into ordinary
    # statements by analyze/foreign_marshal.py (I.N(h.xi)), so `marshal_impl` is never
    # stamped; remove after a clean full-suite run.
    # def _emit_foreign_dict_return(self, rt, impl, call, frees=""):
    #     """Does:    marshals a NULL-terminated alternating key,value,...,NULL `const char**`
    #              FOREIGN return into a `Dictionary[String,String,H]` handle (the
    #              dictionary-at-the-boundary form).
    #     When:    _emit_foreign_call, for a CSTRING_DICT return.
    #     Expects: rt: the return's ResolvedType. impl: the concrete class the analyzer
    #              stamped (`analyze/foreign_marshal.py`). call: the C call's text.
    #              frees: the frees to run after the copy, or "".
    #     Returns: a lambda that builds the concrete dictionary, inserts each decoded
    #              pair, and returns it upcast to the Dictionary return type; a NULL
    #              result gives an empty dictionary.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.

    #     The concrete class is the analyzer's (only for the String/String shape the
    #     boundary admits) — an instance when monomorphized, never rebuilt by name.
    #     """
    #     dict_ty = self._ty(rt)  # _ev_unique<Dictionary<...>>
    #     construct = f"{dict_ty}(make_ev_unique<{tl.lower_class_name(impl, self.u)}>().release())"
    #     # A method is a free function, never a C++ member: insert is the interface's
    #     # dispatcher, called on `_ev_self(_out)`.
    #     insert = self._call_by_name(
    #         rt.decl,
    #         "insert",
    #         "_out",
    #         "->",
    #         "ENVZN::_string_from_utf8(_r[_i]), ENVZN::_string_from_utf8(_r[_i + 1])",
    #         2,
    #     )
    #     return (
    #         f"([&]() -> {dict_ty} {{ const char** _r = {call}; "
    #         f"auto _out = {construct}; "
    #         f"if (_r) {{ for (int _i = 0; _r[_i] && _r[_i + 1]; _i += 2) {{ "
    #         f"{insert}; }} {frees}}} "
    #         f"return _out; }}())"
    #     )

    def _call_result_is_adopted(self, e) -> bool:
        """Does:    tests whether a class-shaped call result comes back as a raw `T*` that
                 _e_IrCall adopts into `_ev_unique<T>(…)`.
        When:    _e_IrCall and _recv_form; _s_IrReturn and _s_IrExprStmt
                 (stmt_return.py); _s_IrAssign (stmt_assign.py); _argop_materialize and
                 _receiver_sep (call_args.py).
        Expects: e: the IrCall.
        Returns: False when the type is not class-shaped; for a `RETURNS REFERENCE`
                 callee (a borrowed `T*`); for a FINAL-class splice; for a value class
                 returned by value (a generic `RETURNS T`, or a lambda
                 invoke); for a value-class element of a non-native value array;
                 and for a primitive-backed value class (`number`). True otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The adopted temporary is an owning handle, so a member chained onto it is
        reached with `->` even when the type is a VALUE CLASS; callers ask
        this rather than re-deriving it. DynamicString / DynamicByteBuffer methods
        (clone-like builders) DO return a raw `T*` and keep the wrap.
        """
        if not sq.is_class_shaped(e.type):
            return False
        # A `RETURNS REFERENCE T` callee hands back a BORROWED `T*` — the object
        # stays its owner's. Adopting it into `_ev_unique<T>` would claim it (and
        # clang rejects the const pointer anyway): `REFERENCE String g =@
        # box->value()` on a `Box[String]`. build_ir stamped `returns_reference`.
        if getattr(e, "returns_reference", False):
            return False
        # A FINAL-class splice never reaches the wrap: `_e_IrCall` returns the
        # stmt-expr value first.
        if not self._suppress_inline and self._inline_target(e) is not None:
            return False
        # A GENERIC `RETURNS T` method instantiated at a by-value class
        # (DynamicString/DynamicByteBuffer) returns the value BY VALUE — there
        # is no raw `T*` via `.release()` to re-wrap. Wrapping it emits
        # `_ev_unique<DynamicString>(DynamicString)` → no matching ctor
        # (Bug D, by-value-class direct-return-to-local). Guarded narrowly:
        # only when the callee's DECLARED return is a type-parameter (so the
        # value comes back by value) AND it resolves to a value class. A
        # CONCRETE value-class return (`ds->clone()` → `DynamicString*`) keeps
        # the wrap, which adopts the pointer then converts to the value local.
        # A LAMBDA invoke (`f(d)` where f: DynamicString -> DynamicString) is
        # the same by-value situation: the C++ lambda returns the
        # value class BY VALUE, so `_ev_unique<DynamicString>(f(d))` has no
        # ctor — the value binds to the value-class local directly, no wrap.
        if (
            e.type.decl is not None
            and self.u.is_value_class(e.type.decl)
            and (self._callee_decl_return_is_type_param(e) or getattr(e, "is_lambda_call", False))
        ):
            return False
        # A VALUE ARRAY's own method (`.data->remove(i)` on a `Money[]`) returns the
        # element BY VALUE — the storage has no class decl to consult, so the
        # type-parameter test above cannot see it. The generic hid this (`T[]`
        # returns a `T`, never class-shaped); a template instance over a value
        # class, or any `Money[]`, does not.
        _recv_t = getattr(getattr(e, "recv", None), "type", None)
        if _recv_t is not None and _recv_t.kind is TypeKind.REFERENCE:
            _recv_t = _recv_t.inner
        if (
            e.type.decl is not None
            and self.u.is_value_class(e.type.decl)
            and _recv_t is not None
            and _recv_t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
            # The C++ array returned its value-class element by value; a native
            # array's instance returns `T*`, adopted like any method's (gate).
            and self._native_elem(_recv_t) is None
        ):
            return False
        # A PRIMITIVE-BACKED value-class (number → Number, complex → Complex)
        # returns its value BY VALUE: its methods construct + return a value
        # (e.g. `a + b` → `Number __op_plus__(...)` returns a `Number`, NOT a
        # raw `Number*`), so there is nothing to re-wrap and
        # `_ev_unique<Number>(Number)` has no ctor. This is narrower than all
        # value-classes on purpose: DynamicString / DynamicByteBuffer methods
        # (clone-like / builders) DO return a raw `T*` and keep the wrap.
        if e.type.decl is not None and e.type.decl.name in primitives.value_class_backing_names():
            return False
        return True

    def _recv_form(self, recv) -> tuple:
        """Does:    spells a receiver for a chained access, with the separator its shape
                 needs.
        When:    _e_IrCall and _emit_call_raw_nonforeign; _s_IrSynchronized
                 (stmt_concurrent.py), _s_IrLoop_form (stmt_control.py) and
                 _field_recv_form (expr_ref.py).
        Expects: recv: the receiver's IR expression.
        Returns: (text, separator). `.` for an IrDeref, a class CONSTANT (a static
                 object, I.K(f)), a SINGLETON, a value-reference param, a VALUE_REF
                 reference to a struct or value class (`const T&`), a VALUE FOREIGN
                 handle, and any other value. `->` for an IrRefOf or IrPipeSlotRef, a
                 REFERENCE, class or interface, a pointer FOREIGN handle, a BORROW-shaped
                 receiver, and an adopted value-class call result.
                 `::` for a NAMESPACE. The self receiver's own spelling and separator.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError ("receiver with no type") for an untyped bare
                 receiver: a compiler bug, never a user error.

        build_ir's normalize_receivers pre-wraps the shape-transition receivers, so the
        wrapper node kind gives the separator; what remains here is
        C++ member-access syntax, not a portable shape decision.
        """
        # build_ir's normalize_receivers pre-wraps the shape-
        # transition receivers — read the wrapper node-kind for the separator (the
        # portable receiver-pointer decision), the bare-receiver separator logic
        # below stays as C++ syntax lowering. IrDeref → `(*recv).`; IrRefOf /
        # IrPipeSlotRef → the pointer forms `->`.
        if isinstance(recv, ir.IrDeref):
            return self.emit_expr(recv), "."
        if isinstance(recv, (ir.IrRefOf, ir.IrPipeSlotRef)):
            return self.emit_expr(recv), "->"
        if isinstance(recv, ir.IrSelf):
            return self._self_ref(), self._inline_recv_sep
        # A SINGLETON's global instance is reached with value-dot (`Sys.field`);
        # a NAMESPACE has no instance, so its member is scope-resolved with `::`
        # (`Math.PI` → `Math::PI`). build_ir binds both as Binding.SINGLETON, so
        # disambiguate on the namespace registry here.
        # A CLASS CONSTANT IS A VALUE, NOT A HANDLE. `CONSTANT
        # String slashLit = "/"` emits a lazy accessor, `static const String&
        # slashLit()` — a static OBJECT, reached as `Fetcher::slashLit()`. The class-kind
        # branch below would spell `->` for it, because a String is normally an
        # owning handle; here there is no handle to dereference, and clang says so
        # ("member reference type 'const String' is not a pointer; did you mean to
        # use '.'?"). I.K(f) makes a CONSTANT a literal VALUE binding, so `.` is
        # the whole of the rule.
        if (
            isinstance(recv, ir.IrVarRef)
            and recv.binding is ir.Binding.CONSTANT
            and (_ct := getattr(recv, "type", None)) is not None
            and not _ct.is_wrapper
            and _ct.kind is TypeKind.CLASS
        ):
            return self.emit_expr(recv), "."
        if isinstance(recv, ir.IrVarRef) and recv.binding is ir.Binding.SINGLETON:
            owner_tid = recv.owner if recv.owner is not None else self.u.type_id(recv.name)
            if self.u.is_namespace(owner_tid):
                return self.emit_expr(recv), "::"
            return self.emit_expr(recv), "."
        # A `const T&` ref-var param is a value reference — its
        # members are reached with `.` even though its type is CLASS/TYPE_PARAM.
        if isinstance(recv, ir.IrVarRef) and nm.cxx_spelling(recv) in self._cur_ref_var_names:
            return self.emit_expr(recv), "."
        # The Array-wrapper subscript (→ IrPipeSlotRef), REFERENCE-to-array
        # (→ IrDeref) and TYPE_PARAM (→ IrRefOf) receivers are wrapped upstream by
        # build_ir's normalize_receivers and handled by the wrapper
        # recognition above — so only the bare-receiver SEPARATOR cases remain here
        # (C++ member-access syntax, not a portable shape decision).
        t = recv.type
        if t is None:
            raise NotImplementedError("receiver with no type")
        # A `REFERENCE` to a STRUCT / VALUE CLASS stamped VALUE_REF lowers to
        # `const T&` (the non-blittable value row of the param modes) — a C++
        # reference, reached with `.`. The pointer rule below spelled `d->name`
        # against `const ExternalDep& d` (epm Externals.validate).
        if (
            t.kind is TypeKind.REFERENCE
            and getattr(recv, "value_shape", None) is ValueShape.VALUE_REF
            and t.inner.kind in (TypeKind.STRUCT, TypeKind.VALUE_CLASS)
        ):
            return self.emit_expr(recv), "."
        if t.kind in (TypeKind.REFERENCE, TypeKind.CLASS, TypeKind.INTERFACE):
            # A reference handle (raw pointer to a class referent — the array
            # referent is the upstream IrDeref case) and an owning class/interface
            # handle both reach members pointer-form `recv->m()`.
            return self.emit_expr(recv), "->"
        # A FOREIGN_TYPE concrete handle reaches its bound-struct members per the
        # bound C type's shape: a POINTER
        # handle (`struct addrinfo *`) uses `->`; a VALUE handle (`struct stat`)
        # uses `.`. (Opaque handles are `void*` with no readable fields.)
        if t.kind is TypeKind.FOREIGN_CONCRETE:
            info = self.u.foreign_types.get(t.decl)
            sep = "." if (info is not None and not info.is_pointer) else "->"
            return self.emit_expr(recv), sep
        # A BORROW-shaped receiver is a `const T*`, so members are reached
        # with `->` regardless of the type's KIND. This matters for a VALUE CLASS,
        # which falls through to the value-dot default below: a value-class LOCAL is
        # a real value and uses `.`, but a value-class BORROW param is a pointer.
        # Keying on the shape rather than the kind is what separates them.
        if getattr(recv, "value_shape", None) is ValueShape.BORROW:
            return self.emit_expr(recv), "->"
        # A VALUE CLASS returned through the pointer ABI is adopted into
        # `_ev_unique<T>(…)` by `_e_IrCall`, so a member chained onto the call is
        # reached through the handle: `h->peek()->identifier()`.
        if (
            isinstance(recv, ir.IrCall)
            and t.kind is TypeKind.VALUE_CLASS
            and self._call_result_is_adopted(recv)
        ):
            return self.emit_expr(recv), "->"
        return self.emit_expr(recv), "."

    def _splice_self_method(self, method_name: str) -> bool:
        """Does:    tests whether an implicit-self call inside a FINAL-inline splice names a
                 sibling method of the inlined class, so it binds to the splice receiver
                 (`_inl_N_recv->method`) rather than the outer class's `this`.
        When:    _emit_call_raw_nonforeign, for a receiverless SELF call.
        Expects: method_name: the callee's name.
        Returns: True inside a splice when the inlined class declares a method of that
                 name; else False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            self._inline_recv is not None
            and self._inline_self_class is not None
            and any(m.name == method_name for m in self._inline_self_class.methods)
        )

    def _wrap_namespace(
        self, class_name: str, *, include_kernel: bool = True, module: str | None = None
    ) -> str | None:
        """Does:    finds the C++ namespace to qualify a class name with.
        When:    _e_IrCall, for the class-shaped-return wrap; _e_IrConvert
                 (expr_operator.py); _e_IrCreate (expr_index_create.py); _e_IrVarRef
                 (expr_ref.py); _emit_when_runtime (when.py).
        Expects: class_name: the class's name. include_kernel: False to leave a kernel
                 class bare. module: the type's declaring module, when known.
        Returns: None for a type of the unit's home module; the module for another
                 non-kernel module;
                 otherwise the first dependency that declares a class of that name
                 (skipping ENVZN when include_kernel is False), or None.
        Mutates: nothing.
        Fails:   returns None when no dependency declares the name.
        Errors:  never.

        The class-shaped-return WRAP qualifies all deps including ENVZN; CREATE
        qualifies explicit deps (`evTest::TestRunner`) but NOT the kernel (`AtomicInt32`
        bare — in scope via `using namespace ENVZN`), so it passes
        include_kernel=False. (The wrap/CREATE ENVZN asymmetry is deliberate.)

        For a LOCAL or a NON-KERNEL-dep type, provenance (the resolved
        TypeId's `.module`) is authoritative: a LOCAL type (module == this module)
        emits bare — a module's own class wins its bare name, never qualified to a
        same-named dependency — and a non-kernel dep qualifies to its module. The
        KERNEL case (`module == "ENVZN"`) and the no-provenance case both fall through
        to the legacy by-name dep scan: that scan leaves a kernel type BARE unless it
        is enumerated in the ENVZN dep's public class list, which keeps template /
        internal kernel types (`Dictionary`, `ReferenceIterator`, `Set`, …) bare
        exactly as before — they are in scope via `using namespace ENVZN`, so
        qualifying them is redundant and would only churn the emit. Provenance is NOT
        used for the kernel because a kernel origin does not, by itself, mean the type
        should carry an `ENVZN::` qualifier.
        """
        if module is not None and module != "ENVZN":
            # The unit's own home: the module for its own unit, the instance's home for a
            # template instance unit (its universe carries it).
            home = getattr(self.u, "home_module", "") or self.ir.root.name
            return None if module == home else module
        for dep in self.ir.deps:
            if not include_kernel and dep.name == "ENVZN":
                continue
            if any(c.id.name == class_name for c in dep.classes):
                return dep.name
        return None

    def _enum_namespace(self, enum_name: str | None) -> str | None:
        """Does:    finds the dependency module (C++ namespace) that declares an enum; the
                 enum analog of _wrap_namespace, which only searches dep CLASSES.
        When:    _e_IrVarRef (expr_ref.py), when the enum's owner carries no namespace.
        Expects: enum_name: the enum's name, or None or "".
        Returns: the first dependency declaring an enum of that name; None for a local
                 enum (no qualifier) and for an empty name.
        Mutates: nothing.
        Fails:   returns None when no dependency declares it.
        Errors:  never.
        """
        if not enum_name:
            return None
        for dep in self.ir.deps:
            if any(en.id.name == enum_name for en in getattr(dep, "enums", ())):
                return dep.name
        return None

    def _iface_method(self, iface_name: str, method_name: str):
        """Does:    looks up a method's signature on an interface, walking every interface
                 it EXTENDS.
        When:    _parametric_adopt_tparam.
        Expects: iface_name: the interface's name. method_name: the method's name.
        Returns: the IrMethodSig, the interface's own winning over an inherited one;
                 None when the interface or the method is unknown.
        Mutates: self._iface_methods, the index over this module's and its dependencies'
                 interfaces, built on first use.
        Fails:   returns None when not found.
        Errors:  never.
        """
        if self._iface_methods is None:
            by_name = {}
            for mod in [self.ir.root, *self.ir.deps]:
                for i in getattr(mod, "interfaces", ()) or ():
                    by_name[i.id.name] = i
            idx: dict[str, dict[str, ir.IrMethodSig]] = {}

            def collect(name, bucket, seen):
                """Does:    gathers one interface's methods, then every parent's, into a bucket,
                         first name wins.
                When:    _iface_method, building the index for each interface.
                Expects: name: the interface's name. bucket: the method-name map being filled.
                         seen: the interfaces already walked.
                Returns: nothing.
                Mutates: bucket (each method name not already present) and seen.
                Fails:   does nothing for an unknown or already-seen name, which makes the walk
                         diamond-safe.
                Errors:  never.

                EVERY parent: `IrInterface.extends` is a TUPLE (I.K.ii(a) — an interface may
                extend one or more).
                """
                i = by_name.get(name)
                if i is None or name in seen:
                    return
                seen.add(name)
                for m in i.methods:
                    bucket.setdefault(m.name, m)
                # EVERY parent: `IrInterface.extends` is a TUPLE (I.K.ii(a) — an
                # interface may extend one or more). `seen` makes the walk
                # diamond-safe.
                for _parent in i.extends or ():
                    collect(_parent.name, bucket, seen)

            for name in by_name:
                collect(name, idx.setdefault(name, {}), set())
            self._iface_methods = idx
        return self._iface_methods.get(iface_name, {}).get(method_name)

    def _parametric_adopt_tparam(self, call):
        """Does:    recognizes a Self-returning clone()-style call on a type-param receiver
                 narrowed by an enclosing `WHEN T IMPLEMENTS X` (the method is declared on
                 X and returns a class-shaped type), for the `_ev_adopt_clone<T>(...)`
                 wrap.
        When:    _argop_materialize, and _argop_classify as the classifier's `adopt`
                 hook (call_args.py); _s_IrLet and _s_IrAssign (stmt_assign.py).
        Expects: call: an IR expression.
        Returns: the receiver's type-parameter name; None when `call` is not a call on
                 a receiver, the receiver is not a type parameter of the current class,
                 no WHEN bound is in force for it, or the bound interface's method is
                 missing or does not return a class-shaped type.
        Mutates: nothing of its own; _iface_method builds its index on first use.
        Fails:   returns None when the call is not that shape.
        Errors:  never.
        """
        if not isinstance(call, ir.IrCall) or call.recv is None:
            return None
        rt = getattr(call.recv, "type", None)
        if rt is None or rt.head.kind is not TypeKind.TYPE_PARAM or rt.head.decl is None:
            return None
        tp = rt.head.decl.name
        if tp not in self._cur_class_tparams:
            return None
        bound = self._when_bounds.get(tp)
        if bound is None:
            return None
        m = self._iface_method(bound, call.callee.name)
        if m is None or m.return_type is None:
            return None
        return tp if sq.is_class_shaped(m.return_type) else None
