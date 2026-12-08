# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/call_args.py — CallArgsMixin — call-argument emission + overload-key matching.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from compiler.cxx_emit import names as nm
from compiler.common import primitives

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind, RefShape, ValueShape
from compiler.evir import nodes as ir
from compiler.cxx_emit import fallback_census as _census
from compiler.evir import shape_queries as sq
from compiler.evir import arg_ops as _arg_ops
from compiler.cxx_emit import type_lowering as tl
from compiler.cxx_emit.emitter.constant_tables import is_constant_table

# The storage-shorthand kinds. A `REFERENCE` to any of these is a pointer to the
# whole container; a PLAIN parameter of one is a value reference.
_ARRAY_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


# Element types whose value-array / ND-array form crosses a FOREIGN BIND as a
# raw C-ABI buffer pointer (`.data()` / `.mutable_data()`): the char/byte family
# plus every fixed-width numeric primitive (BLAS/LAPACK `double*` / `int*`
# operands + `float64[,]` matrices), `int128`/`uint128` included.
#
# DERIVED from the primitive registry, so the analyzer and the emitter read one
# list rather than two kept in sync by hand.
_FFI_BUFFER_ELEMS: frozenset = primitives.FFI_BUFFER_ELEMS  # one registry


def _spelled(tid, u) -> str:
    """Does:    spells a class's C++ name, qualified as the unit being emitted must write it —
             a template instance unit names its consumer's classes `Networking::HttpHeader`
             when inside `namespace ENVZN`.
    When:    CallArgsMixin._argop_materialize (the CLONE_BORROWED and CLONE_REF ops),
             expr_index_create's _e_IrFormatObject, and stmt_assign's
             _s_IrIndexAssign_body.
    Expects: tid: a TypeId. u: the emitting unit's universe.
    Returns: `qualifier::name` (type_lowering.cxx_qualifier), or the bare name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tl._qualified(tid, u)


class CallArgsMixin(_MixinBase):
    # ── calls / create / index ────────────────────────────────────────────────
    def _ref_referent_is_object(self, a) -> bool:
        """Does:    asks whether an `=@` local's referent is a CLASS, INTERFACE or TYPE_PARAM.
        When:    _emit_call_arg, before it dereferences a REFERENCE local.
        Expects: a: an IR expression, normally an IrVarRef.
        Returns: True when the (REFERENCE-peeled) type's head is a class, interface or type
                 parameter; False otherwise, or when the expression has no type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Such a borrow stays a POINTER at every consumer under the unified borrow ABI, so
        deref-by-default is wrong for it: `SortedList`'s `isLessThan(elem)` inside `WHEN T
        IMPLEMENTS Comparable[T]` takes `const Item*`. A borrowed NON-class (primitive /
        struct / value-class) still derefs — that is the common value-param case the
        default was written for.
        """
        t = getattr(a, "type", None)
        if t is None:
            return False
        inner = t.inner if t.kind is TypeKind.REFERENCE and t.args else t
        return inner.head.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.TYPE_PARAM)

    def _emit_call_arg(self, a) -> str:
        """Does:    emits a single call argument where a value is expected, dereferencing the
                 raw-pointer shapes that would otherwise pass a pointer.
        When:    _argop_materialize (the PASS, PASS_CALLARG and MOVE ops), _emit_method_call_arg
                 (its String-move test) and _emit_foreign_arg (a DIRECT argument).
        Expects: a: an IR expression, possibly IrCoerce-wrapped.
        Returns: `*name` for a HANDLE-mode local (a `=@`-bound REFERENCE local, raw `T*`,
                 whose referent is not an object), honouring a FINAL-inline splice rename;
                 `(*call)` for a REFERENCE-returning call; `(*sub)` for a user mirror-accessor
                 subscript; otherwise emit_expr's text. A coercion's cast
                 is reapplied on top of a dereference.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from emit_expr propagates.

        The target-is-reference-param pass-through case needs the callee's parameter
        shape, which this path does not have: deref-by-default matches the common
        value-param case.
        """
        # `a` may be an `IrCoerce`-wrapped scalar crossing — peel
        # to test the structural shape of the SOURCE. Any match below reads
        # the peeled node's own text (never re-running `emit_expr` on the
        # coerce wrapper, which would try to cast the deref-needing shape
        # directly) and reapplies the coercion's own cast on top, so the
        # crossing is not silently dropped when the arg ALSO needs a deref.
        _peeled = self._peel_coerce(a)

        def _wrap(inner: str) -> str:
            """Does:    reapplies the argument's coercion cast on top of a dereferenced form.
            When:    _emit_call_arg, on each dereference it returns.
            Expects: inner: the dereferenced text.
            Returns: the coercion's cast text around `inner` when the argument is an IrCoerce;
                     `inner` unchanged otherwise.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return self._coerce_cast_text(a, inner) if isinstance(a, ir.IrCoerce) else inner

        if (
            isinstance(_peeled, ir.IrVarRef)
            and self._ref_shaped(getattr(_peeled, "type", None))
            and not self._ref_referent_is_object(_peeled)
            and _peeled.binding is ir.Binding.LOCAL
            and nm.cxx_spelling(_peeled) not in self._cur_ref_var_names
        ):
            # honour the FINAL-inline splice rename (`temp` → `_inl_N_temp`) — the
            # local was declared with the prefix, so a deref read must use it too.
            if _peeled.name in self._inline_renames:
                return _wrap(f"*{self._inline_renames[_peeled.name]}")
            return _wrap(f"*{nm.cxx_spelling(_peeled)}")
        # a REFERENCE-returning call value-arg derefs `(*payload->data())`.
        if isinstance(_peeled, ir.IrCall) and _peeled.returns_reference:
            return _wrap(f"(*{self.emit_expr(_peeled)})")
        # a user mirror-accessor subscript (`vec[i]` → operator[] returning MUTABLE
        # REFERENCE T, a raw `T*`) derefs to its value too — the same raw-pointer
        # shape as the ref-local / ref-call above. The value-operand, format, and
        # `=@` contexts deref it too. (Object-shape adapter: reference -> value.)
        if sq.is_mirror_ref_index(_peeled, self.u):
            return _wrap(f"(*{self.emit_expr(_peeled)})")
        return self.emit_expr(a)

    def _emit_call_arg_with_param(
        self, a, param, *, borrow_ptr: bool = True, arg_op: str | None = None
    ) -> str:
        """Does:    emits an argument shaped by its resolved parameter, then applies the two
                 boundary fixes the core cannot: the value-array subscript proxy decay and
                 the octet-crossing cast.
        When:    _emit_method_call_arg and _emit_create_arg.
        Expects: a: the argument expression. param: the resolved IrParam, or None.
                 borrow_ptr: False for a CREATE argument. arg_op: build_ir's stamped
                 ownership op, or None.
        Returns: the core's text; for a concrete-PRIMITIVE value-array subscript (not an
                 Array-wrapper subscript) the value-operand form instead, with any
                 coercion's cast reapplied; then _maybe_cast_octet's cast toward the
                 parameter type.
        Mutates: what the core mutates (the fallback-census counters).
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.

        The core has a dozen `return`s, one per arg-op shape, so the cast is applied at
        the BOUNDARY rather than threaded through each branch — a crossing is a property
        of (param type, argument type), not of which materialization shape the argument
        happened to take. `append(x BAND 0xFF)` is the case that matters: a provably
        masked value the analyzer admits into a `binary` slot, which without this emits a
        bare int.
        """
        out = self._emit_call_arg_with_param_core(a, param, borrow_ptr=borrow_ptr, arg_op=arg_op)
        # VALUE-ARRAY SUBSCRIPT PROXY DECAY at argument position. `_emit_value_
        # operand` carries the decay — a concrete-primitive value-array
        # subscript casts past the C++ write-proxy — but it is called only
        # from the arithmetic/comparison paths, so `f(got[0])` would pass a `_Ref`.
        # That compiles while every element type converted to its parameter in
        # ONE user-defined step (`_Ref<uint8_t>` -> `uint8_t` -> `int64_t` is a
        # user conversion plus a promotion). It stops compiling the moment an
        # element type needs two, which is what a distinct `binary` makes true.
        # The gap is the argument position, not the octet.
        # ONLY a concrete-PRIMITIVE element. The decay exists to cast past the
        # value-array write proxy; an OBJECT array's subscript is a handle
        # (`_ev_unique<String>` / `const String*`) and must keep the borrow/owning
        # treatment the core just computed. Substituting the value-operand form
        # for those threw away the handle ABI and broke identitySmoke and
        # proHashDictionarySmoke — the guard is what makes this a proxy fix
        # rather than a subscript rewrite.
        # `a` may be an `IrCoerce`-wrapped scalar crossing, which
        # is never an `IrIndex` itself — peel to the value UNDERNEATH for this
        # structural test (the decay is a property of the array-subscript
        # SOURCE, not of whatever it happens to be coerced into).
        _peeled = self._peel_coerce(a)
        _et = getattr(_peeled, "type", None)
        # Not an Array-WRAPPER subscript: that is a pipe-XOR `subscript()` whose
        # success slot the core already dereferenced (DEREF_SLOT); the decay would
        # put the tuple back.
        if (
            isinstance(_peeled, (ir.IrIndex, ir.IrProvenReadAt))
            and _et is not None
            and not _et.is_wrapper
            and _et.kind is TypeKind.PRIMITIVE
            and not sq.is_array_subscript(_peeled)
        ):
            out = self._emit_value_operand(_peeled)
            if isinstance(a, ir.IrCoerce):
                # The decay replaced `out` with text built from the PEELED
                # node, bypassing `a`'s own `emit_expr` dispatch (and with it
                # `_e_IrCoerce`'s cast) — reapply the coercion's cast on top
                # of the now-decayed text so it is not silently dropped.
                out = self._coerce_cast_text(a, out)
        # LIVE (see stmt_assign.py's Let/Assign arms): `IrCoerce` covers this position too
        # (`coerce_pass` walks `IrCall`/`IrCreate` args), but a crossing `coercion_kind` leaves
        # UNSTATED (a conversion-operator body's own arg positions, same shape as
        # `_maybe_cast_octet`'s docstring) still needs this fallback; it no-ops on anything
        # `IrCoerce` already cast.
        pt = getattr(param, "type", None) if param is not None else None
        return self._maybe_cast_octet(pt, a, out)

    def _emit_call_arg_with_param_core(
        self, a, param, *, borrow_ptr: bool = True, arg_op: str | None = None
    ) -> str:
        """Does:    shapes a single argument by its ownership op — the param-aware core shared by
                 method calls AND CREATE.
        When:    _emit_call_arg_with_param.
        Expects: a: the argument expression. param: the resolved IrParam, or None.
                 borrow_ptr: False for a CREATE argument. arg_op: build_ir's stamped
                 ownership op (IrCall.arg_ops), or None.
        Returns: _argop_materialize's text for the stamped op, or for the op
                 _argop_classify re-derives when none was stamped.
        Mutates: the fallback census: `argop` is noted covered when the op was stamped,
                 and noted as a re-derivation when it was not.
        Fails:   never.
        Errors:  none of its own; an error materializing the argument propagates.

        `arg_op` is the portable decision; when present the emitter reads it
        instead of re-deriving. It is missing for an unresolvable callee, or a C++-ABI
        BORROW/DEREF op that build_ir does not stamp; a rise in the census count means
        normalize_arg_ops stopped reaching call sites it used to reach. An owning
        parameter takes ownership of an owning lvalue with `std::move` (the analyzer
        already poisoned later uses). The String-by-value transfer is NOT here: it is
        call-site only (_emit_method_call_arg), since CREATE does not String-move its
        arguments.
        """
        if arg_op:
            _census.note_covered("argop")
        else:
            # build_ir did not stamp an ownership op for this arg, so the emitter
            # re-derives it. Counted, not silent: a rise here means normalize_arg_ops
            # stopped reaching call sites it used to reach.
            _census.note("argop")
        op = arg_op or self._argop_classify(a, param, borrow_ptr)
        return self._argop_materialize(op, a, param)

    def _argop_materialize(self, op: str, a, param) -> str:
        """Does:    realizes an argument's ownership OP as C++: the per-backend materialization
                 of a decision made by _argop_classify or stamped by build_ir.
        When:    _emit_call_arg_with_param_core, and _emit_create_arg for a stamped non-PASS
                 op.
        Expects: op: an ownership op label (BORROW, MUT_BORROW_OF, MUT_BORROW_OF_DEREF,
                 BORROW_OF, ADDRESS_OF, DEREF_REF, DEREF_SLOT, ADOPT, DUPLICATE,
                 CLONE_BORROWED, CLONE_REF, PASS_EXPR, MOVE_EXPR, PASS_CALLARG, MOVE, PASS).
                 a: the argument. param: the resolved IrParam, or None.
        Returns: the argument's C++ text. A VALUE CLASS taken from an adopted call result
                 is dereferenced (`std::move(*…)` into an owning slot) whatever the op.
                 BORROW_OF dereferences first for an immutable `REFERENCE <TYPE_PARAM>`
                 slot; ADDRESS_OF of a temporary routes to `_ev_borrow_of`; MOVE of a
                 spliced or lazily present local moves the renamed or materialised text,
                 and passes a ref-var bare. An unknown op is PASS (_emit_call_arg).
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when a CLONE_BORROWED / CLONE_REF argument has no declared
                 type: a compiler bug, never a user error (classify verified both); an
                 error emitting the argument propagates.

        The one EMIT-DEP bit lives here: a FINAL-inline-splice-renamed owned local is
        passed bare or moved under its renamed spelling, because the splice rename is an
        emit-time transform build_ir does not model. BORROW_OF honours the splice rename
        (`use of undeclared identifier 'temp'`, six times in String.ev) and
        hands `_ev_borrow_of` the referent, not the pointer: a `REFERENCE K`
        local is `const K*` while a parameter is `_ev_borrow_t<K>`, and only a dereferenced
        argument lets the trait pick correctly. It does not dereference for a MUTABLE slot,
        since `_ev_borrow_of` returns a CONST borrow (five clang errors in epm's
        out-parameters). ADDRESS_OF takes a named lvalue only: `&<temporary>` is ill-formed
        ("taking the address of a temporary object", four times in epm). The CREATE ops
        (PASS_EXPR, MOVE_EXPR, PASS_CALLARG) are stamped by
        `normalize_arg_ops._create_arg_op`. MOVE compares against the renamed spelling
        (`ch->send(a)` in a FINAL class's method) and moves an `_ev_lazy(x)` local after
        materialising it, never copying a move-only handle.
        """
        # A VALUE CLASS taken BY VALUE from an adopted call result: a concrete
        # value-class `clone()` returns `T*`, which `_e_IrCall` adopts into
        # `_ev_unique<T>` — a handle, not the value the parameter takes. Move the
        # object out of it. Latent in the generic (`HashBucket<…>::clone` was never
        # instantiated by C++); an instance compiles every member.
        _pt = getattr(param, "type", None) if param is not None else None
        if (
            _pt is not None
            and _pt.kind is TypeKind.VALUE_CLASS
            and isinstance(a, ir.IrCall)
            and self._call_result_is_adopted(a)
        ):
            # An OWNING (by-value) slot moves the object out; a borrowing one
            # (`T&`, a plain non-owning value-class param) binds the lvalue the
            # dereference already is — an xvalue cannot bind `T&`.
            if getattr(param, "owns", False):
                return f"std::move(*{self.emit_expr(a)})"
            return f"*{self.emit_expr(a)}"
        if op == "BORROW":
            return self._emit_borrow_arg(a)
        if op == "MUT_BORROW_OF":
            return f"ENVZN::_ev_mut_borrow_of({self.emit_expr(a)})"
        if op == "MUT_BORROW_OF_DEREF":
            return f"ENVZN::_ev_mut_borrow_of(*({self.emit_expr(a)}))"
        if op == "BORROW_OF":
            # A spelled name exists only on an IrVarRef. A FIELD read
            # (`n.key` → `n->key`) has none, so render any non-varref through
            # `emit_expr`. Without this, widening the classifier to field reads
            # could not materialize.
            _base = (
                (nm.cxx_spelling(a) if getattr(a, "name", None) else None)
                if isinstance(a, ir.IrVarRef)
                else None
            )
            # HONOUR A FINAL-INLINE SPLICE RENAME, as every other
            # borrow arm in this file already does. A splice renames the locals it
            # inlines (`temp` -> `_inl_1_temp`); this arm emitted the ORIGINAL name
            # straight from the node, so the splice declared `_inl_1_temp` and then
            # referred to `temp` — `use of undeclared identifier 'temp'`, six times
            # in String.ev alone. Latent until an array `=@` local started routing
            # through BORROW_OF; the omission was always there.
            if _base is not None:
                _base = self._inline_renames.get(getattr(a, "name", ""), _base)
            # HAND THE TRAIT THE REFERENT, NOT THE POINTER.
            #
            # `_ev_borrow_of(const T& v)` DEDUCES T from its argument and then
            # `if constexpr`s on it. A `REFERENCE K` LOCAL is a raw `const K*`
            # (the `REFERENCE T` = `const T*` ABI), so passing it bare deduced
            # `T = const int*` and produced `_ev_borrow_t<const int*>` — a
            # pointer handed to a slot that, at K = int, wants the value:
            #   cannot initialize a parameter of type '_ev_borrow_t<int>'
            #                    with an rvalue of type '_ev_borrow_t<const int*>'
            #
            # The mismatch is that `REFERENCE K` lowers TWO ways: a LOCAL is
            # `const K*`, a PARAMETER is `_ev_borrow_t<K>` — which is `K` by
            # value for a primitive and `const K*` for a heap class. Dereferencing
            # first makes the trait see `const K&` and pick correctly for BOTH:
            # scalar -> by value, class -> `&v`, handle -> `.get()`. That is what
            # `_ev_borrow_of` exists to decide, and it can only decide it if it
            # is told K rather than "pointer to K".
            # ONLY for a `REFERENCE <TYPE_PARAM>` destination, and only when it
            # is not MUTABLE. Those are the two things that make the deref right,
            # and both matter:
            #
            #   • TYPE_PARAM, because that is the slot whose shape is unknown
            #     until instantiation and so must be decided by the trait. An
            #     ARRAY destination has no such ambiguity — `_ev_borrow_of(ptr)`
            #     on an array pointer passes the pointer straight through (a
            #     pointer is not a class, so `_ev_borrow_t` is the identity),
            #     which is already correct.
            #   • not MUTABLE, because `_ev_borrow_of` returns a CONST borrow.
            #     Dereferencing to feed a `MUTABLE REFERENCE T[]` slot added a
            #     const the parameter does not accept — five clang errors in epm
            #     (`readStrings`, `collectFrom`, `compilerFlags`, `linkerFlags`),
            #     every one of them an out-parameter.
            _pt = getattr(param, "type", None) if param is not None else None
            if (
                getattr(a, "value_shape", None) is ValueShape.BORROW
                and _pt is not None
                and _pt.kind is TypeKind.REFERENCE
                and getattr(_pt, "inner", None) is not None
                and _pt.inner.kind is TypeKind.TYPE_PARAM
                and getattr(param, "ref_shape", None) is not RefShape.MUTABLE
            ):
                return f"ENVZN::_ev_borrow_of(*({_base or self.emit_expr(a)}))"
            return f"ENVZN::_ev_borrow_of({_base or self.emit_expr(a)})"
        if op == "ADDRESS_OF":
            # The owned-array -> `const EvArray<T>*` bridge for CREATE args; the
            # method-call path reaches the same C++ via the IrAddressOf transition.
            #
            # A NAMED LVALUE ONLY. `&<temporary>` is ill-formed, and a by-value
            # array RETURN is exactly that: `startsWith(lit->view(…)->copy())`,
            # where `copy()` RETURNS char32[], drew "taking the address of a
            # temporary object" four times in epm. A temporary has no name to
            # point at, so it routes to `_ev_borrow_of`, whose `const T&`
            # parameter binds it and extends its lifetime across the whole call —
            # the same answer the value-class arm of the classifier already gives
            # for the same reason.
            if not isinstance(a, (ir.IrVarRef, ir.IrFieldRead, ir.IrSelf)):
                return f"ENVZN::_ev_borrow_of({self.emit_expr(a)})"
            return f"&{self.emit_expr(a)}"
        if op == "DEREF_REF":
            return f"(*{self.emit_expr(a)})"
        if op == "DEREF_SLOT":
            return f"*{self._slot_ptr(a)}"
        if op == "ADOPT":
            return f"_ev_adopt_clone<{self._parametric_adopt_tparam(a)}>({self.emit_expr(a)})"
        if op == "DUPLICATE":
            return f"ENVZN::_ev_duplicate({nm.cxx_spelling(a)})"
        if op == "CLONE_BORROWED":
            at = a.type
            base = nm.cxx_spelling(a)
            assert at is not None and at.decl is not None  # classify verified both
            return f"_ev_unique<{_spelled(at.decl, self.u)}>(ev_clone(_ev_self({base})))"
        if op == "CLONE_REF":
            at = a.type
            base = nm.cxx_spelling(a)
            assert at is not None and at.inner is not None and at.inner.decl is not None
            return f"_ev_unique<{_spelled(at.inner.decl, self.u)}>(ev_clone(_ev_self({base})))"
        # ── the three CREATE-argument ops ──────────────────────
        # Stamped by `normalize_arg_ops._create_arg_op`, which now owns the
        # branch tree `_emit_create_arg` used to run on its own. These are pure
        # materialization: the DECISION arrived in the IR.
        if op == "PASS_EXPR":
            # Already a pointer — bridged upstream (IrAddressOf / IrGetPointee)
            # or a REFERENCE-typed argument that is a `const T*` as it stands.
            return self.emit_expr(a)
        if op == "MOVE_EXPR":
            # An owning transfer whose source is NOT a bare varref (a field read,
            # a pipe-slot read, a type-param slot), so the name-based move arm
            # below does not apply — move the emitted expression itself.
            return f"std::move({self.emit_expr(a)})"
        if op == "PASS_CALLARG":
            # A concrete-class INIT param binds by const-ref, so an owning local
            # is passed BY NAME: no move (this is what stopped
            # `make_ev_unique<File>(std::move(path))`).
            return self._emit_call_arg(a)
        if op == "MOVE":
            orig = nm.cxx_spelling(a)
            # Inside an inlined splice a local or parameter is renamed
            # `_inl_N_<name>`, so the emitted text never equals the source name and
            # the move fell through to a bare COPY of a move-only handle — clang:
            # "call to deleted constructor of _ev_unique<…>" (`ch->send(a)` in a
            # FINAL class's method, a String `a`). Compare against the renamed
            # spelling. A spliced parameter is bound `auto&& _inl_N_p = (std::move(x))`
            # by its caller, so moving it on is the same transfer.
            base = self._inline_renames.get(orig, orig) if self._inline_renames else orig
            _emitted = self._emit_call_arg(a)
            if base not in self._cur_ref_var_names and _emitted == base:
                return f"std::move({base})"
            # An always-present LOCAL emits `_ev_lazy(x)` (local half),
            # which is an LVALUE ref — so the equality test above misses and this
            # used to fall through to PASS, i.e. a COPY of a move-only handle:
            # "call to deleted constructor of _ev_unique<DynamicString>".
            # Materialise, THEN move, so a move of a never-touched local transfers
            # `""` rather than a null handle.
            if base not in self._cur_ref_var_names and _emitted == f"_ev_lazy({base})":
                return f"std::move({_emitted})"
            return _emitted  # renamed / ref-var → bare (was PASS)
        return self._emit_call_arg(a)  # PASS

    # ── the borrow-param argument shape ──────────────────────────────────────
    # DEAD-CANDIDATE 2026-12-03 — no caller in compiler/, evc or tests; evir/arg_ops.classify
    # and normalize_shapes hold this rule. Remove after a clean full run:
    # def _is_borrow_class_param(self, param) -> bool:
    #     """Does:    asks whether a parameter is a plain (non-owning, non-MODIFY, non-REFERENCE)
    #              heap-class or interface parameter, which type_lowering gives `const T*`.
    #     When:    no live caller; evir/arg_ops.classify and normalize_shapes hold the rule.
    #     Expects: param: an IrParam, or None.
    #     Returns: True for such a parameter; False for None, a wrapper, a REFERENCE shape,
    #              an owning, LOAD or variadic parameter, or any other type.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     if param is None:
    #         return False
    #     t = getattr(param, "type", None)
    #     return bool(
    #         t is not None
    #         and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    #         and not t.is_wrapper
    #         and getattr(param, "ref_shape", RefShape.NONE) is RefShape.NONE
    #         and not getattr(param, "owns", False)
    #         and not getattr(param, "is_load", False)
    #         and not getattr(param, "variadic", False)
    #     )
    #     # The force_const_ref exclusion is GONE. An iface-override param
    #     # forced to match its pure-virtual slot used to lower to `const T&`, for
    #     # which the borrow adapter (`.get()` / `&`) was wrong. It now lowers to
    #     # `const T*` like every other class borrow, so its arguments route through
    #     # the same adapter. Dropping this exclusion and leaving the shape stamp at
    #     # VALUE_REF is what produced `const String**` — the adapter taking the
    #     # address of something already a pointer; value_shape.py is updated in step.
    #     # Borrow-ABI unification: the String/ByteBuffer handle-ABI exemption is gone
    #     # (their borrow params are `T*` now), so their arguments route through the
    #     # borrow adapter like every other class.

    # ── the arg OWNERSHIP-OP classifier ──────────────────────────────────────
    def _argop_classify(self, a, param, borrow_ptr: bool) -> str:
        """Does:    asks `evir/arg_ops.classify` for an argument's ownership op — the one
                 decision normalize_arg_ops also stamps from — supplying the facts the
                 emitter tracks while lowering a body: its borrowed and value-reference
                 names, the WHEN-bound adoption, and the C++ borrow-target test.
        When:    _emit_call_arg_with_param_core, when build_ir stamped no op.
        Expects: a: the argument. param: the resolved IrParam, or None. borrow_ptr: False
                 for a CREATE argument.
        Returns: the op label; "PASS" when classify returns none.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from classify propagates.

        Materialization stays in _argop_materialize.
        """
        return (
            _arg_ops.classify(
                a,
                param,
                borrowed=self._cur_borrowed_class_params,
                ref_vars=self._cur_ref_var_names,
                is_borrow_target=lambda p: tl.param_is_borrow_target(p, self.u),
                borrow_ptr=borrow_ptr,
                adopt=self._parametric_adopt_tparam,
            )
            or "PASS"
        )

    def _shape_assert_borrow_arg(self, a) -> None:
        """Does:    checks, record-only, that build_ir's stamped `a.value_shape` agrees with the
                 shape _emit_borrow_arg's live branches would re-derive for an IrVarRef,
                 before the adapter reads the field.
        When:    _emit_borrow_arg, for each IrVarRef argument.
        Expects: a: an IrVarRef. Active only when the EV_SHAPE_ASSERT environment variable
                 is set.
        Returns: nothing.
        Mutates: writes an `EV_SHAPE_MISMATCH` line to stderr on a disagreement; emits no
                 C++.
        Fails:   does nothing when EV_SHAPE_ASSERT is unset or the shapes agree.
        Errors:  never.

        It mirrors the EV_WHEN_VERDICT_ASSERT / EV_FACTS_ASSERT instruments: a silent
        sweep means the field can drive the adapter byte-identically.
        """
        import os as _os

        if not _os.environ.get("EV_SHAPE_ASSERT"):
            return
        base = nm.cxx_spelling(a)
        if base in self._cur_borrowed_class_params:
            expect = ValueShape.BORROW
        elif base in self._cur_ref_var_names:
            expect = ValueShape.VALUE_REF
        elif self._ref_shaped(getattr(a, "type", None)) and a.binding is ir.Binding.LOCAL:
            expect = ValueShape.BORROW
        else:
            expect = ValueShape.OWNING  # falls through to `.get()`
        got = getattr(a, "value_shape", ValueShape.VALUE)
        if got is not expect:
            import sys as _sys

            _own = getattr(self, "_cur_owner", None)
            _own_nm = getattr(getattr(_own, "id", None), "name", "?")
            print(
                f"EV_SHAPE_MISMATCH borrow_arg name={a.name!r} "
                f"binding={getattr(getattr(a, 'binding', None), 'name', '?')} "
                f"owner={_own_nm} expect={expect.name} got={got.name}",
                file=_sys.stderr,
            )

    def _emit_borrow_arg(self, a) -> str:
        """Does:    hands the callee a `const T*` — the object-shape adapter's BORROW target
                 — from whatever shape the argument has.
        When:    _argop_materialize (the BORROW op), expr_index_create's _e_IrFormatObject,
                 expr_operator's _emit_conv_source and _emit_set_op, and stmt_control's
                 _s_IrPanic.
        Expects: a: the argument expression.
        Returns: the bridge for the argument's shape (table below); a splice-renamed borrow
                 param or local uses its renamed spelling.
        Mutates: the fallback census, through _borrow_norm_stat (covered or fallback).
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.

        A `.get()` on a TEMPORARY handle (`CREATE T()` passed straight in) is safe: the
        temporary outlives the full-expression, so it outlives the call. The choice is a
        pure function of the build_ir-stamped `value_shape` (OWNING→`.get()`,
        VALUE_REF→`&`, BORROW→passthrough); `value_shape` IS the portable decision and the
        bridge is a PER-BACKEND arg-ABI materialization (C++ picked `const T*`).
        normalize_borrow_transitions pre-inserts the node for resolved callees; the
        residual OWNING-LOCAL → `.get()` fallbacks (unresolvable free/namespace/foreign/
        overload callees) are byte-identical. Stamping borrow-positions onto IrCall was
        rejected — it would bake the C++ borrow ABI into the portable IR.

        The bridges:

            a pre-inserted IrGetPointee / IrAddressOf -> its own text (a CONSTANT table's
                                         view, _constant_table_view)
            SELF                       -> `this`         (already a pointer)
            a borrow param (const T*)  -> pass through    (already a `const T*`)
            a value reference (const T&) -> `&name`      (address of the referent)
            a `=@` REFERENCE LOCAL     -> pass through    (already a raw `const T*`)
            a REFERENCE-returning call -> pass through    (already a `const T*`)
            an Array element read      -> the success slot (already a `const T*`)
            a class-handle element     -> `static_cast<const H&>(…).get()`
            anything owning (handle)   -> `.get()`        (handle -> pointee)
        """
        # build_ir's normalize_borrow_transitions may already have
        # inserted the bridge as a transition node — lower it directly (the branches
        # below would otherwise double-wrap it). The transition construction in those
        # branches is now the FALLBACK for args the pass doesn't cover (dep-method
        # calls, non-VarRef producers). `_borrow_norm_stat` measures the coverage.
        if isinstance(a, (ir.IrGetPointee, ir.IrAddressOf)):
            self._borrow_norm_stat("covered")
            view = self._constant_table_view(a)
            if view is not None:
                return view
            return self.emit_expr(a)
        if isinstance(a, ir.IrSelf):
            return self._this()
        if isinstance(a, ir.IrVarRef):
            # FIELD-DRIVEN — read the build_ir-stamped producer shape
            # instead of re-deriving it from `_cur_borrowed_class_params` /
            # `_cur_ref_var_names` / the ref-shaped-LOCAL test. The EV_SHAPE_ASSERT
            # sweep proved (0 mismatches, kernel + every smoke) `value_shape` equals
            # that re-derivation for every STAMPED node, so the field path is
            # byte-identical.
            #
            # Every IrVarRef reaching here carries a real shape (synthesized IR is
            # stamped by the driver's `stamp_synth_shapes` post-pass), so no VALUE
            # fallback is needed. The assert stays as a
            # regression gate (the membership sets are still built for other emit
            # sites and must not drift from the field).
            self._shape_assert_borrow_arg(a)
            base = nm.cxx_spelling(a)
            shape = a.value_shape
            if shape is ValueShape.VALUE_REF:
                # The value-reference → borrow `&` bridge is the IrAddressOf
                # transition (lowers `&<inner>`). It routes through emit_expr(a),
                # which honours FINAL-inline renames.
                self._borrow_norm_stat("fallback")
                return self.emit_expr(ir.IrAddressOf(inner=a, span=a.span))
            if shape is ValueShape.BORROW:
                if a.binding is ir.Binding.PARAM:
                    # a borrow param — already a `const T*`; pass by name, but honour
                    # a FINAL-inline splice rename (`arg` → `_inl_N_arg`) exactly as the
                    # LOCAL branch below does. Without this, an inlined method that
                    # forwards its own class-typed parameter into a nested call emits
                    # the un-renamed param and clang rejects it (undeclared identifier).
                    return self._inline_renames.get(a.name, base)
                if a.binding is ir.Binding.LOCAL:
                    # a `=@`-bound REFERENCE LOCAL is already a raw `const T*` (from
                    # `_ev_ref_of` at the bind) — pass through, honouring a FINAL-
                    # inline splice rename. The `.get()` fallthrough would be invalid
                    # on a pointer, not a handle.
                    return self._inline_renames.get(a.name, base)
            # No VALUE -> `&` branch: an IrAddressOf transition arrives
            # pre-inserted from build_ir and is lowered at the top of this method.
            # OWNING (or a BORROW with another binding) → `.get()` fallthrough.
        # A REFERENCE-returning call already yields a `const T*` — pass it, not `.get()`.
        if isinstance(a, ir.IrCall) and getattr(a, "returns_reference", False):
            return self.emit_expr(a)
        if sq.is_array_subscript(a):
            return self._slot_ptr(a)  # NOT dereffed — want the ptr
        # An OBJECT/value-array subscript of a handle-ABI element (`names[i]` where
        # `names` is `String[]`) yields a `_Ref` PROXY, not an owning handle — a bare
        # `.get()` on the proxy is invalid (`no member named 'get' in ..._Ref`). Force
        # the proxy's implicit conversion to the element handle (`const _ev_unique<T>&`)
        # then `.get()` for the borrow pointer. The kernel-`Array` wrapper subscript
        # (above) already yields the pointer, so it is excluded before this.
        # ANY CLASS ELEMENT, not only the handle-ABI pair. An object
        # array stores `_ev_unique<T>` for every class T, so the subscript yields
        # the same `_Ref` proxy and needs the same two-step bridge whether T is
        # String (handle-ABI) or DataValue (an ordinary class). Gated to the pair,
        # `one->equals(.data[index])` in OrderedArray would hand the raw proxy to a
        # `const DataValue*` slot.
        if (
            isinstance(a, (ir.IrIndex, ir.IrProvenReadAt))
            and (et := getattr(a, "type", None)) is not None
            and (
                tl.is_handle_abi_class(et)
                or (
                    et.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
                    and not et.is_wrapper
                    and et.decl is not None
                )
            )
        ):
            return f"static_cast<const {tl.lower_storage(et, self.u)}&>({self.emit_expr(a)}).get()"
        # The owning-handle → borrow `.get()` bridge is the IrGetPointee transition
        # node (lowers `<inner>.get()`), not an inline string.
        if isinstance(a, ir.IrVarRef):
            self._borrow_norm_stat("fallback")  # a VarRef the pass should have covered
        return self.emit_expr(ir.IrGetPointee(inner=a, span=a.span))

    def _borrow_norm_stat(self, kind: str) -> None:
        """Does:    counts whether build_ir's normalize pass pre-transitioned a borrow argument
                 (`covered`) or the emitter had to build the transition itself (`fallback`):
                 a coverage meter.
        When:    _emit_borrow_arg.
        Expects: kind: "covered" or anything else, read as a fallback.
        Returns: nothing.
        Mutates: the fallback census's `borrow_transition` counter; with EV_BORROW_NORM set,
                 also writes an `EV_BORROW_NORM <kind>` line to stderr.
        Fails:   never.
        Errors:  never.

        Every residual fallback was examined: all are the same correct
        OWNING-class-LOCAL → `<name>.get()` borrow bridge, left because the callee is
        unresolvable in the pass (implicit-self / generic / namespace) — no defect.
        """
        if kind == "covered":
            _census.note_covered("borrow_transition")
        else:
            _census.note("borrow_transition")
        import os as _os

        if not _os.environ.get("EV_BORROW_NORM"):
            return
        import sys as _sys

        print(f"EV_BORROW_NORM {kind}", file=_sys.stderr)

    def _emit_method_call_arg(self, a, param, arg_op: str | None = None) -> str:
        """Does:    emits a METHOD-CALL argument (not a CREATE argument): an owning String
                 VarRef passed to an owning (by-value) String parameter is moved, and every
                 other argument goes through the generic param-aware shaping.
        When:    call_core's _emit_args, and inline's _emit_inline_splice.
        Expects: a: the argument. param: the resolved IrParam, or None. arg_op: build_ir's
                 stamped ownership op, or None.
        Returns: `std::move(name)` for the String transfer (not for a ref-var or a name the
                 plain argument path would rewrite); otherwise
                 _emit_call_arg_with_param's text.
        Mutates: what _emit_call_arg_with_param mutates.
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.

        The transfer applies ONLY to a String param that TAKES THE HANDLE BY VALUE (owns):
        since the borrow-ABI unification a plain String param is `String*` and a REFERENCE
        one `const String&`, and a move fits neither. CREATE skips this layer.
        """
        # The String-uniformity `std::move` transfer applies ONLY to a String param
        # that TAKES THE HANDLE BY VALUE (owns) — since the borrow-ABI unification
        # a plain (borrow) String param is `String*` (→ `.get()` via the borrow
        # adapter) and a force-const-ref / REFERENCE String param is `const String&`
        # (→ deref); moving the handle would fit neither, so it fires for an owning param only.
        if (
            param is not None
            and isinstance(a, ir.IrVarRef)
            and self._is_string_type(getattr(param, "type", None))
            and getattr(param, "owns", False)
        ):
            base = nm.cxx_spelling(a)
            if base not in self._cur_ref_var_names and self._emit_call_arg(a) == base:
                return f"std::move({base})"
        return self._emit_call_arg_with_param(a, param, arg_op=arg_op)

    def _emit_create_arg(self, a, param, arg_op: str | None = None) -> str:
        """Does:    emits a CREATE (constructor / INIT) argument shaped by the resolved INIT
                 parameter.
        When:    expr_index_create's _e_IrCreate, for each argument.
        Expects: a: the argument. param: the resolved INIT IrParam, or None. arg_op: the op
                 normalize_arg_ops stamped, or None.
        Returns: _argop_materialize's text for a stamped op other than PASS; otherwise
                 _emit_call_arg_with_param's text with no borrow adaptation, dereferenced
                 as `*(…)` when the argument returns a reference value and the parameter
                 is not reference-shaped.
        Mutates: what _emit_call_arg_with_param mutates.
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.

        An owning move-only lvalue transfers via `std::move` only into a BY-VALUE slot; a
        CONCRETE class INIT parameter binds by const-ref, so an owning local passes by
        NAME (no `make_ev_unique<File>(std::move(path))`). No String layer: CREATE does
        not String-move its arguments. (A string literal placed after this function's
        first statement repeats this rationale; it is not a docstring.)
        """
        # ═══ THE STAMPED PATH ═══════════════════════════════════
        # `normalize_arg_ops` stamps `IrCreate.arg_ops`, so the ownership
        # DECISION for a CREATE argument arrives in the IR and this function only
        # materializes it. A stamped PASS still rides the boundary wrapper below
        # (octet crossing, value-array proxy decay, reference-return deref): those
        # are C++ materialization of a by-value argument, not an ownership decision.
        if arg_op and arg_op != "PASS":
            return self._argop_materialize(arg_op, a, param)

        """A CREATE/ctor argument shaped by the resolved init param. An owning
        move-only lvalue (pipe-slot read, owning local, owning-param source)
        transfers via std::move ONLY into a BY-VALUE slot: an owning param, a
        type-param `T value` (parametric by-value), an rvalue arg (pipe-slot / not
        a bare VarRef — can only move), or an unknown param shape (struct / dep —
        preserve the prior unconditional transfer). A CONCRETE class init param
        binds by const-ref (param-pass-by-const-ref), so an owning local passes by
        NAME — no move (fixes make_ev_unique<File>(std::move(path)) -> (path)). No
        String layer — bin _emit_CreateExpr does not String-move ctor args."""

        out = self._emit_call_arg_with_param(a, param, borrow_ptr=False, arg_op=arg_op or None)
        # A REFERENCE-returning call in a VALUE slot derefs. `_s_IrLet` and the
        # assignment arm both do this (`_returns_ref_value` -> `*(...)`), the
        # CREATE-argument path did not — so `CREATE(other->data())`, where
        # `data()` RETURNS REFERENCE binary[], handed a `const EvArray<binary>*`
        # to a constructor taking the value and clang rejected the cast. The
        # guard is the same one the assignment arm uses: only when the PARAM is
        # not itself reference-shaped, since a reference slot wants the pointer.
        _pt = getattr(param, "type", None) if param is not None else None
        if self._returns_ref_value(a) and not self._ref_shaped(_pt):
            out = f"*({out})"
        return out

    def _foreign_fact_args(self, f: "ir.ForeignFact") -> list[str]:
        """Does:    builds the C arguments a generic bind's compiler-filled parameter becomes at
                 one call, for a concrete
                 `f.type`.
        When:    call_core's _emit_foreign_call.
        Expects: f: an ir.ForeignFact whose kind is "layout" or an ELEMENT fact, with a
                 concrete type.
        Returns: for `LAYOUT OF T`, `sizeof` and `alignof` of T's storage lowering; for
                 `ELEMENT OF T`, one argument: the address of a per-site constant `EvElem`
                 (E12) whose thunks drop, clone and compare one slot of that lowering (the
                 compare chosen for a handle, a value type, or a plain bit pattern).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the type propagates.
        """
        te = self._ty(f.type)
        if f.kind == "layout":
            return [f"sizeof({te})", f"alignof({te})"]
        h = f.type.head
        is_handle = h.kind in (TypeKind.CLASS, TypeKind.INTERFACE) and not h.is_wrapper
        if is_handle:
            eq = (
                "+[](const void* a, const void* b) -> int { const auto& x = *static_cast<const _Te*>(a);"
                " const auto& y = *static_cast<const _Te*>(b); if (!x || !y) { return !x && !y; }"
                " return x->equals(y.get()); }"
            )
        elif h.kind in (TypeKind.VALUE_CLASS, TypeKind.STRUCT) or (
            h.decl is not None
            and h.decl.name in ("String", "ByteBuffer", "DynamicString", "DynamicByteBuffer")
        ):
            eq = (
                "+[](const void* a, const void* b) -> int { return static_cast<const _Te*>(a)->equals("
                "*static_cast<const _Te*>(b)); }"
            )
        else:
            eq = (
                "(std::has_unique_object_representations_v<_Te> ? nullptr :"
                " +[](const void* a, const void* b) -> int { return *static_cast<const _Te*>(a) =="
                " *static_cast<const _Te*>(b); })"
            )
        return [
            (
                "[]() -> const EvElem* { using _Te = " + te + "; static const EvElem _e = {"
                " sizeof(_Te), alignof(_Te), !std::is_trivially_destructible_v<_Te>,"
                " std::has_unique_object_representations_v<_Te>, 1,"
                " std::is_trivially_destructible_v<_Te> ? nullptr"
                " : +[](void* s) { static_cast<_Te*>(s)->~_Te(); },"
                " +[](void* d, const void* s) { ::new (d) _Te(ENVZN::_ev_array_copy_elem("
                "*static_cast<const _Te*>(s))); },"
                f" {eq} }}; return &_e; }}()"
            )
        ]

    def _emit_foreign_arg(self, a, param, op=None) -> str:
        """Does:    emits a FOREIGN BIND call argument, spelling the crossing that
                 `evir/build_ir/normalize_foreign_ops.arg_op` decided (`IrCall.foreign_ops`).
        When:    call_core's _emit_foreign_call, for each argument.
        Expects: a: the argument. param: the bind's IrParam (unused). op: the argument's
                 foreign op, or None (DIRECT).
        Returns: C_CONSTANT: the bare C symbol; HANDLE: `static_cast<void*>(…)`;
                 ENUM_VALUE: `static_cast<int32_t>(…)`; LOAD_ELEMENT / ELEMENT_REF: the
                 element's address as `void*` (`const` unless written); STRUCT_PTR: the
                 STRUCT's address; CSTRING: a scoped NUL-terminated `const char*`;
                 ARRAY_PTR: the array's data pointer (a native array's store, an N-D
                 block's first cell, else `data()` / `mutable_data()`), typed as the C
                 element when one is named; anything else: _emit_call_arg's text.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.

        A FOREIGN BIND CONSTANT passed directly emits the BARE C symbol (`CblasColMajor`,
        `O_RDONLY`), not the `_ev_fbc_<NAME>` capture: the header's symbol carries its own
        C type, so an enum-typed C parameter receives it, where C++ would reject the
        implicit int→enum the capture forces. An UNSAFE.HANDLE param (the opaque void
        handle, `_UnsafeHandle<void>`) needs the `void*` cast; concrete typed handles
        (UNSAFE.MUTEX) pass through.
        """
        # A FOREIGN BIND CONSTANT passed directly as a foreign-call arg emits the
        # BARE C symbol (`CblasColMajor`, `O_RDONLY`), not the `_ev_fbc_<NAME>`
        # int capture. The header's symbol already carries its own C type, so an
        # enum-typed C parameter (`CBLAS_ORDER`, `CBLAS_TRANSPOSE`, …) receives it
        # correctly — C++ rejects the implicit int→enum the capture would force.
        # For an int-typed C param the bare macro is value-identical to
        # the capture. Only a *direct* constant ref qualifies (a computed
        # expression like `O_WRONLY BOR O_CREAT` is emitted normally).
        # A FOREIGN BIND now declares its param types (`method_id`),
        # so a CONSTANT ref crossing between two scalar widths (e.g. an `int32`
        # constant into a differently-widthed C param) may arrive `IrCoerce`-
        # wrapped. Peel to find the CONSTANT underneath — the bare macro is
        # "value-identical" regardless of target width (see docstring), so no
        # cast belongs here even when a crossing was named.
        # The crossing is DECIDED in `evir/build_ir/normalize_foreign_ops.arg_op` and
        # read from `op` (`IrCall.foreign_ops[i]`); this spells it.
        kind = op.kind if op is not None else ir.ForeignArg.DIRECT
        if kind is ir.ForeignArg.C_CONSTANT:
            # the BARE C symbol: its header carries its own C type
            return self._peel_coerce(a).name
        if kind is ir.ForeignArg.HANDLE:
            return f"static_cast<void*>({self.emit_expr(a)})"
        if kind is ir.ForeignArg.ENUM_VALUE:
            # an ENUM crosses as its int32 value; C++ emits it as an `enum class`
            return f"static_cast<int32_t>({self.emit_expr(a)})"
        if kind is ir.ForeignArg.LOAD_ELEMENT:
            # `LOAD T out` of a generic bind: the element local's address
            return f"static_cast<void*>(&({self.emit_expr(self._peel_coerce(a))}))"
        if kind is ir.ForeignArg.ELEMENT_REF and op is not None:
            # `REFERENCE T v` of a generic bind: the element value's address
            cv = "" if op.writes else "const "
            return f"static_cast<{cv}void*>(&({self.emit_expr(self._peel_coerce(a))}))"
        if kind is ir.ForeignArg.STRUCT_PTR and op is not None:
            # a STRUCT by REFERENCE / MUTABLE REFERENCE: its address. A
            # STRUCT that crosses a FOREIGN BIND IS the C struct (its one definition is
            # the Envzn STRUCT, emitted as C into EV_cstructs.h; 6a′), so no cast: a C
            # parameter naming some other struct is a type error clang reports.
            return f"&({self.emit_expr(self._peel_coerce(a))})"
        if kind is ir.ForeignArg.CSTRING:
            # a scoped NUL-terminated `const char*`; the scratch buffer
            # outlives the full-expression (`op.scope == "call"`)
            return (
                f"static_cast<const char*>("
                f"ENVZN::_cstr_from_string({self.emit_expr(a)}).store.data)"
            )
        if kind is ir.ForeignArg.ARRAY_PTR and op is not None:
            accessor = "mutable_data" if op.writes else "data"
            arg_cpp, sep = self._foreign_array_operand(a)
            ptr = f"({arg_cpp}){sep}{accessor}()"
            elem = self._native_elem(getattr(self._peel_coerce(a), "type", None))
            if elem is not None:
                # A native array's block is its store's, typed as its slots.
                # East const: the element is what is const, so a pointer element reads
                # as `void* const*` (I.K.ii(h.vi)), never `const void**`.
                _cv = "" if op.writes else " const"
                tc = op.c_element if op.c_element is not None else tl._array_elem(elem, self.u)
                return f"static_cast<{tc}{_cv}*>(({arg_cpp}){sep}store.data)"
            _nt = getattr(self._peel_coerce(a), "type", None)
            if _nt is not None and _nt.kind is TypeKind.REFERENCE and _nt.inner is not None:
                _nt = _nt.inner
            if _nt is not None and _nt.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY):
                # An N-D block crosses as its first cell, flat and column-major — the
                # BLAS/LAPACK layout. A runtime `T[,]`'s is its store's (NativeNdArray[T]);
                # a fixed `T[M,N]` is C's own cells.
                _cv = "" if op.writes else " const"
                tc = op.c_element if op.c_element is not None else tl._array_elem(_nt.inner, self.u)
                if _nt.kind is TypeKind.NDARRAY:
                    return f"static_cast<{tc}{_cv}*>(({arg_cpp}){sep}store.data)"
                cells = f"(*{arg_cpp})" if sep == "->" else f"({arg_cpp})"
                return f"reinterpret_cast<{tc}{_cv}*>(&{cells}[0])"
            if op.c_element is not None:
                _cv = "" if accessor == "mutable_data" else "const "
                return f"reinterpret_cast<{_cv}{op.c_element}*>({ptr})"
            return ptr
        return self._emit_call_arg(a)

    def _constant_table_view(self, a) -> "str | None":
        """Does:    builds a VIEW over a CONSTANT table borrowed whole (`sumWords(TABLE)`): C's
                 array of its cells has no store, so the borrow is an `EvArr` descriptor
                 naming the cells, read through the `NativeArray[T]` instance's borrow.
        When:    _emit_borrow_arg, for a pre-inserted IrAddressOf; and shell's _address_of.
        Expects: a: an IR expression.
        Returns: the `reinterpret_cast<const NativeArray…*>(…)` text; None when `a` is not
                 an IrAddressOf of a CONSTANT table with a native element type.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  none of its own; an error emitting the table propagates.

        A REFERENCE runs no CLEANUP and E2172 refuses every growth method, so a view never
        frees or grows the cells. The table has static storage, so one descriptor per call
        site, built once, names it for the program's life.
        """
        if not isinstance(a, ir.IrAddressOf):
            return None
        inner = a.inner
        it = getattr(inner, "type", None)
        if is_constant_table(
            inner, getattr(self, "_cur_const_tables", ()), getattr(self, "_cur_owner", None)
        ):
            elem = self._native_elem(it)
        else:
            return None
        if elem is None:
            return None
        inst = tl.native_array_instance_of(elem)
        cells = self.emit_expr(inner)
        if it is not None and it.kind is TypeKind.REFERENCE:
            cells = f"(*{cells})"
        # The descriptor is a temporary of the call's full-expression: the cells may
        # be a local's, whose address is the call's to borrow and no longer.
        n = f"(int64_t)std::extent_v<std::remove_reference_t<decltype({cells})>>"
        return (
            f"reinterpret_cast<const {inst}*>(&static_cast<const ::EvArr&>("
            f"::EvArr{{(void*)({cells}), {n}, {n}, {n}}}))"
        )

    def _foreign_array_operand(self, a) -> tuple[str, str]:
        """Does:    emits a native-array FOREIGN argument's C++ text and the member operator
                 (`.` or `->`) that reaches its accessors.
        When:    _emit_foreign_arg (ARRAY_PTR), and call_core's _foreign_bounds_prologue
                 (the FOREIGN bounds checks, which bind the operand to a local and must
                 reach it the same way).
        Expects: a: the array argument.
        Returns: a (text, operator) pair: `.` for a ref-var or a non-reference-shaped type,
                 `->` for a reference-shaped one.
        Mutates: self._suppress_inline, set while a pointer-shaped call argument is emitted
                 (so it is not spliced) and restored afterwards, even when emitting raises.
        Fails:   never.
        Errors:  none of its own; an error emitting the argument propagates.
        """
        _nm = nm.cxx_spelling(a) if getattr(a, "name", None) else None
        if _nm and _nm in self._cur_ref_var_names:
            op = "."
        else:
            op = "->" if self._ref_shaped(getattr(a, "type", None)) else "."
        # A REFERENCE-returning method-call arg (`buf->data()`) lowers to a
        # `_ValueArray<T>*` pointer — but if the call gets INLINED the splice
        # collapses the REFERENCE return to a value (lvalue field), losing the
        # pointer the `->` accessor needs. Re-emit with inlining suppressed so
        # it stays a real pointer, consistent with `op`.
        if op == "->" and isinstance(a, ir.IrCall):
            saved = self._suppress_inline
            self._suppress_inline = True
            try:
                arg_cpp = self.emit_expr(a)
            finally:
                self._suppress_inline = saved
        else:
            arg_cpp = self.emit_expr(a)
        return arg_cpp, op

    def _callee_params(self, e):
        """Does:    finds the parameters of a call's resolved callee, with an octet type
                 argument substituted into its `T`-typed parameters.
        When:    call_core's _emit_args.
        Expects: e: an IrCall.
        Returns: the parameter list; None when _callee_method resolves no method.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        m = self._callee_method(e)
        if m is None:
            return None
        return self._subst_octet_params(m.params, getattr(getattr(e, "recv", None), "type", None))

    def _callee_method(self, e):
        """Does:    resolves a call's callee method from the emitter's method table, so the
                 argument emitter can read the target parameter's owning flag.
        When:    _callee_params, and call_core's _emit_call_raw_nonforeign.
        Expects: e: an IrCall.
        Returns: the IrMethod (or signature) _pick_overload chooses among the owner's
                 methods of that name, looking up the EXTENDS chain and then, for an
                 interface, its parent interfaces when the owner declares none; None when
                 the owner is unknown (a free function), no method of that name is found,
                 or no arity matches.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.

        Same-arity overloads share a bucket and are disambiguated by argument type name
        (mirroring common/overload_resolution.resolve_overload): first full match
        wins, else the first candidate. Picking the wrong overload would yield the wrong
        parameter type and owning flag, and so over-moves.
        """
        cls = self._call_owner_class(e)
        if cls is None:
            return None
        cands = self._method_params.get((cls, e.callee.name))
        # INHERITED method: walk the EXTENDS chain when the method isn't declared on
        # the receiver's own class (a `Dog` calling `Animal::setSpecies`). The param
        # shapes must resolve so a handle-ABI arg still routes through the borrow
        # adapter (`.get()`) — the flip made an unresolved borrow param a hard error.
        # Walked by symbol (qualified lookups): the owner's class node,
        # then each EXTENDS parent by the edge's own symbol.
        _node = self._class_by_symbol.get(cls) or self._iface_by_symbol.get(cls)
        _seen = {cls}
        _walk = _node if isinstance(_node, ir.IrClass) else None
        while not cands and _walk is not None:
            _walk = self._parent_node(_walk)
            if _walk is None or self._qual(_walk) in _seen:
                break
            _seen.add(self._qual(_walk))
            cands = self._method_params.get((self._qual(_walk), e.callee.name))
        # INTERFACE PARENTS, breadth-first. The class walk above
        # cannot reach them: `_class_parent` holds only EXTENDS between classes,
        # so a method a class or interface inherits from a PARENT INTERFACE
        # resolved to nothing and the call's args were emitted unshaped —
        # `objectValue->equals(other->objectValue)` handed a
        # `const _ev_unique<Dictionary<…>>` to the `const Dictionary<…>*` slot
        # `Equatable` declares.
        #
        # Reachable the moment `Dictionary` stopped RE-DECLARING the methods it
        # inherits: while it restated `equals`/`isLessThan` they were indexed
        # under its own name and this walk was never needed.
        #
        # A DAG, so `_seen` collapses a diamond to one visit — the locked rule
        # that a contract reached two ways is one contract.
        if not cands and isinstance(_node, ir.IrInterface):
            _queue = list(self._iface_parents_of(_node))
            while _queue and not cands:
                _nxt = _queue.pop(0)
                if self._qual(_nxt) in _seen:
                    continue
                _seen.add(self._qual(_nxt))
                cands = self._method_params.get((self._qual(_nxt), e.callee.name))
                _queue.extend(self._iface_parents_of(_nxt))
        if not cands:
            return None
        n = len(e.args)
        return self._pick_overload(cands, n, e)

    def _callee_decl_return_is_type_param(self, e) -> bool:
        """Does:    asks whether a call's resolved callee DECLARES a type-parameter return (a
                 generic `RETURNS T`), which returns its value BY VALUE at instantiation, so
                 the call site must NOT re-wrap a by-value-class result into an owning
                 handle (Bug D).
        When:    call_core's _call_result_is_adopted.
        Expects: e: an IrCall.
        Returns: True for a TYPE_PARAM return; False otherwise, including for a native-array
                 receiver and whenever the owner or overload cannot be resolved
                 (conservative: keep the wrap).
        Mutates: nothing.
        Fails:   returns False when unresolved.
        Errors:  never.
        """
        if self._native_elem(getattr(getattr(e, "recv", None), "type", None)) is not None:
            # A native array's method is its CONCRETE instance's (switch gate): a
            # value-class `T` comes back as the instance returns it, a `T*` adopted
            # at the call — never the generic's by-value `T`.
            return False
        cls = self._call_owner_class(e)
        if cls is None:
            return False
        cands = self._method_params.get((cls, e.callee.name))
        if not cands:
            return False
        m = self._pick_overload(cands, len(e.args), e)
        if m is None:
            return False
        rt = getattr(m, "return_type", None)
        return rt is not None and rt.kind is TypeKind.TYPE_PARAM

    def _pick_overload(self, cands, n, e):
        """Does:    picks the best candidate of a matching arity (a variadic tail accepts any
                 count from its fixed part up): the only one, else the first whose argument
                 type names all match among the viable ones (_param_viable), else the first
                 of those.
        When:    _callee_method and _callee_decl_return_is_type_param, so both read the SAME
                 resolved method.
        Expects: cands: the candidate IrMethods. n: the argument count. e: the IrCall.
        Returns: the chosen method; None when no arity matches.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """

        # A VARIADIC method (`formatPrintline(String tmpl, opaque... args)`) matches
        # when the actual-arg count reaches its fixed params — the trailing variadic
        # absorbs the rest. Without this a variadic call resolved to NO overload, so
        # its FIXED params went unshaped and a handle-ABI fixed arg (the format
        # template) missed its borrow `.get()` (surfaced by the flip).
        def _arity_ok(m):
            """Does:    asks whether a candidate accepts `n` arguments.
            When:    _pick_overload, filtering the candidates.
            Expects: m: a candidate IrMethod.
            Returns: True when its parameter count is `n`, or its last parameter is variadic and
                     `n` covers the fixed parameters; False otherwise.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            if len(m.params) == n:
                return True
            return bool(
                m.params and getattr(m.params[-1], "variadic", False) and n >= len(m.params) - 1
            )

        by_arity = [m for m in cands if _arity_ok(m)]
        if not by_arity:
            return None
        if len(by_arity) == 1:
            return by_arity[0]
        # Same hazard as the CREATE path: an int literal matches neither `boolean` nor
        # `number` exactly, so a bare fallback would take the first candidate — and an
        # arg emitted BARE leaves C++ free to re-resolve and prefer int->bool. Drop the non-viable
        # candidates first (a numeric arg can never bind a boolean param), then pin the
        # arg at the emit site.
        arg_keys = [self._ovl_key(getattr(a, "type", None)) for a in e.args]
        viable = [
            m
            for m in by_arity
            if all(self._param_viable(p, ak) for p, ak in zip(m.params, arg_keys))
        ]
        if viable:
            by_arity = viable
        for m in by_arity:
            ok = True
            for i in range(min(n, len(m.params))):  # min(): a variadic tail
                an = self._type_name(getattr(e.args[i], "type", None))
                if an is None or an == "?":
                    continue  # wildcard slot
                if an != self._type_name(m.params[i].type):
                    ok = False
                    break
            if ok:
                return m
        return by_arity[0]

    def _call_needs_pin(self, e) -> bool:
        """Does:    asks whether C++ could re-resolve a METHOD call to a different overload than
                 Envzn did, so the arguments must be pinned to their resolved
                 parameter types.
        When:    call_core's _emit_args.
        Expects: e: an IrCall.
        Returns: True when two or more same-arity overloads exist and one of them has a
                 `boolean` or `binary` parameter facing a numeric argument, or a class or
                 interface parameter facing a literal `0`; False otherwise, including when
                 the owner or candidates cannot be found.
        Mutates: nothing.
        Fails:   returns False when unresolved.
        Errors:  never.

        `binary` is a distinct C++ type with an explicit constructor, so an integer does
        not convert to it on its own (`bs->append(0x10)` picks no overload). A `const T*`
        borrow parameter is a null-pointer-constant target, so a literal `0` binds both it
        and a numeric sibling (`append(0)`); the gate is tight on literal 0 to avoid emit
        churn.
        """
        cls = self._call_owner_class(e)
        if cls is None:
            return False
        cands = self._method_params.get((cls, e.callee.name))
        if not cands:
            return False
        n = len(e.args)
        by_arity = [m for m in cands if len(m.params) == n]
        if len(by_arity) < 2:
            return False
        arg_keys = [self._ovl_key(getattr(a, "type", None)) for a in e.args]
        for m in by_arity:
            for i, (p, ak) in enumerate(zip(m.params, arg_keys)):
                pk = self._ovl_key(getattr(p, "type", None))
                if (
                    self._prim_kind(pk) == "boolean"
                    and self._prim_kind(ak) in self._NUMERIC_ARG_KINDS
                ):
                    return True
                # An OCTET param in an overload set. `binary` is a distinct C++
                # type with an explicit constructor, so an integer argument does
                # not convert to it on its own — `bs->append(0x10)` picks no
                # overload at all and clang rejects the call. Pinning the arg to
                # the resolved param type is exactly the fix this mechanism
                # exists for: Envzn already chose the overload, and the pin stops
                # C++ from having to choose again. Same shape as the
                # `append(0)` case documented just below.
                _pk_t = getattr(p, "type", None)
                if (
                    _pk_t is not None
                    and not _pk_t.is_wrapper
                    and _pk_t.kind is TypeKind.PRIMITIVE
                    and _pk_t.decl is not None
                    and _pk_t.decl.name == "binary"
                    and self._prim_kind(ak) in self._NUMERIC_ARG_KINDS
                ):
                    return True
                # Borrow-ABI flip ambiguity: a `const T*` borrow param (CLASS/
                # INTERFACE) is a null-pointer-constant target, so an integer-literal
                # `0` arg binds BOTH it and a sibling numeric overload — C++ can't
                # decide and rejects (`append(0)` vs `append(uint8)`/`append(const
                # ByteBuffer*)`). Pin the literal to its resolved numeric type. Gated
                # tightly on literal-0 (the only ambiguous value) to avoid emit churn.
                pt = getattr(p, "type", None)
                if (
                    pt is not None
                    and not pt.is_wrapper
                    and pt.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
                    and i < len(e.args)
                    and isinstance(e.args[i], ir.IR_INTEGER_LITERALS)
                    and e.args[i].value == 0
                ):
                    return True
        return False

    @staticmethod
    def _ovl_key(t):
        """Does:    keys a type by its bare name for overload resolution (`int64`, `String`,
                 `Foo[]`).
        When:    _pick_overload, _call_needs_pin, _param_key_matches, _param_viable and
                 _pin_create_arg here; decl_init's _init_params and _init_needs_pin; inline's
                 _inline_target.
        Expects: t: a ResolvedType, or None.
        Returns: the referent's key for a REFERENCE; `<element>[]` for any array spelling
                 (`T[]`, `T[N]`, `T[N+]`, N-D); the declaration's name otherwise; None for
                 an unknown type (a `?` the analyzer left), which callers read as a
                 wildcard.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.

        Each special case closed a silent wrong pick: a REFERENCE or array
        type keeps its referent or element in `args`, not `decl`, so it keyed as None and
        matched every argument as a wildcard (`CREATE DynamicString(.data)` and `CREATE
        DynamicByteBuffer(._data)` resolved to the RESERVE constructor). All three array
        spellings are one type for matching: `char32[128+]` IS a `char32[]`, the `+128` a
        STARTING SIZE, not a different type.
        """
        if t is None:
            return None
        # PEEL A `REFERENCE` TO ITS REFERENT. A REFERENCE
        # ResolvedType keeps the referent in `args`, not `decl`, so `decl` is
        # None and this returned None — which `_param_key_matches` reads as a
        # WILDCARD. Every `REFERENCE` parameter therefore matched every argument,
        # and a class with several of them (DynamicString declares
        # `REFERENCE String`, `REFERENCE DynamicString` and `REFERENCE char32[]`)
        # resolved `CREATE DynamicString(.data)` to whichever came first rather
        # than to the one whose referent is a `char32[]`.
        if getattr(getattr(t, "kind", None), "name", "") == "REFERENCE":
            t = getattr(t, "inner", None) or t
            if t is None:
                return None
        # AN ARRAY KEEPS ITS ELEMENT IN `args`, NOT `decl`. So `decl`
        # is None for `binary[]` / `char32[128+]` and this returned None — which
        # `_param_key_matches` treats as a WILDCARD, matching the FIRST same-arity
        # init. `CREATE DynamicByteBuffer(._data)` therefore resolved to
        # `INIT(int64 reserve)` rather than `INIT(REFERENCE binary[] origin)`,
        # and the array argument was shaped against an `int64` slot.
        #
        # Key it as `<element>[]`, the same spelling the `_arrayish` tail below
        # produces for a type that DOES carry a decl, so the two sides compare.
        _ak = getattr(getattr(t, "kind", None), "name", "")
        if _ak in ("ARRAY", "FIXED_ARRAY", "SSO_ARRAY", "NDARRAY", "FIXED_NDARRAY"):
            _inner = getattr(t, "inner", None)
            _id = getattr(_inner, "decl", None) if _inner is not None else None
            return (_id.name + "[]") if _id is not None else None
        d = getattr(t, "decl", None)
        if d is None:
            return None
        # ALL THREE SPELLINGS ARE ONE TYPE for overload matching. `is_array` is
        # set only by the dynamic `T[]`; `T[N]` and `T[N+]` leave it FALSE and
        # carry `fixed_dims` instead. But `char32[128+]` IS a `char32[]` — the
        # `+128` is a STARTING SIZE, not a different type —
        # so keying on `is_array` alone made `.data` (a `char32[128+]` field)
        # key as `char32` and match no `char32[]` parameter at all.
        #
        # The cost was silent: with nothing viable, `_pick_overload` falls back
        # to "the first candidate", which for DynamicString is `INIT(int64
        # reserve)`. So `CREATE DynamicString(.data)` resolved to the RESERVE
        # constructor, the array argument was shaped against an `int64` param,
        # and the mismatch surfaced as clang's "no matching constructor".
        _arrayish = (
            bool(getattr(t, "is_array", False))
            or bool(getattr(t, "fixed_dims", None))
            or getattr(getattr(t, "kind", None), "name", "")
            in ("ARRAY", "FIXED_ARRAY", "SSO_ARRAY")
        )
        return d.name + "[]" if _arrayish else d.name

    def _param_key_matches(self, param, arg_key) -> bool:
        """Does:    asks whether an INIT parameter matches an argument: their type-name keys are
                 equal, or either is unknown (a wildcard, mirroring resolve_overload's `?` /
                 None match).
        When:    decl_init's _init_params.
        Expects: param: an IrParam. arg_key: the argument's _ovl_key, or None.
        Returns: True on a match or a wildcard; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        pk = self._ovl_key(getattr(param, "type", None))
        return pk is None or arg_key is None or pk == arg_key

    # Envzn has NO implicit numeric->boolean conversion, but C++ does: for a
    # class with `INIT(boolean)` and `INIT(number)`, we emitted a bare literal
    # (`make_ev_unique<Thing>(1)`) and let C++ resolve the overload. C++ ranks int->bool
    # (a STANDARD conversion) above int->Number (a USER-DEFINED conversion, since `number`
    # lowers to the class `Number`), so it picked the BOOLEAN constructor every time —
    # regardless of declaration order, silently, with no diagnostic and no crash.
    #
    # `_param_viable` restores Envzn's rule at resolution time; `_pin_create_arg` (below)
    # then pins the choice in the emitted C++ so clang cannot re-resolve it differently.
    _NUMERIC_ARG_KINDS = frozenset(
        {
            "signed_int",
            "unsigned_int",
            "float",
            "binary",
            "number",
            "decimal",
            "complex",
        }
    )

    @staticmethod
    def _prim_kind(name):
        """Does:    looks up a primitive's kind (`boolean`, `signed_int`, `float`, …) by name.
        When:    _call_needs_pin, _param_viable and _pin_create_arg here; decl_init's
                 _init_needs_pin.
        Expects: name: a type-name key, or None.
        Returns: the active primitive's kind; None for an empty name or a name that is not
                 an active primitive.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        if not name:
            return None
        from compiler.common import primitives as _p

        for pr in _p.all_active():
            if pr.name == name:
                return pr.kind
        return None

    def _subst_octet_params(self, params, owner_t):
        """Does:    substitutes the owner's OCTET type argument into `T`-typed parameters.
        When:    _callee_params, and decl_init's _init_params: the two functions that hand
                 out parameter lists.
        Expects: params: the callee's parameters. owner_t: the receiver's or created
                 type, or None.
        Returns: the parameters with each TYPE_PARAM-typed one retyped to `binary` when the
                 owner's first type argument is `binary`; `params` unchanged otherwise.
        Mutates: nothing; replaced parameters are copies.
        Fails:   never; a parameter that cannot be copied stays as it was.
        Errors:  never.

        A generic's params are declared over `T`, so `Array[binary]->append(v)` and
        `CREATE Box[binary](v)` both hand the emitter `append(T)` — the octet is invisible
        and an integer argument emits bare, which clang rejects. Substituting HERE means
        every consumer sees the concrete type: method calls, CREATE, and anything added
        later. Single-argument generics only — `args[0]` is the binding — which is what the
        octet containers are. `.args`, never `.inner`: `inner` asserts a wrapper kind and a
        parametric CLASS is not one.
        """
        if not params or owner_t is None:
            return params
        targs = getattr(owner_t, "args", ()) or ()
        if not targs:
            return params
        b = targs[0]
        if not (
            getattr(b, "kind", None) is TypeKind.PRIMITIVE
            and not getattr(b, "is_wrapper", False)
            and getattr(getattr(b, "decl", None), "name", None) == "binary"
        ):
            return params
        import dataclasses as _dc

        out = []
        for prm in params:
            pt = getattr(prm, "type", None)
            if pt is not None and pt.kind is TypeKind.TYPE_PARAM:
                try:
                    prm = _dc.replace(prm, type=b)
                except Exception:
                    pass
            out.append(prm)
        return out

    def _param_viable(self, param, arg_key) -> bool:
        """Does:    asks whether a parameter is a LEGAL target for an argument of key `arg_key`.
        When:    _pick_overload here, decl_init's _init_params, and inline's _inline_target.
        Expects: param: an IrParam. arg_key: the argument's _ovl_key, or None.
        Returns: False when a NUMERIC argument faces a `boolean` parameter or a class or
                 interface parameter; True otherwise, including for unknown types.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Permissive by default, so nothing that resolved before stops resolving. Envzn has
        no numeric->boolean and no number->class coercion, so such an overload is not a
        candidate at all. Leaving the handle one in is how `HexCodec.toHex(0xAB)`
        resolved to `toHex(ByteBuffer)`.
        """
        pk = self._ovl_key(getattr(param, "type", None))
        if pk is None or arg_key is None:
            return True
        if pk == arg_key:
            return True
        if self._prim_kind(pk) == "boolean" and self._prim_kind(arg_key) in self._NUMERIC_ARG_KINDS:
            return False
        # A NUMERIC argument can never bind a HANDLE parameter either. Envzn has
        # no number->class coercion, so such an overload is not a candidate at
        # all — and leaving it in is how `HexCodec.toHex(0xAB)` resolved to
        # `toHex(ByteBuffer)`: the literal matched neither candidate by name, so
        # the picker fell through to the FIRST, and the emitter then had a
        # `ByteBuffer` param where the developer meant the octet. Dropping the
        # non-viable candidate leaves exactly one, which is the answer the
        # analyzer already reached.
        pt = getattr(param, "type", None)
        if (
            pt is not None
            and not pt.is_wrapper
            and pt.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            and self._prim_kind(arg_key) in self._NUMERIC_ARG_KINDS
        ):
            return False
        return True

    # A numeric arg widened to the one C++ type that selects a class-backed numeric's
    # constructor unambiguously. `Number` has (int64_t) / (uint64_t) / (double) ctors, so a
    # bare `Number(1)` from an `int` is itself ambiguous — the arg must be widened first.
    _CANON_WIDE = {"signed_int": "int64_t", "unsigned_int": "uint64_t", "float": "double"}

    def _pin_create_arg(self, arg_src: str, param, arg) -> str:
        """Does:    pins a CREATE or method-call argument to its RESOLVED parameter type, so C++
                 overload resolution cannot pick a different overload than Envzn did.
        When:    expr_index_create's _e_IrCreate and call_core's _emit_args, only when a pin
                 was found necessary (_init_needs_pin / _call_needs_pin).
        Expects: arg_src: the argument's emitted text. param: the resolved IrParam, or
                 None. arg: the argument expression, possibly IrCoerce-wrapped.
        Returns: `static_cast<P>(arg)` for a primitive parameter; for a class-backed
                 numeric (`number`, `decimal`, `complex`) `P(static_cast<wide>(arg))`, the
                 source widened to int64_t / uint64_t / double first; `arg_src` unchanged
                 when the parameter is not a primitive or the source's kind has no wide form.
        Mutates: nothing.
        Fails:   returns `arg_src` unchanged as above.
        Errors:  never.
        """
        pt = getattr(param, "type", None) if param is not None else None
        if pt is None:
            return arg_src
        pkind = self._prim_kind(self._ovl_key(pt))
        if pkind is None:
            return arg_src
        pcxx = self._ty(pt)
        if pkind in ("number", "decimal", "complex"):
            # `arg` may be `IrCoerce`-wrapped — the widen-kind pick
            # (`_CANON_WIDE`) is about the SOURCE value's own primitive kind,
            # not whatever it was coerced into, so read the peeled type.
            _src_t = getattr(self._peel_coerce(arg), "type", None)
            akind = self._prim_kind(self._ovl_key(_src_t))
            wide = self._CANON_WIDE.get(akind) if akind else None
            if wide is None:
                return arg_src
            return f"{pcxx}(static_cast<{wide}>({arg_src}))"
        return f"static_cast<{pcxx}>({arg_src})"

    def _receiver_sep(self, recv: ir.IrExpr) -> str:
        """Does:    chooses `.` or `->` for a receiver from its ResolvedType. It must
                 agree with _recv_form's separator: the index, field and call paths share
                 the same shape rules.
        When:    expr_index_create's _e_IrIndex, and inline's _emit_inline_splice.
        Expects: recv: the receiver expression.
        Returns: SELF: the current splice separator; a SINGLETON instance or a ref-var:
                 `.`; a CLASS, INTERFACE, REFERENCE or TYPE_PARAM type, or an adopted VALUE
                 CLASS call result: `->`; anything else (value class, struct): `.`.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError for a receiver with no type: a compiler bug, never a
                 user error (the driver's catch-all reports it as E9039).
        """
        if isinstance(recv, ir.IrSelf):
            return self._inline_recv_sep
        # A singleton's global instance is reached value-form (`Math.PI`).
        if isinstance(recv, ir.IrVarRef) and recv.binding is ir.Binding.SINGLETON:
            return "."
        # A `const T&` ref-var param / MUTABLE REFERENCE local is
        # a value reference — members reached with `.` even though kind is CLASS.
        if isinstance(recv, ir.IrVarRef) and nm.cxx_spelling(recv) in self._cur_ref_var_names:
            return "."
        # Every IrExpr leaf carries `type`; the base cannot declare it (see the
        # IrExpr docstring in evir/nodes.py), so this one read is ignored, not narrowed.
        t = recv.type  # type: ignore[attr-defined]
        if t is None:
            raise NotImplementedError("receiver with no type")
        if t.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
            return "->"
        if t.kind is TypeKind.REFERENCE:
            return "->"
        # A type-parameter receiver of a method/field call: at instantiation T
        # binds to the owning handle `_ev_unique<X>` for a class element, so it is
        # pointer-shaped → `->` (primitives never reach here — no methods on them).
        if t.kind is TypeKind.TYPE_PARAM:
            return "->"
        # Must agree with _recv_form: an adopted VALUE CLASS call result
        # is an owning handle.
        if (
            isinstance(recv, ir.IrCall)
            and t.kind is TypeKind.VALUE_CLASS
            and self._call_result_is_adopted(recv)
        ):
            return "->"
        return "."

    def _type_name(self, t):
        """Does:    gives a type's nominal name for overload matching: the wrapper-peeled head's
                 declaration name, ignoring array- and reference-ness as resolve_overload
                 does.
        When:    _pick_overload here; call_core (overload and bounds checks), expr_ref's
                 _self_field_is_owned_string, inline's _inline_target and stmt_assign.
        Expects: t: a ResolvedType, or None.
        Returns: the name; None for None or a structural/unnamed head, read as a wildcard.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        if t is None:
            return None
        h = t.head
        return h.decl.name if h.decl is not None else None
