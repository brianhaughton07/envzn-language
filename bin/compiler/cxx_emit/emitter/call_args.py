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
# whole container (2026-09-16); a PLAIN parameter of one is a value reference.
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


# Element types whose value-array / #31 ND-array form crosses a FOREIGN BIND as a
# raw C-ABI buffer pointer (`.data()` / `.mutable_data()`): the char/byte family
# plus every fixed-width numeric primitive (Enh #277 — BLAS/LAPACK `double*` /
# `int*` operands + `float64[,]` matrices).
#
# DERIVED from the primitive registry (2026-09-15), where it was a hand-written
# list of fourteen names. Two consequences worth stating:
#
#   * It now INCLUDES `int128`/`uint128`. Those are fixed-width numerics and
#     have been V1 since 2026-06-02; the list predated them, so `int128[]` did
#     not cross a BIND as a buffer even though the rule above says it should.
#     That is a behaviour change, and a deliberate one.
#   * The old comment said this "MUST stay in sync with the analyzer's
#     _VA_BOUNDARY_ELEMS" — a symbol that NO LONGER EXISTS. A hand-sync
#     instruction outlived the thing it pointed at, which is the argument for
#     deriving both ends from one registry rather than pairing two lists.
_FFI_BUFFER_ELEMS: frozenset = primitives.FFI_BUFFER_ELEMS  # one registry (2026-11-02)


def _spelled(tid) -> str:
    """A class's C++ name, qualified when its TypeId carries a namespace — a
    template instance unit names its consumer's classes `Networking::HttpHeader`
    from inside `namespace ENVZN` (#76 §10.3)."""
    return f"{tid.namespace}::{tid.name}" if getattr(tid, "namespace", None) else tid.name


class CallArgsMixin(_MixinBase):
    # ── calls / create / index ────────────────────────────────────────────────
    def _ref_referent_is_object(self, a) -> bool:
        """Is this `=@` local's referent a CLASS / INTERFACE / TYPE_PARAM?

        Such a borrow stays a POINTER at every consumer under the unified borrow
        ABI, so deref-by-default below is wrong for it. Two live consumers prove
        the rule rather than argue it: the variadic-`opaque` formatter has a
        dedicated branch for a raw class-pointer borrow (`_opq_pack_one`,
        EV_opaque.hpp:130), and `SortedList`'s `isLessThan(elem)` inside
        `WHEN T IMPLEMENTS Comparable[T]` takes `const Item*`. A borrowed
        NON-class (primitive / struct / value-class) still derefs — that is the
        common value-param case the default was written for."""
        t = getattr(a, "type", None)
        if t is None:
            return False
        inner = t.inner if t.kind is TypeKind.REFERENCE and t.args else t
        return inner.head.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.TYPE_PARAM)

    def _emit_call_arg(self, a) -> str:
        """A single call argument. A HANDLE-mode local (a `=@`-bound REFERENCE
        local, raw `T*`) passed where a value is expected derefs to `*name`
        (emit/args.py:212). NOTE: the target-is-reference-param pass-through case
        needs the callee param shape, which the IR's MethodId doesn't carry yet
        (a build_ir crystallize gap) — deref-by-default matches the common
        value-param case; the rare ref-param target surfaces as DIFF. [ownership]"""
        # Phase 4d.1: `a` may be an `IrCoerce`-wrapped scalar crossing — peel
        # to test the structural shape of the SOURCE. Any match below reads
        # the peeled node's own text (never re-running `emit_expr` on the
        # coerce wrapper, which would try to cast the deref-needing shape
        # directly) and reapplies the coercion's own cast on top, so the
        # crossing is not silently dropped when the arg ALSO needs a deref.
        _peeled = self._peel_coerce(a)

        def _wrap(inner: str) -> str:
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
        # `=@` contexts already deref it; the value-ARG path missed it. (#299/#300
        # family; object-shape adapter: reference -> value.)
        if sq.is_mirror_ref_index(_peeled, self.u):
            return _wrap(f"(*{self.emit_expr(_peeled)})")
        return self.emit_expr(a)

    def _emit_call_arg_with_param(
        self, a, param, *, borrow_ptr: bool = True, arg_op: str | None = None
    ) -> str:
        """Octet-crossing wrapper over the param-aware core below.

        The core has a dozen `return`s, one per arg-op shape, so the cast is
        applied at the BOUNDARY rather than threaded through each branch — a
        crossing is a property of (param type, argument type), not of which
        materialization shape the argument happened to take. `append(x BAND
        0xFF)` is the case that matters: a provably masked value the analyzer
        admits into a `binary` slot, which without this emits a bare int.
        """
        out = self._emit_call_arg_with_param_core(a, param, borrow_ptr=borrow_ptr, arg_op=arg_op)
        # VALUE-ARRAY SUBSCRIPT PROXY DECAY at argument position. `_emit_value_
        # operand` carries the Bug #168 decay — a concrete-primitive value-array
        # subscript casts past the C++ write-proxy — but it was only ever called
        # from the arithmetic/comparison paths, so `f(got[0])` passed a `_Ref`.
        # That compiled while every element type converted to its parameter in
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
        # Phase 4d.1: `a` may be an `IrCoerce`-wrapped scalar crossing, which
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
        # 2026-09-09 — restored LIVE (Phase 4d.2, see stmt_assign.py's Let/
        # Assign arms): `IrCoerce` covers this position too (`coerce_pass`
        # walks `IrCall`/`IrCreate` args), but a crossing `coercion_kind`
        # leaves UNSTATED (a conversion-operator body's own arg positions,
        # same shape as `_maybe_cast_octet`'s docstring) still needs this
        # fallback; it no-ops on anything `IrCoerce` already cast.
        pt = getattr(param, "type", None) if param is not None else None
        return self._maybe_cast_octet(pt, a, out)

    def _emit_call_arg_with_param_core(
        self, a, param, *, borrow_ptr: bool = True, arg_op: str | None = None
    ) -> str:
        """A single argument shaped by the resolved param — the param-aware core
        shared by method calls AND CREATE. A owning param takes ownership of an
        owning lvalue → std::move (the analyzer already poisoned later uses).
        Mirrors bin's _emit_call_arg_with_param (emit/args.py:102): ONLY a bare
        owning IrVarRef is moved — a ref-var (`const T&` borrow) or a ref-shaped
        HANDLE local (emits `*name`) is left to the const-ref-default path. The
        String-by-value transfer is NOT here (call-site only, _emit_method_call_arg)
        because bin's _emit_CreateExpr does not String-move ctor args.

        #48 P1.2: `arg_op` is build_ir's stamped ownership op (IrCall.arg_ops) — the
        portable decision; when present the emitter reads it instead of re-deriving.
        Empty/None → `_argop_classify` fills in (unresolvable callee, or a C++-ABI
        BORROW/DEREF op that build_ir does not stamp)."""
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
        """Realize the chosen ownership OP as C++. The DECISION is `_argop_classify`
        (Phase 1 target: stamped by build_ir); this is the pure per-backend
        materialization — byte-identical to the retired branch tree. The one EMIT-DEP
        bit lives here: a FINAL-inline-splice-renamed owned local is passed bare, not
        `std::move`'d (the old owning-branch fallthrough to PASS), because the splice
        rename is an emit-time transform build_ir does not model."""
        # A VALUE CLASS taken BY VALUE from an adopted call result: a concrete
        # value-class `clone()` returns `T*`, which `_e_IrCall` adopts into
        # `_ev_unique<T>` — a handle, not the value the parameter takes. Move the
        # object out of it. Latent in the generic (`HashBucket<…>::clone` was never
        # instantiated by C++); an instance compiles every member (#76 Phase 6).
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
            # HONOUR A FINAL-INLINE SPLICE RENAME (2026-09-16), as every other
            # borrow arm in this file already does. A splice renames the locals it
            # inlines (`temp` -> `_inl_1_temp`); this arm emitted the ORIGINAL name
            # straight from the node, so the splice declared `_inl_1_temp` and then
            # referred to `temp` — `use of undeclared identifier 'temp'`, six times
            # in String.ev alone. Latent until an array `=@` local started routing
            # through BORROW_OF; the omission was always there.
            if _base is not None:
                _base = self._inline_renames.get(getattr(a, "name", ""), _base)
            # HAND THE TRAIT THE REFERENT, NOT THE POINTER (2026-09-16).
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
            return f"_ev_unique<{_spelled(at.decl)}>(ev_clone(_ev_self({base})))"
        if op == "CLONE_REF":
            at = a.type
            base = nm.cxx_spelling(a)
            assert at is not None and at.inner is not None and at.inner.decl is not None
            return f"_ev_unique<{_spelled(at.inner.decl)}>(ev_clone(_ev_self({base})))"
        # ── the three CREATE-argument ops (2026-09-17) ──────────────────────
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
            # An always-present LOCAL emits `_ev_lazy(x)` (Bug #293, local half),
            # which is an LVALUE ref — so the equality test above misses and this
            # used to fall through to PASS, i.e. a COPY of a move-only handle:
            # "call to deleted constructor of _ev_unique<DynamicString>".
            # Materialise, THEN move, so a move of a never-touched local transfers
            # `""` rather than a null handle.
            if base not in self._cur_ref_var_names and _emitted == f"_ev_lazy({base})":
                return f"std::move({_emitted})"
            return _emitted  # renamed / ref-var → bare (was PASS)
        return self._emit_call_arg(a)  # PASS

    # ── Bug #292: the borrow-param argument shape ────────────────────────────
    def _is_borrow_class_param(self, param) -> bool:
        """A plain (non-owning, non-MODIFY, non-REFERENCE) heap-class/interface param.
        type_lowering gives it `const T*`; this decides which args must become one."""
        if param is None:
            return False
        t = getattr(param, "type", None)
        return bool(
            t is not None
            and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            and not t.is_wrapper
            and getattr(param, "ref_shape", RefShape.NONE) is RefShape.NONE
            and not getattr(param, "owns", False)
            and not getattr(param, "is_load", False)
            and not getattr(param, "variadic", False)
        )
        # gh #151 — the force_const_ref exclusion is GONE. An iface-override param
        # forced to match its pure-virtual slot used to lower to `const T&`, for
        # which the borrow adapter (`.get()` / `&`) was wrong. It now lowers to
        # `const T*` like every other class borrow, so its arguments route through
        # the same adapter. Dropping this exclusion and leaving the shape stamp at
        # VALUE_REF is what produced `const String**` — the adapter taking the
        # address of something already a pointer; value_shape.py is updated in step.
        # Borrow-ABI unification: the String/ByteBuffer handle-ABI exemption is gone
        # (their borrow params are `T*` now), so their arguments route through the
        # borrow adapter like every other class.

    # ── #48 cluster 8 (Phase 0): the arg OWNERSHIP-OP classifier ─────────────
    def _argop_classify(self, a, param, borrow_ptr: bool) -> str:
        """The ownership op for this argument — asked of `evir/arg_ops.classify`,
        the one decision `normalize_arg_ops` also stamps from. The emitter only
        supplies the facts it tracks while lowering a body (its borrowed and
        value-reference names, the WHEN-bound adoption) and the C++ borrow-target
        test; materialization stays in `_argop_materialize`."""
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
        # DEAD-CANDIDATE 2026-10-16 — the decision moved to evir/arg_ops.classify
        # (fallback census, #76: argop 114,382 re-derivations). The body below is
        # that function's source, kept commented for one green full-suite run.
        #     """The would-be build_ir decision: which OWNERSHIP OPERATION shapes this
        #     arg, as a portable label. A standalone MIRROR of `_emit_call_arg_with_param`'s
        #     branch order, reading ONLY facts build_ir will have (the resolved `param`
        #     modes, the stamped node type/binding/kind, and the current-method param sets
        #     `_cur_ref_var_names`/`_cur_borrowed_class_params` — all derivable from the
        #     method's param decls). The `EV_ARGOP_ASSERT` sweep proves it reproduces the
        #     emitter's live branch for every arg over the corpus BEFORE the op is stamped
        #     upstream. One guard (`_emit_call_arg(a) == base`, the move simple-lvalue test)
        #     is emit-shaped and marked `# EMIT-DEP` — the one bit needing a structural
        #     rewrite in build_ir; the sweep tells us whether it ever changes the verdict."""
        #     if borrow_ptr and self._is_borrow_class_param(param):
        #         _at = getattr(a, "type", None)
        #         if (_at is None or _at.kind in (TypeKind.CLASS, TypeKind.INTERFACE,
        #                                         TypeKind.REFERENCE, TypeKind.TYPE_PARAM)
        #                 or isinstance(a, ir.IrSelf)):
        #             return "BORROW"
        #     # gh #151 — an immutable `REFERENCE K` param on a TYPE PARAMETER now lowers
        #     # to `_ev_borrow_t<K>` (type_lowering), which at a heap-class instantiation
        #     # is `const C*`. Feed it the same borrow bridge concrete-class borrow params
        #     # get, so an owning handle yields `.get()`, a value ref `&name`, and an
        #     # already-borrowed source passes through. Classification keys on the
        #     # ARGUMENT type, not the param: inside the template the arg is itself a
        #     # `_ev_borrow_t<K>` param and must pass through untouched, while at a
        #     # concrete call site the arg type tells us whether K instantiated to a
        #     # handle (adapt) or a primitive / VALUE CLASS (`const K&`, pass through).
        #     # param-modes §4.2 — a `MUTABLE REFERENCE K` slot on a TYPE PARAMETER is
        #     # `_ev_mut_borrow_t<K>`: `X*` at an object instantiation, `K&` at a
        #     # primitive. Which applies is decided at instantiation, so hand the trait
        #     # the REFERENT and let `_ev_mut_borrow_of`'s `if constexpr` choose — the
        #     # mutable twin of BORROW_OF. A `=@` reference local is a raw pointer, so
        #     # it is dereferenced first; a forwarded `_ev_mut_borrow_t` parameter is
        #     # already the slot's type and passes bare.
        #     if (param is not None
        #             and getattr(param, "ref_shape", None) is RefShape.MUTABLE
        #             and (_mpt := getattr(param, "type", None)) is not None
        #             and _mpt.kind is TypeKind.REFERENCE
        #             and getattr(_mpt, "inner", None) is not None
        #             and _mpt.inner.kind is TypeKind.TYPE_PARAM):
        #         _mat = getattr(a, "type", None)
        #         if (_mat is not None and _mat.kind is TypeKind.REFERENCE
        #                 and isinstance(a, ir.IrVarRef) and a.binding is ir.Binding.PARAM
        #                 and getattr(_mat, "inner", None) is not None
        #                 and _mat.inner.kind is TypeKind.TYPE_PARAM):
        #             return "PASS"
        #         if _mat is not None and _mat.kind is TypeKind.REFERENCE:
        #             return "MUT_BORROW_OF_DEREF"
        #         return "MUT_BORROW_OF"
        #     if param is not None and not getattr(param, "owns", False):
        #         _pt = getattr(param, "type", None)
        #         # A `REFERENCE` param lands on the borrow form, a type parameter's
        #         # included (`_ev_borrow_t<T>`; Dictionary's
        #         # `insertCopy(REFERENCE K key, …)`). The latter is why insertCopy used to
        #         # DUPLICATE at the call site AND clone again inside — the measured
        #         # double-clone. The callee owns the cloning now; the caller borrows.
        #         # VALUE_CLASS is admitted as a pre-screen kind so a bare value-class
        #         # borrow param (`equals(DynamicByteBuffer other)` → `const T*`) reaches
        #         # the table; the arg-side check below restricts the actual conversion
        #         # to NAMED LVALUES.
        #         _borrow_target = (
        #             _pt is not None
        #             and _pt.kind in (TypeKind.REFERENCE, TypeKind.TYPE_PARAM,
        #                              TypeKind.VALUE_CLASS)
        #             and tl.param_is_borrow_target(param, self.u))
        #         if _borrow_target:
        #             _at = getattr(a, "type", None)
        #             if (_at is not None and not _at.is_wrapper and _at.decl is not None
        #                     and _at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)):
        #                 return "BORROW"
        #             # A bare VALUE-CLASS argument into a `const T*` slot is bridged
        #             # UPSTREAM now (normalize_borrow_transitions inserts IrAddressOf)
        #             # for a NAMED LVALUE — deciding whether an address may be taken is
        #             # not C++ materialization.
        #             #
        #             # A TEMPORARY (`insertCopy("d", CREATE DynamicString("v4"))`) has no
        #             # name to point at and `&<rvalue>` is ill-formed, so it routes to
        #             # `_ev_borrow_of`, whose `const T&` parameter binds the temporary and
        #             # extends its lifetime across the whole call. Safe HERE because this
        #             # is a container copy-in, which reads and copies during the call; the
        #             # dangerous shape — a borrow RETAINED past the call via a `=@`
        #             # field-store — is rejected by the analyzer (E3021) instead.
        #             if (_at is not None and not _at.is_wrapper and _at.decl is not None
        #                     and _at.kind in (TypeKind.VALUE_CLASS, TypeKind.CLASS,
        #                                      TypeKind.STRUCT)
        #                     and not isinstance(a, (ir.IrVarRef, ir.IrSelf,
        #                                            ir.IrFieldRead))):
        #                 return "BORROW_OF"
        #             # An owning TYPE-PARAMETER value (a `K` local/field/param) handed
        #             # to a `_ev_borrow_t<K>` slot. Neither `.get()` nor `&` is right at
        #             # emit time — which applies depends on whether K instantiates to a
        #             # handle or a value — so defer to `_ev_borrow_of`'s `if constexpr`.
        #             # A FIELD read counts as much as a var ref: `lessThan(n.key, key)`
        #             # in RedBlackTreeDictionary passes `n.key` (a `K` field, i.e.
        #             # `_ev_unique<String>` at K=String) into a `_ev_borrow_t<K>` slot.
        #             # Restricting this to IrVarRef left field reads to fall through and
        #             # hand the owning handle straight to a `const String*` parameter.
        #             #
        #             # An ARRAY SLOT counts too (2026-09-24). `result->appendCopy(.keys[s])`
        #             # in ShallowDictionary.keys() passes a `K[]` element, which reaches
        #             # here as `IrDeref(IrElementRef)` — build_ir's deref transition over
        #             # the slot's borrow. Left out, it classified PASS and emitted
        #             # `(*_ev_ref_of(this->_keys.at(s)))`: the element itself, right for a
        #             # primitive K and a clang error at K=String ("no viable conversion
        #             # from 'String' to 'const String *'"). Wrapped in the trait, the
        #             # dereferenced element decides: `&v` for a class, the value for a
        #             # primitive — which also leaves every primitive instantiation's
        #             # meaning unchanged.
        #             if (_at is not None and _at.kind is TypeKind.TYPE_PARAM
        #                     and (isinstance(a, (ir.IrVarRef, ir.IrFieldRead))
        #                          or (isinstance(a, ir.IrDeref)
        #                              and isinstance(a.inner, ir.IrElementRef)))):
        #                 return "BORROW_OF"
        #             # A `=@` REFERENCE local is ALREADY a raw borrow pointer, so it
        #             # passes straight through. Without this it falls to
        #             # `_emit_call_arg`'s deref-by-default (`*elem`), which hands a
        #             # `const Item` to a `const Item*` slot — the case that function's
        #             # own docstring flags as unresolvable without the callee param
        #             # shape. Here we have the param, so we can answer it.
        #             if _at is not None and _at.kind is TypeKind.REFERENCE:
        #                 return "BORROW_OF"
        #     if (isinstance(a, ir.IrVarRef)
        #             and nm.cxx_spelling(a) not in self._cur_ref_var_names
        #             and (at := getattr(a, "type", None)) is not None
        #             and at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        #             and tl.is_handle_abi_class(at)
        #             and param is not None
        #             and (pt := getattr(param, "type", None)) is not None
        #             and pt.kind in (TypeKind.CLASS, TypeKind.INTERFACE) and not pt.is_wrapper
        #             and tl.lower_param(param, self.u)[1]):
        #         return "DEREF_REF"
        #     # THE MIRROR BRIDGE: a BORROW reaching a VALUE-REFERENCE slot (2026-09-16).
        #     #
        #     # `normalize_borrow_transitions` bridges value -> borrow (`&x`). This is the
        #     # other direction, and it only became reachable when `REFERENCE T[]` joined
        #     # the pointer ABI: the caller now holds `const EvArray<T>*` while a PLAIN
        #     # array parameter — `isAsciiNeedle(char32[] needle)` — is still
        #     # `const EvArray<T>&`, because a plain array param is a VALUE parameter, not
        #     # a borrow, and should stay one. Before the change both spellings were
        #     # `const T&` and the call needed no bridge at all; nine StringView call
        #     # sites then failed as "reference to type ... could not bind to an lvalue".
        #     #
        #     # Deref rather than widen the param: making plain array params pointers too
        #     # would change what `char32[] needle` MEANS, and the two are deliberately
        #     # different — `REFERENCE T[]` borrows, `T[]` takes a value.
        #     if (param is not None
        #             and (_a2 := getattr(a, "type", None)) is not None
        #             and _a2.kind is TypeKind.REFERENCE
        #             and (_in2 := getattr(_a2, "inner", None)) is not None
        #             and _in2.kind in _ARRAY_KINDS
        #             and (_p2 := getattr(param, "type", None)) is not None
        #             and _p2.kind in _ARRAY_KINDS
        #             and getattr(param, "ref_shape", None) in (None, RefShape.NONE)):
        #         return "DEREF_REF"
        #     # AN OWNED ARRAY INTO A `REFERENCE T[]` SLOT — take its address (2026-09-16).
        #     #
        #     # `normalize_borrow_transitions` inserts this bridge for METHOD CALLS, but
        #     # that pass walks `IrCall` only; a CREATE's arguments never reach it and are
        #     # shaped here instead, through the resolved INIT params. So
        #     # `CREATE BinaryWord(.keyPool, …)` — where `keyPool` is an OWNED
        #     # `binary[]` field and the ctor takes `const EvArray<binary>*` — had no
        #     # bridge on either side and failed as "no matching constructor … take the
        #     # address of the argument with &".
        #     #
        #     # Guarded against double-application: when the pass DID run, the arg arrives
        #     # already wrapped in IrAddressOf and is lowered at the top of
        #     # `_emit_borrow_arg`, so re-taking the address here would emit `&(&x)`.
        #     if (param is not None
        #             and not isinstance(a, (ir.IrAddressOf, ir.IrGetPointee))
        #             and (_p3 := getattr(param, "type", None)) is not None
        #             and _p3.kind is TypeKind.REFERENCE
        #             and (_i3 := getattr(_p3, "inner", None)) is not None
        #             and _i3.kind in _ARRAY_KINDS
        #             and (_a3 := getattr(a, "type", None)) is not None
        #             and _a3.kind in _ARRAY_KINDS):
        #         return "ADDRESS_OF"
        #     # THE SAME BRIDGE FOR A VALUE-CLASS REFERENT (2026-09-16). The array arm
        #     # above is the only one that existed, so `REFERENCE K` with K bound to a
        #     # VALUE CLASS had no bridge: `_ev_borrow_t<BinaryWord>` is
        #     # `const BinaryWord*` and the named value was passed straight in
        #     # ("no viable conversion from 'BinaryWord'"). Latent until a consumer
        #     # held a `Dictionary[BinaryWord, …]` through the INTERFACE and called
        #     # `lookupFast`/`contains` — nothing did until DataFrame's group-by moved
        #     # off the concrete class.
        #     #
        #     # A NAMED LVALUE ONLY, for the reason the array arm gives: `&<temporary>`
        #     # is ill-formed. An argument already BORROW-shaped is a pointer and needs
        #     # nothing.
        #     if (param is not None
        #             and not isinstance(a, (ir.IrAddressOf, ir.IrGetPointee))
        #             and isinstance(a, (ir.IrVarRef, ir.IrFieldRead, ir.IrSelf))
        #             and getattr(a, "value_shape", None) is not ValueShape.BORROW
        #             and (_p4 := getattr(param, "type", None)) is not None
        #             and _p4.kind is TypeKind.REFERENCE
        #             and (_i4 := getattr(_p4, "inner", None)) is not None
        #             and _i4.kind in (TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM)
        #             and (_a4 := getattr(a, "type", None)) is not None
        #             and (_a4.kind is TypeKind.VALUE_CLASS
        #                  # A `=@` REFERENCE LOCAL of a value class binds as
        #                  # `const T&` — a value reference, so its TYPE is REFERENCE
        #                  # while its storage is still a referent needing `&`.
        #                  or (_a4.kind is TypeKind.REFERENCE
        #                      and getattr(_a4, "inner", None) is not None
        #                      and _a4.inner.kind is TypeKind.VALUE_CLASS))):
        #         # A TYPE-PARAMETER slot spells `_ev_borrow_t<K>`, which is a pointer
        #         # for a NON-blittable value class (BinaryWord) and the VALUE for a
        #         # blittable one (Money). Let the trait decide: `_ev_borrow_of` yields
        #         # whichever form it resolves to. `&` was right only for the first —
        #         # `appendCopy(REFERENCE T)` on `Array[Money]` got `&part` (Phase 1).
        #         if _i4.kind is TypeKind.TYPE_PARAM:
        #             return "BORROW_OF"
        #         return "ADDRESS_OF"
        #     if sq.is_array_subscript(a):
        #         return "DEREF_SLOT"
        #     if self._parametric_adopt_tparam(a) is not None:
        #         return "ADOPT"
        #     pt = getattr(param, "type", None) if param is not None else None
        #     if (pt is not None and pt.kind is TypeKind.TYPE_PARAM
        #             and isinstance(a, ir.IrVarRef)
        #             and nm.cxx_spelling(a) in self._cur_borrowed_class_params
        #             and (at := getattr(a, "type", None)) is not None
        #             and not at.is_wrapper and at.decl is not None
        #             and at.kind in (TypeKind.CLASS, TypeKind.INTERFACE)):
        #         return "CLONE_BORROWED"
        #     if (pt is not None and pt.kind is TypeKind.TYPE_PARAM
        #             and isinstance(a, ir.IrVarRef)
        #             and a.binding in (ir.Binding.LOCAL, ir.Binding.PARAM)
        #             and not getattr(param, "owns", False)
        #             and (at := getattr(a, "type", None)) is not None
        #             and at.decl is not None
        #             and at.kind in (TypeKind.CLASS, TypeKind.INTERFACE,
        #                             TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM)):
        #         return "DUPLICATE"
        #     if (pt is not None and pt.kind is TypeKind.TYPE_PARAM
        #             and not getattr(param, "owns", False)
        #             and isinstance(a, ir.IrVarRef)
        #             and (at := getattr(a, "type", None)) is not None
        #             and at.kind is TypeKind.REFERENCE
        #             and at.inner is not None and not at.inner.is_wrapper
        #             and at.inner.decl is not None
        #             and at.inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)):
        #         return "CLONE_REF"
        #     if (param is not None and getattr(param, "owns", False)
        #             and isinstance(a, ir.IrVarRef)):
        #         base = nm.cxx_spelling(a)
        #         # non-emitting structural form of `_emit_call_arg(a) == base`: an owning
        #         # var emits bare unless it is a deref-ing `=@` ref-shaped LOCAL. (Inline-
        #         # rename mismatch — `base` vs `_inl_N_base` — is EMIT-DEP and unmodelled;
        #         # the sweep reports it.)
        #         _derefs = (self._ref_shaped(getattr(a, "type", None))
        #                    and a.binding is ir.Binding.LOCAL
        #                    and base not in self._cur_ref_var_names)
        #         if base not in self._cur_ref_var_names and not _derefs:
        #             return "MOVE"
        #     return "PASS"
        #

    def _shape_assert_borrow_arg(self, a) -> None:
        """#48 #1a de-risk (record-only, EV_SHAPE_ASSERT): prove the build_ir-stamped
        `a.value_shape` agrees with the shape `_emit_borrow_arg`'s live branches
        re-derive for an IrVarRef, over the whole corpus, BEFORE the adapter is
        flipped to read the field. Emits nothing and changes no C++ — mirrors the
        EV_WHEN_VERDICT_ASSERT / EV_FACTS_ASSERT instruments. A silent sweep means
        the field can drive the adapter byte-identically."""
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
        """Hand the callee a `const T*` — the object-shape adapter's BORROW target
        (object-shape-adapter-design.md §5). Every source shape maps to the one
        correct bridge:

            SELF                       -> `this`         (already a pointer)
            a borrow param (const T*)  -> pass through    (already a `const T*`)
            a value reference (const T&)-> `&name`         (address of the referent)
            a `=@` REFERENCE LOCAL      -> pass through    (already a raw `const T*`)
            a REFERENCE-returning call  -> pass through    (already a `const T*`)
            an Array element read       -> the success slot (already a `const T*`)
            anything owning (handle)    -> `.get()`        (handle -> pointee)

        A `.get()` on a TEMPORARY handle (`CREATE T()` passed straight in) is safe:
        the temporary outlives the full-expression, so it outlives the call.

        #48 verdict (resolved-as-materialization, no further migration): this bridge
        is a pure function of the build_ir-stamped `value_shape` (OWNING→`.get()`,
        VALUE_REF→`&`, BORROW→passthrough). `value_shape` IS the portable decision;
        the bridge is a PER-BACKEND arg-ABI materialization (C++ picked `const T*`) —
        the same category as the `.`/`->` separator and the `_Ref` static_cast that
        stay. normalize_borrow_transitions pre-inserts the node for resolved callees;
        the residual OWNING-LOCAL → `.get()` fallbacks (unresolvable free/namespace/
        foreign/overload callees) are byte-identical. Stamping borrow-positions onto
        IrCall was rejected — it would bake the C++ borrow ABI into the portable IR.
        """
        # #48 #1b-B opt (i): build_ir's normalize_borrow_transitions may already have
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
            # #48 #1a: FIELD-DRIVEN — read the build_ir-stamped producer shape
            # instead of re-deriving it from `_cur_borrowed_class_params` /
            # `_cur_ref_var_names` / the ref-shaped-LOCAL test. The EV_SHAPE_ASSERT
            # sweep proved (0 mismatches, kernel + every smoke) `value_shape` equals
            # that re-derivation for every STAMPED node, so the field path is
            # byte-identical.
            #
            # Synth codec IR (codec_synthesis) is stamped by the driver's
            # `stamp_synth_shapes` post-pass, so every IrVarRef reaching here carries
            # a real shape — no VALUE fallback needed. The assert stays as a
            # regression gate (the membership sets are still built for other emit
            # sites and must not drift from the field).
            self._shape_assert_borrow_arg(a)
            base = nm.cxx_spelling(a)
            shape = a.value_shape
            if shape is ValueShape.VALUE_REF:
                # #48 #1b-B (group B, opt ii): value-reference → borrow `&` bridge is
                # now the live IrAddressOf transition (lowers `&<inner>`). NOTE this
                # routes through emit_expr(a), which honours FINAL-inline renames the
                # old raw `&{base}` did not — the sweep confirms 0 diff (no VALUE_REF
                # var reaches here inside an inline splice) / else surfaces the fix.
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
                    # on a pointer, not a handle (Bug #302 family).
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
        # ANY CLASS ELEMENT, not only the handle-ABI pair (2026-09-16). An object
        # array stores `_ev_unique<T>` for every class T, so the subscript yields
        # the same `_Ref` proxy and needs the same two-step bridge whether T is
        # String (handle-ABI) or DataValue (an ordinary class). Gated to the pair,
        # `one->equals(.data[index])` in OrderedArray handed the raw proxy to a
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
        # #48 #1b-B (group A, opt ii): the owning-handle → borrow `.get()` bridge is
        # now the live IrGetPointee transition node (lowers `<inner>.get()`), not an
        # inline string. Byte-identical — both are `emit_expr(a).get()` — but it makes
        # the transition node exercised in real emit, the prerequisite for moving the
        # insertion into build_ir (opt i).
        if isinstance(a, ir.IrVarRef):
            self._borrow_norm_stat("fallback")  # a VarRef the pass should have covered
        return self.emit_expr(ir.IrGetPointee(inner=a, span=a.span))

    def _borrow_norm_stat(self, kind: str) -> None:
        """#48 #1b-B opt (i) coverage meter (record-only, EV_BORROW_NORM): count how
        often build_ir's normalize pass pre-transitioned a borrow-arg VarRef
        ('covered') vs the emitter had to build the transition itself ('fallback').
        Every residual fallback was examined (2026-07-18): all are the same correct
        OWNING-class-LOCAL → `<name>.get()` borrow bridge, left because the callee is
        unresolvable in the pass (implicit-self / generic / namespace) — no defect."""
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
        """A METHOD-CALL argument (not a CREATE/ctor arg). Applies the String-by-
        value std::move first — a String param takes `_ev_unique<String>` BY VALUE
        (String-uniformity), so an owning String VarRef transfers via std::move
        (bin is_string_uptr → _emit_string_arg, emit/args.py:382) — then the
        generic param-aware shaping. CREATE skips this layer (bin _emit_CreateExpr
        routes straight through _emit_call_arg_with_param)."""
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
        # ═══ THE STAMPED PATH (2026-09-17) ═══════════════════════════════════
        # `normalize_arg_ops` now stamps `IrCreate.arg_ops`, so the ownership
        # DECISION for a CREATE argument arrives in the IR and this function only
        # materializes it. The legacy branch tree below is COMMENTED OUT and kept
        # for one release so the two can be diffed; see the DEAD-CANDIDATE block.
        # A stamped PASS still rides the boundary wrapper below (octet crossing,
        # value-array proxy decay, reference-return deref): those are C++
        # materialization of a by-value argument, not an ownership decision.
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
        # Borrow-ABI: a handle-ABI borrow INIT param (String/ByteBuffer, non-owning)
        # is a `T*` since the flip (decl_init._init_param) — pass its argument as the
        # borrow pointer (a handle → `.get()`, a `=@` REFERENCE String → pass), the
        # same as a method borrow. An owning handle-ABI INIT param keeps the by-value
        # handle and falls through to the transfer path below.
        # ═══ DEAD-CANDIDATE 2026-09-17 — READY TO DELETE ════════════════════
        #
        # The branch tree below decided a CREATE argument's OWNERSHIP in the C++
        # backend. That decision is PORTABLE — a second backend would have to
        # re-derive the identical rule — so it now lives in
        # `normalize_arg_ops._create_arg_op`, which stamps `IrCreate.arg_ops`;
        # the stamped path at the TOP of this function materializes it. Five
        # branches map one-for-one:
        #     (1) handle-ABI class param            -> BORROW
        #     (2) REFERENCE param, class referent   -> BORROW
        #     (3) REFERENCE param, array referent   -> ADDRESS_OF / PASS_EXPR
        #     (4) MOVE param fed by a field read    -> MOVE_EXPR
        #     (5) any other move-only owning lvalue -> MOVE_EXPR / PASS_CALLARG
        #
        # EVIDENCE, corpus-wide: with this block commented out, 670 emitted .cpp
        # /.hpp files across kernel + Networking + epm + every workspace module +
        # 40 smokes are BYTE-IDENTICAL to a control build with it live. 0 differ.
        #
        # Four gaps had to close before that held, each found by DIFFING EMIT
        # rather than by reading — worth knowing if this is ever revisited:
        #   · same-arity INIT overloads must resolve BY ARGUMENT TYPE, with the
        #     emitter's fallback to the first same-arity INIT (DataValue: four);
        #   · a bare class param is REFERENCE-WRAPPED in the IR and the wrapper
        #     carries no `decl`, so the comparison must peel it (DynamicString:
        #     four arity-1 INITs, one of them `int64` — the wrong pick emitted a
        #     handle where a `const String*` was wanted);
        #   · an UNRESOLVED INIT must still classify — a STRUCT has no indexed
        #     INIT, and bailing dropped `std::move` from every struct CREATE in
        #     epm (deleted-copy of `_ev_unique<String>`);
        #   · `_is_move_lvalue` had to move upstream; everything it reads is on
        #     the IR except the enclosing method's owning params, which the pass
        #     already gathers for `borrowed`.
        #
        # NOTE the emitter's own `_is_move_lvalue` (reference.py) STAYS — other
        # call sites still use it. Only this CREATE tree is superseded.
        #
        # _pt = getattr(param, "type", None) if param is not None else None
        # if (_pt is not None and tl.is_handle_abi_class(_pt)
        #         and not getattr(param, "owns", False)
        #         and not getattr(param, "by_ref", False)
        #         and getattr(param, "ref_shape", RefShape.NONE) is RefShape.NONE):
        #     return self._emit_borrow_arg(a)
        # # An EXPLICIT `REFERENCE <class>` INIT param (`INIT(REFERENCE Node t)` →
        # # `const Node*`) also takes the borrow bridge: an owning handle argument
        # # becomes `.get()`, which is pointer→pointer, not the forbidden
        # # object→pointer conversion.
        # #
        # # Deliberately narrow. Widening this to every `param_is_borrow_target`
        # # param broke the KERNEL and all 45 reference smokes (measured), because
        # # the CREATE path also reaches params that predicate calls borrow targets
        # # but whose ctor argument is genuinely the owning handle. Keying on an
        # # explicit ref_shape over a class referent separates the two.
        # if (param is not None
        #         and getattr(param, "ref_shape", RefShape.NONE)
        #             in (RefShape.IMMUT, RefShape.MUTABLE)
        #         and not getattr(param, "owns", False)
        #         and _pt is not None
        #         and (_pt.inner if _pt.kind is TypeKind.REFERENCE and _pt.args
        #              else _pt).head.kind in (TypeKind.CLASS, TypeKind.INTERFACE)):
        #     return self._emit_borrow_arg(a)
        # # NOTE (measured twice, 2026-07-29): bridging a BARE TYPE_PARAM init param
        # # through `_emit_borrow_arg` here breaks the KERNEL and every smoke. The
        # # CREATE path reaches type-param init params whose ctor argument is
        # # genuinely the owning handle (the storage the object takes over), so the
        # # borrow bridge is wrong for them. `Box.ev:137` needs a different answer —
        # # most likely the INIT param should own, since a Box OWNS its content.
        # # Bug #313: a value-array-of-objects FIELD read (`this->items`) into an owning
        # # param transfers the buffer — moving the object's field out is legal when
        # # the object is being consumed (analyzer poisons later reads). #307's
        # # _is_move_lvalue only recognizes owning LOCALS and owning array PARAMS, not a
        # # field source, so a field-array arg was copy-constructed → the kernel
        # # object-array clones each element (no `clone` on an interface → clang E9028).
        # # Gated on the owning param, so a non-owning (copy) array param still copies.
        # # CLASS/INTERFACE joined the list when the owning INIT param stopped lowering
        # # `const T&` and became the by-value owning handle (decl_init._init_param).
        # # A const-ref slot needed no move, so a class-typed field source never hit
        # # this branch; a by-value `_ev_unique<T>` slot is move-ONLY, so passing the
        # # field as an lvalue selects the deleted copy ctor. Same #313 rationale, same
        # # owning gate — a non-owning (copy) param still copies.
        # if getattr(param, "owns", False) and isinstance(a, ir.IrFieldRead):
        #     _at = getattr(a, "type", None)
        #     if _at is not None and _at.kind in (
        #             TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY,
        #             TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY,
        #             TypeKind.CLASS, TypeKind.INTERFACE):
        #         return f"std::move({self.emit_expr(a)})"
        # if self._is_move_lvalue(a):
        #     pt = getattr(param, "type", None) if param is not None else None
        #     if (param is None
        #             or getattr(param, "owns", False)
        #             or not isinstance(a, ir.IrVarRef)
        #             or (pt is not None and pt.kind is TypeKind.TYPE_PARAM)):
        #         return f"std::move({self.emit_expr(a)})"
        #     return self._emit_call_arg(a)          # concrete-class const-ref slot
        # out = self._emit_call_arg_with_param(a, param, borrow_ptr=False)
        # # A REFERENCE-returning call in a VALUE slot derefs. `_s_IrLet` and the
        # # assignment arm both do this (`_returns_ref_value` -> `*(...)`), the
        # # CREATE-argument path did not — so `CREATE(other->data())`, where
        # # `data()` RETURNS REFERENCE binary[], handed a `const EvArray<binary>*`
        # # to a constructor taking the value and clang rejected the cast. The
        # # guard is the same one the assignment arm uses: only when the PARAM is
        # # not itself reference-shaped, since a reference slot wants the pointer.
        # _pt = getattr(param, "type", None) if param is not None else None
        # if self._returns_ref_value(a) and not self._ref_shaped(_pt):
        #     out = f"*({out})"
        # return out
        # ═══ END-DEAD-CANDIDATE (block above is LIVE fallback) ═══════════════

        # the branch tree that used to decide a CREATE argument's OWNERSHIP in
        # the C++ backend. That decision is PORTABLE — a second backend would
        # have had to re-derive the identical rule — so it now lives in
        # `normalize_arg_ops._create_arg_op`, which stamps `IrCreate.arg_ops`,
        # and this function only materializes what it is handed.
        #
        # The five branches below map one-for-one onto the stamped ops:
        #     (1) handle-ABI class param            -> BORROW
        #     (2) REFERENCE param, class referent   -> BORROW
        #     (3) REFERENCE param, array referent   -> ADDRESS_OF / PASS_EXPR
        #     (4) MOVE param fed by a field read    -> MOVE_EXPR
        #     (5) any other move-only owning lvalue -> MOVE_EXPR / PASS_CALLARG
        #
        # The RESIDUAL below the marker (`_emit_call_arg_with_param` plus the
        # ref-value deref) is NOT superseded: it is genuine C++-ABI shaping and
        # stays live, reached whenever the stamp is empty.
        #
        # Evidence for the swap: kernel emit is BYTE-IDENTICAL with the stamped
        # path active (0 of 133 headers differ, same build profile), and the
        # stamp fires 75 times across the kernel — ADDRESS_OF 26, PASS_EXPR 18,
        # MOVE_EXPR 18, BORROW 12, PASS_CALLARG 1.

        # _pt = getattr(param, "type", None) if param is not None else None
        # if (_pt is not None and tl.is_handle_abi_class(_pt)
        # and not getattr(param, "owns", False)
        # and not getattr(param, "by_ref", False)
        # and getattr(param, "ref_shape", RefShape.NONE) is RefShape.NONE):
        # return self._emit_borrow_arg(a)
        # # An EXPLICIT `REFERENCE <class>` INIT param (`INIT(REFERENCE Node t)` →
        # # `const Node*`) also takes the borrow bridge: an owning handle argument
        # # becomes `.get()`, which is pointer→pointer, not the forbidden
        # # object→pointer conversion.
        # #
        # # Deliberately narrow. Widening this to every `param_is_borrow_target`
        # # param broke the KERNEL and all 45 reference smokes (measured), because
        # # the CREATE path also reaches params that predicate calls borrow targets
        # # but whose ctor argument is genuinely the owning handle. Keying on an
        # # explicit ref_shape over a class referent separates the two.
        # if (param is not None
        # and getattr(param, "ref_shape", RefShape.NONE)
        # in (RefShape.IMMUT, RefShape.MUTABLE)
        # and not getattr(param, "owns", False)
        # and _pt is not None
        # and (_pt.inner if _pt.kind is TypeKind.REFERENCE and _pt.args
        # else _pt).head.kind in (TypeKind.CLASS, TypeKind.INTERFACE)):
        # return self._emit_borrow_arg(a)
        # # AN EXPLICIT `REFERENCE T[]` INIT PARAM (2026-09-16). Same shape as the
        # # class arm above, one referent kind over: since `REFERENCE T[]` lowers to
        # # `const EvArray<T>*`, an OWNED array argument must hand over its address
        # # and an already-borrowed one must pass straight through.
        # #
        # # `CREATE DynamicString(.data)` — `.data` is the object's own
        # # `char32[128+]` field, `INIT(REFERENCE char32[] origin)` the target — fell
        # # past every arm here and emitted `make_ev_unique<DynamicString>(this->data)`,
        # # a value into a pointer slot.
        # #
        # # Narrow for the same reason the class arm is: keyed on an EXPLICIT
        # # ref_shape over an ARRAY referent, so the type-param and owning-storage
        # # INIT params the note below describes are untouched.
        # _ref_inner = (_pt.inner if (_pt is not None and _pt.kind is TypeKind.REFERENCE
        # and _pt.args) else None)
        # if (param is not None
        # and getattr(param, "ref_shape", RefShape.NONE)
        # in (RefShape.IMMUT, RefShape.MUTABLE)
        # and not getattr(param, "owns", False)
        # and _ref_inner is not None
        # and _ref_inner.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY,
        # TypeKind.SSO_ARRAY, TypeKind.NDARRAY,
        # TypeKind.FIXED_NDARRAY)):
        # _at = getattr(a, "type", None)
        # if isinstance(a, (ir.IrAddressOf, ir.IrGetPointee)):
        # return self.emit_expr(a)                 # already bridged upstream
        # if _at is not None and _at.kind is TypeKind.REFERENCE:
        # return self.emit_expr(a)                 # already a `const T*`
        # # Named lvalue only — a temporary binds through `_ev_borrow_of`
        # # instead (see the ADDRESS_OF note above).
        # if not isinstance(a, (ir.IrVarRef, ir.IrFieldRead, ir.IrSelf)):
        # return f"ENVZN::_ev_borrow_of({self.emit_expr(a)})"
        # return f"&{self.emit_expr(a)}"
        # # NOTE (measured twice, 2026-07-29): bridging a BARE TYPE_PARAM init param
        # # through `_emit_borrow_arg` here breaks the KERNEL and every smoke. The
        # # CREATE path reaches type-param init params whose ctor argument is
        # # genuinely the owning handle (the storage the object takes over), so the
        # # borrow bridge is wrong for them. `Box.ev:137` needs a different answer —
        # # most likely the INIT param should own, since a Box OWNS its content.
        # # Bug #313: a value-array-of-objects FIELD read (`this->items`) into an owning
        # # param transfers the buffer — moving the object's field out is legal when
        # # the object is being consumed (analyzer poisons later reads). #307's
        # # _is_move_lvalue only recognizes owning LOCALS and owning array PARAMS, not a
        # # field source, so a field-array arg was copy-constructed → the kernel
        # # object-array clones each element (no `clone` on an interface → clang E9028).
        # # Gated on the owning param, so a non-owning (copy) array param still copies.
        # # CLASS/INTERFACE joined the list when the owning INIT param stopped lowering
        # # `const T&` and became the by-value owning handle (decl_init._init_param).
        # # A const-ref slot needed no move, so a class-typed field source never hit
        # # this branch; a by-value `_ev_unique<T>` slot is move-ONLY, so passing the
        # # field as an lvalue selects the deleted copy ctor. Same #313 rationale, same
        # # owning gate — a non-owning (copy) param still copies.
        # if getattr(param, "owns", False) and isinstance(a, ir.IrFieldRead):
        # _at = getattr(a, "type", None)
        # if _at is not None and _at.kind in (
        # TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY,
        # TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY,
        # TypeKind.CLASS, TypeKind.INTERFACE):
        # return f"std::move({self.emit_expr(a)})"
        # if self._is_move_lvalue(a):
        # pt = getattr(param, "type", None) if param is not None else None
        # if (param is None
        # or getattr(param, "owns", False)
        # or not isinstance(a, ir.IrVarRef)
        # or (pt is not None and pt.kind is TypeKind.TYPE_PARAM)):
        # return f"std::move({self.emit_expr(a)})"
        # return self._emit_call_arg(a)          # concrete-class const-ref slot
        # ═══ END-DEAD-CANDIDATE ══════════════════════════════════════════════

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
        """The C arguments a generic bind's compiler-filled parameter becomes at one
        call (native-array-primitive-design §16, §19.2), `f.type` concrete:
        `LAYOUT OF T` is the size and alignment of T's storage lowering; `ELEMENT OF T`
        is the address of a per-site constant `EvElem` (E12) whose thunks drop, clone
        and compare one slot of that lowering."""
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
        """A FOREIGN BIND call argument. An UNSAFE.HANDLE param (the opaque void
        handle, `_UnsafeHandle<void>`) takes a `static_cast<void*>(...)` to reach
        the C `void*` parameter; concrete typed handles (UNSAFE.MUTEX → a typed
        _UnsafeHandle) pass through. Mirrors emit/emitter.py:2514."""
        # A FOREIGN BIND CONSTANT passed directly as a foreign-call arg emits the
        # BARE C symbol (`CblasColMajor`, `O_RDONLY`), not the `_ev_fbc_<NAME>`
        # int capture. The header's symbol already carries its own C type, so an
        # enum-typed C parameter (`CBLAS_ORDER`, `CBLAS_TRANSPOSE`, …) receives it
        # correctly — C++ rejects the implicit int→enum the capture would force
        # (Enh #278). For an int-typed C param the bare macro is value-identical to
        # the capture. Only a *direct* constant ref qualifies (a computed
        # expression like `O_WRONLY BOR O_CREAT` is emitted normally).
        # Phase 4d.1: a FOREIGN BIND now declares its param types (`method_id`),
        # so a CONSTANT ref crossing between two scalar widths (e.g. an `int32`
        # constant into a differently-widthed C param) may arrive `IrCoerce`-
        # wrapped. Peel to find the CONSTANT underneath — the bare macro is
        # "value-identical" regardless of target width (see docstring), so no
        # cast belongs here even when a crossing was named.
        # The crossing is DECIDED in `evir/build_ir/normalize_foreign_ops.arg_op` and
        # read from `op` (`IrCall.foreign_ops[i]`, Phase 1 2026-11-02); this spells it.
        kind = op.kind if op is not None else ir.ForeignArg.DIRECT
        if kind is ir.ForeignArg.C_CONSTANT:
            # the BARE C symbol (Enh #278): its header carries its own C type
            return self._peel_coerce(a).name
        if kind is ir.ForeignArg.HANDLE:
            return f"static_cast<void*>({self.emit_expr(a)})"
        if kind is ir.ForeignArg.ENUM_VALUE:
            # an ENUM crosses as its int32 value; C++ emits it as an `enum class`
            return f"static_cast<int32_t>({self.emit_expr(a)})"
        if kind is ir.ForeignArg.LOAD_ELEMENT:
            # `LOAD T out` of a generic bind: the element local's address (§19.2)
            return f"static_cast<void*>(&({self.emit_expr(self._peel_coerce(a))}))"
        if kind is ir.ForeignArg.ELEMENT_REF and op is not None:
            # `REFERENCE T v` of a generic bind: the element value's address (§19.2)
            cv = "" if op.writes else "const "
            return f"static_cast<{cv}void*>(&({self.emit_expr(self._peel_coerce(a))}))"
        if kind is ir.ForeignArg.STRUCT_PTR and op is not None:
            # a STRUCT by REFERENCE / MUTABLE REFERENCE: its address (§19.6 item 3). A
            # STRUCT that crosses a FOREIGN BIND IS the C struct (its one definition is
            # the Envzn STRUCT, emitted as C into EV_cstructs.h; 6a′), so no cast: a C
            # parameter naming some other struct is a type error clang reports.
            return f"&({self.emit_expr(self._peel_coerce(a))})"
        if kind is ir.ForeignArg.CSTRING:
            # a scoped NUL-terminated `const char*` (Bug #262); the scratch buffer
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
                # A native array's block is its store's (§19.2), typed as its slots.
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
                # a fixed `T[M,N]` is C's own cells (§6).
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
        # DEAD-CANDIDATE 2026-11-02 — this body is superseded by `op.kind` above (the
        # same predicates, in the same order, moved to normalize_foreign_ops.arg_op);
        # experiments/native-array-primitive/phase1/emit_diff.sh shows the emitted
        # C++ byte-identical. Remove after a clean full run.
        # _peeled = self._peel_coerce(a)
        # if (isinstance(_peeled, ir.IrVarRef)
        #         and _peeled.binding is ir.Binding.CONSTANT and _peeled.owner is None):
        #     return _peeled.name
        # if param is not None:
        #     t = param.type
        #     if (t is not None and t.kind is TypeKind.PRIMITIVE
        #             and Adjective.UNSAFE in t.adjectives
        #             and t.decl is not None and t.decl.name == "HANDLE"):
        #         return f"static_cast<void*>({self.emit_expr(a)})"
        #     # String param → scoped NUL-terminated `const char*` via
        #     # _cstr_from_string (Bug #262: a C-string callee reads to the NUL,
        #     # so the un-terminated bytes from _utf8_from_string overread on
        #     # glibc). The scratch buffer outlives the full-expression.
        #     if (t is not None and not t.is_wrapper and t.decl is not None
        #             and t.decl.name == "String"):
        #         return (f"reinterpret_cast<const char*>("
        #                 f"ENVZN::_cstr_from_string({self.emit_expr(a)}).data())")
        #     # value-array OR #31 ND-array of a blittable scalar primitive at a
        #     # FOREIGN slot → raw pointer via `.data()` (`.mutable_data()` under
        #     # LOAD). Both _ValueArray<T> and the blittable _NdArray (either MODE)
        #     # expose the same data()/mutable_data() accessors. The OBJECT backing
        #     # deliberately has NONE — a _ev_unique<T>* is meaningless across a C ABI —
        #     # and cannot reach here anyway: _FFI_BUFFER_ELEMS is primitive-only. An ND
        #     # array's column-major buffer feeds LAPACK/BLAS with no transpose
        #     # (Enh #277). A REFERENCE-shaped arg (stored `*`) uses `->`; locals/
        #     # params/owned fields use `.`. emit/emitter.py:2492 (foreign-arg-value-array).
        #     if (t is not None and t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY,
        #                                      TypeKind.SSO_ARRAY, TypeKind.NDARRAY,
        #                                      TypeKind.FIXED_NDARRAY)
        #             and self._type_name(t) in _FFI_BUFFER_ELEMS):
        #         accessor = "mutable_data" if getattr(param, "is_load", False) else "data"
        #         # `_ref_shaped` is a TYPE test, and `REFERENCE T[]` lowers two
        #         # different ways: a FIELD or `=@` local is stored as `T*` (needs
        #         # `->`), while a PARAM is passed as `const T&` (needs `.`). The
        #         # type is REFERENCE in both cases, so the type alone cannot
        #         # choose the operator — `_cur_ref_var_names` is the register that
        #         # can, and `type_lowering.lower_param` puts array referents in it
        #         # for exactly this reason ("is_ref_var (members via `.`) for
        #         # class/array/value referents"). Without this a
        #         # `METHOD find(REFERENCE char32[] needle)` emitted `needle->data()`
        #         # against a reference and clang rejected it. (2026-08-25.)
        #         arg_cpp, op = self._foreign_array_operand(a)
        #         ptr = f"({arg_cpp}){op}{accessor}()"
        #         # `binary[]` hands the C boundary a `binary*`, and the C
        #         # prototype says `uint8_t*` — C has no octet type and never will.
        #         # The two are layout-identical by construction (EV_binary.hpp
        #         # static_asserts size, alignment, trivial copyability and unique
        #         # object representation), so this reinterprets a pointer whose
        #         # pointee is bit-for-bit the same; it moves no bytes and cannot
        #         # lose one. This is the ONE place the octet's C++ identity is
        #         # deliberately set aside, and it is set aside at the boundary
        #         # where C is the other party.
        #         #
        #         # gh #412 makes that the rule for EVERY element, not an exception:
        #         # a native array crosses as a pointer to its element's C type,
        #         # spelled explicitly, whatever the element. `char8[]` is the case
        #         # that forced it — `char8_t` is a distinct C++20 type that converts
        #         # to no `char*`, so `puts(char8[])` died in clang — but writing the
        #         # pointee out for all of them means no argument rides an implicit
        #         # conversion that happens to exist for one C prototype and not the
        #         # next. Constness follows the parameter MODE, never the C
        #         # prototype: plain = read → `const T*`, `LOAD` = written → `T*`.
        #         _c_pointee = tl.ffi_c_pointee(self._type_name(t))
        #         if _c_pointee is not None:
        #             _cv = "" if accessor == "mutable_data" else "const "
        #             return f"reinterpret_cast<{_cv}{_c_pointee}*>({ptr})"
        #         return ptr
        # return self._emit_call_arg(a)

    def _constant_table_view(self, a) -> "str | None":
        """A CONSTANT table borrowed whole (`sumWords(TABLE)`) behind the switch gate:
        C's array of its cells has no store, so the borrow is a VIEW over them — an
        `EvArr` descriptor naming the cells, read through the `NativeArray[T]`
        instance's borrow (native-array-primitive-design §19.2, E8). A REFERENCE
        runs no CLEANUP and E2172 refuses every growth method, so a view never
        frees or grows the cells. The table has static storage, so one descriptor
        per call site, built once, names it for the program's life."""
        if not isinstance(a, ir.IrAddressOf):
            return None
        inner = a.inner
        it = getattr(inner, "type", None)
        # DEAD-CANDIDATE 2026-11-05 — the view switch: a fixed `T[N]` into a `T[]` slot is
        # an IrArrayView, decided in build_ir. Only a CONSTANT table still takes this
        # path. Remove after a clean full run:
        # if it is not None and it.kind is TypeKind.FIXED_ARRAY:
        #     # A fixed `T[N]` takes the view only where the slot is a `T[]`; a
        #     # `REFERENCE T[N]` slot takes the array's own address (normalize_shapes
        #     # types the bridge as the SLOT when they differ).
        #     at = getattr(a, "type", None)
        #     if at is not None and at.kind is TypeKind.REFERENCE and at.args:
        #         at = at.args[0]
        #     if at is None or at.kind not in (TypeKind.ARRAY, TypeKind.SSO_ARRAY):
        #         return None
        #     elem = it.inner
        # elif is_constant_table(...):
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
        """A native-array FOREIGN argument's C++ text, and the member operator
        (`.` or `->`) that reaches its accessors. Shared by the argument
        lowering above and by the gh #412 bounds checks in `_emit_call_raw`,
        which bind the operand to a local and must reach it the same way."""
        _nm = nm.cxx_spelling(a) if getattr(a, "name", None) else None
        if _nm and _nm in self._cur_ref_var_names:
            op = "."
        else:
            op = "->" if self._ref_shaped(getattr(a, "type", None)) else "."
        # A REFERENCE-returning method-call arg (`buf->data()`) lowers to a
        # `_ValueArray<T>*` pointer — but if the call gets INLINED the splice
        # collapses the REFERENCE return to a value (lvalue field), losing the
        # pointer the `->` accessor needs. Re-emit with inlining suppressed so
        # it stays a real pointer, consistent with `op`. emit/emitter.py:2498.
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
        m = self._callee_method(e)
        if m is None:
            return None
        return self._subst_octet_params(m.params, getattr(getattr(e, "recv", None), "type", None))

    def _callee_method(self, e):
        """The resolved callee's IrParam tuple for an IrCall, or None when it
        can't be resolved (free function, unknown owner, no arity match). Lets the
        call-arg emitter read the target param's owning flag — mirrors bin's
        _lookup_method_params_full (emit/emitter.py). Same-arity overloads share a
        bucket and are disambiguated by arg-type-name (mirrors
        analyzer_support.resolve_overload, Bug #57/#177) — first full match wins,
        else the first candidate (bin's historical default). Without this, picking
        the wrong overload yields the wrong param type/owning flag → over-moves."""
        cls = self._call_owner_class(e)
        if cls is None:
            return None
        cands = self._method_params.get((cls, e.callee.name))
        # INHERITED method: walk the EXTENDS chain when the method isn't declared on
        # the receiver's own class (a `Dog` calling `Animal::setSpecies`). The param
        # shapes must resolve so a handle-ABI arg still routes through the borrow
        # adapter (`.get()`) — the flip made an unresolved borrow param a hard error.
        # Walked by symbol (qualified lookups, 2026-11-11): the owner's class node,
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
        # INTERFACE PARENTS, breadth-first (2026-09-16). The class walk above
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
        """True when the resolved callee's DECLARED return type is a type-
        parameter (a generic `RETURNS T`) — such a call returns its value BY
        VALUE at instantiation (no class-shaped `T*`/`.release()`), so the call
        site must NOT re-wrap a by-value-class result into an owning handle
        (Bug D). False when the owner/overload can't be resolved (conservative —
        keep the wrap)."""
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
        """The best same-arity overload candidate (the IrMethod; arg-type
        disambiguated — first full match else first), or None when no arity
        matches. Shared by _callee_params and the declared-return probe so both
        read the SAME resolved method."""

        # A VARIADIC method (`formatPrintline(String tmpl, opaque... args)`) matches
        # when the actual-arg count reaches its fixed params — the trailing variadic
        # absorbs the rest. Without this a variadic call resolved to NO overload, so
        # its FIXED params went unshaped and a handle-ABI fixed arg (the format
        # template) missed its borrow `.get()` (surfaced by the flip).
        def _arity_ok(m):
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
        # Bug #85 (METHOD half). Same delegation defect the CREATE path had: an int
        # literal matched neither `boolean` nor `number` exactly, so this fell through to
        # the first candidate — and even when it resolved correctly, the arg was emitted
        # BARE, leaving C++ free to re-resolve and prefer int->bool. Drop the non-viable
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
        """True when C++ could re-resolve a METHOD call to a different overload than Envzn
        did — same numeric-vs-boolean conflict as `_init_needs_pin` (Bug #85)."""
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
        """A bare type-name key for init-overload resolution (`int64`, `String`,
        `Foo[]`), or None when the type is unknown (a `?` the analyzer left).
        Both primitives and classes carry `decl.name` (a primitive's decl is
        `TypeId(<keyword>)`)."""
        if t is None:
            return None
        # PEEL A `REFERENCE` TO ITS REFERENT (2026-09-16). A REFERENCE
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
        # AN ARRAY KEEPS ITS ELEMENT IN `args`, NOT `decl` (2026-09-16). So `decl`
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
        # `+128` is a STARTING SIZE, not a different type (Brian, 2026-09-16) —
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
        """An init param matches an arg when their type-name keys are equal, or
        either is unknown (wildcard — mirrors resolve_overload's `?`/None match)."""
        pk = self._ovl_key(getattr(param, "type", None))
        return pk is None or arg_key is None or pk == arg_key

    # Bug #85. Envzn has NO implicit numeric->boolean conversion, but C++ does: for a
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
        if not name:
            return None
        from compiler.common import primitives as _p

        for pr in _p.all_active():
            if pr.name == name:
                return pr.kind
        return None

    def _subst_octet_params(self, params, owner_t):
        """Substitute the owner's OCTET type-argument into `T`-typed params.

        A generic's params are declared over `T`, so `Array[binary]->append(v)`
        and `CREATE Box[binary](v)` both hand the emitter `append(T)` — the octet
        is invisible and an integer argument emits bare, which clang rejects.
        Substituting HERE, in the two functions that hand out param lists, means
        every consumer sees the concrete type: method calls, CREATE, and anything
        added later. Doing it per-consumer is how one decision becomes several.

        Single-argument generics only — `args[0]` is the binding — which is what
        the octet containers are, and keeps this from guessing at generics it
        cannot resolve. `.args`, never `.inner`: `inner` asserts a wrapper kind
        and a parametric CLASS is not one.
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
        """Is this init param a LEGAL target for an argument of type `arg_key`?

        Permissive by default (unknown types stay wildcards, so nothing that resolved
        before stops resolving). The one rule enforced: a NUMERIC argument can never bind
        a `boolean` parameter — Envzn has no numeric->boolean coercion, so such an init is
        not a candidate at all.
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
        """Pin a CREATE argument to its RESOLVED param type, so C++ overload resolution
        cannot pick a different constructor than Envzn did (Bug #85).

        Only reached for the numeric-vs-boolean conflict (see `_init_needs_pin`), so this
        cannot churn emit for code that was never ambiguous.
        """
        pt = getattr(param, "type", None) if param is not None else None
        if pt is None:
            return arg_src
        pkind = self._prim_kind(self._ovl_key(pt))
        if pkind is None:
            return arg_src
        pcxx = self._ty(pt)
        if pkind in ("number", "decimal", "complex"):
            # Phase 4d.1: `arg` may be `IrCoerce`-wrapped — the widen-kind pick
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
        """`.` vs `->`, derived from the receiver's ResolvedType (DESIGN §5):
        `this` and owning-handle / reference-to-class receivers use `->`;
        value-class / struct values use `.`. Mirrors _recv_form's separator
        decision — must agree with it (the index/field paths and the call path
        share the same shape rules)."""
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
        # gh #322 — must agree with _recv_form: an adopted VALUE CLASS call result
        # is an owning handle.
        if (
            isinstance(recv, ir.IrCall)
            and t.kind is TypeKind.VALUE_CLASS
            and self._call_result_is_adopted(recv)
        ):
            return "->"
        return "."

    def _type_name(self, t):
        """Nominal type-name for overload matching — the wrapper-peeled head decl
        name (mirrors bin's TypeRef.name, which resolve_overload compares while
        ignoring array/ref-ness). None for a structural/unnamed head → wildcard."""
        if t is None:
            return None
        h = t.head
        return h.decl.name if h.decl is not None else None
