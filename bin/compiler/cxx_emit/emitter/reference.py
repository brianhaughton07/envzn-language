# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/reference.py — ReferenceMixin — move / clone / upcast / reference-source machinery.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.cxx_emit import names as nm
from compiler.common.resolved_type import TypeKind, is_move_only_value
from compiler.evir import nodes as ir
from compiler.cxx_emit import type_lowering as tl


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class ReferenceMixin(_MixinBase):
    def _move_param_names(self, params) -> frozenset:
        """Param names that are OWNING move-only sources — i.e. a owning param.
        A borrowed param is NOT one: the caller keeps its value, so a consume site
        clones instead of moving.

        A bare type-param `T value` USED to be listed here, on the reasoning that
        it was "passed by value, owning at instantiation". That stopped being true
        at gh #151, when a bare type-param param became a BORROW
        (`_ev_borrow_t<K>` — `const C*` for a heap class). Keeping it meant every
        consume site std::move'd a borrow: `.key := k` emitted
        `this->key = std::move(k)`, assigning a `const String*` into an
        `_ev_unique<String>` field, which clang rejects
        (benchmarks/s04_dict/envzn_genslot). It looked fine for `V = int64` only
        because a BLITTABLE type borrows BY VALUE, so the move degraded to a copy
        — which is why the defect hid: it fires only for a non-blittable
        instantiation of a generic.

        `owns` is the sole criterion."""
        return frozenset(p.name for p in params if getattr(p, "owns", False))

    def _is_move_lvalue(self, e) -> bool:
        """A move-only OWNING lvalue consumed in a transfer position (`:=` RHS,
        ctor/call arg, field-assign RHS) → wrap in std::move. The analyzer already
        rejects use-after-move, so moving at every consume site is sound and
        matches the first-gen. Owning sources: an owning LOCAL, a pipe-slot read,
        or a owning param (a borrowed const-ref param is NOT — it clones instead).
        A type-param (T) is move-only at instantiation (may bind a class handle)."""
        t = getattr(e, "type", None)
        if t is None:
            return False
        # Bug #307: a owning param whose type is an ARRAY (a value container of owning
        # element handles) is a move-only source too — its buffer transfers, the
        # element handles std::move'd (O(1)), never cloned. The general CLASS/… gate
        # below excludes arrays (is_wrapper), so recognise the owning array param here.
        if (
            isinstance(e, ir.IrVarRef)
            and e.binding is ir.Binding.PARAM
            and nm.cxx_spelling(e) in self._cur_move_params
            and t.kind
            in (
                TypeKind.ARRAY,
                TypeKind.FIXED_ARRAY,
                TypeKind.SSO_ARRAY,
                TypeKind.NDARRAY,
                TypeKind.FIXED_NDARRAY,
            )
        ):
            return True
        # An `opaque` (I.D.v (c)) is move-only too: its box has no copy.
        if t.is_wrapper or (
            t.kind
            not in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.VALUE_CLASS,
                TypeKind.TYPE_PARAM,
                TypeKind.GROUP,
            )
            and not is_move_only_value(t)
        ):
            # A GROUP lowers to `std::variant<owned members…>` — move-only when any
            # member is an owning handle, so it moves at every consume site too.
            return False
        if isinstance(e, ir.IrPipeRead):
            # Only $= (SLOT) is a movable lvalue (_EvGet<i> ref); $! is a
            # _string_from_utf8(...) prvalue, $# a .code prvalue — never moved.
            return e.slot_kind is ir.PipeSlotKind.SLOT
        if isinstance(e, ir.IrVarRef):
            if e.binding is ir.Binding.LOCAL:
                return True
            if e.binding is ir.Binding.PARAM and nm.cxx_spelling(e) in self._cur_move_params:
                return True
        return False

    def _is_owning_field_read(self, e) -> bool:
        """A `:=` RHS reading an OWNING class field (`.head.next`, a chained
        FieldAccess over an `_ev_unique<T>`-stored field) transfers ownership →
        std::move out. The unique handle's copy-ctor is deleted, so a plain copy
        fails clang (WorkerPoolCore `WorkerJobNode dropped := .head.next`). A
        REFERENCE field reads as a raw pointer (REFERENCE kind), never an owning
        handle — excluded by the non-wrapper CLASS/INTERFACE gate. Port of bin's
        vardecl-from-field-move (emit/emitter.py:5199)."""
        if not isinstance(e, ir.IrFieldRead):
            return False
        t = getattr(e, "type", None)
        # TYPE_PARAM too: a `T value` field is move-only at a class instantiation
        # (`_ev_unique<C>`); `std::move` is a no-op cast for a primitive T
        # (LinkedList `value := popped.value`).
        return (
            t is not None
            and not t.is_wrapper
            and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.TYPE_PARAM, TypeKind.GROUP)
        )

    def _coerce_class_upcast(self, lhs_type, init, rhs: str) -> str:
        """When a class-handle init binds to a LHS of a DIFFERENT class/interface
        type (the covariant case `ReferenceIterator it := list->iterator()` where
        iterator() returns the concrete `LinkedListIterator`), re-wrap the owning
        handle into the LHS type via `.release()` — `unique_ptr` isn't covariant,
        so the raw-pointer upcast does the conversion. emit/emitter.py VarDecl
        class-coercion. No-op when LHS == init type or either isn't class-shaped."""
        lt = lhs_type
        # A CREATE binds via its `make_ev_unique<Derived>(...)` rvalue. Release-
        # rewrap to the LHS interface ONLY when the created class DIRECTLY
        # implements it (bin's _is_recv_self_returning / vardecl-interface-upcast-
        # create gate). Otherwise — a plain class upcast (`Base b := CREATE
        # Derived(…)`) or an interface satisfied only transitively (`Shuffler ←
        # SeededRandom IMPLEMENTS Random`) — the implicit `unique_ptr<Derived> →
        # unique_ptr<Base>` conversion does it, no rewrap.
        if isinstance(init, ir.IrCreate):
            if (
                lt is not None
                and not lt.is_wrapper
                and lt.kind is TypeKind.INTERFACE
                and lt.decl is not None
            ):
                ci = self.u.classes.get(init.cls)
                if ci is not None and any(
                    i.name.split("<", 1)[0] == lt.decl.name for i in ci.implements
                ):
                    return f"_ev_unique<{tl.lower_class_name(lt, self.u)}>({rhs}.release())"
            return rhs
        it = getattr(init, "type", None)
        if (
            lt is not None
            and not lt.is_wrapper
            and lt.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            and it is not None
            and not it.is_wrapper
            and it.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            and lt.decl is not None
            and it.decl is not None
            and lt.decl.name != it.decl.name
        ):
            return f"_ev_unique<{tl.lower_class_name(lt, self.u)}>({rhs}.release())"
        return rhs

    def _ref_shaped(self, t) -> bool:
        return t is not None and t.kind is TypeKind.REFERENCE

    def _returns_ref_value(self, e) -> bool:
        """A value-context expr that yields a raw `const T*`/`T*` and so must be
        deref'd: a REFERENCE-typed `=@` LOCAL (raw pointer), or an IrCall whose
        callee RETURNS REFERENCE. A REFERENCE PARAM is a value reference (`const
        X&`, evir's uniform REFERENCE-param lowering), NOT a raw pointer — it is
        used directly, never `*key`. (Mirrors the LOCAL-only deref gate in
        _emit_call_arg / _emit_value_operand.)"""
        if self._ref_shaped(getattr(e, "type", None)):
            if isinstance(e, ir.IrVarRef) and e.binding is ir.Binding.PARAM:
                return False
            return True
        return isinstance(e, ir.IrCall) and e.returns_reference

    def _is_string_constref_clone(self, s) -> bool:
        """`.field = stringParam` from a BORROWED (const-ref, non-move) String
        param deep-copies: a const-ref can't be moved and the field's
        _ev_unique<String> has no copy-assign. STRING-SPECIFIC (the four-form
        String-uniformity rule, emit/emitter.py:5789) — NOT all classes (a regular
        class param assigns directly: `.it = i`)."""
        v = s.value
        if not (
            s.self_root
            and s.op == "="
            and isinstance(v, ir.IrVarRef)
            and v.binding is ir.Binding.PARAM
            and v.name not in self._cur_move_params
        ):
            return False
        t = v.type
        return t is not None and not t.is_wrapper and t.decl is not None and t.decl.name == "String"
