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
        """Does:    collects the names of the params that are OWNING move-only sources: the
                 params whose `owns` flag is set.
        When:    _init_context (decl_init.py) and emit_method (decl_method.py), to set
                 self._cur_move_params before a body is emitted.
        Expects: params: the IrParams of an INIT or a method; may be empty.
        Returns: a frozenset of the owning params' names; empty when none owns.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A borrowed param is NOT one: the caller keeps its value, so a consume site
        clones instead of moving.

        A bare type-param `T value` is not listed here either: it is a BORROW
        (`_ev_borrow_t<K>` — `const C*` for a heap class). Listing it would make every
        consume site std::move a borrow: `.key := k` would emit
        `this->key = std::move(k)`, assigning a `const String*` into an
        `_ev_unique<String>` field, which clang rejects. A BLITTABLE type borrows BY
        VALUE, so there the move degrades to a copy and hides the defect; it shows
        only for a non-blittable instantiation of a generic.

        `owns` is the sole criterion.
        """
        return frozenset(p.name for p in params if getattr(p, "owns", False))

    def _is_move_lvalue(self, e) -> bool:
        """Does:    tests whether an expression is a move-only OWNING lvalue, which a
                 transfer position (a `:=` right-hand side, a constructor or call argument,
                 a field-assign right-hand side) wraps in std::move.
        When:    _s_IrLet and _s_IrAssign (stmt_assign.py), choosing whether to move the
                 value.
        Expects: e: an IR expression; its type may be None. self._cur_move_params holds
                 the current body's owning param names.
        Returns: True for an owning array param (its buffer transfers and its
                 element handles move, never clone); for a value of class, interface,
                 value-class, type-param or GROUP type, or a move-only value such as an
                 `opaque` (I.D.v (c)), that is a LOCAL, an owning param, or a `$=` pipe
                 slot read. False otherwise: no type, any other wrapper or kind, a
                 borrowed param, a `$!` or `$#` pipe read (each a prvalue), and any other
                 node.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The analyzer already rejects use-after-move, so moving at every consume site
        is sound. A borrowed const-ref param clones
        instead. A type-param (T) is move-only at instantiation (may bind a class
        handle). normalize_arg_ops.py keeps the IR-side mirror of this test.
        """
        t = getattr(e, "type", None)
        if t is None:
            return False
        # A owning param whose type is an ARRAY (a value container of owning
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
        """Does:    tests whether a `:=` right-hand side reads an OWNING class field (`.head.next`,
                 a chained field read over an `_ev_unique<T>`-stored field), which
                 transfers ownership and so is moved out with std::move.
        When:    _s_IrLet and _s_IrAssign (stmt_assign.py), choosing whether to move the
                 value.
        Expects: e: an IR expression.
        Returns: True for an IrFieldRead whose type is a non-wrapper class, interface,
                 type parameter or GROUP; False for any other node or type, and when the
                 type is None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The unique handle's copy-ctor is deleted, so a plain copy fails clang
        (WorkerPoolCore `WorkerJobNode dropped := .head.next`). A REFERENCE field
        reads as a raw pointer (REFERENCE kind), never an owning handle — excluded by
        the non-wrapper kind gate.
        """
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
        """Does:    re-wraps a class-handle initializer into the declared type when that is
                 a DIFFERENT class or interface (the covariant case
                 `ReferenceIterator it := list->iterator()`, where iterator() returns the
                 concrete `LinkedListIterator`), through `_ev_unique<LHS>(rhs.release())`:
                 `unique_ptr` is not covariant, so the raw-pointer upcast converts it.
        When:    _s_IrLet (stmt_assign.py), on the emitted initializer of a declaration.
        Expects: lhs_type: the declared ResolvedType, or None. init: the initializer's IR
                 expression. rhs: the initializer's emitted C++ text.
        Returns: the re-wrapped text, or `rhs` unchanged. A CREATE is re-wrapped only
                 when the declared type is an interface the created class DIRECTLY
                 implements; a plain class upcast or an interface met only transitively
                 (`Shuffler` ← SeededRandom IMPLEMENTS Random) converts implicitly. Any
                 other initializer is re-wrapped when both types are non-wrapper classes
                 or interfaces with different declaration names.
        Mutates: nothing.
        Fails:   never; `rhs` comes back unchanged when either type is missing or not
                 class-shaped, or the names match.
        Errors:  never.
        """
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
        """Does:    tests whether a type is a REFERENCE.
        When:    _returns_ref_value, _e_IrIsValid, and the argument emitters in call_args.py
                 (_emit_call_arg, _shape_assert_borrow_arg, _emit_create_arg,
                 _foreign_array_operand).
        Expects: t: a ResolvedType, or None.
        Returns: True when `t` is a REFERENCE; False otherwise, and for None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return t is not None and t.kind is TypeKind.REFERENCE

    def _returns_ref_value(self, e) -> bool:
        """Does:    tests whether a value-context expression yields a raw `const T*`/`T*`
                 that must be dereferenced: a REFERENCE-typed `=@` LOCAL (a raw pointer),
                 or an IrCall whose callee RETURNS REFERENCE.
        When:    _s_IrLet and _s_IrAssign (stmt_assign.py), and _emit_create_arg
                 (call_args.py).
        Expects: e: an IR expression.
        Returns: True for a REFERENCE-typed expression other than a param, and for an
                 IrCall with `returns_reference`; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A REFERENCE PARAM is a value reference (`const X&`, evir's uniform
        REFERENCE-param lowering), NOT a raw pointer — it is used directly, never
        `*key`. (Mirrors the LOCAL-only deref gate in _emit_call_arg /
        _emit_value_operand.)
        """
        if self._ref_shaped(getattr(e, "type", None)):
            if isinstance(e, ir.IrVarRef) and e.binding is ir.Binding.PARAM:
                return False
            return True
        return isinstance(e, ir.IrCall) and e.returns_reference

    def _is_string_constref_clone(self, s) -> bool:
        """Does:    tests whether a self-field assignment `.field = stringParam` reads a
                 BORROWED (const-ref, non-owning) String param, which must deep-copy: a
                 const-ref cannot be moved and the field's `_ev_unique<String>` has no
                 copy-assign.
        When:    _s_IrAssign (stmt_assign.py).
        Expects: s: the IrAssign.
        Returns: True when the target is rooted at self, the operator is `=`, the value
                 is a param not in self._cur_move_params, and its type is the non-wrapper
                 `String`; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        STRING-SPECIFIC (the four-form String-uniformity rule) — NOT all classes (a
        regular class param assigns directly: `.it = i`).
        """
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
