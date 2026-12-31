# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/stmt_assign.py — StmtAssignMixin — LET / assignment / indexed / multi-assign emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses
import re as _re
from typing import TYPE_CHECKING

from compiler.cxx_emit import names as nm
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind, is_move_only_value
from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.cxx_emit import type_lowering as tl


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class StmtAssignMixin(_MixinBase):
    # ═════════════════════════════════════════════════════════════════════════
    # Statement emitters — each takes (self, s, indent), returns the indented
    # statement text (the `#line` directive is prepended by emit_stmt).
    # ═════════════════════════════════════════════════════════════════════════
    def _s_IrLet(self, s, indent):
        """Does:    emits a local declaration (`T x = v`, `T x := v`, `REFERENCE T x =@ v`, a
                 method-body CONSTANT) as one C++ declaration, choosing the initializer's
                 ownership spelling: a move, a clone, a dereference, or a plain copy.
        When:    the statement dispatch, through node_lowering's IrLet entry; and itself once,
                 to emit a checked recovery's declaration after its check.
        Expects: s: an IrLet with its type resolved. indent: the statement's column.
        Returns: the declaration's C++ text; for a checked recovery, the _lens_check line, a
                 newline, then the declaration. In order of precedence: a move out of a
                 narrowed `WHEN` subject (_narrowed_move); a recovery downcast (`recover`), a
                 lens cast for `=@`, else a released-handle cast; a `=@` raw-pointer bind,
                 wrapped in `_ev_as_lens` when it widens; a CONSTANT as a block-scope `static`;
                 a bare declaration with no initializer; a fixed N-D allocation,
                 value-initialized; an argful CREATE of a value array, through its own
                 constructor; a parametric clone adopted by `_ev_adopt_clone`; an
                 interface-typed call result, re-adopted; then the general case: a clone of an
                 array cell or of an owning SELF field, a `std::move` of a move-only lvalue or
                 of an array `:=` stamped as a move, a dereference of a REFERENCE-returning
                 call, and the octet and HANDLE fallbacks.
        Mutates: adds a `=@` local whose referent is a primitive or value class to
                 `_cur_ref_locals` (a later write to it dereferences), and a CONSTANT array's
                 name to `_cur_const_tables`.
        Fails:   never.
        Errors:  none of its own; an error emitting the initializer propagates.

        A FINAL-inline body renames a declared local with the splice prefix (`_inl_N_<local>`);
        otherwise the declared name is the local's own spelling (an L-8 flipped handle
        declares `x__h`).
        """
        pad = " " * indent
        # The declared C++ name. A FINAL-inline body renames a declared local with
        # the splice prefix (`_inl_N_<local>`); otherwise it is the local's own
        # spelling (an L-8 flipped handle declares `x__h`).
        decl = self._inline_renames.get(s.name) or nm.cxx_spelling(s)
        # A move out of a narrowed runtime-`WHEN` subject into an owning local —
        # `Named n := c` inside `WHEN c IMPLEMENTS Named` (see `_narrowed_move`).
        if s.init is not None and s.kind is not ir.AssignKind.REFBIND:
            _narrow = self._narrowed_move(s.init, s.type)
            if _narrow is not None:
                return f"{pad}{self._ty(s.type)} {decl} = {_narrow};"
        # Concrete-type RECOVERY downcast. The
        # analyzer proved `Concrete z := <interface/super handle>` legal; realize
        # it as a `static_cast` on the released owning handle (no RTTI — the type
        # is statically proven). `unique` only; the raw class is the handle's
        # inner. Non-recovery bindings never set `recover` → golden byte-identical.
        if getattr(s, "recover", False):
            lhs_t = self._ty(s.type)
            check = self._lens_check(s, pad)
            if check:
                return check + "\n" + self._s_IrLet(dataclasses.replace(s, checked=False), indent)
            if s.kind is ir.AssignKind.REFBIND:
                # REFERENCE recovery (`REFERENCE C r =@ a`) — a
                # provenance-proven downcast on a BORROWED pointer, no ownership
                # transfer. `_ty` gives the referent pointer type (`const C*` /
                # `C*`); static_cast the source pointer (base*) to it. Explicit
                # type always (never `auto*` — a static_cast target must be
                # named). Safe: verify/recovery_flow proved the concrete type, so
                # this replaces the clang-rejected raw `= base.get()` bind.
                src = self.emit_expr(s.init)
                return f"{pad}{lhs_t} {decl} = ENVZN::_ev_lens_cast<{lhs_t}>({src});"
            m = _re.match(r"_ev_unique<(.+)>\s*$", lhs_t)
            if m is not None:
                raw = m.group(1)
                inner = self.emit_expr(s.init)
                # Inside a runtime `WHEN x IS C` arm the subject reads as the
                # narrowed RAW pointer (`_ev_narrow_x`), which owns nothing; the
                # ownership being moved is the original handle's, so release that.
                if isinstance(s.init, ir.IrVarRef) and inner == f"_ev_narrow_{s.init.name}":
                    inner = s.init.name
                return (
                    f"{pad}{lhs_t} {decl} = "
                    f"{lhs_t}(static_cast<{raw}*>(static_cast<void*>({inner}.release())));"
                )
        if s.kind is ir.AssignKind.REFBIND:
            # `REFERENCE T x =@ source` — raw-pointer LHS (const T* / T*), source
            # lowered to a pointer. Record the name: a later
            # value-write to a primitive/value reference local must deref `(*x)`.
            if s.type is not None and s.type.kind is TypeKind.REFERENCE:
                inner = s.type.inner
                if inner is not None and inner.kind in (TypeKind.PRIMITIVE, TypeKind.VALUE_CLASS):
                    self._cur_ref_locals.add(decl)
            # In a mirror form's body, deduce the pointer const-ness from the
            # source (`auto*`) so the SAME body text serves both the const form
            # (source is `const T*`) and the mut form (`T*`). Outside a mirror
            # body, keep the explicit `const T*` / `T*` from the declared kind.
            _decl_ty = "auto*" if getattr(self, "_cur_in_mirror_body", False) else self._ty(s.type)
            _rhs = self.emit_expr(s.init)
            if _decl_ty != "auto*" and self._lens_widens(s.type, getattr(s.init, "type", None)):
                _rhs = f"ENVZN::_ev_as_lens({_rhs})"
            return f"{pad}{_decl_ty} {decl} = {_rhs};"
        if s.is_constant:
            # Method-body `CONSTANT <type> <name> = <literal>` — same
            # three shapes as _emit_constant_field, but with the body indent and
            # block-scope `static` (no `inline` — illegal at block scope).
            t = s.type
            name = decl
            if t is not None and t.kind in (
                TypeKind.ARRAY,
                TypeKind.FIXED_ARRAY,
                TypeKind.SSO_ARRAY,
            ):
                elem = t.inner
                elem_cpp = self._ty(elem)
                n = len(s.init.elements)
                elems = ", ".join(self._emit_constant_value(e, elem) for e in s.init.elements)
                self._cur_const_tables.add(name)
                return f"{pad}static constexpr {elem_cpp} {name}[{n}] = {{ {elems} }};"
            if (
                t is not None
                and not t.is_wrapper
                and t.decl is not None
                and t.decl.name == "String"
            ):
                rhs = self._emit_constant_value(s.init, t)
                from .expr_literal import native_array_literal
                from compiler.cxx_emit.names import instance_identifier

                cells = [x.strip() for x in rhs.split(",") if x.strip()]
                lit = native_array_literal(
                    "ENVZN::" + instance_identifier("ENVZN:NativeArray[char32]"),
                    "char32_t",
                    cells,
                    table="{" + rhs + "}",
                )
                # Held in `_ev_forever` (EV_forever.hpp): never destroyed, so no destructor
                # is registered at exit, where a thread still running could read it (gh #752).
                # The body reads `name` through the reference, as it read the object.
                # DEAD-CANDIDATE 2026-12-30 a plain static registers its destructor at exit:
                #     return f"{pad}static const String {name}{{{lit}, {len(cells)}}};"
                return (
                    f"{pad}static const ENVZN::_ev_forever<String> {name}_storage{{{lit}, {len(cells)}}}; "
                    f"const String& {name} = {name}_storage.v;"
                )
            rhs = self._emit_constant_value(s.init, t)
            return f"{pad}static constexpr {self._ty(t)} {name} = {rhs};"
        # truly-bare decl (no initializer, VALUE kind) → default-constructed, no
        # `= {}`: an array relies on the EvArray default ctor,
        # a class/interface handle default-constructs `_ev_unique<T>` to nullptr,
        # a value-class stack-default-constructs. A bare decl lowers VALUE+IrEmpty;
        # an explicit `:= EMPTY`/`:= []` is DEEP (keeps `= {}`), so gate on VALUE.
        if (
            s.kind is ir.AssignKind.VALUE
            and isinstance(s.init, ir.IrEmpty)
            and s.type is not None
            and s.type.kind
            in (
                TypeKind.ARRAY,
                TypeKind.FIXED_ARRAY,
                TypeKind.SSO_ARRAY,
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.VALUE_CLASS,
            )
        ):
            local = decl
            # `T[N+]` — growable with a STARTING SIZE of N. Same storage as a
            # plain `T[]` (String's); N arrives through the capacity ctor, which
            # carries `reserveExact` semantics. Mirrors `_field_line`.
            if s.type.kind is TypeKind.SSO_ARRAY and s.type.dims:
                # Parens, not braces: a braced-init-list prefers the
                # `initializer_list<T>` ctor (see `_field_line`).
                return f"{pad}{self._ty(s.type)} {local}({tl._dim_cpp(s.type.dims[0], self.u)});"
            if s.type.kind is TypeKind.FIXED_ARRAY:
                # `T[N]` is C's array of its cells, which has no
                # constructor: `{}` zeroes every cell, as the old template's did.
                return f"{pad}{self._ty(s.type)} {local}{{}};"
            return f"{pad}{self._ty(s.type)} {local};"
        # A fixed `T[M,N]` is C's array of its cells. Its implicit allocation
        # declares them value-initialized, `Tc name[n]{}`: every cell is zero at the
        # allocation (EMPTY), as a fixed `T[N]`'s are above.
        if (
            isinstance(s.init, ir.IrNdAlloc)
            and s.type is not None
            and s.type.kind is TypeKind.FIXED_NDARRAY
        ):
            return f"{pad}{self._ty(s.type)} {decl}{{}};"
        # storage-shorthand capacity init: `char32[] b := CREATE(16)` → the value-
        # array's own ctor with the capacity hint (`EvArray<char32_t>(16)`), NOT the
        # element type's.
        # Gated on a value-array (ARRAY/SSO) LHS + an argful CREATE; a zero-arg
        # CREATE() / `[]` took the bare-decl path above.
        if (
            isinstance(s.init, ir.IrCreate)
            and s.init.args
            and s.type is not None
            and s.type.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY)
        ):
            lhs_t = self._ty(s.type)
            # A REFERENCE source DEREFS — the same rule `_e_IrCreate` applies to
            # the expression form, and this declaration form needs it for the
            # same reason: since `REFERENCE T[]` joined the pointer ABI,
            # `int32[] copy := CREATE(origin)` handed a `const EvArray<int32_t>*`
            # to a functional-style cast expecting the container.
            #
            # Keyed on the ARG's REFERENCE type, so a parameter, a `=@` local and
            # a reference-returning call all answer alike.
            return f"{pad}{lhs_t} {decl} = {lhs_t}({self._array_alloc_args(s.init.args)});"
        # `:=` parametric clone: `T copied := this->inner->clone()` on a type-param
        # receiver narrowed by `WHEN T IMPLEMENTS Cloneable` — adopt the raw `T*`
        # into T's storage shape via `_ev_adopt_clone<T>`.
        if s.kind is ir.AssignKind.DEEP:
            adopt = self._parametric_adopt_tparam(s.init)
            if adopt is not None:
                return (
                    f"{pad}{self._ty(s.type)} {decl} = "
                    f"_ev_adopt_clone<{adopt}>({self.emit_expr(s.init)});"
                )
        # INTERFACE-typed LHS bound from a method call (`ReferenceIterator it :=
        # coll->iterator()`): a covariant upcast. The callee returns a raw concrete
        # pointer wrapped at binding; `_ev_unique` isn't covariant, so release the
        # owning temp and re-adopt into the interface handle (raw-pointer upcast) —
        # or adopt a bare covariant pointer straight (no .release()). Keys on the
        # LHS being an interface, NOT on a name mismatch (the call is often typed as
        # the interface itself).
        if (
            isinstance(s.init, ir.IrCall)
            and s.type is not None
            and not s.type.is_wrapper
            and s.type.kind is TypeKind.INTERFACE
        ):
            lhs_t = self._ty(s.type)
            inner = self.emit_expr(s.init)
            if inner.startswith(("_ev_unique<", "make_ev_unique<")):
                inner = f"{inner}.release()"
            return f"{pad}{lhs_t} {decl} = {lhs_t}({inner});"
        rhs = self._coerce_class_upcast(s.type, s.init, self.emit_expr(s.init))
        # `:=` from an array subscript → DEEP-COPY (clone) the array-owned element,
        # never a move-out (epm `String fn := pkg.fieldNames[f]`).
        # IrMultiIndex is here for the N-D clone read `String c := a[i,j]`
        # (I.J.i(q): "Reading an object cell binds a reference or takes a CLONE").
        # A cell read is an accessor, never a move-out — same rule as 1-D — and
        # without this the emit is a bare copy-init from a move-only `_ev_unique`,
        # which clang rejects (deleted copy ctor).
        # An `Array[T]` subscript is a pipe-XOR producer whatever binds it, so a
        # primitive's plain `=` also has to take the success slot.
        sd = (
            self._subscript_deep_copy(s.init)
            if (
                s.kind is ir.AssignKind.DEEP
                and isinstance(s.init, (ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt))
            )
            or sq.is_array_subscript(s.init)
            else None
        )
        if sd is None and s.kind is ir.AssignKind.DEEP and self._is_owning_self_field_ref(s.init):
            # `String x := compilerSetting` — `:=` declaring a local from an owning
            # field read clones (read-and-keep).
            sd = f"ENVZN::_ev_duplicate({self.emit_expr(s.init)})"
        if sd is not None:
            return f"{pad}{self._ty(s.type)} {decl} = {sd};"
        # `:=` (DEEP) from a move-only LVALUE (pipe-slot read / owning local) →
        # std::move out (transfer ownership). rvalues (CREATE / call result) are
        # already movable; a const-ref class PARAM clones instead (deferred).
        if (
            s.kind is ir.AssignKind.DEEP
            and s.type is not None
            and not s.type.is_wrapper
            and (
                s.type.kind
                in (
                    TypeKind.CLASS,
                    TypeKind.INTERFACE,
                    TypeKind.VALUE_CLASS,
                    TypeKind.TYPE_PARAM,
                    TypeKind.GROUP,
                )
                or is_move_only_value(s.type)
            )
            and (
                self._is_move_lvalue(s.init)
                or (isinstance(s.init, ir.IrPipeRead) and s.init.slot_kind is ir.PipeSlotKind.SLOT)
                or self._is_owning_field_read(s.init)
            )
        ):
            # move only into an OWNING destination — a `int32 v := $=` slot read
            # (slot typed type-param T but bound to a concrete primitive) must not
            # std::move a non-owning value, so the destination kind gates it. A
            # bare `$=` (SLOT) read is always a movable lvalue (_EvGet ref) even
            # when its own slot type isn't propagated, so accept it directly here
            # rather than via _is_move_lvalue's source-type check (pathSmoke
            # `Array[Path] entries := $=`).
            rhs = f"std::move({rhs})"
        elif (
            s.kind is ir.AssignKind.DEEP
            and getattr(s, "is_move", False)
            and s.type is not None
            and s.type.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.NDARRAY)
        ):
            # `Widget[] b := a` MOVES the array — the
            # analyzer stamped the verdict and poisoned `a`. It used to copy.
            rhs = f"std::move({rhs})"
        # A REFERENCE-returning init (`b->value()` → `const T*`) bound to a VALUE
        # LHS derefs the raw pointer: `int32 v := b->value()` → `*(b->value())`.
        elif self._returns_ref_value(s.init) and not self._ref_shaped(s.type):
            rhs = f"*({rhs})"
        # `_maybe_cast_octet` is LIVE:
        # `IrCoerce` (ENUM_TO_INT / the octet kinds) carries
        # every crossing `coercion.coercion_kind` can name, and the `kind` on
        # the node is what `_e_IrCoerce`/`_coerce_cast_text` lowers — but
        # `coerce_pass` deliberately leaves a conversion-operator body's
        # `value = v` write UNSTATED (see `_maybe_cast_octet`'s own
        # docstring), and this helper no-ops on an already-`IrCoerce`-wrapped
        # `s.init`, so it is a pure fallback for the residual
        # `coerce.unstated` shape, not re-derived work.
        rhs = self._maybe_cast_octet(s.type, s.init, rhs)
        rhs = self._handle_takes_owned(s.type, s.init, rhs)
        return f"{pad}{self._ty(s.type)} {decl} = {rhs};"

    def _handle_takes_owned(self, target_t, value, rhs: str) -> str:
        """Does:    hands an `UNSAFE.HANDLE` (a `void *`) a fresh owned object's pointer, taken out
                 of its `_ev_unique`: `.b = c->clone()`.
        When:    _s_IrLet and _s_IrAssign, as the last rewrite of the value.
        Expects: target_t: the destination's type, or None. value: the value IR expression.
                 rhs: the value's C++ text.
        Returns: `(rhs).release()` when the destination is the HANDLE primitive and the value
                 is a class or interface; else `rhs` unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The handle holds the pointer from now on and never destroys it (I.I.viii(b)).
        """
        from compiler.common.resolved_type import TypeKind as _K

        vt = getattr(value, "type", None)
        if (
            target_t is not None
            and target_t.kind is _K.PRIMITIVE
            and target_t.decl is not None
            and target_t.decl.name == "HANDLE"
            and vt is not None
            and vt.kind in (_K.CLASS, _K.INTERFACE)
        ):
            return f"({rhs}).release()"
        return rhs

    def _subscript_deep_copy(self, e):
        """Does:    builds the deep copy of an array cell a `:=` or `=` reads, or says a plain copy
                 suffices.
        When:    _s_IrLet and _s_IrAssign, for a value that is an array subscript.
        Expects: e: an IrProvenReadAt, IrMultiIndex or IrIndex, or an `Array[T]` subscript
                 call.
        Returns: `ENVZN::_ev_duplicate(<cell>)` when the element is a class, interface or type
                 parameter: a proven cell read in place, an N-D cell through its fused
                 subscript, or a 1-D cell through the checked read. None for a
                 primitive or value-class element. For an `Array[T]` subscript, the success
                 slot's referent: duplicated for an owning element, dereferenced for any other.
                 None for anything else.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  none of its own; an error emitting the cell propagates.

        `:=` / `=` from `arr[i]` establishes ownership by CLONING the array-OWNED element: the
        subscript is a read accessor, never a move-out. The collection's
        TEMPLATE qualifier constrains the element to Cloneable-or-primitive, so
        `_ev_duplicate` (an owning handle clones the pointee; a primitive or value class
        copies) always resolves.
        """
        ot = getattr(e.obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            ot = ot.inner
        if isinstance(e, ir.IrProvenReadAt):
            # a proven cell is read in place, so an owning element clones as
            # the checked one does
            el = ot.inner if ot is not None else None
            if el is None or el.kind not in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.TYPE_PARAM,
            ):
                return None
            return f"ENVZN::_ev_duplicate({self._e_IrProvenReadAt(e)})"
        # N-D object cell — `String c := a[i,j]`. The cell is reached through
        # `recv(i, j)` (the fused subscript), not `.data()[i]`, so it needs its own
        # arm; everything else about the rule is identical to 1-D above.
        if (
            ot is not None
            and ot.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY)
            and isinstance(e, ir.IrMultiIndex)
        ):
            el = ot.inner
            if el is None or el.kind not in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.TYPE_PARAM,
            ):
                return None  # a primitive cell plain-copies
            return f"ENVZN::_ev_duplicate({self._e_IrMultiIndex(e)})"
        if ot is not None and ot.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            el = ot.inner
            if el is None or el.kind not in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.TYPE_PARAM,
            ):
                return None
            # Nothing proved this index (a proven one is IrProvenReadAt): the checked
            # read, its guard build_ir's — a native cell or C's cells alike.
            return f"ENVZN::_ev_duplicate({self._e_IrIndex(e)})"
        if sq.is_array_subscript(e):
            et = getattr(e, "type", None)
            if et is None or et.kind not in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.TYPE_PARAM,
            ):
                # A primitive / value-class element plain-copies — but the copy
                # is of the success slot's REFERENT, not of the pipe-XOR tuple
                # `subscript()` returns. Returning None here let the caller copy
                # the whole `_EvTuple<const T*, _EvStatus>` into `int32 g`, which
                # clang rejects (`int64 v = s[i]` on Array/Stack).
                return f"(*{self._slot_ptr(e)})"
            return f"ENVZN::_ev_duplicate(*{self._slot_ptr(e)})"
        return None

    def _is_owning_self_field_ref(self, e) -> bool:
        """Does:    tests whether `e` is a bare implicit-self OWNING field read (`compilerSetting`,
                 an IrVarRef with binding SELF_FIELD over an `_ev_unique<T>`-stored field).
        When:    _s_IrLet and _s_IrAssign: a `:=` from it into a local clones, since the
                 instance keeps the field.
        Expects: e: an IR expression.
        Returns: True for such a read of a non-wrapper class, interface or type-parameter
                 field; False otherwise. A REFERENCE field reads as a raw pointer (REFERENCE
                 kind), so it is excluded.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not (isinstance(e, ir.IrVarRef) and e.binding is ir.Binding.SELF_FIELD):
            return False
        t = getattr(e, "type", None)
        return (
            t is not None
            and not t.is_wrapper
            and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.TYPE_PARAM)
        )

    def _s_IrAssign(self, s, indent):
        """Does:    emits an assignment (`x = v`, `x := v`, `x =@ v`) to a local, a SELF field or a
                 field chain, choosing the value's ownership spelling.
        When:    the statement dispatch, through node_lowering's IrAssign entry.
        Expects: s: an IrAssign; `target_type` is set where the target's type matters. indent:
                 the statement's column.
        Returns: the statement's C++ text. The target is a chained field path (build_ir's
                 typed IrFieldRead chain), a SELF member (renamed when the field is), or a
                 local, dereferenced when it is a value reference local. The value is, in
                 order: a checked recovery store (Q15) after its _lens_check; a move out of a
                 narrowed `WHEN` subject; a `=@` rebind, a SHARED field's new count, or a lens
                 widening; `nullptr` for `.f = ""` on an owning String field; a move
                 out of an adopted value-class call result; a native array moved from a
                 local; a parametric clone adopted; a clone of an array cell or of an owning
                 SELF field into a local; a dereference, a move, or a clone of a borrowed
                 parameter by the source's shape. A write to an owning UNION arm
                 (`init_in_place`) constructs the handle in the slot with placement new.
        Mutates: nothing of its own; the expression emitter may.
        Fails:   never.
        Errors:  none of its own; an error emitting the target or value propagates.
        """
        pad = " " * indent
        # Chained LHS (`.f.g = v` / `m.data := …`) — build_ir crystallized the path
        # into a typed IrFieldRead chain, so emit_expr derives each link's `.`/`->`
        # from the intermediate's type (`this->inner->v`, `counter->data`).
        if s.chain:
            lhs = self.emit_expr(s.lhs_chain)
        elif s.self_root:
            fld = self._active_field_renames().get(s.name) or s.name
            lhs = self._self_member(fld)
        else:
            lhs = self._inline_renames.get(s.name, s.name)
            # A value-write to a primitive/value reference LOCAL (`MUTABLE
            # REFERENCE int32 m =@ …; m = 99`) writes through the raw pointer:
            # `(*m) = 99`, not `m = 99` (int → pointer). Not for a `=@`
            # rebind (handled below — that retargets the pointer itself).
            if s.kind is not ir.AssignKind.REFBIND and lhs in self._cur_ref_locals:
                lhs = f"(*{lhs})"
        if getattr(s, "recover", False) and s.self_root and not s.chain:
            # A narrowing field store `.f := v` (Q15): checked first when flow left
            # it unproven, then the same released-handle cast as a recovery IrLet.
            m = _re.match(r"_ev_unique<(.+)>\s*$", self._ty(s.target_type))
            if m is not None:
                raw = m.group(1)
                check = self._lens_check(s, pad)
                move = f"{pad}{lhs} = _ev_unique<{raw}>(static_cast<{raw}*>(static_cast<void*>({self.emit_expr(s.value)}.release())));"
                return (check + "\n" + move) if check else move
        if s.kind is not ir.AssignKind.REFBIND and s.op in ("=", ":="):
            _narrow = self._narrowed_move(s.value, s.target_type)
            if _narrow is not None:
                return f"{pad}{lhs} = {_narrow};"
        if s.kind is ir.AssignKind.REFBIND:
            # A SHARED reference FIELD (`SHARED MUTABLE REFERENCE T`, lowered to a
            # strong `_ev_shared<T>` handle) takes a NEW strong count on its
            # referent: build_ir's `IrShared` arrives as the value
            # (`= ENVZN::_ev_share(channel)`), so this arm only materializes it.
            # A plain REFERENCE field stays the raw-pointer reference-source.
            if s.self_root and self._self_field_is_shared(s.name):
                return f"{pad}{lhs} = {self.emit_expr(s.value)};"
            # `=@` raw-pointer rebind — RHS lowered to a pointer (reuses the
            # reference-source lowering).
            _rhs = self.emit_expr(s.value)
            if self._lens_widens(getattr(s, "target_type", None), getattr(s.value, "type", None)):
                _rhs = f"ENVZN::_ev_as_lens({_rhs})"
            return f"{pad}{lhs} = {_rhs};"
        # `.f = ""` on an owning String FIELD resets the handle. A String
        # field starts empty and every read goes through `_ev_lazy`, which yields
        # `""` for an empty handle, so the empty literal needs no allocation: release
        # the old value and leave the handle empty. Fields only — a local is not
        # guaranteed to be read through `_ev_lazy`.
        if (
            s.self_root
            and not s.chain
            and isinstance(s.value, ir.IrStringLit)
            and s.value.value == ""
            and self._self_field_is_owned_string(s.name)
        ):
            return f"{pad}{lhs} = nullptr;"
        rhs = self.emit_expr(s.value)
        # A VALUE CLASS slot fed an ADOPTED call result: a concrete value-class
        # method returns `T*`, which `_e_IrCall` wraps into `_ev_unique<T>` — a
        # handle the slot cannot take (`=` is ambiguous between T's own copy/move
        # and the handle's conversions). Move the object out. The generic hid it:
        # a `RETURNS K` callee returns by value; `RedBlackTreeDictionary[VPt, …]`
        # .remove's `removedKey := cloneKeyAt(idx)` does not (flag-on).
        _vt = getattr(s.value, "type", None)
        if (
            isinstance(s.value, ir.IrCall)
            and _vt is not None
            and _vt.kind is TypeKind.VALUE_CLASS
            and not _vt.is_wrapper
            and self._call_result_is_adopted(s.value)
        ):
            rhs = f"std::move(*{rhs})"
        # LIVE (see the Let arm above): a
        # `value = v` write inside a conversion-operator body — the pipe-XOR
        # AS-into-`binary` operators — is `IrAssign` too, and `coerce_pass`
        # leaves it UNSTATED (see `_maybe_cast_octet`'s docstring), so this
        # fallback is still load-bearing here; it no-ops on anything
        # `IrCoerce` already cast.
        rhs = self._maybe_cast_octet(getattr(s, "target_type", None), s.value, rhs)
        rhs = self._handle_takes_owned(getattr(s, "target_type", None), s.value, rhs)
        if (
            s.kind is ir.AssignKind.DEEP
            and isinstance(s.value, ir.IrVarRef)
            and s.value.binding is ir.Binding.LOCAL
            and self._native_elem(getattr(s.value, "type", None)) is not None
        ):
            # `.field := local` of a native array (census kind B): a MOVE, as `:=`
            # from a local is — the array is move-only and its copy may be
            # deleted outright (an element with no `clone()`).
            return f"{pad}{lhs} = std::move({rhs});"
        # `ci := ri->clone()` — a `:=` from a parametric Self-returning clone (raw
        # `T*`) on a type-param receiver narrowed by `WHEN T IMPLEMENTS Cloneable`.
        # Adopt the raw clone into T's storage shape via `_ev_adopt_clone<T>` (no
        # viable `=` between raw `Path*` and `_ev_unique<Path>` otherwise). Mirrors
        # the IrLet vardecl-adopt.
        adopt = self._parametric_adopt_tparam(s.value) if s.kind is ir.AssignKind.DEEP else None
        if adopt is not None:
            return f"{pad}{lhs} {s.op} _ev_adopt_clone<{adopt}>({rhs});"
        # `value := .data[i]` — a `:=` from an array subscript. The subscript is a
        # READ accessor that yields a REFERENCE to the array-OWNED element; `:=`
        # establishes ownership = a DEEP-COPY (clone), NEVER a move-out (the
        # subscript is not a remove). This clones a borrowed/
        # const cell too (epm `String fn := pkg.fieldNames[f]`), where a
        # `mutable_data()` move-out is not even available.
        sd = (
            self._subscript_deep_copy(s.value)
            if (
                s.kind is ir.AssignKind.DEEP
                and isinstance(s.value, (ir.IrIndex, ir.IrProvenReadAt))
            )
            or sq.is_array_subscript(s.value)
            else None
        )
        if sd is not None:
            return f"{pad}{lhs} {s.op} {sd};"
        # `cmd := compilerSetting` — `:=` from an OWNING field READ into a LOCAL
        # DEEP-COPIES (clones): the instance owns the field, so you take an owned
        # copy, never move it out (epm Builder). A
        # field-to-field restructure (LHS is a field/cell — self_root/chain) keeps
        # the owning-field move-out below, and a chained `.head.next` read stays an
        # IrFieldRead move (genuine node-splice consume). Only the bare implicit-self
        # field VarRef (SELF_FIELD) into a plain local is the read-and-keep case.
        if (
            s.kind is ir.AssignKind.DEEP
            and not s.self_root
            and not s.chain
            and lhs not in self._cur_ref_locals
            and self._is_owning_self_field_ref(s.value)
        ):
            return f"{pad}{lhs} {s.op} ENVZN::_ev_duplicate({rhs});"
        if self._returns_ref_value(s.value):
            # REFERENCE-return → value deref. A bare reference/handle VarRef
            # derefs without parens (`last = *v`, emit assign-handle-deref/
            # assign-deref-copy); a call/other expr keeps parens (`*(b->value())`).
            rhs = f"*{rhs}" if isinstance(s.value, ir.IrVarRef) else f"*({rhs})"
        elif (
            s.kind is ir.AssignKind.DEEP
            and getattr(s, "is_move", False)
            and (vt := getattr(s.value, "type", None)) is not None
            and vt.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.NDARRAY)
        ):
            # `q := p` on arrays MOVES p; the analyzer stamped
            # the verdict and poisoned `p`. It used to copy.
            rhs = f"std::move({rhs})"
        elif (
            s.kind is ir.AssignKind.DEEP
            and s.self_root
            and isinstance(s.value, ir.IrVarRef)
            and s.value.binding is ir.Binding.PARAM
            and s.value.name not in self._cur_move_params
            and (st := s.value.type) is not None
            and not st.is_wrapper
            and st.kind is TypeKind.TYPE_PARAM
        ):
            # `.key := k` where `k` is a BARE type-param param — i.e. a BORROW.
            # The caller keeps its value, so this cannot move; it is a
            # deep copy into the field's owning storage, exactly like the
            # CLASS/INTERFACE arm below does for a borrowed concrete param
            # (`_ev_unique<String>(s->clone())`).
            #
            # The two arms disagreed: a concrete `String` param cloned correctly
            # while `K = String` emitted `std::move(k)` — assigning a `const
            # String*` into an `_ev_unique<String>` field, which clang rejects with
            # "no viable overloaded '='" (benchmarks/s04_dict/envzn_genslot).
            # `V = int64` looked fine only because a BLITTABLE type borrows BY
            # VALUE, so the move degraded to a value copy. Same source construct,
            # same meaning — the generic path had simply never been migrated when
            # bare type-param params became borrows.
            #
            # `_ev_duplicate_borrow<K>` is the helper that already exists for this
            # (EV_handles.hpp), and is what the explicit `DUPLICATE k` operator
            # lowers to — which is why spelling the clone by hand worked. This
            # makes the implicit `:=` agree with it. It defers the handle-vs-value
            # choice to instantiation: `clone()` for a heap class, a value copy for
            # a primitive or VALUE CLASS.
            #
            # Placed BEFORE the move arms deliberately: `_is_move_lvalue` matches a
            # type-param VarRef and would otherwise win with `std::move`.
            rhs = f"ENVZN::_ev_duplicate_borrow<{tl.lower_storage(st, self.u)}>({rhs})"
        elif self._is_owning_field_read(s.value):
            # `.head.next := dropped.next` — transfer an owning field out (the
            # `_ev_unique` copy-assign is deleted). Mirrors the IrLet field-move.
            rhs = f"std::move({rhs})"
        elif self._is_move_lvalue(s.value):
            # Transfer an owning move-lvalue. A pipe-slot ($=) read moves on ANY
            # op (_EvGet yields an lvalue ref to move out); an owning VarRef
            # moves on `:=` (assign-parametric-move @9, any LHS) AND on `=` into a
            # LOCAL (assign-uptr-move @14, which is gated on a plain-string LHS —
            # so a self-field `this->f = v` stays a plain copy, NOT a move). When
            # the `=`-into-local LHS is itself a value-reference (ref_var), the
            # owning RHS is deref-copied instead (assign-deref-copy).
            local_value_assign = (
                s.kind is ir.AssignKind.VALUE
                and not s.self_root
                and isinstance(s.value, ir.IrVarRef)
            )
            if local_value_assign and s.name in self._cur_ref_var_names:
                rhs = f"*{rhs}"
            elif (
                isinstance(s.value, ir.IrPipeRead)
                or s.kind is ir.AssignKind.DEEP
                or local_value_assign
            ):
                # An owning param lowered `const T&` (the INIT heap-class
                # convention) can't be std::move'd directly — `std::move` on a const
                # ref yields a const rvalue that binds to the deleted copy-assign. The
                # ownership contract says the caller surrendered ownership, so const_cast to
                # a mutable rvalue and move the pointer out.
                if (
                    isinstance(s.value, ir.IrVarRef)
                    and s.value.name in self._cur_const_ref_params
                    and s.value.name in self._cur_move_params
                ):
                    rhs = f"const_cast<std::remove_cvref_t<decltype({rhs})>&>({rhs})"
                rhs = f"std::move({rhs})"
        elif (
            s.kind is ir.AssignKind.DEEP
            and s.self_root
            and isinstance(s.value, ir.IrVarRef)
            and (
                s.value.name in self._cur_const_ref_params
                or s.value.name in self._cur_borrowed_class_params
            )
            and s.value.name not in self._cur_move_params
            and (st := s.value.type) is not None
            and not st.is_wrapper
            and st.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        ):
            # `.field := borrowedParam` — a `:=` self-field store from a BORROWED
            # (const-ref, non-move) owning-class param can't move (the caller keeps
            # its handle), so deep-copy into the field's owning handle. General
            # over heap classes incl. parametric collections (`Array[Widget]`),
            # not String-specific.
            rhs = f"{tl.lower_storage(st, self.u)}(ev_clone(_ev_self({rhs})))"
        elif self._is_string_constref_clone(s):
            rhs = f"_ev_unique<String>(ev_clone(_ev_self({rhs})))"  # borrowed String param → deep copy
        if s.init_in_place and s.target_type is not None:
            # A write to an OWNING UNION arm (build_ir's `init_in_place`): construct
            # the handle in the slot. `lhs = rhs` would run the handle's operator=
            # over bytes another arm left there and free them as a pointer.
            return f"{pad}::new ((void*)&({lhs})) {tl.lower_storage(s.target_type, self.u)}({rhs});"
        return f"{pad}{lhs} {s.op} {rhs};"

    def _c_abi_cell_value(self, s) -> str | None:
        """Does:    converts the value written into a `C.*` array cell (`sizes[i] = n`) into the C
                 width, with the range check a `C.*` FOREIGN argument gets (I.D.x), never
                 C++'s silent truncation.
        When:    _s_IrIndexAssign_body.
        Expects: s: an IrIndexAssign.
        Returns: call_core._c_abi_checked's checked conversion of the value; None when the
                 array's element is not a `C.*` primitive.
        Mutates: nothing.
        Fails:   returns None for any other cell.
        Errors:  none of its own; an error emitting the value propagates.

        The ARRAY's element is read, not the cell's type: an element READ is typed as the
        fixed-width integer it enters Envzn as, so a `C.mode_t` cell is narrower than the
        `uint64` an element read yields.
        """
        # the ARRAY's element, not the cell type: an element READ is typed as the
        # fixed-width integer it enters Envzn as, so the cell's own type says uint64
        arr = getattr(getattr(s.target, "obj", None), "type", None)
        cell = arr.head if arr is not None and arr.is_wrapper else None
        if (
            cell is None
            or cell.kind is not TypeKind.PRIMITIVE
            or cell.decl is None
            or cell.decl.name not in primitives.C_ABI_ENVZN_TYPE
        ):
            return None
        from compiler.cxx_emit.emitter.call_core import _c_abi_checked

        return _c_abi_checked(self.emit_expr(s.value), self._ty(cell), "C-ABI array element")

    def _s_IrIndexAssign(self, s, indent):
        """Does:    emits `recv[idx] = rhs`; on a native array whose index build_ir guarded
                 NON_NEGATIVE it builds the GROWING write itself.
        When:    the statement dispatch, through node_lowering's IrIndexAssign entry.
        Expects: s: an IrIndexAssign. indent: the statement's column.
        Returns: _s_IrIndexAssign_body's text for every other target. For the growing write,
                 one C++ block: the index into a temp, the value into a local, then the
                 growth, the construction or assignment of the slot (and of each slot of any
                 gap it opens), and the new length.
        Mutates: sets `_native_grow_marker` while the body is emitted, so _e_IrIndex hands back
                 a marker in place of the target, and clears it after, even when emitting
                 raises.
        Fails:   never.
        Errors:  AssertionError when the body's text is not `<marker> = <value>;`: a compiler
                 bug, never a user error. An error emitting a part propagates.

        The store is built here from the value the body produces, as two statements in one
        block: the INDEX into a temp, then the write `recv[temp] := value` — the value read (or
        moved) into a local, then the growth, then the store. The value is taken before the
        block can grow: as an lvalue it was read after (C++17 sequences `=`'s right operand
        first, but an lvalue is converted at the store), so `.data[i + n] = .data[i]` read the
        block the growth had freed. And the index is computed before the value is taken: this
        write used to be an immediately-invoked C++ lambda whose by-value ARGUMENT was the
        value, so `got[o->at()] := o` moved `o` before the body read `o->at()` — a null read
        (epm `build --jobs`).

        A C++ class with a vtable or a value class held by value is CONSTRUCTED into a slot at
        or past the old length (its zero bytes are not a value of it;
        I.J.vi), and so is each slot of a gap the write opens, by its default; every
        other element is assigned.
        """
        tgt = s.target
        # The growing write is the one whose coordinate build_ir guarded NON_NEGATIVE;
        # a proven target is its own node (IrProvenReadAt / IrProvenWriteAt).
        elem = (
            self._native_elem(getattr(tgt.obj, "type", None))
            if isinstance(tgt, ir.IrIndex)
            and isinstance(tgt.index, ir.IrIndexGuard)
            and tgt.index.check is ir.GuardCheck.NON_NEGATIVE
            else None
        )
        if elem is None:
            return self._s_IrIndexAssign_body(s, indent)
        marker = "__EV_NATIVE_GROW_TARGET__"
        self._native_grow_marker = marker
        try:
            text = self._s_IrIndexAssign_body(s, indent)
        finally:
            self._native_grow_marker = None
        pad = " " * indent
        head = f"{pad}{marker} = "
        if not text.startswith(head) or not text.endswith(";"):
            raise AssertionError(
                f"native growing write: unexpected assignment shape {text[:120]!r}"
            )
        value = text[len(head) : -1]
        recv = self.emit_expr(tgt.obj)
        ot = tgt.obj.type
        if ot.kind is TypeKind.REFERENCE:
            recv = f"(*{recv})"
        tc = tl._array_elem(elem, self.u)
        # The growing write, whole: grow past `growAt`, then the slot. A C++ class
        # with a vtable or a value class held by value is CONSTRUCTED into a slot at
        # or past the old length (its zero bytes are not a value of it;
        # I.J.vi), and so is each slot of a gap the write
        # opens, by its default; every other element is assigned.
        # Two statements in one block, no lambda: the index into a temp first, then
        # the write `recv[temp] := value`. The value is taken into `_ev_v` before the
        # block can grow; every later use of the coordinate is the temp.
        return (
            f"{pad}{{ const int64_t _ev_ix = {self.emit_expr(tgt.index.index)};\n"
            f"{pad}  auto&& _a = {recv}; const int64_t _i = _ev_ix; {tc} _ev_v = {value}; "
            f"const int64_t _ev_old = _a.store.length; "
            f"if (_i < 0) {{ ENVZN::_value_array_throw_oob(_i, _a.store.length); }} "
            f"if (_i >= _a.store.growAt && ::ev_arr_grow_to_fit(&_a.store, _i + 1, "
            f"sizeof({tc}), alignof({tc})) < 0) {{ "
            f'ENVZN::_ev_math_throw("a native array cannot grow past the size ceiling"); }} '
            f"{tc}* _ev_c = static_cast<{tc}*>(_a.store.data); "
            f"if constexpr (ENVZN::_ev_constructs_slot_v<{tc}>) {{ "
            f"if constexpr (std::is_default_constructible_v<{tc}>) {{ "
            f"for (int64_t _k = _ev_old; _k < _i; ++_k) {{ ::new ((void*)(_ev_c + _k)) {tc}(); }} }} "
            f"if (_i >= _ev_old) {{ ::new ((void*)(_ev_c + _i)) {tc}(std::move(_ev_v)); }} "
            f"else {{ _ev_c[_i] = std::move(_ev_v); }} }} "
            f"else {{ _ev_c[_i] = std::move(_ev_v); }} "
            f"if (_i >= _ev_old) {{ _a.store.length = _i + 1; }} }}"
        )

    def _s_IrIndexAssign_body(self, s, indent):
        """Does:    emits `recv[idx] = rhs` as a plain subscript assignment, with the `:=` cases
                 that move or clone.
        When:    _s_IrIndexAssign, for every indexed assignment; for a native growing write
                 its text is taken apart and rebuilt there.
        Expects: s: an IrIndexAssign. indent: the statement's column.
        Returns: `<target> = <value>;`. A proven C3-fill write (IrProvenWriteAt) stores in
                 place. A `:=` between N-D object cells moves (I.J.i(d) / E5025); a `:=` from
                 a named variable moves into the cell, except that a BORROWED class
                 parameter is cloned into a module-class cell. A value into a `C.*` cell is
                 range-checked (_c_abi_cell_value).
        Mutates: sets `_native_write_target` while the target is emitted, so a native array's
                 subscript is emitted as the growing write rather than a checked read, and
                 clears it after, even when emitting raises.
        Fails:   never.
        Errors:  none of its own; an error emitting the target or value propagates.
        """
        # `recv[idx] = rhs` — the LHS subscript is the assignable lvalue / HWM
        # write-proxy (same _e_IrIndex form); the RHS goes through emit_expr (so a
        # value-array operand picks up its static_cast via _emit_value_operand).
        #
        # `:=` (DEEP) carve-outs, keyed on the cell element type (target.type) and
        # the RHS shape:
        #   - class cell + VarRef → `lhs = std::move(rhs);` — a cell `:=` MOVES the
        #     source in. Only a BORROWED source would need a deep copy, and
        #     E6040 refuses `:=` out of a REFERENCE before it gets here.
        #   - non-class cell (parametric T[] / dep class) + VarRef →
        #     `lhs = std::move(rhs);`  (kernel clone-into-local-then-`:=` idiom).
        # All other shapes (CREATE / literal / slot-to-slot IndexExpr, and every
        # VALUE `=`) fall through to the default `lhs = rhs;` — the literal/CREATE
        # wrapping happens inside emit_expr, and `_ObjectArray::_Ref` carries the
        # slot-relocate move overload so `arr[0] := arr[2]` lowers straight.
        pad = " " * indent
        c_abi_value = self._c_abi_cell_value(s)
        # C3-fill (IrProvenWriteAt): a proven write into storage `CREATE(n)`
        # reserved — no grow; the enclosing loop sets the length once.
        if isinstance(s.target, ir.IrProvenWriteAt):
            value = c_abi_value if c_abi_value is not None else self.emit_expr(s.value)
            return f"{pad}{self.emit_expr(s.target)} = {value};"
        # `a[i] = v` on either array kind lowers to a plain subscript assignment:
        # both `_ValueArray` and `_ObjectArray` return a `_Ref` write proxy whose
        # `operator=` carries the grow-on-write, the sparse-gap zero-fill, and
        # (for the object side) the slot-relocate move. The veneer keeps that
        # proxy for exactly this reason -- routing the write through a `set(i, v)`
        # method instead cannot express the move-only case, because `set` takes
        # its value by value and `_ev_unique<T>` has no copy ctor. Retiring the
        # proxy in favour of emitter-owned subscript lowering is a separate
        # change.
        # A native array's subscript TARGET is the growing write; every
        # other subscript of it reads, checked.
        self._native_write_target = True
        try:
            lhs = (
                self._e_IrMultiIndex(s.target)  # ND `a[i,j] := v`
                if isinstance(s.target, ir.IrMultiIndex)
                else self._e_IrProvenReadAt(s.target)  # a proven in-range overwrite
                if isinstance(s.target, ir.IrProvenReadAt)
                else self._e_IrIndex(s.target)
            )
        finally:
            self._native_write_target = False
        # ND OBJECT-CELL slot-to-slot relocate — `a[i,j] := a[k,l]`.
        # The 1-D path leans on `_ObjectArray::_Ref`'s move overload (see above), but
        # `_e_IrMultiIndex` hands back a BARE `elem&` from `recv(i,j)` — there is no
        # proxy to carry the overload — so a plain `=` between two owning-handle cells
        # selects the DELETED copy-assign of `_ev_unique`. Relocate explicitly.
        # `:=` on an object cell MOVES (I.J.i(d) / E5025: it empties the source); it
        # does not clone, so there is no `clone()` re-wrap here.
        # Gated on a NON-primitive cell: until object-element N-D existed, every N-D
        # cell was a primitive, so this branch cannot fire on pre-existing code and
        # the blittable lowering stays byte-identical.
        if (
            s.kind is ir.AssignKind.DEEP
            and isinstance(ir.as_index(s.target), ir.IrMultiIndex)
            and isinstance(ir.as_index(s.value), (ir.IrMultiIndex, ir.IrIndex))
            and s.target.type is not None
            and s.target.type.kind is not TypeKind.PRIMITIVE
        ):
            return f"{pad}{lhs} = std::move({self.emit_expr(s.value)});"
        if s.kind is ir.AssignKind.DEEP and isinstance(s.value, ir.IrVarRef):
            nm = self._type_name(s.target.type)
            tgt = s.target.type
            # A VALUE CLASS cell is value-typed — stored inline, not as an
            # `_ev_unique<T>` handle. Move the value into the slot; do NOT clone into
            # an owning handle (which would also drop the element's template args,
            # e.g. `_ev_unique<CollisionNode>` instead of `CollisionNode<K,V>`).
            is_value_cell = tgt is not None and tgt.kind is TypeKind.VALUE_CLASS
            elem_class = nm if (nm in self._module_class_names() and not is_value_cell) else None
            # `:=` into an object cell RELOCATES (E5025, I.J.i(d)): the source is owned
            # and moves. Only a BORROWED source (a const-ref or borrowed class param,
            # not a move param) cannot be moved from, so only it is deep-copied.
            # Cloning every source whose element is a class of the current module
            # would make every concrete `Array[Class].append` deep-copy the value it
            # owns.
            borrowed = (
                s.value.name in self._cur_const_ref_params
                or s.value.name in self._cur_borrowed_class_params
            )
            if elem_class is not None and borrowed and s.value.name not in self._cur_move_params:
                from .call_args import _spelled

                elem_class = (
                    _spelled(tgt.head.decl, self.u) if tgt.head.decl is not None else elem_class
                )
                return f"{pad}{lhs} = _ev_unique<{elem_class}>(ev_clone(_ev_self({self.emit_expr(s.value)})));"
            return f"{pad}{lhs} = std::move({self.emit_expr(s.value)});"
        if c_abi_value is not None:
            return f"{pad}{lhs} = {c_abi_value};"
        return f"{pad}{lhs} = {self.emit_expr(s.value)};"

    def _lens_check(self, s, pad) -> str:
        """Does:    emits the run-time check of an unproven narrowing (`checked`, stamped by
                 verify/recovery_flow).
        When:    _s_IrLet and _s_IrAssign, for a recovery.
        Expects: s: an IrLet or IrAssign with a target type. pad: the statement's indentation.
        Returns: one `if` line that calls `ENVZN::_ev_lens_mismatch` when the object's tag is
                 not the target class; "" when `s` is not `checked`. An EMPTY source skips the
                 check (and narrows to EMPTY).
        Mutates: nothing.
        Fails:   returns "" for an unchecked narrowing.
        Errors:  AssertionError when a checked narrowing has no target type: a compiler bug,
                 never a user error.

        The check runs before the move, so on a mismatch the source still owns the object. A
        class-held source asks its `_classname` tag; an interface-held object is at its own
        address with its tag first, so it asks `ev_tag_of`, never RTTI.
        """
        if not getattr(s, "checked", False):
            return ""
        src = s.init if isinstance(s, ir.IrLet) else s.value
        target = s.type if isinstance(s, ir.IrLet) else s.target_type
        while target is not None and target.kind is TypeKind.REFERENCE and target.inner is not None:
            target = target.inner
        src_t = getattr(src, "type", None)
        while src_t is not None and src_t.kind is TypeKind.REFERENCE and src_t.inner is not None:
            src_t = src_t.inner
        # A recovery always names its target class (build_ir's `recover` requires it);
        # never skip a check for want of one.
        assert target is not None, "a checked narrowing without a target type"
        raw = tl.lower_base(target, self.u)
        p = self.emit_expr(src)
        is_borrow = (
            src_t is not None
            and getattr(src, "type", None) is not None
            and getattr(src, "type").kind is TypeKind.REFERENCE
        )
        ptr = (
            p if (is_borrow or getattr(s, "kind", None) is ir.AssignKind.REFBIND) else f"{p}.get()"
        )
        if src_t is not None and src_t.kind is TypeKind.INTERFACE:
            # An interface-held object is at its own address, tag first.
            cond = f"!::ev_is(::ev_tag_of({ptr}), &{raw}::_ev_type)"
            have = f"::ev_tag_of({ptr})"
        else:
            cond = f"!::ev_is(({ptr})->_classname, &{raw}::_ev_type)"
            have = f"({ptr})->_classname"
        return (
            f"{pad}if (({ptr}) != nullptr && {cond}) "
            f"{{ ENVZN::_ev_lens_mismatch({have}, &{raw}::_ev_type); }}"
        )

    def _narrowed_move(self, value, target_t):
        """Does:    moves a narrowed runtime-`WHEN` subject into an owning slot.
        When:    _s_IrLet and _s_IrAssign, before any other value handling.
        Expects: value: the value IR expression. target_t: the slot's type, or None.
        Returns: `_ev_unique<C>(static_cast<C*>(static_cast<void*>(x.release())))` when `value`
                 is a local renamed `_ev_narrow_<name>` and the slot is an `_ev_unique`; None
                 otherwise.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.

        Inside `WHEN held IS C` the subject reads as the narrowed RAW pointer
        `_ev_narrow_held`, which owns nothing — `std::move` of it was a pointer clang could not
        assign to `_ev_unique<C>`. The ownership moved is the ORIGINAL handle's: release it and
        adopt the pointer as the slot's class, which the `ev_is` test that opened the arm
        proved. Every lens is the object's own address, so the class-lens case and
        the cross cast between unrelated interfaces are spelled the same way.
        """
        if not isinstance(value, ir.IrVarRef):
            return None
        if self._inline_renames.get(value.name) != f"_ev_narrow_{value.name}":
            return None
        m = _re.match(r"_ev_unique<(.+)>\s*$", self._ty(target_t) if target_t is not None else "")
        if m is None:
            return None
        raw = m.group(1)
        # A CLASS-lens arm (`class_lens`: class subject, class target) moving into a
        # CLASS slot: every class on the path is related by EXTENDS, which the arm's
        # `ev_is` proved — `static_cast`.
        if self._lens_narrowed.get(value.name) and target_t.kind is TypeKind.CLASS:
            return f"_ev_unique<{raw}>(static_cast<{raw}*>(static_cast<void*>({value.name}.release())))"
        # `dynamic_cast`, not `static_cast`: the slot may be an INTERFACE the
        # subject's static interface is not related to by inheritance (a
        # cross-cast, `Cloneable` → `Named`), which only the RTTI cast can state.
        # The arm's own cast already proved it; this one cannot fail.
        # Every lens is the object's own address, so a cross cast (an
        # interface to an unrelated interface) goes through `void*`; the arm's own
        # `ev_is` proved it.
        return f"_ev_unique<{raw}>(static_cast<{raw}*>(static_cast<void*>({value.name}.release())))"

    def _s_IrMultiAssign(self, s, indent):
        """Does:    emits `a, b := f()`: the call's tuple into a temp, then one declaration or
                 assignment per slot.
        When:    the statement dispatch, through node_lowering's IrMultiAssign entry.
        Expects: s: an IrMultiAssign whose rhs returns a multi or pipe result. indent: the
                 statements' column.
        Returns: the lines: `auto _ret_N = <call>;` (a call emitted raw, without the class-return
                 wrap), then per slot: `$?` declares nothing; an existing slot is assigned; a
                 reference slot is `auto`; any other slot is declared with its type. A class,
                 value-class, type-parameter or interface slot moves out of the tuple; a
                 REFERENCE tuple slot bound to a value local is dereferenced.
        Mutates: increments `_ret_n`, naming the temp.
        Fails:   never.
        Errors:  none of its own; an error emitting the call propagates.
        """
        # `a, b := f()` → `auto _ret_N = f(); T a = _EvGet<0>(_ret_N); …`.
        # Per-slot: a move-only (heap/value-class) slot
        # moves the get; an existing slot is a bare assign; a reference slot uses
        # `auto` (picks up the tuple's `T*`/`const T*`); `$?` discards.
        # (the ref-flag→handle-local registration is deferred.)
        pad = " " * indent
        tmp = f"_ret_{self._ret_n}"
        self._ret_n += 1
        # The rhs is a multi/pipe-returning call → its result is the _EvTuple, NOT
        # a class-shaped value. Emit it RAW (bypass the _ev_unique<T> class-return
        # wrap _e_IrCall would add from the primary return type) —
        # `auto _ret_N = recv->m(args)` bare.
        rhs = self._emit_call_raw(s.rhs) if isinstance(s.rhs, ir.IrCall) else self.emit_expr(s.rhs)
        lines = [f"{pad}auto {tmp} = {rhs};"]
        for i, slot in enumerate(s.slots):
            if slot.is_discard:  # `$?` — occupies a position, declares nothing
                continue
            # A class / value-class slot moves out of the tuple. TYPE_PARAM too: a
            # generic slot (e.g. the `V` of a `(boolean, V)` multi-return) is owning at
            # a managed instantiation (V = a heap class), where a copy ctor is deleted —
            # `std::move` is correct for both (a move of a primitive is just a copy).
            # INTERFACE too: an interface-typed slot is an owning `_ev_unique<I>`
            # exactly as a class slot is (`boolean f, Shape g := bucket->lookup(…)`
            # copied it — "call to deleted constructor of _ev_unique<Shape>").
            mv = (
                not slot.is_reference
                and slot.type is not None
                and not slot.type.is_wrapper
                and slot.type.kind
                in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.TYPE_PARAM, TypeKind.INTERFACE)
            )
            get = f"_EvGet<{i}>(std::move({tmp}))" if mv else f"_EvGet<{i}>({tmp})"
            # A REFERENCE-typed tuple slot bound to a VALUE local must DEREF. The
            # callee's slot types ride on the call's PIPE_XOR / MULTI result type,
            # so the mismatch is visible right here: `int32 v, $? := m->lookup(30)`
            # against `lookup RETURNS (MUTABLE REFERENCE V | STATUS)` puts an
            # `int32_t*` in slot 0 and declares `int32_t v`. `=@` slots keep the
            # pointer (that is what binding a reference means) and an `is_existing`
            # slot assigns through whatever it was declared as.
            _rt = getattr(s.rhs, "type", None)
            if _rt is not None and _rt.kind in (TypeKind.PIPE_XOR, TypeKind.MULTI):
                _slot_t = _rt.args[i] if i < len(_rt.args) else None
            else:
                # A pipe call's `type` is its PRIMARY slot type, not a PIPE_XOR
                # wrapper — so slot 0's type is the call type itself and there is
                # nothing to index. Reading only `.args` left `_st` empty and the
                # deref never fired.
                _slot_t = _rt if i == 0 else None
            if (
                not slot.is_reference
                and not slot.is_existing
                and _slot_t is not None
                and _slot_t.kind is TypeKind.REFERENCE
                and slot.type is not None
                and slot.type.kind is not TypeKind.REFERENCE
            ):
                get = f"(*{get})"
            if slot.is_existing:
                lines.append(f"{pad}{slot.name} = {get};")
            elif slot.is_reference:
                lines.append(f"{pad}auto {slot.name} = {get};")
            else:
                lines.append(f"{pad}{self._ty(slot.type)} {slot.name} = {get};")
        return "\n".join(lines)
