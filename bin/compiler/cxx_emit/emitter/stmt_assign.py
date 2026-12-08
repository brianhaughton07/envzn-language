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
        # DEAD-CANDIDATE 2026-10-29 — analyze/opaque_calls rewrites a typed handle stored into an
        # `opaque` inside UNSAFE into `opaque[H]->wrap(h)` before run 2, so this branch
        # no longer sees one, and `_opq_wrap` is gone. Remove after a clean full run.
        # # `opaque o = f` / `opaque o := f` inside UNSAFE: the declaration wraps the
        # # typed C handle exactly as the assignment `o = f` does (I.I.viii (c.i);
        # # translate/REQUEST_opaque_move.md, item 2).
        # if self._in_unsafe and s.init is not None:
        #     _wrap = self._handle_pointee(s.type, s.init)
        #     if _wrap is not None:
        #         return (f"{pad}{self._ty(s.type)} {decl} = "
        #                 f"ENVZN::_opq_wrap<{_wrap}>({self.emit_expr(s.init)});")
        # Slice B (DESIGN_QUEUE #12): concrete-type RECOVERY downcast. The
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
                # Phase 3b: REFERENCE recovery (`REFERENCE C r =@ a`) — a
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
            # lowered to a pointer. emit/emitter.py:4925. Record the name: a later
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
            # Method-body `CONSTANT <type> <name> = <literal>` (Bug #97) — same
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
                # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
                # return (f"{pad}static constexpr ENVZN::_ValueArrayConst<"
                #         f"{elem_cpp}, {n}> {name} = {{{{ {elems} }}}};")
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
                return f"{pad}static const String {name}{{{lit}, {len(cells)}}};"
                # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
                # return (f"{pad}static const String {name}"
                #         f"{{ENVZN::_ValueArray<char32_t>{{{rhs}}}}};")
            rhs = self._emit_constant_value(s.init, t)
            return f"{pad}static constexpr {self._ty(t)} {name} = {rhs};"
        # truly-bare decl (no initializer, VALUE kind) → default-constructed, no
        # `= {}` (bin's vardecl-default / vardecl-value-class-default,
        # emit/emitter.py:5135/5122): an array relies on the EvArray default ctor,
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
        # A fixed `T[M,N]` is C's array of its cells (§6). Its implicit allocation
        # declares them value-initialized, `Tc name[n]{}`: every cell is zero at the
        # allocation (EMPTY, §7), as a fixed `T[N]`'s are above.
        if (
            isinstance(s.init, ir.IrNdAlloc)
            and s.type is not None
            and s.type.kind is TypeKind.FIXED_NDARRAY
        ):
            return f"{pad}{self._ty(s.type)} {decl}{{}};"
        # DEAD-CANDIDATE 2026-11-05 — the view switch: build_ir copies a value into a fixed array with copyInto. Remove after a clean full run:
        # # Any other value — a copy, a clone, a cell-wise `p * q` — is the zeroed cells
        # # filled from it, one owning copy per cell (C's array has no copy-init).
        # if (s.init is not None and s.type is not None
        #         and s.type.kind is TypeKind.FIXED_NDARRAY):
        #     return (f"{pad}{self._ty(s.type)} {decl}{{}};\n"
        #             + self._fixed_nd_store(pad, decl, s.init, s.type))
        # storage-shorthand capacity init: `char32[] b := CREATE(16)` → the value-
        # array's own ctor with the capacity hint (`EvArray<char32_t>(16)`), NOT the
        # element type's. emit/emitter.py:5005 (vardecl-storage-capacity, Bug #108).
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
        # into T's storage shape via `_ev_adopt_clone<T>`. emit/emitter.py:5027.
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
        # the interface itself). emit/emitter.py:5280 (vardecl-interface-upcast-call).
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
        # never a move-out (Brian, 2026-06-18; epm `String fn := pkg.fieldNames[f]`).
        # IrMultiIndex is here for the N-D clone read `String c := a[i,j]`
        # (I.J.i(q): "Reading an object cell binds a reference or takes a CLONE").
        # A cell read is an accessor, never a move-out — same rule as 1-D — and
        # without this the emit is a bare copy-init from a move-only `_ev_unique`,
        # which clang rejects (deleted copy ctor).
        # An `Array[T]` subscript is a pipe-XOR producer whatever binds it, so a
        # primitive's plain `=` also has to take the success slot (gh #356).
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
            # field read clones (read-and-keep; Brian Option 1).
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
            # `Widget[] b := a` MOVES the array (Brian, 2026-09-23) — the
            # analyzer stamped the verdict and poisoned `a`. It used to copy.
            rhs = f"std::move({rhs})"
        # A REFERENCE-returning init (`b->value()` → `const T*`) bound to a VALUE
        # LHS derefs the raw pointer: `int32 v := b->value()` → `*(b->value())`.
        elif self._returns_ref_value(s.init) and not self._ref_shaped(s.type):
            rhs = f"*({rhs})"
        # 2026-09-09 — `_maybe_cast_octet` restored LIVE (Phase 4d.2):
        # `IrCoerce` (ENUM_TO_INT / the octet kinds, Phase 4d.1/4d.2) carries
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
        """An `UNSAFE.HANDLE` (a `void *`) given a fresh owned object — `.b =
        c->clone()` — takes its pointer out of the `_ev_unique`: the handle holds
        it from now on and never destroys it (I.I.viii(b), gh #563)."""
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

    # DEAD-CANDIDATE 2026-10-29 — used only by the two UNSAFE auto-wrap branches above, both
    # commented out. Remove with them.
    # def _opaque_wrap_cpp(self, s):
    #     """The `cpp_pointee` (e.g. `SSL_CTX *`) when assignment `s` stores a typed
    #     FOREIGN_TYPE handle into an `opaque` — a self-field or a local — else
    #     None. Drives the `_opq_wrap` at the UNSAFE boundary (caller gates on
    #     `_in_unsafe` + `op == "="`). The handle may be any typed expression: a
    #     FOREIGN call result (TLSSocket's `.ssl = FOREIGN::SSL_new(...)`) or a
    #     typed local filled through an out-param (`.db = handle`, sqlite3_open_v2)
    #     — I.I.viii (c.i)/(d). Until 2026-10-19 only the call form wrapped, and a
    #     local reached clang as a plain `=` (E9028)."""
    #     ft = getattr(s, "target_type", None)
    #     if ft is None and getattr(s, "self_root", False):
    #         owner = getattr(self, "_cur_owner", None)
    #         if owner is not None:
    #             for f in owner.fields:
    #                 if f.name == s.name:
    #                     ft = f.type
    #                     break
    #     return self._handle_pointee(ft, s.value)
    # def _handle_pointee(self, target_t, value):
    #     """The `cpp_pointee` of `value` when it is a typed FOREIGN_TYPE handle
    #     stored into an `opaque` target — else None. Shared by the assignment
    #     (`o = f`) and the declaration (`opaque o = f`)."""
    #     if target_t is None or not (self._type_name(target_t) == "opaque"
    #                                 or target_t.kind is TypeKind.FOREIGN_OPAQUE):
    #         return None
    #     vt = getattr(value, "type", None)
    #     if vt is not None and vt.kind is TypeKind.FOREIGN_CONCRETE:
    #         info = self.u.foreign_types.get(vt.decl)
    #         return info.cpp_pointee if info is not None else None
    #     return None
    def _subscript_deep_copy(self, e):
        """The deep-copy of an array subscript element, or None when a plain copy
        suffices. `:=`/`=` from `arr[i]` establishes ownership by CLONING the
        array-OWNED element — the subscript is a read accessor, never a move-out
        (Brian, 2026-06-18). The collection's TEMPLATE qualifier constrains the
        element to Cloneable-or-primitive, so `_ev_duplicate` (owning handle →
        clone the pointee; primitive/value-class → copy) always resolves. Only an
        OWNING (class/interface/type-param) element needs it; a primitive/value-
        class cell plain-copies (→ None). value-array → `_ev_duplicate(recv.data()
        [i])` (the const accessor, available on a borrowed/const array too, where
        `mutable_data()` is not — epm); Array[T] wrapper → clone the pipe-XOR
        success-slot referent."""
        ot = getattr(e.obj, "type", None)
        if ot is not None and ot.kind is TypeKind.REFERENCE:
            ot = ot.inner
        if isinstance(e, ir.IrProvenReadAt):
            # a proven cell (#19) is read in place, so an owning element clones as
            # the checked one does
            el = ot.inner if ot is not None else None
            if el is None or el.kind not in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.TYPE_PARAM,
            ):
                return None
            return f"ENVZN::_ev_duplicate({self._e_IrProvenReadAt(e)})"
        # #31 N-D object cell — `String c := a[i,j]`. The cell is reached through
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
            # read, its guard build_ir's (#19) — a native cell or C's cells alike.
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
                # clang rejects (gh #356: `int64 v = s[i]` on Array/Stack).
                return f"(*{self._slot_ptr(e)})"
            return f"ENVZN::_ev_duplicate(*{self._slot_ptr(e)})"
        return None

    def _is_owning_self_field_ref(self, e) -> bool:
        """A bare implicit-self OWNING field read (`compilerSetting`, lowered to an
        IrVarRef binding=SELF_FIELD over an `_ev_unique<T>`-stored field). `:=` from
        it into a local clones (the instance keeps the field). A REFERENCE field
        reads as a raw pointer (REFERENCE kind) — excluded by the non-wrapper
        class/interface/type-param gate."""
        if not (isinstance(e, ir.IrVarRef) and e.binding is ir.Binding.SELF_FIELD):
            return False
        t = getattr(e, "type", None)
        return (
            t is not None
            and not t.is_wrapper
            and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.TYPE_PARAM)
        )

    def _s_IrAssign(self, s, indent):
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
            # `(*m) = 99` (bin), not `m = 99` (int → pointer). Not for a `=@`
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
            # reference-source lowering). emit/emitter.py:5516.
            _rhs = self.emit_expr(s.value)
            if self._lens_widens(getattr(s, "target_type", None), getattr(s.value, "type", None)):
                _rhs = f"ENVZN::_ev_as_lens({_rhs})"
            return f"{pad}{lhs} = {_rhs};"
        # `.f = ""` on an owning String FIELD resets the handle (gh #367). A String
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
        # .remove's `removedKey := cloneKeyAt(idx)` does not (#76, flag-on).
        _vt = getattr(s.value, "type", None)
        if (
            isinstance(s.value, ir.IrCall)
            and _vt is not None
            and _vt.kind is TypeKind.VALUE_CLASS
            and not _vt.is_wrapper
            and self._call_result_is_adopted(s.value)
        ):
            rhs = f"std::move(*{rhs})"
        # 2026-09-09 — restored LIVE (Phase 4d.2, see the Let arm above): a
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
            # from a local is — the array is move-only (§19.2) and its copy may be
            # deleted outright (an element with no `clone()`).
            return f"{pad}{lhs} = std::move({rhs});"
        # DEAD-CANDIDATE 2026-10-29 — analyze/opaque_calls rewrites a typed handle stored into an
        # `opaque` inside UNSAFE into `opaque[H]->wrap(h)` before run 2, so this branch
        # no longer sees one, and `_opq_wrap` is gone. Remove after a clean full run.
        # # V1 Part E: inside UNSAFE, assigning a typed FOREIGN-handle return into an
        # # `opaque` self-field auto-wraps it (`_opq_wrap<SSL_CTX *>(...)`) — the
        # # symmetric counterpart to the auto-peek on a FOREIGN arg. The opaque field
        # # is the confinement-legal carrier of the C pointer across calls (first-gen
        # # emitter.py:5758).
        # if self._in_unsafe and s.op in ("=", ":="):
        #     _wrap = self._opaque_wrap_cpp(s)
        #     if _wrap is not None:
        #         return f"{pad}{lhs} = ENVZN::_opq_wrap<{_wrap}>({rhs});"
        # `ci := ri->clone()` — a `:=` from a parametric Self-returning clone (raw
        # `T*`) on a type-param receiver narrowed by `WHEN T IMPLEMENTS Cloneable`.
        # Adopt the raw clone into T's storage shape via `_ev_adopt_clone<T>` (no
        # viable `=` between raw `Path*` and `_ev_unique<Path>` otherwise). Mirrors
        # the IrLet vardecl-adopt; port of bin's assign-parametric-adopt-clone
        # (emit/emitter.py:5547).
        adopt = self._parametric_adopt_tparam(s.value) if s.kind is ir.AssignKind.DEEP else None
        if adopt is not None:
            return f"{pad}{lhs} {s.op} _ev_adopt_clone<{adopt}>({rhs});"
        # `value := .data[i]` — a `:=` from an array subscript. The subscript is a
        # READ accessor that yields a REFERENCE to the array-OWNED element; `:=`
        # establishes ownership = a DEEP-COPY (clone), NEVER a move-out (the
        # subscript is not a remove — Brian, 2026-06-18). This clones a borrowed/
        # const cell too (epm `String fn := pkg.fieldNames[f]`), where the old
        # `mutable_data()` move-out wasn't even available.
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
        # copy, never move it out (Brian Option 1, 2026-06-18; epm Builder). A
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
            # `q := p` on arrays MOVES p (Brian, 2026-09-23); the analyzer stamped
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
            # `.key := k` where `k` is a BARE type-param param — i.e. a BORROW
            # (gh #151). The caller keeps its value, so this cannot move; it is a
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
                # Bug #119(a): a owning param lowered `const T&` (the INIT heap-class
                # convention) can't be std::move'd directly — `std::move` on a const
                # ref yields a const rvalue that binds to the deleted copy-assign. The
                # ownership contract says the caller surrendered ownership, so const_cast to
                # a mutable rvalue and move the pointer out. emit/emitter.py:5918.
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
            # not String-specific. emit/emitter.py:5900 (self-assign-constref-clone).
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
        """A write into a `C.*` array cell (`sizes[i] = n`): the Envzn integer is
        converted into the C width with the same range check a `C.*` FOREIGN
        argument gets (I.D.x), never C++'s silent truncation — a `C.mode_t` cell is
        narrower than the `uint64` an element read yields (2026-11-02). None for any
        other cell."""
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
        """`recv[idx] = rhs`. On a native array behind the switch gate the target is
        the GROWING write, and the store is built here from the value the branches
        below produce as two statements in one block: the INDEX into a temp, then
        the write `recv[temp] := value` — the value read (or moved) into a local,
        then the growth, then the store. The value is taken before the
        block can grow: as an lvalue it was read after (C++17 sequences `=`'s right
        operand first, but an lvalue is converted at the store), so
        `.data[i + n] = .data[i]` read the block the growth had freed. And the index
        is computed before the value is taken: this write used to be an
        immediately-invoked C++ lambda whose by-value ARGUMENT was the value, so
        `got[o->at()] := o` moved `o` before the body read `o->at()` — a null read
        (epm `build --jobs`, 2026-11-17)."""
        tgt = s.target
        # The growing write is the one whose coordinate build_ir guarded NON_NEGATIVE
        # (#19); a proven target is its own node (IrProvenReadAt / IrProvenWriteAt).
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
        # or past the old length (its zero bytes are not a value of it; §5
        # zero_is_empty, §14.2c, I.J.vi), and so is each slot of a gap the write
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
        # `recv[idx] = rhs` — the LHS subscript is the assignable lvalue / HWM
        # write-proxy (same _e_IrIndex form); the RHS goes through emit_expr (so a
        # value-array operand picks up its static_cast via _emit_value_operand).
        # emit/emitter.py:_emit_stmt_IndexedAssignStmt.
        #
        # `:=` (DEEP) carve-outs, keyed on the cell element type (target.type) and
        # the RHS shape — mirror bin's op==":=" branches:
        #   - class cell + VarRef → `lhs = std::move(rhs);` — a cell `:=` MOVES the
        #     source in (gh #467). Only a BORROWED source would need a deep copy, and
        #     E6040 refuses `:=` out of a REFERENCE before it gets here.
        #   - non-class cell (parametric T[] / dep class) + VarRef →
        #     `lhs = std::move(rhs);`  (kernel clone-into-local-then-`:=` idiom, Bug #72).
        # All other shapes (CREATE / literal / slot-to-slot IndexExpr, and every
        # VALUE `=`) fall through to the default `lhs = rhs;` — the literal/CREATE
        # wrapping happens inside emit_expr, and `_ObjectArray::_Ref` carries the
        # slot-relocate move overload so `arr[0] := arr[2]` lowers straight.
        pad = " " * indent
        c_abi_value = self._c_abi_cell_value(s)
        # C3-fill (#19, IrProvenWriteAt): a proven write into storage `CREATE(n)`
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
        # proxy in favour of emitter-owned subscript lowering is plan item E8, a
        # separate change.
        # A native array's subscript TARGET is the growing write (§19.2); every
        # other subscript of it reads, checked.
        self._native_write_target = True
        try:
            lhs = (
                self._e_IrMultiIndex(s.target)  # #31 ND `a[i,j] := v`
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
            # e.g. `_ev_unique<CollisionNode>` instead of `CollisionNode<K,V>`). 2026-06-24.
            is_value_cell = tgt is not None and tgt.kind is TypeKind.VALUE_CLASS
            elem_class = nm if (nm in self._module_class_names() and not is_value_cell) else None
            # `:=` into an object cell RELOCATES (E5025, I.J.i(d)): the source is owned
            # and moves. Only a BORROWED source (a const-ref or borrowed class param,
            # not a move param) cannot be moved from, so only it is deep-copied.
            # Before gh #467 this arm cloned every source whose element was a class of
            # the current module. That was invisible inside `Array.append` while its
            # element was a template parameter; once #76 made every instance concrete,
            # every `Array[Class].append` deep-copied the value it owned.
            borrowed = (
                s.value.name in self._cur_const_ref_params
                or s.value.name in self._cur_borrowed_class_params
            )
            if elem_class is not None and borrowed and s.value.name not in self._cur_move_params:
                from .call_args import _spelled

                elem_class = _spelled(tgt.head.decl) if tgt.head.decl is not None else elem_class
                return f"{pad}{lhs} = _ev_unique<{elem_class}>(ev_clone(_ev_self({self.emit_expr(s.value)})));"
            return f"{pad}{lhs} = std::move({self.emit_expr(s.value)});"
        if c_abi_value is not None:
            return f"{pad}{lhs} = {c_abi_value};"
        return f"{pad}{lhs} = {self.emit_expr(s.value)};"

    def _lens_check(self, s, pad) -> str:
        """The run-time check of an unproven narrowing (`checked`, stamped by
        verify/recovery_flow; LENS_LOWERING_DESIGN.md Q15–Q19), or "". It runs
        before the move, so on a mismatch the source still owns the object; an
        EMPTY source skips it and narrows to EMPTY. A class-held source asks its
        tag; an interface-held one cannot reach the tag until Phase 2, so it asks
        `dynamic_cast` (Brian, 2026-11-09)."""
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
            # Phase 2: an interface-held object is at its own address, tag first.
            cond = f"!::ev_is(::ev_tag_of({ptr}), &{raw}::_ev_type)"
            have = f"::ev_tag_of({ptr})"
            # DEAD-CANDIDATE 2026-11-09 — the RTTI check (Phase 1's interface case).
            # Remove after a clean full-suite run:
            #     cond = f"dynamic_cast<const {raw}*>({ptr}) == nullptr"
            #     have = "nullptr"
        else:
            cond = f"!::ev_is(({ptr})->_classname, &{raw}::_ev_type)"
            have = f"({ptr})->_classname"
        return (
            f"{pad}if (({ptr}) != nullptr && {cond}) "
            f"{{ ENVZN::_ev_lens_mismatch({have}, &{raw}::_ev_type); }}"
        )

    def _narrowed_move(self, value, target_t):
        """The move of a narrowed runtime-`WHEN` subject into an owning slot, or
        None. Inside `WHEN held IS C` the subject reads as the narrowed RAW
        pointer `_ev_narrow_held`, which owns nothing — `std::move` of it was a
        pointer clang could not assign to `_ev_unique<C>`. The ownership moved is
        the ORIGINAL handle's: release it and adopt the pointer as the slot's
        class, which the `dynamic_cast` that opened the arm proved."""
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
        # `ev_is` proved — `static_cast` (LENS_LOWERING_DESIGN §13 Phase 1).
        if self._lens_narrowed.get(value.name) and target_t.kind is TypeKind.CLASS:
            return f"_ev_unique<{raw}>(static_cast<{raw}*>(static_cast<void*>({value.name}.release())))"
        # `dynamic_cast`, not `static_cast`: the slot may be an INTERFACE the
        # subject's static interface is not related to by inheritance (a
        # cross-cast, `Cloneable` → `Named`), which only the RTTI cast can state.
        # The arm's own cast already proved it; this one cannot fail.
        # Phase 2: every lens is the object's own address, so a cross cast (an
        # interface to an unrelated interface) goes through `void*`; the arm's own
        # `ev_is` proved it.
        return f"_ev_unique<{raw}>(static_cast<{raw}*>(static_cast<void*>({value.name}.release())))"
        # DEAD-CANDIDATE 2026-11-09 — the RTTI cross cast (Phase 2). Remove after a
        # clean full-suite run:
        #     return f"_ev_unique<{raw}>(dynamic_cast<{raw}*>({value.name}.release()))"

    def _s_IrMultiAssign(self, s, indent):
        # `a, b := f()` → `auto _ret_N = f(); T a = _EvGet<0>(_ret_N); …`.
        # emit/emitter.py:6553. Per-slot: a move-only (heap/value-class) slot
        # moves the get; an existing slot is a bare assign; a reference slot uses
        # `auto` (picks up the tuple's `T*`/`const T*`); `$?` discards.
        # (the ref-flag→handle-local registration is deferred.)
        pad = " " * indent
        tmp = f"_ret_{self._ret_n}"
        self._ret_n += 1
        # The rhs is a multi/pipe-returning call → its result is the _EvTuple, NOT
        # a class-shaped value. Emit it RAW (bypass the _ev_unique<T> class-return
        # wrap _e_IrCall would add from the primary return type) — bin emits
        # `auto _ret_N = recv->m(args)` bare. emit/emitter.py:6553.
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
