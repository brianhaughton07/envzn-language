# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/stmt_return.py — StmtReturnMixin — RETURN / ASSERT / EXPR / trivial-statement emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir
from compiler.cxx_emit import type_lowering as tl


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


# Array slot kinds whose local is moved into a slot-return tuple rather than copied.
_ARRAY_SLOT_KINDS = (TypeKind.ARRAY, TypeKind.SSO_ARRAY, TypeKind.NDARRAY)


class StmtReturnMixin(_MixinBase):
    def _s_IrReturn(self, s, indent):
        """Does:    emits a RETURN.
        When:    lower_stmt's IrReturn entry, through emit_stmt.
        Expects: s: the IrReturn; `s.value` may be None. indent: its indentation in
                 spaces. The emitter's current-method state (_cur_slots,
                 _cur_ret_reference, _cur_ret_class_shaped, _cur_ret_narrowed_type) is
                 set by emit_method.
        Returns: the C++ statement. Inside a PARALLEL body (self._task_exit set), a
                 `goto` to the task's exit, which it marks used. In a slot-returning method, _emit_slot_return's
                 tuple; a bare `return;` with no value; in a REFERENCE-returning method,
                 the referent as lowered. In a class-shaped (`T*`) method: an
                 owning self-field is cloned, never released (a release would steal the
                 field); a value-class call result already adopted into a handle
                 releases it; a value-class value is heap-allocated with
                 `new T(std::move(v))`; a self-delegate call returning an interface is
                 re-wrapped by the narrowed return type; anything else
                 releases its handle through `_ev_as_lens`. Otherwise the plain value.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the value propagates.
        """
        pad = " " * indent
        if self._task_exit is not None:
            # A RETURN in a PARALLEL body ends the task (I.L.ii(d)); the analyzer refused
            # any value (E2077). Leave through the task's exit, which clears
            # `_ev_current_task`, never by the method's return shape.
            self._task_exit[1] = True
            return f"{pad}goto {self._task_exit[0]};"
        if self._cur_slots is not None:
            return self._emit_slot_return([s.value] if s.value is not None else [], pad)
        if s.value is None:
            return f"{pad}return;"
        # REFERENCE-returning method: lower the returned referent through
        # the reference-source machinery. Checked before the class-shaped (T*) case.
        if self._cur_ret_reference:
            return f"{pad}return {self.emit_expr(s.value)};"
        # class-shaped return (T*): surrender the owning handle via .release().
        # A naive `this->field.release()` on an owned-field
        # getter would STEAL the field — clone-on-read instead (the safe carve-out;
        # the other sub-cases (optional field / value-class
        # local) are deferred and surface as DIFF). [flagged: above-floor review]
        if self._cur_ret_class_shaped:
            v = s.value
            # DEAD-CANDIDATE 2026-12-14 — #710: build_ir now wraps `RETURN (.field)` of an
            # owned class field in an IrDuplicate (lower_stmt._returns_owned_self_field), so
            # the copy runs through clone() and this copy-construct arm is unreachable.
            # Remove after a clean full-suite run.
            # if (
            #     isinstance(v, ir.IrFieldRead)
            #     and isinstance(v.obj, ir.IrSelf)
            #     and v.type is not None
            #     and not v.type.is_wrapper
            #     and v.type.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            # ):
            #     cn = tl.lower_class_name(v.type, self.u)
            #     # The field access is emitted through `emit_expr`, NOT
            #     # spelled `this->{field}` here. Building it textually bypassed the
            #     # `IrFieldRead` lowering and with it BOTH of the things that
            #     # lowering does: the `_ev_lazy` wrapper that materialises `""` for
            #     # a never-assigned always-present field, and the
            #     # field/method-collision rename. `RETURN (.name)` on an
            #     # auto-initialised `String` therefore emitted `*this->name` over a
            #     # NULL handle — a raw SIGSEGV on the field the constitution
            #     # (I.E.e.i) promises is `""`, reachable from the most ordinary
            #     # accessor a developer can write.
            #     return f"{pad}return ENVZN::_ev_as_lens(make_ev_unique<{cn}>(*{self.emit_expr(v)}).release());"
            # value-class return (DynamicString/DynamicByteBuffer): the local is a
            # stack VALUE, not an owning handle — heap-allocate from it so the
            # class-shaped `T*` return type is satisfied
            # (`return new T(std::move(v))`); the caller re-wraps into the handle.
            # …except a value-class CALL result already adopted into a handle (a
            # concrete value-class method returns `T*`, which `_e_IrCall` wraps):
            # hand its pointer back. `new T(handle)` is no constructor at all — it
            # was ambiguous in `HashBucket[VPt, …].keyCloneAt` (flag-on).
            if (
                isinstance(v, ir.IrCall)
                and v.type is not None
                and v.type.kind is TypeKind.VALUE_CLASS
                and self._call_result_is_adopted(v)
            ):
                return f"{pad}return {self.emit_expr(v)}.release();"
            if v.type is not None and not v.type.is_wrapper and v.type.kind is TypeKind.VALUE_CLASS:
                cn = tl.lower_class_name(v.type, self.u)
                return f"{pad}return new {cn}(std::move({self.emit_expr(v)}));"
            # The method's return is covariant-narrowed to the concrete
            # owner (`Self*`), but a self-delegate call declared to return the
            # interface would wrap as `_ev_unique<Iface>(raw).release()` → `Iface*`,
            # clashing with the `Self*` signature. Because the delegate is a call on
            # SELF, it is narrowed to the SAME concrete owner (its raw pointer is
            # already `Self*`), so re-wrapping by the narrowed return type is sound
            # and makes the pointer type match. Scoped to the self-delegate call: an
            # arbitrary interface value is not known to be the concrete owner.
            nt = self._cur_ret_narrowed_type
            if (
                nt is not None
                and nt.kind is TypeKind.CLASS
                and isinstance(v, ir.IrCall)
                and isinstance(v.recv, ir.IrSelf)
                and v.type is not None
                and not v.type.is_wrapper
                and v.type.kind is TypeKind.INTERFACE
            ):
                base = tl.lower_class_name(nt, self.u)
                return f"{pad}return ENVZN::_ev_as_lens(_ev_unique<{base}>({self._emit_call_raw(v)}).release());"
            # The declared return may be a lens of the value's class (an
            # interface, a parent): no C++ base relates them; the analyzer proved
            # the widening, and it is the object's own address (X25).
            return f"{pad}return ENVZN::_ev_as_lens({self.emit_expr(v)}.release());"
        # Plain value return: value-consuming, so a raw-pointer reference (a `=@`
        # primitive reference local, a REFERENCE-returning call, a mirror accessor)
        # derefs to its value. build_ir's normalize_value_derefs
        # wraps the returned reference in the IrDeref transition upstream, so the
        # emitter just lowers what it is handed. (The REFERENCE-return and
        # class-shaped-return cases are handled above.)
        return f"{pad}return {self.emit_expr(s.value)};"

    def _s_IrMultiReturn(self, s, indent):
        """Does:    emits a multi-value RETURN as the method's slot tuple.
        When:    lower_stmt's IrMultiReturn entry, through emit_stmt.
        Expects: s: the IrMultiReturn. indent: its indentation in spaces.
        Returns: _emit_slot_return's `return _EvMakeTuple(...);` text.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError outside a multi-slot method (self._cur_slots is
                 None): a compiler bug, never a user error.
        """
        if self._cur_slots is None:
            raise NotImplementedError("multi-return outside a multi-slot method")
        return self._emit_slot_return(list(s.values), " " * indent)

    def _emit_slot_return(self, provided, pad) -> str:
        """Does:    assembles a multi- or pipe-return `_EvMakeTuple`. A single RETURN of a
                 bare slot NAME (`RETURN(t)`) fills every slot from its default-init
                 local, which the body assigned; any other values fill the slots by
                 position.
        When:    _s_IrReturn inside a slot-returning method, and _s_IrMultiReturn.
        Expects: provided: the returned IR expressions, possibly empty. pad: the
                 indentation text.
        Returns: the `return _EvMakeTuple(...);` text. A slot not filled by position
                 reads its local. A class, interface, value-class, type-param or GROUP
                 slot is wrapped in std::move either way; an array slot (1-D or N-D; a
                 fixed array is never a return, E2041) read from its local is moved too.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when self._cur_slots is None: a compiler bug, never a user
                 error. An error emitting a value propagates.
        """
        # `coerce_pass` never wraps a multi/pipe-return value (no
        # per-slot type exists to gate against — see coerce_pass.py's
        # IrMultiReturn arm), so `provided[0]` is never an IrCoerce today; the
        # peel is defensive only, in case that scope widens later.
        slots = self._cur_slots
        assert slots is not None  # a slot RETURN only occurs inside a slot-returning method
        slot_names = {nm for nm, _, _ in slots}
        override = {}
        if not (
            len(provided) == 1
            and isinstance(self._peel_coerce(provided[0]), ir.IrVarRef)
            and self._peel_coerce(provided[0]).name in slot_names
        ):
            override = {i: e for i, e in enumerate(provided)}
        parts = []
        for i, (nm, t, _is_ref) in enumerate(slots):
            val = self.emit_expr(override[i]) if i in override else nm
            if t.kind in (
                TypeKind.CLASS,
                TypeKind.INTERFACE,
                TypeKind.VALUE_CLASS,
                TypeKind.TYPE_PARAM,
                TypeKind.GROUP,
            ):
                val = f"std::move({val})"
            elif i not in override and t.kind in _ARRAY_SLOT_KINDS:
                # The slot's own local ends here, so it is moved, never copied. A copy
                # deep-clones the array, and an N-D slot the body never assigned (a
                # failing pipe RETURN) has no axes to clone from: copying it built a
                # 0-axis array, which the N-D array refuses at run time.
                val = f"std::move({val})"
            parts.append(val)
        return f"{pad}return _EvMakeTuple({', '.join(parts)});"

    def _s_IrAssert(self, s, indent):
        """Does:    emits ASSERT / ASSERT!: when the condition is false, print the kind,
                 the `src:line` and the message, then the failure dump, then halt through
                 `_ev_assert_abort()` (flush, no CLEANUP, no unwind).
        When:    lower_stmt's IrAssert entry, through emit_stmt.
        Expects: s: the IrAssert; `s.span` may be None (line 0). indent: its indentation
                 in spaces.
        Returns: the `if (!(cond)) { ... }` C++ text; "" for a plain ASSERT in a `-prod`
                 build, which is stripped without evaluating the condition. `src` is the
                 target's module name.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the condition or message propagates.
        """
        # Programmer-error assertion — HALTS (abort without unwind) on
        # failure. Plain `ASSERT` is dev-only and STRIPPED under `-prod`;
        # `ASSERT!` (`always_on`) survives `-prod`. On failure: message +
        # `src:line`, then (instrumentation-gated) an auto SNAPSHOT + STACKTRACE,
        # then `_ev_assert_abort()` (flush + std::abort, no CLEANUP).
        # `src` is the module/artifact label (kernel emit threads the per-artifact
        # file stem; module emit uses module_name).
        if not s.always_on and self.ir.target.prod_build:
            return ""  # plain ASSERT: stripped under -prod (no condition eval)
        pad = " " * indent
        cond = self.emit_expr(s.cond)
        msg = self.emit_expr(s.message)
        src = self.ir.target.module_name
        line = s.span.line if s.span else 0
        kind = "ASSERT!" if s.always_on else "ASSERT"
        dump = self._emit_failure_dump(s, indent + 4)
        return (
            f"{pad}if (!({cond})) {{\n"
            f'{pad}    ENVZN::_ev_eputs("{kind} failed at {src}:{line}: ");\n'
            f"{pad}    ENVZN::_ev_eputs_str({msg});\n"
            f'{pad}    ENVZN::_ev_eputs("\\n");\n'
            f"{dump}"
            f"{pad}    ENVZN::_ev_assert_abort();\n"
            f"{pad}}}"
        )

    def _s_IrUnreachable(self, s, indent):
        """Does:    emits UNREACHABLE!: an always-on, unconditional halt that prints
                 `UNREACHABLE reached at src:line`, the optional message and the failure
                 dump, then calls the [[noreturn]] `_ev_assert_abort()`, so C++ knows the
                 block diverges.
        When:    lower_stmt's IrUnreachable entry, through emit_stmt.
        Expects: s: the IrUnreachable; `s.message` and `s.span` may be None. indent: its
                 indentation in spaces.
        Returns: the `{ ... }` C++ block.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the message propagates.
        """
        # UNREACHABLE! — always-on, unconditional, diverging abort. Message
        # optional. `_ev_assert_abort()` is [[noreturn]], so C++ knows the block
        # diverges (the analyzer already proved the path terminates).
        pad = " " * indent
        src = self.ir.target.module_name
        line = s.span.line if s.span else 0
        msg_part = (
            f'{pad}    ENVZN::_ev_eputs(": ");\n'
            f"{pad}    ENVZN::_ev_eputs_str({self.emit_expr(s.message)});\n"
            if s.message is not None
            else ""
        )
        dump = self._emit_failure_dump(s, indent + 4)
        return (
            f"{pad}{{\n"
            f'{pad}    ENVZN::_ev_eputs("UNREACHABLE reached at {src}:{line}");\n'
            f"{msg_part}"
            f'{pad}    ENVZN::_ev_eputs("\\n");\n'
            f"{dump}"
            f"{pad}    ENVZN::_ev_assert_abort();\n"
            f"{pad}}}"
        )

    def _s_IrExprStmt(self, s, indent):
        """Does:    emits an expression statement. A call's result is discarded, so the RAW
                 call is emitted, not the owning-handle wrap _e_IrCall adds at a binding
                 site.
        When:    lower_stmt's IrExprStmt entry, through emit_stmt.
        Expects: s: the IrExprStmt. indent: its indentation in spaces.
        Returns: the C++ statement: a bulk-memory intrinsic (System->memoryCopy) as its
                 intrinsic; a FINAL-method splice from _maybe_inline; a native array's own
                 method with an OWNING result, adopted and cast to `(void)` so what it
                 returns is released here; any other call raw; a non-call expression as
                 emitted.
        Mutates: nothing of its own; _maybe_inline may.
        Fails:   never.
        Errors:  none of its own; an error emitting the expression propagates.
        """
        # A statement-context call discards its result: emit the RAW call, not
        # the owning-handle re-wrap (`_e_IrCall` wraps class-shaped returns for
        # binding sites only — a discarded `arr.remove(0);` stays unwrapped).
        if isinstance(s.expr, ir.IrCall):
            # A void bulk-memory intrinsic (System->memoryCopy) is a statement:
            # intercept it HERE too, else it escapes to a real method call.
            mi = self._maybe_memory_intrinsic(s.expr)
            if mi is not None:
                return f"{' ' * indent}{mi};"
            sp = self._maybe_inline(s.expr, has_value=False)
            if sp is not None:
                return f"{' ' * indent}{sp};"
            if self._native_elem(
                getattr(s.expr.recv, "type", None)
            ) is not None and self._call_result_is_adopted(s.expr):
                # An OWNING result nobody binds (`arr->remove(0)` dropping what it
                # removed): adopt it into its handle so it is released here, as a
                # by-value handle would have been. A raw `T*` thrown away leaks.
                # Only a native array's own method reaches here (switch gate): any
                # other owning result is bound or discarded with `$?`.
                return f"{' ' * indent}(void){self.emit_expr(s.expr)};"
            return f"{' ' * indent}{self._emit_call_raw(s.expr)};"
        return f"{' ' * indent}{self.emit_expr(s.expr)};"

    def _s_IrBreak(self, s, indent):
        """Does:    emits BREAK: every FINALLY the jump leaves, innermost first, then
                 `break;`, or `goto _ev_brk_<label>;` for `BREAK <name>`.
        When:    lower_stmt's IrBreak entry, through emit_stmt.
        Expects: s: the IrBreak; its `label` may be absent. indent: its indentation in
                 spaces. A label lexically encloses the jump (analyze proved it, E4023).
        Returns: the C++ text, the FINALLY bodies first.
        Mutates: nothing of its own; _emit_exit_finallys may.
        Fails:   never.
        Errors:  none of its own; an error emitting a FINALLY body propagates.

        C++ runs every destructor on the way out, which is what discharges the
        unwinding rule — CLEANUP compiles to a real ~Class(), measured in P0. C++ has
        no `finally`, and a jump takes neither the exception path nor the normal-exit
        path, so without this the FINALLY is silently skipped. The unlabelled form runs
        them too.
        """
        # `BREAK <name>` → a jump to the label emitted after that block's
        # closing brace. Analyze has already proven the label lexically encloses
        # this jump (E4023), so the target always exists and always lies forward.
        # C++ runs every destructor on the way out, which is what discharges the
        # unwinding rule — CLEANUP compiles to a real ~Class(), measured in P0.
        lbl = getattr(s, "label", None)
        # Run every FINALLY this jump leaves, innermost first, BEFORE jumping.
        # C++ has no `finally` — the body is duplicated for the exception and
        # normal-exit paths, and a jump takes NEITHER, so without this it is
        # silently skipped. Applies to the UNLABELLED form too.
        fin = self._emit_exit_finallys(lbl, indent)
        if lbl:
            return f"{fin}{' ' * indent}goto _ev_brk_{self._lbl(lbl)};"
        return f"{fin}{' ' * indent}break;"

    def _s_IrContinue(self, s, indent):
        """Does:    emits CONTINUE: every FINALLY the jump leaves, innermost first, then
                 `continue;`, or `goto _ev_cnt_<label>;` for `CONTINUE <name>`,
                 which jumps to the END of that loop's body so its increment and
                 condition still run.
        When:    lower_stmt's IrContinue entry, through emit_stmt.
        Expects: s: the IrContinue; its `label` may be absent. indent: its indentation in
                 spaces.
        Returns: the C++ text, the FINALLY bodies first.
        Mutates: nothing of its own; _emit_exit_finallys may.
        Fails:   never.
        Errors:  none of its own; an error emitting a FINALLY body propagates.
        """
        # `CONTINUE <name>` → a jump to the END of that loop's body, NOT its
        # top: the loop's own increment/condition must still run.
        lbl = getattr(s, "label", None)
        fin = self._emit_exit_finallys(lbl, indent)  # rule 4 — see _s_IrBreak
        if lbl:
            return f"{fin}{' ' * indent}goto _ev_cnt_{self._lbl(lbl)};"
        return f"{fin}{' ' * indent}continue;"

    def _s_IrForeignStmt(self, s, indent):
        """Does:    emits a foreign statement's C++ text as written.
        When:    lower_stmt's IrForeignStmt entry, through emit_stmt.
        Expects: s: the IrForeignStmt; `s.cpp_text` is its C++. indent: its indentation
                 in spaces.
        Returns: the indented text.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{' ' * indent}{s.cpp_text}"

    def _s_IrDrop(self, s, indent):
        """Does:    emits an IrDrop as a comment, not code: clang's RAII does the teardown,
                 and the comment makes the drop set LLVM will owe visible and countable,
                 one `// IrDrop <name>` per line.
        When:    lower_stmt's IrDrop entry, through emit_stmt.
        Expects: s: the IrDrop. indent: its indentation in spaces.
        Returns: `// IrDrop <var>`; inside a FINAL-inline splice, whose statements are
                 joined onto one line where a `//` would comment out the rest,
                 `/* IrDrop <var> */` (unindented). Either form greps as `IrDrop <name>`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # A comment, not code: clang's RAII does the teardown. It makes the drop
        # set LLVM will owe visible and countable in the emitted C++ — one
        # `// IrDrop <name>` per line. Inside a FINAL-inline splice the statements
        # are joined onto ONE line (`({ a; b; })`), where a `//` would comment out
        # the rest of the expression, so there it is `/* IrDrop <name> */`.
        # Either form greps as `IrDrop <name>`.
        if self._inline_recv is not None:
            return f"/* IrDrop {s.var} */"
        return f"{' ' * indent}// IrDrop {s.var}"

    def _s_IrSynchRelease(self, s, indent):
        """Does:    emits an IrSynchRelease as a comment: `_ev_lock_guard` releases the
                 lock, and the comment makes each release LLVM will owe countable.
        When:    lower_stmt's IrSynchRelease entry, through emit_stmt.
        Expects: s: the IrSynchRelease. indent: its indentation in spaces.
        Returns: `// IrSynchRelease <sync_id>`; inside a FINAL-inline splice,
                 `/* IrSynchRelease <sync_id> */` (unindented).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # The same kind of comment, for the same reason: `_ev_lock_guard` releases
        # the lock, and the comment makes each release LLVM will owe countable.
        if self._inline_recv is not None:
            return f"/* IrSynchRelease {s.sync_id} */"
        return f"{' ' * indent}// IrSynchRelease {s.sync_id}"

    def _s_IrSuperInit(self, s, indent):
        """Does:    refuses to emit a SUPER INIT call as a statement.
        When:    lower_stmt's IrSuperInit entry, through emit_stmt. Not reached: the INIT
                 emitters in decl_init.py take the IrSuperInit out of the INIT body
                 before emitting it.
        Expects: s: the IrSuperInit. indent: its indentation in spaces.
        Returns: nothing; it always raises.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError, always: reaching it is a compiler bug, never a user
                 error.
        """
        raise NotImplementedError
