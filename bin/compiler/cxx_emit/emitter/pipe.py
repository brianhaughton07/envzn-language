# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/pipe.py — PipeMixin — pipe-call / pipe-IF / pipe-WHILE emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.cxx_emit import names as nm


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class PipeMixin(_MixinBase):
    def _emit_pipe_call(self, call) -> str:
        """Does:    emits the call a pipe binds (`auto __pipe_N = <call>`) like _emit_call_raw,
                 except that an implicit-self (`.m()`) receiver is qualified as SELF.
        When:    _s_IrPipeIf and _s_IrPipeWhile, for the bound call.
        Expects: call: the pipe's call, normally an IrCall; any other expression is accepted.
        Returns: for a non-FOREIGN IrCall on SELF: bare `m(args)` inside a NAMESPACE (there is no
                 `this`; a self-call is a sibling free function, as call_core spells it), the
                 sibling's free function on SELF through _self_call when _free_callee finds one
                 and no inline splice is active, else the _this_call form. Any other
                 IrCall goes to _emit_call_raw; a non-call to emit_expr.
        Mutates: nothing of its own.
        Fails:   never.
        Errors:  none of its own; an exception from argument or call lowering propagates.

        The arguments go through the parameter-aware _emit_args, not a parameter-blind map: a
        callee whose parameter lowers to `const T&` (force-const-ref / REFERENCE) fed a
        handle-ABI `T*` borrow needs the deref (`*needle`), which only that path applies.
        The general self-call is bare; the pipe path qualifies SELF, which is the only reason
        this fast path exists.
        """
        if isinstance(call, ir.IrCall) and isinstance(call.recv, ir.IrSelf) and not call.is_foreign:
            name = nm.cpp_method_name(call.callee.name)
            # PARAM-AWARE args (was a param-blind `_emit_call_arg` map): a callee
            # whose param lowers to `const T&` (force-const-ref / REFERENCE) fed a
            # handle-ABI `T*` borrow arg needs the deref (`*needle`), which only
            # the param-aware path applies. `_emit_args` resolves the callee params +
            # the variadic-opaque tail exactly as the general self-call does — the
            # only reason this fast-path exists is the `this->` SELF qualification.
            args = self._emit_args(call)
            if isinstance(self._cur_owner, ir.IrNamespace):
                return f"{name}({args})"
            # The sibling's free function (or dispatcher) on SELF.
            _fn = (
                self._free_callee(call, start=self._cur_class)
                if self._cur_class is not None and self._inline_recv is None
                else None
            )
            if _fn is not None:
                return self._self_call(name, args, fn=_fn)
            return self._this_call(name, args)
        return self._emit_call_raw(call) if isinstance(call, ir.IrCall) else self.emit_expr(call)

    def _bare_status_tuple(self, s, call_cpp: str) -> str:
        """Does:    wraps a plain-STATUS call bound as a pipe in a one-element tuple
                 (`_EvMakeTuple(...)`), so every `_EvGet<0>` (the test, `$!`, `$#`) reads its
                 STATUS like any pipe's STATUS half.
        When:    _s_IrPipeIf and _s_IrPipeWhile, on the emitted call.
        Expects: s: the IrPipeIf or IrPipeWhile. call_cpp: the call's emitted C++ text.
        Returns: the wrapped text when the STATUS sits in slot 0; `call_cpp` unchanged otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A plain-STATUS call returns a bare `_EvStatus`, not a tuple. A real pipe always carries a
        value slot first, so a STATUS in slot 0 means the plain form.
        """
        if s.status_slot == 0:
            return f"_EvMakeTuple({call_cpp})"
        return call_cpp

    def _s_IrPipeIf(self, s, indent):
        """Does:    emits a desugared pipe-call IF: a scope block holding the
                 `auto __pipe_N = call;` temp and a STATUS-slot SUCCESS test, then the THEN and
                 ELSE bodies, whose `$=` / `$!` / `$#` are IrPipeReads over the temp.
        When:    statement emit, through node_lowering's IrPipeIf entry.
        Expects: s: an IrPipeIf. indent: the block's column; the temp and the `if` sit 4 deeper,
                 the bodies 8 deeper.
        Returns: the block's C++ text. `IF NOT call()` inverts the SUCCESS test, so its THEN runs
                 on FAILURE and the branches keep their source order.
        Mutates: nothing of its own; emitting the bodies updates the emitter's per-statement
                 state (temp counters, #line dedup).
        Fails:   never.
        Errors:  none of its own; an exception from a nested lowering propagates.
        """
        # Desugared pipe-call IF: a scope block holding the
        # `auto __pipe_N = call;` temp + a STATUS-slot SUCCESS test, then the
        # THEN/ELSE bodies (whose $=/$!/$# are IrPipeRead over __pipe_N). Indents:
        # block at `indent`, temp+if at +4, bodies at +8.
        #
        # NEGATION: `IF NOT call()` runs its THEN on FAILURE, so the STATUS test
        # is inverted rather than the bodies being swapped — the emitted branches
        # then sit in the same order as the source, which is what a reader
        # stepping through the C++ expects. Dropping the NOT here would run both
        # branches inverted. `negated` defaults False.
        pad = " " * indent
        inner = " " * (indent + 4)
        deep = indent + 8
        leaf = f"_EvGet<{s.status_slot}>({s.temp_name}).kind == _EvStatus::StatusKind::SUCCESS"
        if getattr(s, "negated", False):
            leaf = f"!({leaf})"
        # the pipe call returns a TUPLE (consumed by _EvGet) — emit it BARE,
        # without the class-shaped owning-handle wrap _e_IrCall would add (its
        # IrCall.type is the success-slot type).
        call_cpp = self._bare_status_tuple(s, self._emit_pipe_call(s.call))
        parts = [
            f"{pad}{{",
            f"{inner}auto {s.temp_name} = {call_cpp};",
            f"{inner}if ({leaf}) {{",
        ]
        for st in s.then_body:
            parts.append(self.emit_stmt(st, deep))
        if s.else_body is not None:
            parts.append(f"{inner}}} else {{")
            for st in s.else_body:
                parts.append(self.emit_stmt(st, deep))
        parts.append(f"{inner}}}")
        parts.append(f"{pad}}}")
        return "\n".join(parts)

    def _s_IrPipeWhile(self, s, indent):
        """Does:    emits a desugared pipe-call WHILE: `while (true) { auto __pipe_N = call;
                 if (!SUCCESS) break; body }`, whose body reads `$=` / `$!` / `$#` as IrPipeReads
                 over the temp.
        When:    statement emit, through node_lowering's IrPipeWhile entry.
        Expects: s: an IrPipeWhile. indent: the loop's column; the temp, the break test and the
                 body sit 4 deeper.
        Returns: the loop's C++ text, with empty lines dropped. `WHILE NOT call()` loops while the
                 call fails, so its break test is the un-negated SUCCESS check.
        Mutates: nothing of its own; emitting the body updates the emitter's per-statement state
                 (temp counters, #line dedup).
        Fails:   never.
        Errors:  none of its own; an exception from a nested lowering propagates.
        """
        # Desugared pipe-call WHILE: while(true){ auto __pipe_N=call;
        # if(!SUCCESS) break; body } — body's $=/$!/$# are IrPipeRead over __pipe_N.
        pad = " " * indent
        inner = " " * (indent + 4)
        deep = indent + 4
        leaf = f"_EvGet<{s.status_slot}>({s.temp_name}).kind == _EvStatus::StatusKind::SUCCESS"
        call_cpp = self._bare_status_tuple(s, self._emit_pipe_call(s.call))
        # `WHILE NOT call()` loops while the call FAILS, so the break test is
        # the un-negated SUCCESS check; the plain form breaks on NOT-success.
        brk = leaf if getattr(s, "negated", False) else f"!({leaf})"
        parts = [
            f"{pad}while (true) {{",
            f"{inner}auto {s.temp_name} = {call_cpp};",
            f"{inner}if ({brk}) break;",
        ]
        for st in s.body:
            parts.append(self.emit_stmt(st, deep))
        parts.append(f"{pad}}}")
        return "\n".join(x for x in parts if x != "")
