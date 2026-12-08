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
        """The pipe-bound call (`auto __pipe_N = <call>`). Like _emit_call_raw, but
        an implicit-self (`.m()`) receiver in a CLASS method emits `this->m(...)` —
        the pipe path qualifies SELF (emit/pipe.py:183), unlike the general
        self-call which is bare (emitter.py:3332). In a NAMESPACE there is no
        `this`: a self-call is a sibling free function, so it stays bare `m(...)`
        (matches call_core's bare self-call form)."""
        if isinstance(call, ir.IrCall) and isinstance(call.recv, ir.IrSelf) and not call.is_foreign:
            name = nm.cpp_method_name(call.callee.name)
            # PARAM-AWARE args (was a param-blind `_emit_call_arg` map): a callee
            # whose param lowers to `const T&` (force-const-ref / REFERENCE) fed a
            # handle-ABI `T*` borrow arg needs the #263 deref (`*needle`), which only
            # the param-aware path applies. `_emit_args` resolves the callee params +
            # the variadic-opaque tail exactly as the general self-call does — the
            # only reason this fast-path exists is the `this->` SELF qualification.
            args = self._emit_args(call)
            if isinstance(self._cur_owner, ir.IrNamespace):
                return f"{name}({args})"
            # Phase 3: the sibling's free function (or dispatcher) on SELF.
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
        """A plain-STATUS call bound as a pipe (gh #470) returns a bare `_EvStatus`,
        not a tuple. Its STATUS is slot 0 — a real pipe always carries a value slot
        first — so wrap it in a one-element tuple and every `_EvGet<0>` (the test,
        `$!`, `$#`) reads it like any pipe's STATUS half."""
        if s.status_slot == 0:
            return f"_EvMakeTuple({call_cpp})"
        return call_cpp

    def _s_IrPipeIf(self, s, indent):
        # Desugared pipe-call IF (emit/pipe.py:404): a scope block holding the
        # `auto __pipe_N = call;` temp + a STATUS-slot SUCCESS test, then the
        # THEN/ELSE bodies (whose $=/$!/$# are IrPipeRead over __pipe_N). Indents:
        # block at `indent`, temp+if at +4, bodies at +8.
        #
        # NEGATION: `IF NOT call()` runs its THEN on FAILURE, so the STATUS test
        # is inverted rather than the bodies being swapped — the emitted branches
        # then sit in the same order as the source, which is what a reader
        # stepping through the C++ expects. This comment used to say negated
        # pipe conditions were "deferred"; they were not deferred, they reached
        # here and had the NOT silently dropped, running both branches inverted.
        # (Fixed 2026-09-02; `negated` defaults False so all other emit is
        # byte-identical.)
        pad = " " * indent
        inner = " " * (indent + 4)
        deep = indent + 8
        leaf = f"_EvGet<{s.status_slot}>({s.temp_name}).kind == _EvStatus::StatusKind::SUCCESS"
        if getattr(s, "negated", False):
            leaf = f"!({leaf})"
        # the pipe call returns a TUPLE (consumed by _EvGet) — emit it BARE,
        # without the class-shaped owning-handle wrap _e_IrCall would add (its
        # IrCall.type is the success-slot type). emit/pipe.py _emit_pipe_call_bare.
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
        # Desugared pipe-call WHILE (emit/pipe.py:595): while(true){ auto __pipe_N=call;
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
