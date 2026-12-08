# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/snapshot.py — SnapshotMixin — debug SNAPSHOT / STACKTRACE / failure-dump emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class SnapshotMixin(_MixinBase):
    # II.M.a SNAPSHOT / STACKTRACE and the ASSERT / UNREACHABLE! failure dump. build_ir
    # lowers each into a statement list on the node (`dump`: calls into the kernel's
    # DebugDump namespace) and this backend emits
    # that list through the ordinary statement emitter when `-debug` is on, and
    # nothing otherwise.
    # SNAPSHOT / STACKTRACE (II.M.a) ride the INSTRUMENTATION axis (`-debug`),
    # decoupled from build posture (`-prod`) by the build-mode two-axis model.
    # A default build (no `-debug`) emits nothing
    # — keeping golden byte-identical — but `-prod -debug` (the "observable
    # release" / profiling cell) IS now active: optimized AND instrumented.
    def _debug_stmts_active(self) -> bool:
        """Does:    gates II.M.a SNAPSHOT / STACKTRACE, the failure dump and the per-method frame
                 guard: they emit whenever instrumentation (`-debug`) is on, INDEPENDENT of
                 posture (`-prod`).
        When:    _s_IrSnapshot, _emit_failure_dump, _s_IrStacktrace, and _frame_guard.
        Expects: nothing; reads the IR target's `debug_build`.
        Returns: True when the build is `-debug`, else False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        This makes the profiling cell (`-prod -debug`) reachable. A default build (no
        `-debug`) still emits nothing, so golden stays byte-identical; only the `-prod -debug`
        cell changes.
        """
        return self.ir.target.debug_build

    def _s_IrSnapshot(self, s, indent):
        """Does:    emits II.M.a SNAPSHOT as the node's `dump` (a header line, then every in-scope
                 binding, as build_ir lowered them) inside its own `{ }` block.
        When:    the statement dispatch, through node_lowering's IrSnapshot entry.
        Expects: s: an IrSnapshot whose `dump` is a statement list. indent: the block's column.
        Returns: the block's C++ text; just the braces and comment when `dump` emits nothing;
                 "" unless `-debug`, so a default build stays byte-identical.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   returns "" when instrumentation is off.
        Errors:  none of its own; an error emitting a dump statement propagates.
        """
        if not self._debug_stmts_active():
            return ""
        pad_i = " " * indent
        body = self._emit_body(s.dump, indent + 4)
        return f"{pad_i}{{  // SNAPSHOT" + (f"\n{body}" if body else "") + f"\n{pad_i}}}"

    def _emit_failure_dump(self, s, indent) -> str:
        """Does:    emits the scope + STACKTRACE that an ASSERT / ASSERT! / UNREACHABLE! prints
                 just before the program stops: the node's `dump`, under `-debug` only
                 (it fires in `-prod -debug` too).
        When:    _s_IrAssert and _s_IrUnreachable, which splice it between lines.
        Expects: s: an IrAssert or IrUnreachable whose `dump` is a statement list. indent: the
                 column of the dump's statements.
        Returns: the dump's C++ text ending in a newline; "" when it is empty or when
                 instrumentation is off.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   returns "" when instrumentation is off.
        Errors:  none of its own; an error emitting a dump statement propagates.
        """
        if not self._debug_stmts_active():
            return ""
        body = self._emit_body(s.dump, indent)
        return body + "\n" if body else ""

    def _s_IrStacktrace(self, s, indent):
        """Does:    emits II.M.a STACKTRACE as the node's `dump`: the lexical LABEL chain when
                 inside one, then the shadow stack.
        When:    the statement dispatch, through node_lowering's IrStacktrace entry.
        Expects: s: an IrStacktrace whose `dump` is a statement list. indent: the statements'
                 column.
        Returns: the dump's C++ text; "" unless `-debug`.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   returns "" when instrumentation is off.
        Errors:  none of its own; an error emitting a dump statement propagates.
        """
        if not self._debug_stmts_active():
            return ""
        return self._emit_body(s.dump, indent)
