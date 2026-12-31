# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/stmt_concurrent.py — StmtConcurrentMixin — CONCURRENT / PARALLEL / SYNCHRONIZED emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir.ir_walker import child_field_names, is_ir_node


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


def _spawns_on_this_scope(node) -> bool:
    """Does:    tells whether an EvIR subtree holds a PARALLEL that spawns on the CONCURRENT
             being emitted: an IrParallel anywhere in it, except inside a nested
             IrConcurrent, whose PARALLELs spawn on that inner scope.
    When:    _s_IrConcurrent, for each top-level statement of the body, to place the
             join guard.
    Expects: node: an EvIR node.
    Returns: True when such an IrParallel is reachable without passing through an
             IrConcurrent; False otherwise (a nested IrConcurrent itself answers False).
    Mutates: nothing.
    Fails:   never.
    Errors:  TypeError from child_field_names when `node` is not a dataclass.

    It walks the fields ir_walker.child_field_names names (the walkers' published
    contract) rather than ir_walker.iter_nodes, because the walk must stop at a nested
    IrConcurrent, and iter_nodes cannot be pruned. A lowering choice (where a guard goes),
    not a legality decision.
    """
    if isinstance(node, ir.IrParallel):
        return True
    if isinstance(node, ir.IrConcurrent):
        return False
    for name in child_field_names(type(node)):
        v = getattr(node, name)
        for x in v if isinstance(v, tuple) else (v,):
            if is_ir_node(x) and _spawns_on_this_scope(x):
                return True
    return False


class StmtConcurrentMixin(_MixinBase):
    def _s_IrConcurrent(self, s, indent):
        """Does:    emits a CONCURRENT block: a C++ block holding a stack `_ev_task_scope`,
                 the body (whose PARALLELs spawn on that scope), then
                 `join_and_propagate()`, which joins every task and rethrows the first
                 task exception on this thread.
        When:    lower_stmt's IrConcurrent entry, through emit_stmt.
        Expects: s: the IrConcurrent. indent: the block's indentation in spaces.
        Returns: the block's C++ text; the body line is left out when the body emits
                 nothing. After each top-level body statement that spawns on this scope
                 comes an `_ev_scope_join_guard` over the scope (gh #753).
        Mutates: self._scope_n, advanced to name the scope `__ev_scope_<n>`; pushes that
                 name on self._scope_stack for the body and pops it afterwards, even when
                 the body raises. self._join_guard_n, advanced once per join guard.
        Fails:   never.
        Errors:  none of its own; an error emitting the body propagates.
        """
        # CONCURRENT { … } → a block with a stack `_ev_task_scope` guard. Nested
        # PARALLELs spawn on it. At the end of the body we emit
        # `scope.join_and_propagate()`, which joins every spawned task and then
        # rethrows the first task exception (if any) on this thread — so a PANIC
        # inside a PARALLEL propagates OUT of the CONCURRENT scope like a normal
        # throw. The guard's dtor is a noexcept join-only safety net for the
        # exceptional exit path (it cannot rethrow).
        #
        # That safety net runs too late on its own: the scope is declared before the
        # body, so its destructor runs AFTER every body local drops, and a task still
        # running reads a dropped local through its `[&]` capture (gh #753). So right
        # after each top-level statement that spawns on this scope comes a join guard,
        # `_ev_scope_join_guard`, destroyed before every local declared ahead of it; on
        # the normal path its join is a no-op.
        pad = " " * indent
        i1 = " " * (indent + 4)
        scope_var = f"__ev_scope_{self._scope_n}"
        self._scope_n += 1
        self._scope_stack.append(scope_var)
        try:
            out = [f"{pad}{{", f"{i1}ENVZN::_ev_task_scope {scope_var};"]
            # DEAD-CANDIDATE 2026-12-30 the body is emitted statement by statement, for the join
            # guards (gh #753):
            #     body = self._emit_body(s.body, indent + 4)
            parts = []
            for st in s.body:
                parts.append(self.emit_stmt(st, indent + 4))
                if _spawns_on_this_scope(st):
                    self._join_guard_n += 1
                    parts.append(
                        f"{i1}ENVZN::_ev_scope_join_guard __ev_jg_{self._join_guard_n}{{{scope_var}}};"
                    )
            body = "\n".join(parts)
            if body:
                out.append(body)
            out.append(f"{i1}{scope_var}.join_and_propagate();")
            out.append(f"{pad}}}")
            return "\n".join(out)
        finally:
            self._scope_stack.pop()

    def _s_IrParallel(self, s, indent):
        """Does:    emits a PARALLEL block as a task spawned on the innermost CONCURRENT
                 scope: it names a Task `task-<n>`, points `_ev_current_task` at it, binds
                 `currentTask`, runs the body inside try/catch (a caught exception goes to
                 the scope's `capture_failure`), then clears `_ev_current_task`.
        When:    lower_stmt's IrParallel entry, through emit_stmt.
        Expects: s: the IrParallel. indent: the statement's indentation in spaces. An
                 enclosing CONCURRENT is being emitted, so self._scope_stack is not empty.
        Returns: the `<scope>.spawn([&]() { ... });` C++ text.
        Mutates: self._task_n, advanced once. self._task_exit: this task's exit frame
                 while the body is emitted, then the enclosing one again. Adds `currentTask` to
                 self._cur_ref_var_names while the body is emitted, so the body reads it
                 with value-dot, and removes it afterwards unless it was already there.
        Fails:   never.
        Errors:  IndexError when no CONCURRENT encloses the PARALLEL: a compiler bug,
                 never a user error. An error emitting the body propagates.
        """
        # PARALLEL { … } → a task spawned on the innermost CONCURRENT scope: build
        # a named Task, set the `_ev_current_task` TLS slot, bind `currentTask`,
        # run the body in try/catch (an escaping exception → scope.capture_failure(
        # std::current_exception()); the enclosing CONCURRENT's join_and_propagate()
        # rethrows it after join), clear the slot. `currentTask` is a value reference
        # (Task&) — register it as a ref_var so the body uses value-dot.
        pad = " " * indent
        i1 = " " * (indent + 4)
        scope_var = self._scope_stack[-1]
        self._task_n += 1
        saved = "currentTask" in self._cur_ref_var_names
        self._cur_ref_var_names.add("currentTask")
        # A bare RETURN in the body ends the task (I.L.ii(d)). It must leave through
        # the task's own exit, which clears `_ev_current_task`: a C++ `return;` from
        # the lambda skipped that line (design §4.8, findings D4). _s_IrReturn emits
        # `goto <label>;` while this frame is innermost; the label is written only when
        # a RETURN used it, so a task without one emits exactly as before.
        exit_label = f"__ev_task_end_{self._task_n}"
        enclosing_exit = self._task_exit
        self._task_exit = [exit_label, False]
        try:
            body = self._emit_body(s.body, indent + 8)
            exit_used = self._task_exit[1]
        finally:
            self._task_exit = enclosing_exit
        if not saved:
            self._cur_ref_var_names.discard("currentTask")
        out = [
            f"{pad}{scope_var}.spawn([&]() {{",
            f"{i1}ENVZN::_ev_unique<ENVZN::String> __ev_task_name = "
            f'ENVZN::_string_from_utf8("task-{self._task_n}");',
            # Task's INIT is `INIT(String name)` → a `const String*` borrow since
            # the flip (it clones the name via `:=`, so the borrow is read-only and
            # the named local outlives the ctor call). Pass the handle's pointer,
            # not a move of the handle.
            f"{i1}ENVZN::Task __ev_task = ENVZN::_ev_build_value<ENVZN::Task>(__ev_task_name.get());",  # built by its INIT
            f"{i1}ENVZN::_ev_current_task = &__ev_task;",
            f"{i1}ENVZN::Task& currentTask = *ENVZN::_ev_current_task;",
            f"{i1}(void)currentTask;  // suppress unused-warning if body doesn't reference it",
            f"{i1}try {{",
        ]
        if body:
            out.append(body)
        out.append(f"{i1}}} catch (...) {{")
        out.append(f"{i1}    {scope_var}.capture_failure(std::current_exception());")
        out.append(f"{i1}}}")
        if exit_used:
            # Jumping OUT of a try block is legal C++, and every scope it leaves runs
            # its destructors (a SYNCHRONIZED guard releases its lock).
            out.append(f"{i1}{exit_label}:;")
        out.append(f"{i1}ENVZN::_ev_current_task = nullptr;")
        out.append(f"{pad}}});")
        return "\n".join(out)

    def _s_IrSynchronized(self, s, indent):
        """Does:    emits a SYNCHRONIZED block: a C++ block holding an `_ev_lock_guard` over
                 the target Mutex's `native` field, which releases the lock on every exit
                 path, then the body.
        When:    lower_stmt's IrSynchronized entry, through emit_stmt.
        Expects: s: the IrSynchronized; `s.mutex` is the target expression. indent: the
                 block's indentation in spaces.
        Returns: the block's C++ text. The receiver is spelled by _recv_form (`m->native`,
                 `m.native`, or a self-field chain).
        Mutates: self._sync_n, advanced to name the guard `__ev_sync_<n>`.
        Fails:   never.
        Errors:  none of its own; an error from _recv_form or the body propagates.
        """
        # SYNCHRONIZED(target) { … } → a block holding an `_ev_lock_guard` over the
        # target Mutex's `native` field; the guard releases on every exit path.
        # The target's receiver shape (owning local `m->native`, param `m.native`,
        # self-field chain `this->a->b->native`) comes from _recv_form.
        pad = " " * indent
        i1 = " " * (indent + 4)
        guard = f"__ev_sync_{self._sync_n}"
        self._sync_n += 1
        recv, sep = self._recv_form(s.mutex)
        out = [f"{pad}{{", f"{i1}ENVZN::_ev_lock_guard {guard}({recv}{sep}native);"]
        body = self._emit_body(s.body, indent + 4)
        if body:
            out.append(body)
        out.append(f"{pad}}}")
        return "\n".join(out)
