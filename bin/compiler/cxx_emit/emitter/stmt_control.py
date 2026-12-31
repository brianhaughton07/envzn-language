# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/stmt_control.py — StmtControlMixin — IF / loop / MATCH / TRY / block control flow.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir

from compiler.cxx_emit import type_lowering as tl


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


@lru_cache(maxsize=None)
def _emit_root_for(path: str) -> str:
    """Does:    finds the tree root a source path should be reported relative to.
    When:    _source_rel, for a PANIC's embedded source path.
    Expects: path: a source path, absolute or relative to the working directory.
    Returns: the nearest ancestor directory that holds a `bin/` directory; "" when none
             does or the path cannot be resolved.
    Mutates: nothing; results are cached per path (lru_cache).
    Fails:   returns "" as above.
    Errors:  never; a resolve failure is caught.

    Anchored on a sibling `bin/` directory, which marks the root in BOTH layouts the
    compiler sees: the internal repo, and the flat public bundle, which puts `bin/` at
    its root too.
    """
    try:
        p = Path(path).resolve()
    except Exception:
        return ""
    for anc in p.parents:
        if (anc / "bin").is_dir():
            return str(anc)
    return ""


def _source_rel(path: str) -> str:
    """Does:    makes a PANIC's embedded source path ROOT-RELATIVE.
    When:    _s_IrPanic, for the thrown error's `siteFile`.
    Expects: path: the span's file path, or "".
    Returns: a module-qualified location (`ENVZN:Array.ev`) unchanged; otherwise the path
             relative to _emit_root_for's root, with `/` separators; "" for "";
             the path unchanged when no root is found (a module built outside any tree),
             which is no worse than before, or when the relative path cannot be made.
    Mutates: nothing.
    Fails:   returns the path unchanged as above.
    Errors:  never; a failure making the relative path is caught.

    The span carries whatever path the compiler was invoked with, and that path is
    compiled into the artifact as data. Two consequences, both real:

      * NON-DETERMINISTIC EMIT. `make kernel` passes an absolute `$(EV_ROOT)/kernel`
        while the golden harness passes a relative one, so the same sources produced
        different bytes depending on invocation. `golden_normalize.py` rewrites `#line`
        paths but cannot see a string literal embedded as data, so golden could not
        referee it either.
      * A PATH LEAK INTO A SHIPPED BINARY. `/Users/<name>/...` compiled into an artifact
        a user receives — the same class as the pre-publish payload audit, one layer
        down.
    """
    if not path:
        return ""
    from compiler.common.spans import is_module_location

    if is_module_location(path):
        return path  # `ENVZN:Array.ev` already names no machine
    root = _emit_root_for(path)
    if not root:
        return path
    try:
        return os.path.relpath(Path(path).resolve(), root).replace(os.sep, "/")
    except Exception:
        return path


def _u32_array_literal(text: str) -> str:
    """Does:    spells a Python string as a `char32[]` literal (the `NativeArray[char32]`
             instance), the form the emitter stamps into the compiler-injected
             Error.siteFile at a throw site (I.M.ii).
    When:    _s_IrPanic.
    Expects: text: the string, possibly "".
    Returns: expr_literal.native_char32_literal's C++ text for it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from .expr_literal import native_char32_literal

    return native_char32_literal(text)


class StmtControlMixin(_MixinBase):
    def _s_IrIf(self, s, indent):
        """Does:    emits an IF as a C++ `if` / `else if` / `else` chain, one clause per IR clause.
        When:    the statement dispatch, through node_lowering's IrIf entry.
        Expects: s: an IrIf with at least one clause. indent: the chain's column.
        Returns: the chain's C++ text; an empty body leaves no blank line.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   never.
        Errors:  none of its own; an error emitting a condition or body propagates.
        """
        pad = " " * indent
        out = []
        for i, cl in enumerate(s.clauses):
            kw = "if" if i == 0 else "} else if"
            out.append(f"{pad}{kw} ({self._emit_cond(cl.cond)}) {{")
            out.append(self._emit_body(cl.body, indent + 4))
        if s.else_body is not None:
            out.append(f"{pad}}} else {{")
            out.append(self._emit_body(s.else_body, indent + 4))
        out.append(f"{pad}}}")
        return "\n".join(x for x in out if x != "")

    def _emit_fill_after(self, s, pad) -> str:
        """Does:    after a loop whose writes went through `_ev_write_proven_at` (C3-fill), sets
                 each filled array's length: once, not once per element.
        When:    _s_IrLoop_form, after a FOR_RANGE or C-style loop.
        Expects: s: the IrLoop; its `fill_after` holds (array, count) pairs, each array a local
                 runtime `T[]` (loop_elision `_rule_c3_fill` proves no other kind). pad: the
                 loop's indentation.
        Returns: one `ENVZN::_ev_arr_set_filled(...)` line per pair, each led by a newline; ""
                 when there are none. A REFERENCE-typed array is dereferenced first.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an operand propagates.
        """
        out = []
        # C3-fill proves only a local runtime `T[]` (loop_elision `_rule_c3_fill`), so
        # every filled array is a native one.
        for d, c in getattr(s, "fill_after", ()):
            recv = self.emit_expr(d)
            if d.type.kind is TypeKind.REFERENCE:
                recv = f"(*{recv})"
            out.append(f"\n{pad}ENVZN::_ev_arr_set_filled(&({recv}).store, {self.emit_expr(c)});")
        return "".join(out)

    def _const_step_sign(self, step) -> "int | None":
        """Does:    finds the sign of a FOR STEP when the source fixes it.
        When:    _s_IrLoop_form, choosing a FOR_RANGE loop's test.
        Expects: step: the step expression, or None when the loop has no STEP.
        Returns: +1 for no STEP; +1 or -1 for an integer literal, or `-` applied to one,
                 through any implicit coercion (a zero literal counts as +1); None when only
                 the running program can tell.
        Mutates: nothing.
        Fails:   returns None for a step that is not a constant.
        Errors:  never.
        """
        if step is None:
            return 1
        e = step
        while isinstance(e, ir.IrCoerce):
            e = e.value
        neg = False
        if isinstance(e, ir.IrUnary) and e.op == "-":
            neg, e = True, e.operand
            while isinstance(e, ir.IrCoerce):
                e = e.value
        if isinstance(e, ir.IrIntLit):
            v = -e.value if neg else e.value
            return -1 if v < 0 else 1
        return None

    # The ENTRIES a jump has to unwind through. One stack, two kinds:
    #   ("loop",    <label or None>)  — a loop/labelled statement boundary
    #   ("finally", <ir body>)        — a TRY whose FINALLY the jump would cross
    # A jump walks it from the top, collecting FINALLY bodies until it reaches
    # its own boundary, and emits them INNERMOST FIRST before the jump itself.
    #
    # This exists because C++ has no `finally`: the emitter already duplicates
    # the body twice (catch-all + normal exit), and a jump takes NEITHER path.
    # Measured before it was written — a plain `BREAK` out of a TRY silently
    # skipped its FINALLY, which is a PRE-EXISTING bug this also closes.
    _exit_stack: list = []

    def _finallys_crossed(self, label):
        """Does:    collects the FINALLY bodies between a jump and its target, innermost first.
        When:    _emit_exit_finallys.
        Expects: label: the jump's LABEL, or None for the innermost enclosing loop (a plain
                 BREAK / CONTINUE).
        Returns: the FINALLY bodies found walking `_exit_stack` from the top until the target's
                 boundary: the first "loop" entry for None, else the entry with that label;
                 [] when none is crossed.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out = []
        for kind, val in reversed(self._exit_stack):
            if kind == "finally":
                out.append(val)
            elif label is None or val == label:
                break
        return out

    def _emit_exit_finallys(self, label, indent):
        """Does:    emits every FINALLY a jump crosses, innermost first, ahead of the jump.
        When:    _s_IrBreak and _s_IrContinue.
        Expects: label: the jump's LABEL, or None. indent: the jump's column.
        Returns: each crossed FINALLY body followed by a newline; "" when none is crossed,
                 which is the case for every jump in the corpus today, so emit stays
                 byte-identical.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   never.
        Errors:  none of its own; an error emitting a FINALLY body propagates.
        """
        bodies = self._finallys_crossed(label)
        if not bodies:
            return ""
        return "".join(self._emit_body(b, indent) + "\n" for b in bodies)

    def _s_IrLoop(self, s, indent):
        """Does:    emits a loop through its per-form emit; a LABELLED loop gets a trailing
                 `_ev_brk_<name>: ;`, the target of `BREAK <name>`.
        When:    the statement dispatch, through node_lowering's IrLoop entry.
        Expects: s: an IrLoop. indent: the loop's column.
        Returns: the loop's C++ text, with the break target on its own line after the closing
                 brace when labelled.
        Mutates: pushes a ("loop", label) entry on `_exit_stack` while the loop is emitted and
                 pops it afterwards, even when emitting raises.
        Fails:   never.
        Errors:  none of its own; NotImplementedError and other errors from _s_IrLoop_form
                 propagate.

        The break target sits immediately after the loop's closing brace, which is the ONLY
        placement C++ accepts unconditionally: nothing is declared between the jump and the
        label at the label's own scope, so it can never bypass an initialization. The
        `CONTINUE` target is a different problem and lives in `_emit_loop_body`. Both shapes
        are measured.
        """
        lbl = getattr(s, "label", None)
        self._exit_stack.append(("loop", lbl))
        try:
            out = self._s_IrLoop_form(s, indent)
        finally:
            self._exit_stack.pop()
        if lbl:
            out += f"\n{' ' * indent}_ev_brk_{self._lbl(lbl)}: ;"
        return out

    def _emit_loop_body(self, s, indent):
        """Does:    emits a loop's body, with the `CONTINUE <name>` target when the loop is
                 labelled.
        When:    _s_IrLoop_form, for every loop form.
        Expects: s: the IrLoop. indent: the body's column.
        Returns: the body's text; for a labelled loop, the body wrapped in its own `{ }` one
                 level out, then `_ev_cnt_<name>: ;` as the last thing inside the loop braces.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   never.
        Errors:  none of its own; an error emitting the body propagates.

        THE LABEL MUST SIT ONE SCOPE SHALLOWER THAN THE BODY'S DECLARATIONS. The naive
        placement is rejected outright:

            for (…) { if (c) goto cnt;  std::string s = "x";  cnt: ; }
            error: cannot jump from this goto statement to its label
            note: jump bypasses variable initialization

        …which is an ordinary Envzn program (`CONTINUE outer` before a local declaration).
        Wrapping the body in its own `{ }` puts every body declaration a level deeper, so the
        label bypasses nothing. The label is the LAST thing inside the loop braces, so the
        increment and condition still run — a jump to the loop TOP would skip the increment
        and hang.
        """
        body = self._emit_body(s.body, indent)
        lbl = getattr(s, "label", None)
        if not lbl:
            return body
        pad = " " * (indent - 4)
        inner = "\n" + self._emit_body(s.body, indent + 4) if s.body else ""
        return f"{pad}{{{inner}\n{pad}}}\n{pad}_ev_cnt_{self._lbl(lbl)}: ;"

    def _s_IrLoop_form(self, s, indent):
        """Does:    emits one loop by its form: FOR/IN, WHILE, UNTIL, FOR_RANGE, REPEAT, DO_WHILE
                 or C-style.
        When:    _s_IrLoop.
        Expects: s: an IrLoop whose `form` is one of those. indent: the loop's column.
        Returns: the loop's C++ text. FOR/IN is the iterator protocol inside its own `{ }`:
                 `iterator()`, then `hasNext()` / `next()` called as the functions they lower
                 to, the loop variable bound to next()'s slot 0, and a `for` with the index in
                 its increment slot under WITH INDEX. FOR_RANGE is a `for` over the counter
                 type the EvIR states, its test chosen by the STEP's sign, with any
                 C3-fill lengths after it. REPEAT is `for (;;)` bare or an int64 counter loop;
                 C-style is a native `for` whose header holds the init and step inline.
        Mutates: increments `_rep_n` for a counted REPEAT, naming its counter.
        Fails:   never.
        Errors:  NotImplementedError for a loop form it does not know; an error emitting a
                 part propagates.
        """
        pad = " " * indent
        if s.form is ir.LoopForm.FOR_IN:
            # FOR/IN → the iterator protocol: get an iterator, while-hasNext, bind
            # the loop var to next()'s slot 0 (a REFERENCE to the element). Wrapped
            # in a `{ }` block so `_ev_iter`/`_ev_nv` don't leak. Handled BEFORE the
            # shared `body` emit below — the body is emitted ONCE here (at the
            # deeper indent), so its `#line` directives aren't consumed twice.
            i1 = " " * (indent + 4)
            inner_body = self._emit_loop_body(s, indent + 8)
            # Class collection / user `Iterator OF T`: choose the member
            # accessor from the iterable's lowered form the way ordinary
            # method-call emit does (_recv_form) — an owning handle uses
            # `->`, a `const T&` REFERENCE/value iterable uses `.`.
            # pipe-XOR `next()` extracted with `_EvGet<0>`.
            recv, sep = self._recv_form(s.iterable)
            # With `WITH INDEX`, the `while` becomes a `for` so the
            # increment sits in the FOR-SLOT. This is load-bearing, not
            # cosmetic: locked rule 7 says the index advances on CONTINUE,
            # and a `++i` at the body tail is SKIPPED by `continue` —
            # measured in the Phase-0 probe, which produced 0,1,2 where
            # 0,2,4 was required. The for-slot also leaves the index at the
            # triggering element after BREAK, which rule 7 also requires.
            # Without an index the `while` is emitted verbatim, so every
            # existing FOR/IN stays byte-identical against golden.
            # `iterator()`, `hasNext()` and `next()` are the functions they
            # lower to, on the iterable's class or interface and on the iterator's.
            _it_t = (
                s.iterable.type.inner
                if s.iterable.type.kind is TypeKind.REFERENCE
                else s.iterable.type
            )
            _it_name = _it_t.decl if getattr(_it_t, "decl", None) is not None else None
            _iter_m = self._method_by_name(_it_name, "iterator", 0)
            _rt = _iter_m[1].return_type if _iter_m is not None else None
            _iter_name = _rt.decl if _rt is not None and _rt.decl is not None else None
            # The iterator's name is the one the EvIR states (`iter_temp`), so the
            # `// IrDrop` comments after the loop and at its exits name this variable.
            it = s.iter_temp or "_ev_iter"
            has_next = self._call_by_name(_iter_name, "hasNext", it, "->", "", 0)
            if getattr(s, "index_var", None):
                head = f"{i1}for (int64_t {s.index_var} = 0; {has_next}; ++{s.index_var}) {{"
            else:
                head = f"{i1}while ({has_next}) {{"
            out = [
                f"{pad}{{",
                f"{i1}auto {it} = {self._call_by_name(_it_name, 'iterator', recv, sep, '', 0)};",
                head,
                f"{i1}    auto _ev_nv = {self._call_by_name(_iter_name, 'next', it, '->', '', 0)};",
                f"{i1}    auto {s.var} = _EvGet<0>(_ev_nv);",
            ]
            if inner_body:
                out.append(inner_body)
            out.append(f"{i1}}}")
            out.append(f"{pad}}}")
            return "\n".join(out)
        body = self._emit_loop_body(s, indent + 4)
        body_block = "\n" + body if body else ""
        if s.form is ir.LoopForm.WHILE:
            return f"{pad}while ({self._emit_cond(s.cond)}) {{{body_block}\n{pad}}}"
        if s.form is ir.LoopForm.UNTIL:
            return f"{pad}while (!({self._emit_cond(s.cond)})) {{{body_block}\n{pad}}}"
        if s.form is ir.LoopForm.FOR_RANGE:
            frm = self.emit_expr(s.from_expr)
            to = self.emit_expr(s.to_expr)
            step = f"{s.var} += {self.emit_expr(s.step)}" if s.step is not None else f"++{s.var}"
            # I.H(b): STEP "accepts a negative value for a countdown" — a
            # NEGATIVE step counts DOWN, so the test is `>=` (TO) / `>` (UNTIL).
            # The test was always `<=` / `<`, and `FOR n = 3 TO -3 STEP -2` ran
            # zero times with no diagnostic. A constant step's sign is
            # known here; any other step is tested by its sign each iteration,
            # read as often as the increment reads it.
            up = "<" if s.exclusive else "<="
            down = ">" if s.exclusive else ">="
            sign = self._const_step_sign(s.step)
            if sign is None:
                stp = self.emit_expr(s.step)
                cond = f"(({stp}) >= 0 ? ({s.var} {up} {to}) : ({s.var} {down} {to}))"
            else:
                cond = f"{s.var} {down if sign < 0 else up} {to}"
            # int64_t, not int32_t. Must agree with the analyzer's
            # type for the same variable (`expr_typing` FOR_RANGE arm) — the idiom
            # `FOR i = 0 UNTIL .length` counts against an int64 bound since item 4,
            # and an int32 counter mismatches it at every site.
            # The counter's C++ type is the one the EvIR states
            # (`IrLoop.counter_type`); every bound already matches it.
            head = f"{pad}for ({self._ty(s.counter_type)} {s.var} = {frm}; {cond}; {step}) {{"
            return f"{head}{body_block}\n{pad}}}{self._emit_fill_after(s, pad)}"
        if s.form is ir.LoopForm.REPEAT:
            # `count is None` is the BARE infinite form `REPEAT { }`.
            # `for (;;)` rather than `while (true)` — it is the idiom that draws
            # no -Wall constant-condition complaint.
            if s.count is None:
                head = f"{pad}for (;;) {{"
            else:
                n = self._rep_n
                self._rep_n += 1
                count = self.emit_expr(s.count)
                # int64_t: the count is an int64 expression, and an int32_t
                # counter against it would narrow the count.
                head = f"{pad}for (int64_t _rep_{n} = 0; _rep_{n} < ({count}); ++_rep_{n}) {{"
            return f"{head}{body_block}\n{pad}}}"
        if s.form is ir.LoopForm.DO_WHILE:
            inner = self._emit_cond(s.cond)
            cond = f"!({inner})" if s.negate else inner
            return f"{pad}do {{{body_block}\n{pad}}} while ({cond});"
        if s.form is ir.LoopForm.C_STYLE:
            # C-style `FOR <decl>; <cond>; <step> { body }` → a native C++ for,
            # NOT a while-rewrite: in a for, CONTINUE jumps to the step clause,
            # so a `while (cond) { body; step }` lowering would skip the step on
            # CONTINUE (infinite loop). init is an IrLet (typed loop-var decl, C++
            # for-scoped), c_step an assignment; render each inline (strip the
            # statement emitter's indent + trailing ';' + #line directive) so they
            # sit in the for-header.
            init = self._inline_stmt(s.init) if s.init is not None else ""
            cond = self._emit_cond(s.cond) if s.cond is not None else ""
            step = self._inline_stmt(s.c_step) if s.c_step is not None else ""
            head = f"{pad}for ({init}; {cond}; {step}) {{"
            return f"{head}{body_block}\n{pad}}}{self._emit_fill_after(s, pad)}"
        raise NotImplementedError(f"loop form {s.form}: later 49c")

    def _inline_stmt(self, s):
        """Does:    renders a statement for a `for(...)` header: no indent, no trailing `;`, and no
                 `#line` directive, either of which would break the one-line header.
        When:    _s_IrLoop_form, for a C-style loop's init and step.
        Expects: s: an IR statement (the init IrLet or the step assignment).
        Returns: the statement's text, stripped.
        Mutates: sets `_suppress_line` while the statement is emitted and restores it after,
                 even when emitting raises.
        Fails:   never.
        Errors:  none of its own; an error from the statement emitter propagates.

        It reuses the real statement emitters, so the declaration and assignment lowering is
        never duplicated.
        """
        saved = self._suppress_line
        self._suppress_line = True
        try:
            txt = self.emit_stmt(s, 0).strip()
        finally:
            self._suppress_line = saved
        return txt[:-1] if txt.endswith(";") else txt

    def _s_IrMatch(self, s, indent):
        """Does:    emits a MATCH as an `if` / `else if` chain, by its subject kind.
        When:    the statement dispatch, through node_lowering's IrMatch entry.
        Expects: s: an IrMatch whose subject kind is VALUE, STATUS, CONDITION or GROUP. indent:
                 the chain's column.
        Returns: the chain's C++ text, the default body as its `else`. VALUE compares the
                 subject to each pattern, or uses the arm's own condition (an
                 implicit-subject WHEN); STATUS compares `.kind` and binds the message as a
                 String for an arm that names a bind; CONDITION tests each
                 arm's condition; GROUP tests `std::get_if<T>` per member type and binds the
                 held alternative by reference when the arm names a bind.
        Mutates: nothing of its own; the statement emitter may.
        Fails:   never.
        Errors:  NotImplementedError for a subject kind it does not know; an error emitting a
                 part propagates.
        """
        if s.subject_kind is ir.MatchSubject.VALUE:
            # value/enum-case MATCH → `if (subj == p0){…} else if (subj == p1){…}`.
            pad = " " * indent
            subj = self.emit_expr(s.subject)
            out = []
            for i, arm in enumerate(s.arms):
                kw = "if" if i == 0 else "} else if"
                if arm.cond is not None:
                    # Implicit-subject WHEN (operator-prefix `WHEN == x`,
                    # range `WHEN a TO b`, leading-dot `.m()`): the parser already
                    # rewrote the pattern into a full condition referencing the
                    # subject, so build_ir set `arm.cond` (and left `arm.pattern`
                    # None). Emit the condition directly.
                    out.append(f"{pad}{kw} ({self._emit_cond(arm.cond)}) {{")
                else:
                    out.append(f"{pad}{kw} ({subj} == {self.emit_expr(arm.pattern)}) {{")
                out.append(self._emit_body(arm.body, indent + 4))
            if s.default_body is not None:
                out.append(f"{pad}}} else {{")
                out.append(self._emit_body(s.default_body, indent + 4))
            out.append(f"{pad}}}")
            return "\n".join(x for x in out if x != "")
        if s.subject_kind is ir.MatchSubject.STATUS:
            # STATUS MATCH → a kind-comparison chain `if (s.kind ==
            # _EvStatus::StatusKind::X){…}`. A FAILURE/PARTIAL_SUCCESS arm with a bind
            # prepends `_ev_unique<String> {name} = ENVZN::_string_from_utf8(
            # s.message);` to the body.
            pad = " " * indent
            ipad = " " * (indent + 4)
            subj = self.emit_expr(s.subject)
            out = []
            for i, arm in enumerate(s.arms):
                kw = "if" if i == 0 else "} else if"
                kname = arm.pattern.kind.name
                out.append(f"{pad}{kw} ({subj}.kind == _EvStatus::StatusKind::{kname}) {{")
                if arm.bind_name:
                    out.append(
                        f"{ipad}_ev_unique<String> {arm.bind_name} = "
                        f"ENVZN::_string_from_utf8({subj}.message);"
                    )
                out.append(self._emit_body(arm.body, indent + 4))
            if s.default_body is not None:
                out.append(f"{pad}}} else {{")
                out.append(self._emit_body(s.default_body, indent + 4))
            out.append(f"{pad}}}")
            return "\n".join(x for x in out if x != "")
        if s.subject_kind is ir.MatchSubject.CONDITION:
            # Subject-less MATCH (`MATCH { WHEN <cond>: … }`) → a bare if/else-if
            # chain on the arm conditions. The parser leaves each arm's condition
            # in `pattern` (is_condition defaults False for this form), so prefer
            # `cond` when present and fall back to `pattern`.
            pad = " " * indent
            out = []
            for i, arm in enumerate(s.arms):
                kw = "if" if i == 0 else "} else if"
                cond = arm.cond if arm.cond is not None else arm.pattern
                out.append(f"{pad}{kw} ({self._emit_cond(cond)}) {{")
                out.append(self._emit_body(arm.body, indent + 4))
            if s.default_body is not None:
                out.append(f"{pad}}} else {{")
                out.append(self._emit_body(s.default_body, indent + 4))
            out.append(f"{pad}}}")
            return "\n".join(x for x in out if x != "")
        if s.subject_kind is ir.MatchSubject.GROUP:
            # GROUP MATCH → a `std::get_if<Ti>(&subj)` chain, one arm per member
            # type; the bind aliases the held alternative (`auto& b = *p`). The
            # variant's alternatives are `self._ty(member)` — the identical lowering
            # `emit_group` uses — so the `get_if<…>` template arg matches exactly.
            pad = " " * indent
            ipad = " " * (indent + 4)
            subj = self.emit_expr(s.subject)
            out = []
            for i, arm in enumerate(s.arms):
                kw = "if" if i == 0 else "} else if"
                mty = self._ty(arm.bind_type)
                ptr = f"_gmp{i}"
                out.append(f"{pad}{kw} (auto* {ptr} = std::get_if<{mty}>(&{subj})) {{")
                if arm.bind_name:
                    out.append(f"{ipad}auto& {arm.bind_name} = *{ptr};")
                out.append(self._emit_body(arm.body, indent + 4))
            if s.default_body is not None:
                out.append(f"{pad}}} else {{")
                out.append(self._emit_body(s.default_body, indent + 4))
            out.append(f"{pad}}}")
            return "\n".join(x for x in out if x != "")
        raise NotImplementedError(f"MATCH subject kind {s.subject_kind}: later 49c")

    def _s_IrTry(self, s, indent):
        """Does:    emits TRY / RECOVER / FINALLY as C++ `try` / `catch`.
        When:    the statement dispatch, through node_lowering's IrTry entry.
        Expects: s: an IrTry with RECOVER clauses (`catches`), a FINALLY body, or both. indent:
                 the statement's column.
        Returns: the C++ text. With clauses and FINALLY: an inner try holding the clauses,
                 inside an outer catch-all that runs FINALLY and rethrows, then FINALLY again
                 on the normal path. With FINALLY alone: one catch-all, then FINALLY again.
                 With clauses alone: the try and its one catch. A TRY with clauses is wrapped in
                 a block that declares its recover-type table, and the try block that the
                 clauses cover begins with an `_ev_recover_guard` over it.
        Mutates: pushes ("finally", body) on `_exit_stack` while the TRY body is emitted, so a
                 jump out of it runs FINALLY, and pops it after, even when emitting raises.
                 self._recover_guard_n, advanced once for a TRY with clauses.
        Fails:   never.
        Errors:  none of its own; an error emitting a part propagates.

        C++ has no `finally`, so a FINALLY body is duplicated: once in a catch-all that
        rethrows (the exception path) and once after the try (the normal-exit path).

        The recover guard puts the clause types on the thread's recover stack while the
        covered try block runs (EV_handles.hpp), so a raise inside it can tell, before it
        throws, whether a RECOVER will catch it or the program must begin stopping
        (graceful-exit design, P3). The guard is the try block's first statement, so it
        is popped before a clause body runs: a raise inside a RECOVER body is not caught
        by its own TRY, and does not count it.
        """
        pad = " " * indent
        ipad = " " * (indent + 4)

        def recover_arms(out, catch_pad, body_indent):
            """Does:    emits the one `catch` of the raised carrier and the RECOVER clauses inside
                     it.
            When:    _s_IrTry, when the TRY has RECOVER clauses.
            Expects: out: the line list being built. catch_pad: the column of the `catch`.
                     body_indent: the column of the clause tests.
            Returns: nothing.
            Mutates: appends to `out`; adds each clause's bind name to `_cur_ref_var_names` while
                     its body is emitted, and removes it after unless it was already there.
            Fails:   never.
            Errors:  none of its own; an error emitting a clause body propagates.

            The clauses are tried in order with `ev_is` on the raised object's tag (a clause names
            a class or any ancestor of it), and no match rethrows. The bind is the object seen
            through the clause's class: a C++ value reference, so its members use value-dot (a
            ref_var in the arm body). A cross-module type is spelled `Module::Type`.
            """
            # ONE `catch` of the carrier; the RECOVER
            # clauses are tried in order with `ev_is` on the raised object's tag (a
            # clause names a class or any ancestor of it), and no match rethrows.
            # The bind is the object seen through the clause's class: a C++ value
            # reference, so its members use value-dot (a ref_var in the arm body).
            # `tl._qualified` emits `Module::Type` for a cross-module type.
            cpad = " " * body_indent
            out.append(f"{catch_pad}}} catch (ENVZN::EvRaised& __ev_raised) {{")
            for k, c in enumerate(s.catches):
                t = tl._qualified(c.error_type, self.u)
                kw = "if" if k == 0 else "} else if"
                out.append(f"{cpad}{kw} (::ev_is(::ev_tag_of(__ev_raised.obj), &{t}::_ev_type)) {{")
                out.append(f"{cpad}    {t}& {c.bind_name} = *static_cast<{t}*>(__ev_raised.obj);")
                saved = c.bind_name in self._cur_ref_var_names
                self._cur_ref_var_names.add(c.bind_name)
                out.append(self._emit_body(c.body, body_indent + 4))
                if not saved:
                    self._cur_ref_var_names.discard(c.bind_name)
            out.append(f"{cpad}}} else {{")
            out.append(f"{cpad}    throw;")
            out.append(f"{cpad}}}")

        # The recover-type table and its guard, for a TRY with clauses.
        rg_line = ""
        rt_decl = None
        if s.catches:
            self._recover_guard_n += 1
            n = self._recover_guard_n
            types = ", ".join(
                f"&{tl._qualified(c.error_type, self.u)}::_ev_type" for c in s.catches
            )
            rt_decl = f"{ipad}static const ::EvType* const __ev_rt_{n}[] = {{ {types} }};"
            rg_line = f"ENVZN::_ev_recover_guard __ev_rg_{n}(__ev_rt_{n}, {len(s.catches)});"

        out = [f"{pad}try {{"]
        if s.finally_body is not None and s.catches:
            # TRY + CATCH + FINALLY: inner try with user catches, outer catch-all
            # runs FINALLY + rethrow; then FINALLY again on the normal path.
            out = [f"{pad}try {{", f"{ipad}try {{", " " * (indent + 8) + rg_line]
            self._exit_stack.append(("finally", s.finally_body))
            try:
                out.append(self._emit_body(s.body, indent + 8))
            finally:
                self._exit_stack.pop()
            recover_arms(out, ipad, indent + 8)
            out.append(f"{ipad}}}")
            out.append(f"{pad}}} catch (...) {{")
            out.append(self._emit_body(s.finally_body, indent + 4))
            out.append(f"{ipad}throw;")
            out.append(f"{pad}}}")
            out.append(self._emit_body(s.finally_body, indent))
        elif s.finally_body is not None:
            # TRY + FINALLY (no CATCH): catch-all runs FINALLY + rethrow, then again.
            self._exit_stack.append(("finally", s.finally_body))
            try:
                out.append(self._emit_body(s.body, indent + 4))
            finally:
                self._exit_stack.pop()
            out.append(f"{pad}}} catch (...) {{")
            out.append(self._emit_body(s.finally_body, indent + 4))
            out.append(f"{ipad}throw;")
            out.append(f"{pad}}}")
            out.append(self._emit_body(s.finally_body, indent))
        else:
            # TRY + CATCH (no finally).
            out.append(f"{ipad}{rg_line}")
            out.append(self._emit_body(s.body, indent + 4))
            recover_arms(out, pad, indent + 4)
            out.append(f"{pad}}}")
        if rt_decl is not None:
            # One block around the TRY, so the table's name is local to it. The FINALLY that
            # follows the try on the normal path moves inside the block too, unchanged (its
            # lines keep their column; the block adds no indentation).
            out = [f"{pad}{{", rt_decl, *out, f"{pad}}}"]
        return "\n".join(x for x in out if x != "")

    def _s_IrPanic(self, s, indent):
        """Does:    emits a PANIC: builds the error as a named local by its INIT, stamps its class
                 tag and its throw-site fields, then raises it.
        When:    the statement dispatch, through node_lowering's IrPanic entry.
        Expects: s: an IrPanic naming the error class, its arguments and its span. indent: the
                 statement's column.
        Returns: the C++ block: the local built by `ENVZN::_ev_build_value`, its class stamped,
                 `siteFile` (the root-relative source path), `line_number` and `siteThread`
                 set, then `ENVZN::_ev_raise` (the carrier, Q3).
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an argument propagates.

        I.M.ii: the compiler injects the throw-site fields (filename, line_number, threadName)
        onto the constructed error before throwing. `siteThread` reads the current PARALLEL
        task's name (empty on the main thread) through the kernel helper, which reads it at
        the C++ level. A cross-module error type is qualified `Module::Type`, as the
        RECOVER catch spells it.
        """
        # I.M.ii — the compiler injects the throw-site fields (filename,
        # line_number, threadName) onto the constructed error before throwing.
        # Error and its subclasses are value/copyable (char[]/int32 members), so
        # build the instance as a named local, stamp the site, then throw it.
        # `threadName` reads the current PARALLEL task's name (empty on the main
        # thread) via the kernel helper, which reads the Task name at the C++
        # level.
        pad = " " * indent
        ip = " " * (indent + 4)

        # Borrow-ABI: an Error ctor's String/ByteBuffer message param is a `T*`
        # borrow since the flip, so a handle-ABI-class throw argument (the message
        # String — a literal, a handle, a `$!` read) routes through the borrow
        # adapter (→ `.get()` / pass); an `int32` code and the like stay by value.
        def _throw_arg(a):
            """Does:    emits one PANIC argument in the shape the error's INIT takes.
            When:    _s_IrPanic, for each argument.
            Expects: a: the argument IR expression.
            Returns: the borrow form (_emit_borrow_arg) for a handle-ABI class such as a String
                     message, since an Error's String / ByteBuffer parameter is a `T*` borrow;
                     else the plain expression, as for an `int32` code.
            Mutates: nothing of its own.
            Fails:   never.
            Errors:  none of its own; an error emitting the argument propagates.
            """
            at = getattr(a, "type", None)
            return (
                self._emit_borrow_arg(a)
                if (at is not None and tl.is_handle_abi_class(at))
                else self.emit_expr(a)
            )

        args = ", ".join(_throw_arg(a) for a in s.args)
        # Qualify a cross-module error type (`Module::Type`) so the
        # constructed local names the dep namespace (mirror of the RECOVER catch).
        cls = tl._qualified(s.cls, self.u)
        # An object class has no constructor; the error is built by its INIT.
        ctor = f"{cls} __ev_err = ENVZN::_ev_build_value<{cls}>({args});"
        file_lit = _u32_array_literal(_source_rel(getattr(s.span, "file", "") or ""))
        line_no = int(getattr(s.span, "line", 0) or 0)
        return "\n".join(
            [
                f"{pad}{{",
                f"{ip}{ctor}",
                # The error's tag names its concrete class:
                # a thrown error is built here, never through make_ev_unique.
                f"{ip}ENVZN::_ev_stamp_classname(&__ev_err);",
                f"{ip}__ev_err.siteFile = {file_lit};",
                f"{ip}__ev_err.line_number = {line_no};",
                f"{ip}__ev_err.siteThread = ev_clone(&ENVZN::_ev_current_thread_name()->data);",
                f"{ip}ENVZN::_ev_raise(std::move(__ev_err));",  # the carrier (Q3)
                f"{pad}}}",
            ]
        )

    def _s_IrBlock(self, s, indent):
        """Does:    emits a block as a C++ `{ }` scope; a LABELLED block (the early-exit
                 ladder) also gets a trailing `_ev_brk_<name>: ;`.
        When:    the statement dispatch, through node_lowering's IrBlock entry.
        Expects: s: an IrBlock. indent: the block's column.
        Returns: the scope's C++ text, with the break target after it when labelled. A block is
                 BREAK-only (it has no next iteration), so it needs no CONTINUE target.
        Mutates: for a labelled block, pushes a ("loop", label) entry on `_exit_stack` while
                 the body is emitted and pops it after, even when emitting raises.
        Fails:   never.
        Errors:  none of its own; an error emitting the body propagates.
        """
        pad = " " * indent
        lbl = getattr(s, "label", None)
        if lbl:
            self._exit_stack.append(("loop", lbl))
        try:
            body = self._emit_body(s.body, indent + 4)
        finally:
            if lbl:
                self._exit_stack.pop()
        out = f"{pad}{{{chr(10) + body if body else ''}\n{pad}}}"
        # A LABELLED bare block — the early-exit ladder. BREAK-only (a block
        # has no next iteration), so it needs the trailing target and nothing else.
        if lbl:
            out += f"\n{pad}_ev_brk_{self._lbl(lbl)}: ;"
        return out

    def _s_IrUnsafe(self, s, indent):
        """Does:    emits `UNSAFE { body }` as a plain C++ scope, like _s_IrBlock: UNSAFE is a
                 compile-time gate (a memory-safety analyzer relaxation) with no runtime effect.
        When:    the statement dispatch, through node_lowering's IrUnsafe entry.
        Expects: s: an IrUnsafe. indent: the scope's column.
        Returns: the scope's C++ text.
        Mutates: sets `_in_unsafe` while the body is emitted, so a FOREIGN-call boundary
                 unwraps and wraps opaque and typed handles (an `opaque` field carries an
                 `SSL*` across calls), then restores it; it is not restored when emitting
                 raises.
        Fails:   never.
        Errors:  none of its own; an error emitting the body propagates.
        """
        # `UNSAFE { body }` → a plain C++ scope. UNSAFE is a compile-time gate (a
        # memory-safety analyzer relaxation) with no runtime effect, so it lowers
        # like _s_IrBlock. `_in_unsafe` is set while emitting the body so a
        # FOREIGN-call boundary auto-(un)wraps opaque↔typed handles (an `opaque`
        # field carries an `SSL*` across calls; the typed peek/wrap happens here).
        pad = " " * indent
        prev = self._in_unsafe
        self._in_unsafe = True
        body = self._emit_body(s.body, indent + 4)
        self._in_unsafe = prev
        return f"{pad}{{{chr(10) + body if body else ''}\n{pad}}}"
