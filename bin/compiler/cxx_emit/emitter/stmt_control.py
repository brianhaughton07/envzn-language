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

# DEAD-CANDIDATE 2026-11-05 — #19: only the retired array arm of FOR-IN read it. Remove
# after a clean full run:
# from compiler.cxx_emit.emitter.constant_tables import is_c_cells
from compiler.cxx_emit import type_lowering as tl


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


@lru_cache(maxsize=None)
def _emit_root_for(path: str) -> str:
    """The tree root a source path should be reported relative to, or "".

    Anchored on a sibling `bin/` directory, which marks the root in BOTH layouts
    the compiler sees: the internal repo, and the flat public bundle (§2 of
    public-release-design.md puts `bin/` at the repo root there too).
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
    """A PANIC's embedded source path, made ROOT-RELATIVE.

    The span carries whatever path the compiler was invoked with, and that path
    is compiled into the artifact as data. Two consequences, both real:

      * NON-DETERMINISTIC EMIT. `make kernel` passes an absolute `$(EV_ROOT)/kernel`
        while the golden harness passes a relative one, so the same sources
        produced different bytes depending on invocation. `golden_normalize.py`
        rewrites `#line` paths but cannot see a string literal embedded as data,
        so golden could not referee it either.
      * A PATH LEAK INTO A SHIPPED BINARY. `/Users/<name>/...` compiled into an
        artifact a user receives — the same class as the pre-publish payload
        audit, one layer down.

    Falls back to the path unchanged when no root is found (a module built
    outside any tree), which is no worse than before.
    """
    if not path:
        return ""
    root = _emit_root_for(path)
    if not root:
        return path
    try:
        return os.path.relpath(Path(path).resolve(), root).replace(os.sep, "/")
    except Exception:
        return path


def _u32_array_literal(text: str) -> str:
    """A char[] (EvArray<char32_t> ≡ _ValueArray<char32_t>) literal for a Python
    string — the form the emitter stamps into the compiler-injected
    Error.siteFile char[] at a throw site (I.M.ii). Empty uses `()` not `{}` to
    dodge the brace-init overload (matches expr_literal._e_IrStringLit)."""
    from .expr_literal import native_char32_literal

    return native_char32_literal(text)
    # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
    # if not text:
    #     return "ENVZN::_ValueArray<char32_t>()"
    # cps = ", ".join(f"0x{ord(c):X}" for c in text)
    # return f"ENVZN::_ValueArray<char32_t>{{{cps}}}"


class StmtControlMixin(_MixinBase):
    def _s_IrIf(self, s, indent):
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

    # DEAD-CANDIDATE 2026-11-05 — #19: build_ir writes `FOR (i, j) IN g` (nested counted loops) as EvIR
    # (native-array-primitive-design §19.13), so no emitter lowers it. Remove after a
    # clean full run:
    # def _s_IrNdForEach(self, s, indent):
    #     # #31 FOR (i, j) IN grid → `rank` nested loops with axis 0 (the contiguous,
    #     # column-major axis) INNERMOST, so iteration is cache-optimal by
    #     # construction. Outermost loop = highest axis; each extent is `_nd_extent`'s
    #     # (a fixed array's constant, a runtime array's store field), which derefs a
    #     # `REFERENCE float64[,]` param exactly as the subscript does.
    #     out = []
    #     for d in range(s.rank):
    #         axis = s.rank - 1 - d          # d=0 → outer (highest axis); last → axis 0
    #         var = s.coords[axis]
    #         ipad = " " * (indent + d * 4)
    #         ext = self._nd_extent(s.recv, ir.IrIntLit(value=axis))
    #         out.append(f"{ipad}for (int64_t {var} = 0; {var} < {ext}; ++{var}) {{")
    #     body = self._emit_body(s.body, indent + s.rank * 4)
    #     if body:
    #         out.append(body)
    #     for d in range(s.rank - 1, -1, -1):
    #         out.append(f'{" " * (indent + d * 4)}}}')
    #     return "\n".join(out)

    def _emit_fill_after(self, s, pad) -> str:
        """C3-fill: after a loop whose writes went through `_ev_write_proven_at`,
        each filled array takes its length — once, not once per element."""
        out = []
        # C3-fill proves only a local runtime `T[]` (loop_elision `_rule_c3_fill`), so
        # every filled array is a native one.
        for d, c in getattr(s, "fill_after", ()):
            recv = self.emit_expr(d)
            if d.type.kind is TypeKind.REFERENCE:
                recv = f"(*{recv})"
            out.append(f"\n{pad}ENVZN::_ev_arr_set_filled(&({recv}).store, {self.emit_expr(c)});")
            # DEAD-CANDIDATE 2026-11-05 — the old templates' `_ev_set_filled`; nothing but a
            # native array reaches a fill. Remove after a clean full run:
            # else:
            #     out.append(f"\n{pad}{self.emit_expr(d)}._ev_set_filled({self.emit_expr(c)});")
        return "".join(out)

    def _const_step_sign(self, step) -> "int | None":
        """+1 / -1 for a STEP whose sign is fixed in the source (absent → +1, an
        integer literal, or `-` applied to one, through any implicit coercion);
        None when only the running program can tell (gh #400)."""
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

    # DEAD-CANDIDATE 2026-11-05 — #19: build_ir writes a hoisted bounds check (an `IF` of guards ahead of the loop) as EvIR
    # (native-array-primitive-design §19.13), so no emitter lowers it. Remove after a
    # clean full run:
    # def _emit_hoist_checks(self, s, pad) -> str:
    #     """Emit ONE up-front bounds check per hoist obligation before the loop, so
    #     the body's `.data()[i]` reads are provably in-range. Floor-safe: an OOB is
    #     caught here, once, before any unchecked access. Each check is its own `{ }`
    #     scope so the `_ho`/`_hn`/`_hs` temps don't collide across obligations.

    #     The loop touches `arr[off + i]` for i in `[start, bound)`, so the check is

    #         if (start < bound && (off+start < 0 || off+bound > arr.length())) throw

    #     (each sum overflow-checked; an overflowing sum throws)

    #     exactly covering that range and no more. The `start < bound` conjunct is
    #     load-bearing, not an optimization: a loop that runs ZERO times touches
    #     nothing, and a check that fired anyway would be a PANIC where the program
    #     had no fault. (It also retires a latent spurious throw in the old FOR-only
    #     form, which rejected `n < 0` outright even though such a loop never runs.)

    #     Gated on the OBLIGATIONS, not on `hot`: the same hoist is now produced by the
    #     automatic `analyze/loop_elision` pass for loops the developer never annotated,
    #     and those loops are not `hot`. A loop with no obligations still emits nothing,
    #     so non-elided output is unchanged.

    #     The temps are `int64_t`, NOT `int32_t`. They are `int32` quantities, but
    #     `_ho + _hn` in int32 is signed-overflow UB — in the one guard every unchecked
    #     access downstream trusts. Latent while HOTLOOP was opt-in and rare; reachable
    #     everywhere once the proof runs automatically. int64 makes the sum exact for any
    #     int32 pair, so a hostile offset/bound can no longer wrap past the comparison."""
    #     checks = getattr(s, "hoist_checks", ())
    #     nd_checks = getattr(s, "nd_hoist_checks", ())
    #     if not checks and not nd_checks:
    #         return ""
    #     lines = []
    #     for (obj, offset, bound, start) in checks:
    #         a = self._arr_ref_expr(obj)
    #         off = self.emit_expr(offset)
    #         bd = self.emit_expr(bound)
    #         st = self.emit_expr(start)
    #         # THE SEPARATOR IS THE RECEIVER'S, not a hardcoded `.` (2026-09-17).
    #         # Under the borrow ABI a `String`/class parameter is a `const T*`, so
    #         # the hoisted guard emitted `s.length()` against a pointer and clang
    #         # refused it ("member reference type 'const String *' is a pointer").
    #         # Every other receiver site already asks `_receiver_sep`; this one
    #         # was written before the ABI flip and kept the dot.
    #         # `_arr_ref_expr` ALREADY derefs a REFERENCE-shaped object, handing
    #         # back `(*(x))` — a value, which takes `.`. It does NOT deref a
    #         # class-typed BORROW (`const String*`, the gh #151 ABI), which takes
    #         # `->`. So the separator has to agree with what it actually produced,
    #         # not with the raw object: asking `_receiver_sep(obj)` unconditionally
    #         # flipped the already-dereffed array cases to `->` and broke those
    #         # instead.
    #         _sep = "." if a.startswith("(*(") else self._receiver_sep(obj)
    #         _alen = (f"{a}{_sep}store.length" if self._native_elem(getattr(obj, "type", None)) is not None
    #                  else f"{a}{_sep}length()")
    #         # The two sums are computed by `__builtin_add_overflow`, not `+`: with
    #         # 64-bit lengths the offset and bound are int64, so `_ho + _hn` can wrap,
    #         # and this is the guard every elided read below trusts. An overflowing
    #         # sum is out of range by definition and throws. It is also what makes a
    #         # read's `c + i` overflow-proven (`_prove_offset_add`, 2026-10-22).
    #         lines.append(
    #             f"{pad}{{ int64_t _ho = {off}, _hn = {bd}, _hs = {st}, _hb = 0, _he = 0; "
    #             f"if (_hs < _hn && (__builtin_add_overflow(_ho, _hs, &_hb) || _hb < 0 "
    #             f"|| __builtin_add_overflow(_ho, _hn, &_he) || _he > (int64_t){_alen})) "
    #             f"ENVZN::_value_array_throw_oob((int32_t)_he, {_alen}); }}")
    #     # A2-nd-range: one guard per (array, axis). A RANGE axis covers
    #     # [coord+start, coord+bound) against dim(axis); a POINT axis checks the one
    #     # coordinate. Both sit behind `start < bound`, so a zero-trip loop checks
    #     # nothing. The N-D extents are int64 already.
    #     for (obj, axis, coord, bound, start, point) in nd_checks:
    #         c = self.emit_expr(coord)
    #         bd = self.emit_expr(bound)
    #         st = self.emit_expr(start)
    #         if getattr(point, "value", False):
    #             lines.append(
    #                 f"{pad}{{ int64_t _hc = {c}, _hn = {bd}, _hs = {st}, _hd = {self._nd_extent(obj, axis)}; "
    #                 f"if (_hs < _hn && (_hc < 0 || _hc >= _hd)) "
    #                 f"ENVZN::_value_array_throw_oob(_hc, _hd); }}")
    #         else:
    #             lines.append(
    #                 f"{pad}{{ int64_t _ho = {c}, _hn = {bd}, _hs = {st}, _hd = {self._nd_extent(obj, axis)}, _hb = 0, _he = 0; "
    #                 f"if (_hs < _hn && (__builtin_add_overflow(_ho, _hs, &_hb) || _hb < 0 "
    #                 f"|| __builtin_add_overflow(_ho, _hn, &_he) || _he > _hd)) "
    #                 f"ENVZN::_value_array_throw_oob(_he, _hd); }}")
    #     return "\n".join(lines) + "\n"

    # #69 rule 4: the ENTRIES a jump has to unwind through. One stack, two kinds:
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
        """FINALLY bodies between here and the jump's target, innermost first.
        `label` None = the innermost enclosing loop (plain BREAK/CONTINUE)."""
        out = []
        for kind, val in reversed(self._exit_stack):
            if kind == "finally":
                out.append(val)
            elif label is None or val == label:
                break
        return out

    def _emit_exit_finallys(self, label, indent):
        """Text for every crossed FINALLY, or "" when none — which is the case
        for every jump in the corpus today, so emit stays byte-identical."""
        bodies = self._finallys_crossed(label)
        if not bodies:
            return ""
        return "".join(self._emit_body(b, indent) + "\n" for b in bodies)

    def _s_IrLoop(self, s, indent):
        """#69: thin wrapper over the per-form emit. A LABELLED loop gets a
        trailing `_ev_brk_<name>: ;` — the target of `BREAK <name>` — placed
        immediately after the loop's closing brace, which is the ONLY placement
        C++ accepts unconditionally: nothing is declared between the jump and the
        label at the label's own scope, so it can never bypass an initialization.
        The `CONTINUE` target is a different problem and lives in
        `_emit_loop_body` below. Both shapes were measured in Phase 0."""
        lbl = getattr(s, "label", None)
        # # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
        # (build_ir now tracks the lexical LABEL chain and bakes it into the dump.)
        # # #69 P5b: the LEXICAL label chain, for SNAPSHOT / STACKTRACE. Pushed
        # # around the body emit so a debug aid anywhere inside reports which
        # # labelled blocks it is standing in. Static — the chain is known at emit
        # # time, so it costs nothing at runtime and needs no kernel support.
        # if lbl:
        #     self._label_chain.append(lbl)
        self._exit_stack.append(("loop", lbl))
        try:
            out = self._s_IrLoop_form(s, indent)
        finally:
            self._exit_stack.pop()
            # # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
            # if lbl:
            #     self._label_chain.pop()
        if lbl:
            out += f"\n{' ' * indent}_ev_brk_{self._lbl(lbl)}: ;"
        return out

    def _emit_loop_body(self, s, indent):
        """Body text for a loop, with the `CONTINUE <name>` target if labelled.

        THE LABEL MUST SIT ONE SCOPE SHALLOWER THAN THE BODY'S DECLARATIONS.
        Phase 0 measured the naive placement being rejected outright:

            for (…) { if (c) goto cnt;  std::string s = "x";  cnt: ; }
            error: cannot jump from this goto statement to its label
            note: jump bypasses variable initialization

        …which is an ordinary Envzn program (`CONTINUE outer` before a local
        declaration). Wrapping the body in its own `{ }` puts every body
        declaration a level deeper, so the label bypasses nothing. The label is
        the LAST thing inside the loop braces, so the increment and condition
        still run — a jump to the loop TOP would skip the increment and hang.
        """
        body = self._emit_body(s.body, indent)
        lbl = getattr(s, "label", None)
        if not lbl:
            return body
        pad = " " * (indent - 4)
        inner = "\n" + self._emit_body(s.body, indent + 4) if s.body else ""
        return f"{pad}{{{inner}\n{pad}}}\n{pad}_ev_cnt_{self._lbl(lbl)}: ;"

    def _s_IrLoop_form(self, s, indent):
        pad = " " * indent
        if s.form is ir.LoopForm.FOR_IN:
            # FOR/IN → the iterator protocol: get an iterator, while-hasNext, bind
            # the loop var to next()'s slot 0 (a REFERENCE to the element). Wrapped
            # in a `{ }` block so `_ev_iter`/`_ev_nv` don't leak. Handled BEFORE the
            # shared `body` emit below — the body is emitted ONCE here (at the
            # deeper indent), so its `#line` directives aren't consumed twice.
            # emit/emitter.py FOR-IN lowering.
            i1 = " " * (indent + 4)
            inner_body = self._emit_loop_body(s, indent + 8)
            # DEAD-CANDIDATE 2026-11-05 — #19: `FOR x IN arr` over an array is a counted
            # loop build_ir writes (native-array-primitive-design §19.2), so only a class
            # collection reaches this lowering. Remove after a clean full run:
            # it = self.emit_expr(s.iterable)
            # it_t = getattr(s.iterable, "type", None)
            # _inner = (it_t.inner if it_t is not None and it_t.kind is TypeKind.REFERENCE
            #           else None)                  # `.inner` asserts on a non-wrapper
            # if (_inner is not None
            #         and _inner.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)):
            #     _recv, _sep = self._recv_form(s.iterable)
            #     it = _recv if _sep == "." else f"(*{_recv})"
            #     it_t = _inner
            # if it_t is not None and it_t.kind in (
            #         TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            #     # A raw `T[]` array (NOT the `Array[T]` wrapper class): its kernel
            #     # `iterator()` yields elements BY VALUE, but the shared body was
            #     # lowered for a REFERENCE(elem) var it DEREFERENCES (`*x` / `x->`) —
            #     # i.e. a POINTER — for EVERY element kind, value elements included
            #     # (see refReturnForInSmoke: `total + (*x)`). A value-array's by-value
            #     # `next()` can't hand back a stable pointer, so drive the loop by
            #     # INDEX over the array buffer and bind the var to a borrow pointer
            #     # INTO that buffer. `{it}` is bound once (it may be side-effecting,
            #     # e.g. `coll->ref()`). Bug #264 (value-array param) / #294 (object).
            #     if is_c_cells(
            #             s.iterable, getattr(self, "_cur_const_tables", ()),
            #             getattr(self, "_cur_owner", None)):
            #         # A CONSTANT table is C's array of its cells: the
            #         # bound is its extent, and each cell is borrowed in place.
            #         out = [f"{pad}{{",
            #                f"{i1}auto&& _ev_arr = {it};",
            #                f"{i1}for (int64_t _ev_i = 0; _ev_i < (int64_t)std::extent_v<"
            #                f"std::remove_reference_t<decltype(_ev_arr)>>; ++_ev_i) {{",
            #                f"{i1}    auto {s.var} = &{self._arr_slot('_ev_arr', '_ev_i')};"]
            #     else:
            #         out = [f"{pad}{{",
            #                f"{i1}auto&& _ev_arr = {it};",
            #                f"{i1}for (int64_t _ev_i = 0; _ev_i < "
            #                f"{'_ev_arr.store.length' if self._native_elem(it_t) is not None else '_ev_arr.length()'}; "
            #                f"++_ev_i) {{",
            #                f"{i1}    {self._raw_array_forin_bind(s.var, it_t)}"]
            #     # #67: this branch is ALREADY an index loop, so `WITH INDEX`
            #     # costs one const alias. `const` is not the enforcement of the
            #     # read-only rule (E4032 in analyze is) — it is a second lock at
            #     # the C++ level, free here because this branch never needs to
            #     # mutate the user's name. `continue` is correct for free: the
            #     # increment is in the for-slot, not the body tail.
            #     if getattr(s, "index_var", None):
            #         out.append(f"{i1}    const int64_t {s.index_var} = _ev_i;")
            # Class collection / user `Iterator OF T`: choose the member
            # accessor from the iterable's lowered form the way ordinary
            # method-call emit does (_recv_form) — an owning handle uses
            # `->`, a `const T&` REFERENCE/value iterable uses `.` (issue
            # #143). pipe-XOR `next()` extracted with `_EvGet<0>`.
            recv, sep = self._recv_form(s.iterable)
            # #67: with `WITH INDEX`, the `while` becomes a `for` so the
            # increment sits in the FOR-SLOT. This is load-bearing, not
            # cosmetic: locked rule 7 says the index advances on CONTINUE,
            # and a `++i` at the body tail is SKIPPED by `continue` —
            # measured in the Phase-0 probe, which produced 0,1,2 where
            # 0,2,4 was required. The for-slot also leaves the index at the
            # triggering element after BREAK, which rule 7 also requires.
            # Without an index the `while` is emitted verbatim, so every
            # existing FOR/IN stays byte-identical against golden.
            # Phase 3: `iterator()`, `hasNext()` and `next()` are the functions they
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
            has_next = self._call_by_name(_iter_name, "hasNext", "_ev_iter", "->", "", 0)
            if getattr(s, "index_var", None):
                head = f"{i1}for (int64_t {s.index_var} = 0; {has_next}; ++{s.index_var}) {{"
            else:
                head = f"{i1}while ({has_next}) {{"
            out = [
                f"{pad}{{",
                f"{i1}auto _ev_iter = {self._call_by_name(_it_name, 'iterator', recv, sep, '', 0)};",
                head,
                f"{i1}    auto _ev_nv = {self._call_by_name(_iter_name, 'next', '_ev_iter', '->', '', 0)};",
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
            # zero times with no diagnostic (gh #400). A constant step's sign is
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
            # int64_t, not int32_t (2026-08-24). Must agree with the analyzer's
            # type for the same variable (`expr_typing` FOR_RANGE arm) — the idiom
            # `FOR i = 0 UNTIL .length` counts against an int64 bound since item 4,
            # and an int32 counter mismatches it at every site.
            # The counter's C++ type is the one the EvIR states
            # (`IrLoop.counter_type`); every bound already matches it.
            head = f"{pad}for ({self._ty(s.counter_type)} {s.var} = {frm}; {cond}; {step}) {{"
            return f"{head}{body_block}\n{pad}}}{self._emit_fill_after(s, pad)}"
        if s.form is ir.LoopForm.REPEAT:
            # #69: `count is None` is the BARE infinite form `REPEAT { }`.
            # `for (;;)` rather than `while (true)` — it is the idiom that draws
            # no -Wall constant-condition complaint.
            if s.count is None:
                head = f"{pad}for (;;) {{"
            else:
                n = self._rep_n
                self._rep_n += 1
                count = self.emit_expr(s.count)
                # int64_t: the count is an int64 expression, and an int32_t
                # counter against it is the narrowing every other loop lost
                # in Phase 4 (2026-09-08).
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
            # sit in the for-header. emit/emitter.py C-style for.
            init = self._inline_stmt(s.init) if s.init is not None else ""
            cond = self._emit_cond(s.cond) if s.cond is not None else ""
            step = self._inline_stmt(s.c_step) if s.c_step is not None else ""
            head = f"{pad}for ({init}; {cond}; {step}) {{"
            return f"{head}{body_block}\n{pad}}}{self._emit_fill_after(s, pad)}"
        raise NotImplementedError(f"loop form {s.form}: later 49c")

    # DEAD-CANDIDATE 2026-11-05 — #19: build_ir writes `FOR x IN arr` over an array (a counted loop over proven cells) as EvIR
    # (native-array-primitive-design §19.13), so no emitter lowers it. Remove after a
    # clean full run:
    # def _raw_array_forin_bind(self, var, arr_t):
    #     """Bind a raw-array `FOR/IN` loop var to a borrow POINTER into the array buffer
    #     at `_ev_arr.data()[_ev_i]`, matched to the pointer shape the (shared) body
    #     expects for a `REFERENCE(elem)` var. A heap class / interface element is stored
    #     as an owning handle, so `.get()` yields the referent pointer; a value / struct /
    #     value-class element is stored bare, so `&` takes the element's address.
    #     `arr_t` is the array type. Bug #264 / #294."""
    #     # The array CELL storage is the ground truth: an owning handle
    #     # (`_ev_unique<T>` / `_ev_shared<T>` — String and every heap class /
    #     # interface) needs `.get()` to reach the referent; a bare cell (struct,
    #     # value-class, primitive) needs `&` to take the element's address.
    #     es = tl._array_elem(arr_t.inner, self.u).strip()
    #     handle_stored = es.startswith(("_ev_unique<", "_ev_shared<",
    #                                    "ENVZN::_ev_unique<", "ENVZN::_ev_shared<"))
    #     elem = self._native_elem(arr_t)
    #     if handle_stored:
    #         return f"auto {var} = {self._arr_slot('_ev_arr', '_ev_i', elem)}.get();"
    #     return f"auto {var} = &{self._arr_slot('_ev_arr', '_ev_i', elem)};"

    def _inline_stmt(self, s):
        """Render a statement for a `for(...)` header: no indent, no trailing
        ';', and no `#line` directive (either would break the one-line header).
        Reuses the real statement emitters so the decl/assignment lowering is
        never duplicated."""
        saved = self._suppress_line
        self._suppress_line = True
        try:
            txt = self.emit_stmt(s, 0).strip()
        finally:
            self._suppress_line = saved
        return txt[:-1] if txt.endswith(";") else txt

    def _s_IrMatch(self, s, indent):
        if s.subject_kind is ir.MatchSubject.VALUE:
            # value/enum-case MATCH → `if (subj == p0){…} else if (subj == p1){…}`.
            pad = " " * indent
            subj = self.emit_expr(s.subject)
            out = []
            for i, arm in enumerate(s.arms):
                kw = "if" if i == 0 else "} else if"
                if arm.cond is not None:
                    # Bug #18 implicit-subject WHEN (operator-prefix `WHEN == x`,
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
            # STATUS MATCH (Bug #34) → a kind-comparison chain `if (s.kind ==
            # _EvStatus::StatusKind::X){…}`. A FAILURE/PARTIAL_SUCCESS arm with a bind
            # prepends `_ev_unique<String> {name} = ENVZN::_string_from_utf8(
            # s.message);` to the body. emit/match.py:_emit_status_match.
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
            # `cond` when present and fall back to `pattern`. Mirrors first-gen
            # emit_value_match (the `s.expr is None` branch).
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
        """TRY / CATCH / FINALLY. C++ has no `finally`, so a FINALLY body is
        duplicated: once in a catch-all that rethrows (exception path) and once
        after the try (normal-exit path). emit/match.py:emit_try."""
        pad = " " * indent
        ipad = " " * (indent + 4)

        def recover_arms(out, catch_pad, body_indent):
            # Phase 3 step 6 (Q3, X8): ONE `catch` of the carrier; the RECOVER
            # clauses are tried in order with `ev_is` on the raised object's tag (a
            # clause names a class or any ancestor of it), and no match rethrows.
            # The bind is the object seen through the clause's class: a C++ value
            # reference, so its members use value-dot (a ref_var in the arm body).
            # Bug #280: `tl._qualified` emits `Module::Type` for a cross-module type.
            cpad = " " * body_indent
            out.append(f"{catch_pad}}} catch (ENVZN::EvRaised& __ev_raised) {{")
            for k, c in enumerate(s.catches):
                t = tl._qualified(c.error_type)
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

        out = [f"{pad}try {{"]
        if s.finally_body is not None and s.catches:
            # TRY + CATCH + FINALLY: inner try with user catches, outer catch-all
            # runs FINALLY + rethrow; then FINALLY again on the normal path.
            out = [f"{pad}try {{", f"{ipad}try {{"]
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
            out.append(self._emit_body(s.body, indent + 4))
            recover_arms(out, pad, indent + 4)
            out.append(f"{pad}}}")
        return "\n".join(x for x in out if x != "")

    def _s_IrPanic(self, s, indent):
        # I.M.ii — the compiler injects the throw-site fields (filename,
        # line_number, threadName) onto the constructed error before throwing.
        # Error and its subclasses are value/copyable (char[]/int32 members), so
        # build the instance as a named local, stamp the site, then throw it.
        # `threadName` reads the current PARALLEL task's name (empty on the main
        # thread) via the kernel helper — the "reading the Task name at the C++
        # level" that sidesteps Bug #180.
        pad = " " * indent
        ip = " " * (indent + 4)

        # Borrow-ABI: an Error ctor's String/ByteBuffer message param is a `T*`
        # borrow since the flip, so a handle-ABI-class throw argument (the message
        # String — a literal, a handle, a `$!` read) routes through the borrow
        # adapter (→ `.get()` / pass); an `int32` code and the like stay by value.
        def _throw_arg(a):
            at = getattr(a, "type", None)
            return (
                self._emit_borrow_arg(a)
                if (at is not None and tl.is_handle_abi_class(at))
                else self.emit_expr(a)
            )

        args = ", ".join(_throw_arg(a) for a in s.args)
        # #296: qualify a cross-module error type (`Module::Type`) so the
        # constructed local names the dep namespace (mirror of the RECOVER catch).
        cls = tl._qualified(s.cls)
        # Phase 3: an object class has no constructor; the error is built by its INIT.
        ctor = f"{cls} __ev_err = ENVZN::_ev_build_value<{cls}>({args});"
        # DEAD-CANDIDATE 2026-11-10 — construction by C++ constructor; remove after a clean full run:
        # ctor = f"{cls} __ev_err({args});" if args else f"{cls} __ev_err;"
        file_lit = _u32_array_literal(_source_rel(getattr(s.span, "file", "") or ""))
        line_no = int(getattr(s.span, "line", 0) or 0)
        return "\n".join(
            [
                f"{pad}{{",
                f"{ip}{ctor}",
                # The error's tag names its concrete class (LENS_LOWERING_DESIGN §2.1):
                # a thrown error is built here, never through make_ev_unique.
                f"{ip}ENVZN::_ev_stamp_classname(&__ev_err);",
                f"{ip}__ev_err.siteFile = {file_lit};",
                f"{ip}__ev_err.line_number = {line_no};",
                # DEAD-CANDIDATE 2026-11-04 — the gate's off arm read
                #     `ENVZN::_ev_current_thread_name_chars()` (retired with EvArray).
                f"{ip}__ev_err.siteThread = ev_clone(&ENVZN::_ev_current_thread_name()->data);",
                f"{ip}ENVZN::_ev_raise(std::move(__ev_err));",  # the carrier (Q3)
                f"{pad}}}",
            ]
        )

    def _s_IrBlock(self, s, indent):
        pad = " " * indent
        lbl = getattr(s, "label", None)
        if lbl:
            # # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
            # self._label_chain.append(lbl)          # P5b — see _s_IrLoop
            self._exit_stack.append(("loop", lbl))
        try:
            body = self._emit_body(s.body, indent + 4)
        finally:
            if lbl:
                self._exit_stack.pop()
                # # DEAD-CANDIDATE 2026-11-12 — superseded by the build_ir dump (snapshot-stacktrace-c-design §4.2); remove after a clean full run.
                # self._label_chain.pop()
        out = f"{pad}{{{chr(10) + body if body else ''}\n{pad}}}"
        # #69: a LABELLED bare block — the early-exit ladder. BREAK-only (a block
        # has no next iteration), so it needs the trailing target and nothing else.
        if lbl:
            out += f"\n{pad}_ev_brk_{self._lbl(lbl)}: ;"
        return out

    def _s_IrUnsafe(self, s, indent):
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
