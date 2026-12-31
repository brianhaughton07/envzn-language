# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/expr_literal.py — ExprLiteralMixin — literal / status / presence expression emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

# DEAD-CANDIDATE 2026-12-03 — imported only by _array_elem_is_value, retired below:
# from compiler.common import primitives
from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir
from compiler.cxx_emit import type_lowering as tl

from .support import _CHAR_CPP_ESCAPES, _cpp_int_literal, _cstring_literal


def native_array_literal(inst: str, tc: str, cells: list, *, table: str | None = None) -> str:
    """Does:    builds a native array literal ("a reserve plus stores"): the
             `NativeArray[T]` instance built at its length, then each slot written.
    When:    _e_IrArrayLit and native_char32_literal here; _s_IrLet (stmt_assign.py);
             _nd_from_extents (expr_index_create.py).
    Expects: inst: the instance's C++ type. tc: the slot's C++ type. cells: the
             cells' C++ texts, in order. table: a constant initializer for the cells
             (a String literal's `U"…"`), or None.
    Returns: `<inst>()`, the plain `CREATE()`, when there are no cells; with a
             `table`, a lambda that copies it in with one `memcpy` of `len(cells)`
             slots; otherwise a lambda that takes the cells as its ARGUMENTS and
             moves each into its slot, in order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The length is set before any cell is written: an unwritten slot is all-zero,
    which is EMPTY and drops as nothing, so a cell that throws part-way leaks
    nothing. The cells are arguments, not the body, so they are evaluated in the
    caller's full-expression: a temporary a cell borrows (a FormatArgument over
    `x INTO String`) lives until that expression ends, as it did with the C++
    array's variadic maker.
    """
    n = len(cells)
    if n == 0:
        return f"{inst}()"
    if table is not None:
        return (
            f"([]() {{ {inst} _a(int64_t({n})); static constexpr {tc} _c[] = {table}; "
            f"std::memcpy(_a.store.data, _c, {n} * sizeof({tc})); _a.store.length = {n}; "
            f"return _a; }}())"
        )
    # The cells are the lambda's ARGUMENTS, not its body: evaluated in the caller's
    # full-expression, a temporary a cell borrows (a FormatArgument over `x INTO
    # String`) lives until that expression ends, as it did with the C++ array's
    # variadic maker. Written in order, each moved into its slot.
    return (
        f"([](auto&&... _c) {{ {inst} _a(int64_t({n})); _a.store.length = {n}; "
        f"{tc}* _s = static_cast<{tc}*>(_a.store.data); int64_t _k = 0; "
        f"((_s[_k++] = std::forward<decltype(_c)>(_c)), ...); return _a; }}"
        f"({', '.join(cells)}))"
    )


def native_char32_literal(text: str) -> str:
    """Does:    builds `text` as a `char32[]`, the `NativeArray[char32]` instance, for a
             String.
    When:    _e_IrStringLit, and _u32_array_literal (stmt_control.py) for the site
             file stamped at a throw.
    Expects: text: the string's characters.
    Returns: native_array_literal's text, with _u32_literal's `U"…"` as the table.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.cxx_emit.names import instance_identifier

    inst = "ENVZN::" + instance_identifier("ENVZN:NativeArray[char32]")
    return native_array_literal(inst, "char32_t", list(text), table=_u32_literal(text))


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class ExprLiteralMixin(_MixinBase):
    # ── literals ─────────────────────────────────────────────────────────────
    def _e_IrStringLit(self, e):
        """Does:    emits a string literal as a new String over a `char32[]` of its
                 characters and its length.
        When:    lower_node's IrStringLit row, through emit_expr.
        Expects: e: the IrStringLit.
        Returns: `make_ev_unique<String>(<char32 literal>, <length>)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"make_ev_unique<String>({native_char32_literal(e.value)}, {len(e.value)})"

    def _e_IrIntLit(self, e):
        """Does:    emits an integer literal; a literal the analyzer typed as the octet
                 `binary` is cast to it.
        When:    lower_node's IrIntLit and IrBinaryLit rows, through emit_expr.
        Expects: e: the IrIntLit or IrBinaryLit; `fmt` and `digits` may be absent.
        Returns: _cpp_int_literal's text (an int128 as halves, a value past INT64_MAX
                 as `ull`, a hex source literal as hex), wrapped in
                 `static_cast<binary>(…)` when the literal's type is `binary`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # int128 (>UINT64_MAX) → hi/lo halves; >INT64_MAX → `ull`; a negative
        # magnitude past INT64_MAX folds the sign in (see _cpp_int_literal).
        # `fmt` reproduces a hex source literal as hex.
        lit = _cpp_int_literal(e.value, getattr(e, "fmt", ""), getattr(e, "digits", ""))
        # A literal the analyzer TYPED as the octet must emit as one. `binary`
        # lowers to `enum class binary : uint8_t`, which compares with and
        # combines with nothing but itself — so `c >= 0x41` emitted a bare C++
        # `int` and clang rejected a comparison the analyzer had already accepted
        # by letting the literal adopt `binary`. Same failure `_e_IrCharLit`
        # records below: the emitted C++ stopped saying what the analyzer decided.
        _d = getattr(getattr(e, "type", None), "decl", None)
        if getattr(_d, "name", "") == "binary":
            return f"static_cast<{self._ty(e.type)}>({lit})"
        return lit

    def _e_IrFloatLit(self, e):
        """Does:    emits a float literal as Python's `repr` of its value, with `.0` added
                 when that has no `.` or exponent.
        When:    lower_node's IrFloatLit row, through emit_expr.
        Expects: e: the IrFloatLit.
        Returns: the C++ literal text.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        s = repr(e.value)
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s

    def _e_IrCharLit(self, e):
        """Does:    emits a character literal whose PREFIX matches its resolved width: `u8''`
                 for char8, `u''` for char16, `U''` for char32.
        When:    lower_node's IrCharLit row, through emit_expr.
        Expects: e: the IrCharLit.
        Returns: the C++ character literal: an escape from _CHAR_CPP_ESCAPES, printable
                 ASCII as itself, anything else as a `\\U` universal character name. A
                 value that is not a single character becomes `\\U00000000`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # char → a C++ character literal whose PREFIX matches the resolved width:
        # `u8''` for char8, `u''` for char16, `U''` for char32. Emitting `U''` for
        # all three was correct by accident — the ladder only gives char8 an ASCII
        # code point, which converts cleanly — but it wrote a `char32_t` literal
        # into a `char8_t` slot, so the emitted C++ stopped saying what the
        # analyzer decided. Escape table / printable-ASCII / \U universal-
        # character-name.
        _n = getattr(getattr(e, "type", None), "decl", None)
        _pfx = {"char8": "u8", "char16": "u"}.get(getattr(_n, "name", "") or "", "U")
        v = e.value
        esc = _CHAR_CPP_ESCAPES.get(v)
        if esc is not None:
            return f"{_pfx}'{esc}'"
        cp = ord(v) if len(v) == 1 else 0
        if 0x20 <= cp <= 0x7E:
            return f"{_pfx}'{v}'"
        return f"{_pfx}'\\U{cp:08X}'"

    def _e_IrNone(self, e):
        """Does:    emits NONE / EMPTY as the absence value of its type.
        When:    lower_node's IrNone row, through emit_expr.
        Expects: e: the IrNone; its type may be None.
        Returns: `nullptr` for a class or interface slot, and for an OPTIONAL of one; `{}`
                 for any other non-OPTIONAL type — the TYPE DEFAULT (I.D.iv), the one
                 spelling correct for a primitive, value class, struct or unbound T;
                 `std::nullopt` for an OPTIONAL of anything else and for an untyped node.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # NONE → `nullptr` for a heap-class slot (`_ev_unique<T>`, natively nullable
        # in 2.0 — incl. wrapper collections and interface handles); `std::nullopt`
        # for a genuine value-shaped `std::optional<prim>`.
        t = e.type
        if t is not None:
            if t.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
                return "nullptr"
            if (
                t.kind is TypeKind.OPTIONAL
                and t.inner is not None
                and t.inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
            ):
                return "nullptr"
            # A BARE slot — a primitive, a value class, a struct, or a TYPE PARAM
            # — is not `std::optional` at all, so `std::nullopt` does not even
            # convert; the absence value for a bare type is the TYPE DEFAULT
            # (I.D.iv). `{}` is value-initialisation: 0 for a scalar, nullptr for
            # a pointer, all-members-zero for an aggregate, and the default ctor
            # for a class — the one spelling that is correct for an unbound T,
            # which is exactly what a generic veneer's zero-fill needs.
            #
            # Fixed HERE rather than in the parser: `EMPTY` must keep parsing to
            # NoneLit because the ANALYZER reads that node as ABSENCE — mapping
            # it to EmptyLit makes `Widget w = EMPTY` look like a value
            # assignment and trips E3023 multi-owner (absenceSmoke catches it).
            if t.kind is not TypeKind.OPTIONAL:
                return "{}"
        return "std::nullopt"

    def _e_IrArrayLit(self, e):
        """Does:    emits an array literal.
        When:    lower_node's IrArrayLit row, through emit_expr.
        Expects: e: the IrArrayLit; its type may be a REFERENCE to the array.
        Returns: native_array_literal's text for a native 1-D array; otherwise (a fixed
                 `T[N]`, whose cells are C's own array) a brace list `{e0, e1, …}`, and
                 `{}` for no elements.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting an element propagates.
        """
        elem = self._native_elem(e.type)
        if elem is not None:
            at = e.type.inner if e.type.kind is TypeKind.REFERENCE else e.type
            return native_array_literal(
                tl.native_array_instance(at),
                tl._array_elem(elem, self.u),
                [self.emit_expr(el) for el in e.elements],
            )
        # array literal → C++ brace-init list `{e0, e1, …}`; `[]` → `{}`.
        # (spec:array-literal)
        #
        # Every `T[]` literal returns above. A `T[N]`'s cells are C's own array, whose
        # brace initializer move-initializes an object cell as well.
        # VALUE-element brace-init: each element is a value, so a raw-pointer
        # reference element (`[refInt, 5]`) derefs to its value. (Object-shape
        # adapter: reference -> value.)
        return "{" + ", ".join(self.emit_expr(el) for el in e.elements) + "}"

    # DEAD-CANDIDATE 2026-12-03 — no caller in compiler/, evc or tests. Remove after a clean
    # full run:
    # def _array_elem_is_value(self, arr_t) -> bool:
    #     """Does:    tests whether an array type backs onto `_ValueArray` (brace-init-able)
    #              rather than `_ObjectArray`, mirroring the C++ `ev_is_blittable_v<T>`
    #              (`is_arithmetic || is_enum`) that `EvArray<T>` selects on.
    #     When:    no live caller.
    #     Expects: arr_t: an array ResolvedType, or None.
    #     Returns: True for an ENUM element, a PRIMITIVE not backed by a value class, and
    #              when the element is unknown (not a wrapper, or None); False for every
    #              other element (class, interface, struct, String).
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     elem = arr_t.inner if (arr_t is not None and arr_t.is_wrapper) else None
    #     if elem is None:
    #         return True
    #     if elem.kind is TypeKind.ENUM:
    #         return True
    #     if elem.kind is TypeKind.PRIMITIVE:
    #         nm = elem.decl.name if elem.decl is not None else ""
    #         return not primitives.is_value_class_backed(nm)
    #     return False

    # ── status / presence / pipe / lambda / foreign ───────────────────────────
    # IrStatusLit / IrIsStatus / IrEmpty / IrForeignExpr lower via the canonical
    # node_lowering table (retired `_e_Ir*` stubs). `_status_message_arg` stays
    # here — it is IrStatusLit's computed `msg` slot (node_lowering._status_msg).
    def _status_message_arg(self, msg) -> str:
        """Does:    emits a STATUS literal's message argument.
        When:    node_lowering._status_msg, the computed `msg` slot of the IrStatusLit
                 rows.
        Expects: msg: the message's IR expression.
        Returns: a C string literal for an IrStringLit (the `const char*` overload);
                 otherwise `ENVZN::_utf8_from_string(<msg>)` for a runtime String, its
                 argument taken through `_ev_self` for a CONSTANT String, which is a value
                 (`const String&`) where every other String is a handle or a pointer.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the message propagates.
        """
        if isinstance(msg, ir.IrStringLit):
            return _cstring_literal(msg.value)
        text = self.emit_expr(msg)
        if isinstance(msg, ir.IrVarRef) and msg.binding is ir.Binding.CONSTANT:
            from compiler.cxx_emit.emitter.expr_ref import _is_string_constant

            if _is_string_constant(msg):
                text = f"_ev_self({text})"
        return f"ENVZN::_utf8_from_string({text})"

    def _e_IrIsValid(self, e):
        """Does:    emits the `IS VALID` presence test, or its negation.
        When:    lower_node's IrIsValid row, through emit_expr.
        Expects: e: the IrIsValid; `e.negated` selects the negation.
        Returns: the parenthesized test: `static_cast<bool>(_ev_ref_of(x))` for a
                 REFERENCE to a type parameter (a pointer for a heap class, the value for
                 a blittable value class); `static_cast<bool>(x)`
                 for any other REFERENCE; `x.has_value()` for an OPTIONAL of a non-class;
                 `_ev_is_present(x)` for a type parameter or a non-wrapper value class
                 (R24); otherwise a `nullptr` comparison.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error emitting the subject propagates.

        Concrete code never reaches the value-class arm: E6068 reports a presence test
        on a value class, and R24 exempts only the stamped instance test.
        """
        # `IS VALID` presence test. A value-shaped optional (std::optional<prim>)
        # → `.has_value()`; a class-opt / owning class handle (`_ev_unique<T>`,
        # nullptr ≡ NONE) / foreign handle → a nullptr check.
        # (weak-ref `.is_valid()` deferred.)
        inner = self.emit_expr(e.subject)
        t = e.subject.type
        # A REFERENCE handle (raw `const T*`/`T*`, e.g. a `=@`-bound local or a
        # FOR/IN loop var) exposes `operator bool` → `static_cast<bool>` (shape-
        # agnostic over `_ev_ref_t<T>`).
        # A `REFERENCE T` on a TYPE PARAMETER is `_ev_borrow_t<T>`: a raw pointer
        # for a heap class, the VALUE for a blittable value class (Money), which
        # has no `operator bool`. `_ev_ref_of` is the identity on the pointer and
        # takes the address of the value, so one test covers both — null for a
        # borrowed class, always present for a value (Array.appendCopy on
        # Array[Money]).
        if (
            t is not None
            and t.kind is TypeKind.REFERENCE
            and getattr(t, "inner", None) is not None
            and t.inner.kind is TypeKind.TYPE_PARAM
        ):
            return (
                f"(!static_cast<bool>(ENVZN::_ev_ref_of({inner})))"
                if e.negated
                else f"(static_cast<bool>(ENVZN::_ev_ref_of({inner})))"
            )
        if self._ref_shaped(t):
            return (
                f"(!static_cast<bool>({inner}))" if e.negated else f"(static_cast<bool>({inner}))"
            )
        if (
            t is not None
            and t.kind is TypeKind.OPTIONAL
            and t.inner.kind not in (TypeKind.CLASS, TypeKind.INTERFACE)
        ):
            return f"(!{inner}.has_value())" if e.negated else f"({inner}.has_value())"
        # A parametric type-param T: at instantiation T may be an owning handle
        # (`_ev_unique<X>` — null-check) OR a value-class (DynamicString — no EMPTY
        # state, always present, no `operator bool`). `_ev_is_present` dispatches on
        # T's storage shape so the same emit works for both — a bare `== nullptr`
        # would not compile against a value-class T.
        # A template INSTANCE's `IS VALID` on what was `T` (R24): for a VALUE class
        # it is "the runtime test, unchanged" — the generic's `_ev_is_present`,
        # since a value has no `nullptr` to compare with (`Array[Money].append`,
        # money flag-on). Concrete code never reaches here: E6068 reports a presence
        # test on a value class, and R24 exempts only the stamped instance test.
        if t is not None and (
            t.kind is TypeKind.TYPE_PARAM
            or (t.kind is TypeKind.VALUE_CLASS and not getattr(t, "is_wrapper", False))
        ):
            return f"(!_ev_is_present({inner}))" if e.negated else f"(_ev_is_present({inner}))"
        op = "==" if e.negated else "!="
        return f"({inner} {op} nullptr)"

    def _e_IrPipeRead(self, e):
        """Does:    emits a pipe-slot read: `$=` as `_EvGet<i>(temp)`, `$!` as the status
                 message made a String, `$#` as the status code.
        When:    lower_node's IrPipeRead row, through emit_expr.
        Expects: e: the IrPipeRead.
        Returns: the C++ read text.
        Mutates: nothing.
        Fails:   never.
        Errors:  NotImplementedError for any other slot kind: a compiler bug, never a
                 user error.
        """
        # $= → _EvGet<i>(temp); $! → _string_from_utf8(get<status>.message);
        # $# → get<status>.code.
        t = e.temp_name
        if e.slot_kind is ir.PipeSlotKind.SLOT:
            return f"_EvGet<{e.slot_index}>({t})"
        if e.slot_kind is ir.PipeSlotKind.STATUS_MSG:
            return f"ENVZN::_string_from_utf8(_EvGet<{e.slot_index}>({t}).message)"
        if e.slot_kind is ir.PipeSlotKind.ERRCODE:
            return f"_EvGet<{e.slot_index}>({t}).code"
        raise NotImplementedError(f"pipe slot kind {e.slot_kind}")

    def _e_IrLambda(self, e):
        """Does:    emits a lambda literal (I.F.v) as a C++ lambda capturing by reference
                 `[&]`, each param an `auto&&` forwarding reference.
        When:    lower_node's IrLambda row, through emit_expr.
        Expects: e: the IrLambda: a block body (`is_block`, `body_stmts`) or an
                 expression body (`body_expr`).
        Returns: the lambda text; a block body's statements are emitted at indent 0.
        Mutates: nothing of its own; emitting the body may.
        Fails:   never.
        Errors:  none of its own; an error emitting the body propagates.

        `auto&&` (not bare `auto`) is load-bearing: a CLASS element passed to the
        lambda is a move-only `_ev_unique<T>` whose copy constructor is deleted
        (Array[Widget]->filter(…)). V1 lambdas are non-escaping, so `[&]` is safe; the
        analyzer's §D inference checked the signature.
        """
        # I.F.v — a lambda literal lowers to a C++ lambda with forwarding-reference
        # `auto&&` params and full capture-by-reference `[&]`. `auto&&` (not bare
        # `auto`) is load-bearing: a CLASS element passed to the lambda is a move-
        # only owning handle (`_ev_unique<T>`) whose copy ctor is deleted, so a
        # by-value `auto` param fails to compile (Array[Widget]->filter(…)); the
        # forwarding reference binds primitives and class handles alike without a
        # copy. V1 lambdas are non-escaping, so `[&]` is safe and needs no per-
        # lambda type machinery; the analyzer's §D inference checked the signature.
        params = ", ".join(f"auto&& {p}" for p in e.params)
        if e.is_block:
            # A RETURN in the lambda's body is the lambda's own, even inside a task.
            enclosing_exit, self._task_exit = self._task_exit, None
            try:
                body = "\n".join(self.emit_stmt(s, 0) for s in e.body_stmts)
            finally:
                self._task_exit = enclosing_exit
            return f"[&]({params}) {{\n{body}\n}}"
        return f"[&]({params}) {{ return ({self.emit_expr(e.body_expr)}); }}"


def _u32_literal(text):
    """Does:    builds a `char32_t` string literal (`U"..."`) for `text`, escaped
             exhaustively.
    When:    native_char32_literal, as the table of a String's `char32[]`.
    Expects: text: the string.
    Returns: the literal. A quote, a backslash and `?` are escaped; printable ASCII
             stays literal so the C++ reads; anything else goes out as
             `\\U########`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Anything outside printable ASCII goes out as \\U######## rather than raw
    bytes: unambiguous, ASCII-safe in the emitted file, and it sidesteps source
    encoding entirely.

    `?` is escaped even though it is printable. Two consecutive `?` open a
    TRIGRAPH (`??=` and friends) and clang warns on the sequence; with ~2.8k
    literal sites, any text containing `??` -- a URL query, doubled punctuation
    -- would light up the build.
    """
    out = []
    for ch in text:
        cp = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "?":
            out.append("\\?")
        elif 0x20 <= cp <= 0x7E:
            out.append(ch)
        else:
            out.append("\\U%08X" % cp)
    return 'U"' + "".join(out) + '"'
