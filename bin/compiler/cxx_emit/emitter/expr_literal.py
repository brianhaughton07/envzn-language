# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/expr_literal.py — ExprLiteralMixin — literal / status / presence expression emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import primitives
from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir
from compiler.cxx_emit import type_lowering as tl

from .support import _CHAR_CPP_ESCAPES, _cpp_int_literal, _cstring_literal


def native_array_literal(inst: str, tc: str, cells: list, *, table: str | None = None) -> str:
    """A native array literal (native-array-primitive-design §19.2: "a reserve plus
    stores"): the `NativeArray[T]` instance `inst` built at its length, then each
    slot (`tc`) written. A constant `table` (a String literal's `U"…"`) is one
    `memcpy` of `len(cells)` slots. The length is set before any cell is written: an
    unwritten slot is all-zero, which is EMPTY and drops as nothing, so a cell that
    throws part-way leaks nothing. Empty is the plain `CREATE()`."""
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
    """`text` as a `char32[]` — the `NativeArray[char32]` instance — for a String."""
    from compiler.cxx_emit.names import instance_identifier

    inst = "ENVZN::" + instance_identifier("ENVZN:NativeArray[char32]")
    return native_array_literal(inst, "char32_t", list(text), table=_u32_literal(text))


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class ExprLiteralMixin(_MixinBase):
    # ── literals (emit/emitter.py:_emit_StringLit/_emit_IntLit/…) ──────────────
    def _e_IrStringLit(self, e):
        return f"make_ev_unique<String>({native_char32_literal(e.value)}, {len(e.value)})"
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch retired the gate (native-array-primitive §19.3); remove after a clean full run:
        # # String storage is char32[] (UTF-32). A literal emits as a `U"..."`
        # # string literal plus its LENGTH, consumed by the (pointer, length)
        # # constructor.
        # #
        # # It used to emit a brace-init list of hex codepoints, which IS a
        # # `std::initializer_list` -- banned from emitted code -- and which cost
        # # one comma-separated integer per character across ~2.8k literal sites.
        # # A `U"..."` literal is static read-only data the linker can merge, and
        # # the constructor bulk-fills from it.
        # #
        # #
        # # ONE allocation, not two. The array built here used to be passed to
        # # `String(const EvArray&)`, which reserved a SECOND buffer and copied
        # # into it — two heap allocations and two memcpys for every literal in
        # # the program, ~2,800 of them, with the first array destroyed
        # # immediately.
        # #
        # # The second argument selects String's literal constructor,
        # # `INIT(char32[] origin, int64 length)`. Because an owning param lowers to a
        # # BY-VALUE `EvArray<char32_t>` parameter, C++17's guaranteed copy
        # # elision constructs the prvalue below directly into it — no temporary
        # # is materialised — and the constructor move-assigns the buffer pointer
        # # into `String::data`. Measured 2 allocations -> 1.
        # #
        # # The length is redundant with the array's own, and deliberately so: it
        # # gives that INIT a different ARITY from `INIT(REFERENCE char32[])`.
        # # Owning and REFERENCE of the same type at the same arity both lower to a
        # # one-argument constructor over `EvArray<char32_t>` and clang rejects
        # # the pair as ambiguous — so the extra argument is what lets the two
        # # coexist. See String.ev for the full note.
        # # THE EMPTY LITERAL TAKES THE SAME TWO-ARGUMENT CTOR (2026-09-16).
        # #
        # # It used to emit the ONE-argument form, which was harmless only while
        # # `INIT(REFERENCE char32[] origin)` also lowered to a one-argument ctor
        # # over `EvArray<char32_t>` BY VALUE — the two were interchangeable. Since
        # # `REFERENCE T[]` joined the pointer ABI that ctor is
        # # `String(const EvArray<char32_t>*)`, so the one-argument call passes a
        # # VALUE where a pointer is wanted: "no matching constructor for
        # # initialization of 'ENVZN::String'", 19 sites, every `RETURN ("")`.
        # #
        # # Using the two-argument form is what the note above already argues for
        # # on its own terms — the extra length is what gives the literal ctor an
        # # arity of its own — and it removes the last case where an empty literal
        # # and a non-empty one construct a String differently.
        # if e.value == "":
        #     return ('make_ev_unique<String>(ENVZN::_ValueArray<char32_t>(), 0)')
        # return ('make_ev_unique<String>(ENVZN::_ValueArray<char32_t>('
        #         + _u32_literal(e.value) + ', ' + str(len(e.value)) + '), '
        #         + str(len(e.value)) + ')')

    def _e_IrIntLit(self, e):
        # int128 (>UINT64_MAX) → hi/lo halves; >INT64_MAX → `ull`; a negative
        # magnitude past INT64_MAX folds the sign in (see _cpp_int_literal).
        # emit:1713. `fmt` reproduces a hex source literal as hex.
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
        s = repr(e.value)
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s

    def _e_IrCharLit(self, e):
        # char → a C++ character literal whose PREFIX matches the resolved width:
        # `u8''` for char8, `u''` for char16, `U''` for char32. Emitting `U''` for
        # all three was correct by accident — the ladder only gives char8 an ASCII
        # code point, which converts cleanly — but it wrote a `char32_t` literal
        # into a `char8_t` slot, so the emitted C++ stopped saying what the
        # analyzer decided. Escape table / printable-ASCII / \U universal-
        # character-name, as before. (2026-08-26.)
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
        # NONE → `nullptr` for a heap-class slot (`_ev_unique<T>`, natively nullable
        # in 2.0 — incl. wrapper collections and interface handles); `std::nullopt`
        # for a genuine value-shaped `std::optional<prim>`. emit/emitter.py:4390/4406.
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
        elem = self._native_elem(e.type)
        if elem is not None:
            at = e.type.inner if e.type.kind is TypeKind.REFERENCE else e.type
            return native_array_literal(
                tl.native_array_instance(at),
                tl._array_elem(elem, self.u),
                [self.emit_expr(el) for el in e.elements],
            )
        # array literal → C++ brace-init list `{e0, e1, …}`; `[]` → `{}`.
        # emit/emitter.py:_emit_ArrayLit (spec:array-literal).
        #
        # A VALUE-element array (`int32[]`, an enum[], the char32 codepoint
        # arrays) backs onto `_ValueArray`, which has an `initializer_list` ctor,
        # so brace-init is correct. A NON-EMPTY OBJECT-element array (`String[]`,
        # `Widget[]`, a struct[]) backs onto `_ObjectArray`, whose move-only
        # elements CANNOT form an `initializer_list` — so it has no brace-init
        # form. Route those through the `_ev_object_array_of(...)` factory (a free
        # caller on the frozen array surface — EV_object_array.hpp). Empty arrays
        # keep `{}` (default-construct) for either backing.
        # DEAD-CANDIDATE 2026-11-04 — the native-array switch: every `T[]` literal
        # returns above, and a `T[N]`'s cells are C's own array, whose brace initializer
        # move-initializes an object cell as well. Remove after a clean full run:
        # if e.elements and not self._array_elem_is_value(e.type):
        #     return ("ENVZN::_ev_object_array_of("
        #             + ", ".join(self.emit_expr(el) for el in e.elements) + ")")
        # VALUE-element brace-init: each element is a value, so a raw-pointer
        # reference element (`[refInt, 5]`) derefs to its value. (Object-shape
        # adapter: reference -> value.)
        return "{" + ", ".join(self.emit_expr(el) for el in e.elements) + "}"

    def _array_elem_is_value(self, arr_t) -> bool:
        """Does an array type back onto `_ValueArray` (brace-init-able) rather than
        `_ObjectArray`? Mirrors the C++ `ev_is_blittable_v<T>` (`is_arithmetic ||
        is_enum`) that `EvArray<T>` selects on: a non-value-class PRIMITIVE or an
        ENUM element is a value array; everything else (class/interface/struct/
        String) is an object array. Defaults to True (brace-init) when the element
        type is unknown."""
        elem = arr_t.inner if (arr_t is not None and arr_t.is_wrapper) else None
        if elem is None:
            return True
        if elem.kind is TypeKind.ENUM:
            return True
        if elem.kind is TypeKind.PRIMITIVE:
            nm = elem.decl.name if elem.decl is not None else ""
            return not primitives.is_value_class_backed(nm)
        return False

    # ── status / presence / pipe / lambda / foreign ───────────────────────────
    # IrStatusLit / IrIsStatus / IrEmpty / IrForeignExpr lower via the canonical
    # node_lowering table (retired `_e_Ir*` stubs, #3). `_status_message_arg` stays
    # here — it is IrStatusLit's computed `msg` slot (node_lowering._status_msg).
    def _status_message_arg(self, msg) -> str:
        """STATUS-message arg: StringLit → C-string (`const char*` overload);
        runtime String → `_utf8_from_string(...)`. emit/args.py:384."""
        if isinstance(msg, ir.IrStringLit):
            return _cstring_literal(msg.value)
        return f"ENVZN::_utf8_from_string({self.emit_expr(msg)})"

    def _e_IrIsValid(self, e):
        # `IS VALID` presence test. A value-shaped optional (std::optional<prim>)
        # → `.has_value()`; a class-opt / owning class handle (`_ev_unique<T>`,
        # nullptr ≡ NONE) / foreign handle → a nullptr check.
        # emit/emitter.py:_emit_IsValidExpr. (weak-ref `.is_valid()` deferred.)
        inner = self.emit_expr(e.subject)
        t = e.subject.type
        # A REFERENCE handle (raw `const T*`/`T*`, e.g. a `=@`-bound local or a
        # FOR/IN loop var) exposes `operator bool` → `static_cast<bool>` (shape-
        # agnostic over `_ev_ref_t<T>`). emit/emitter.py:4536 (isvalid-handle-or-ref).
        # A `REFERENCE T` on a TYPE PARAMETER is `_ev_borrow_t<T>`: a raw pointer
        # for a heap class, the VALUE for a blittable value class (Money), which
        # has no `operator bool`. `_ev_ref_of` is the identity on the pointer and
        # takes the address of the value, so one test covers both — null for a
        # borrowed class, always present for a value (param-modes Phase 1,
        # Array.appendCopy on Array[Money]).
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
        # would not compile against a value-class T. emit/emitter.py:4532 (Bug #167).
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
        # $= → _EvGet<i>(temp); $! → _string_from_utf8(get<status>.message);
        # $# → get<status>.code. emit/pipe.py:87-120.
        t = e.temp_name
        if e.slot_kind is ir.PipeSlotKind.SLOT:
            return f"_EvGet<{e.slot_index}>({t})"
        if e.slot_kind is ir.PipeSlotKind.STATUS_MSG:
            return f"ENVZN::_string_from_utf8(_EvGet<{e.slot_index}>({t}).message)"
        if e.slot_kind is ir.PipeSlotKind.ERRCODE:
            return f"_EvGet<{e.slot_index}>({t}).code"
        raise NotImplementedError(f"pipe slot kind {e.slot_kind}")

    def _e_IrLambda(self, e):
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
            body = "\n".join(self.emit_stmt(s, 0) for s in e.body_stmts)
            return f"[&]({params}) {{\n{body}\n}}"
        return f"[&]({params}) {{ return ({self.emit_expr(e.body_expr)}); }}"


def _u32_literal(text):
    """A `char32_t` string literal (U"...") for `text`, escaped exhaustively.

    Anything outside printable ASCII goes out as \\U######## rather than raw
    bytes: unambiguous, ASCII-safe in the emitted file, and it sidesteps source
    encoding entirely. Printable ASCII stays literal so the C++ reads.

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
