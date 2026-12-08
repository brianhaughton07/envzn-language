# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/coercion.py — the one authority on implicit scalar coercion
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.coercion
# ─────────────────────────────────────────────────────────────────────────────
"""The single answer for "which clause admits this crossing" — Phase 4d.1 of
`docs/specifications-drafted/literal-typing-authority-design.md`.

`analyze/expr_diagnostics._conversion_is_implicit` collapsed six distinct
verdicts (plain widening, same-width reinterpretation, mask-bounded
narrowing, the octet offset that owes a runtime range check, the
literal-masked integer, the folded constant) into one boolean. This module is
the same rule, refactored to name WHICH clause fired instead of throwing that
answer away — so a later pass (Phase 4d's `IrCoerce` node, Part B) can stamp
the verdict on the IR rather than re-deriving it a second time.

ROOT MODULE — sits beside `primitives.py` and `conversions.py`, not inside
`analyze/` or `evir/`. It may import ONLY `compiler.common.primitives` (+ stdlib):
both the analyzer (full AST context) and `build_ir` (bare IR slot types) call
it, so it must know nothing about `ast_nodes` or `evir.nodes`. Each caller
builds its own `CrossingShape` from whatever node shape it has on hand."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from compiler.common import primitives


class CoerceKind(Enum):
    """Which clause of the default-deny conversion check (I.F / I.D.i(b.i) /
    constitution §28.3) admitted a `src` -> `dst` crossing with no explicit
    `AS`/`INTO`. `coercion_kind` returns one of these, or `None` to refuse."""

    #: `primitives.admission_kind` returned `"widen"` — I.F's numeric
    #: widening lattice (`widens_to`): a signed int into a wider-or-equal
    #: signed int, unsigned into unsigned, any integer into any float,
    #: float32 into float64, a char into a strictly wider integer, or
    #: integer into `decimal128`. No information is lost in the value model.
    WIDEN = auto()
    #: `primitives.admission_kind` returned `"reinterpret"` — a same-width,
    #: same-signedness char/unsigned pair (`char32<->uint32`): no bits move
    #: and no value changes, but it is not the identity pair (I.D.i(b)).
    REINTERPRET = auto()
    #: `_narrowing_is_provably_safe` clause (b) — constitution §28.3's "prove
    #: safety" clause: a value provably bounded by a mask/modulo/shift to fit
    #: the destination's bit width (`x BAND 0xFF` into a narrower integer).
    NARROW_PROVEN = auto()
    #: A crossing INTO a conversion operator's own declared target type,
    #: admitted from inside that operator's body (Brian's ruling
    #: 2026-09-09). INERT in Phase 4d.1 — the analyzer does not yet walk
    #: operator bodies to supply `declaring_target`, but the parameter and
    #: this arm exist so Part B's callers can ask the question once the
    #: analyzer does.
    NARROW_BY_OPERATOR = auto()
    #: The C++ built-in PROMOTED an octet-typed operator result to `int`;
    #: narrow it back to the type the IR already stamped on the node.
    #:
    #: `src == dst == binary` BY DESIGN — that is the point. `binary`
    #: (`EV_binary.hpp`) overloads `& | ^ ~ << >>` to return `binary` again
    #: only when EVERY operand is already `binary`-typed in C++; the moment
    #: one is not, the built-in falls back to the promoted `int`. So
    #: `(c - 0x30) BAND 0x0F` — typed `binary` by `_bitwise_type`'s
    #: provably-masked-narrower-operand rule — computes as an `int` in C++ and
    #: needs the narrowing back, while carrying no NAME crossing for
    #: `_wrap_for_slot` to notice. It is a MATERIALIZATION fact the emitter
    #: must be TOLD, not a language crossing: the value's Envzn type never
    #: changed. Under LLVM there is no integral promotion — `add i8` is `i8` —
    #: so that backend lowers this kind as IDENTITY.
    OCTET_RESULT = auto()
    #: `_octet_offset_into_octet`, the wrapping sub-case — I.D.i(b.i)'s
    #: `&+`/`&-`/`&*` landing in an octet slot. Modular arithmetic; the
    #: emitter exempts these from the runtime range shim because a wrap
    #: cannot go out of `0x00`..`0xFF` in the first place.
    WRAP_TRUNC = auto()
    #: `_octet_offset_into_octet` for any op in `OCTET_ARITH` other than a
    #: single-operand `+`/`-` offset or a wrap — today: the folded-constant
    #: path, and any of `* / ~/ % ^` (or `+`/`-` with BOTH operands octet)
    #: reaching this admission (I.D.i(b.i)). Owes a runtime `0x00..0xFF`
    #: check.
    OCTET_RANGE = auto()
    #: `_octet_offset_into_octet`, `+` with exactly one octet operand,
    #: landing in an octet slot (I.D.i(b.i): "the offset operators... whose
    #: result conforms to whatever slot receives it"). Lowers to the fused
    #: offset shim `ev_check_binary_add`.
    OCTET_OFFSET_ADD = auto()
    #: As above, `-` with the octet operand on the LEFT (`binary - integer`).
    OCTET_OFFSET_SUB = auto()
    #: As above, `-` with the octet operand on the RIGHT (`integer - binary`).
    OCTET_OFFSET_RSUB = auto()
    #: MIXED-SIGN ARITHMETIC (Phase 8 family #2, Brian's ruling 2): a
    #: `+ - *` with one signed and one unsigned integer operand, landing in
    #: an integer slot at least as wide as the wider operand. The exact
    #: result of such an op belongs to NEITHER operand's type — `u - s` can
    #: be negative and `s - u` can exceed the signed maximum — so the old
    #: answer, "the left operand's type wins and the other slot is E2007",
    #: made operand ORDER decide which half of the range you were allowed to
    #: ask for. The ruling replaces it: compute in a type wide enough to be
    #: exact, then range-check into the DESTINATION and panic if it does not
    #: fit, which is the shape `OCTET_OFFSET_*` above already has.
    #:
    #: The width floor is what keeps this from dissolving a different rule.
    #: Only the SIGN-cross refusal is lifted here; a destination narrower
    #: than the wider operand is still a NARROWING, still I.F/§28.3's
    #: question, and still E2007 at compile time (Brian, 2026-09-21).
    MIXED_SIGN_ARITH = auto()
    #: I.D.i(b.ii)'s CHAR OFFSET — `c + n` / `n + c` with exactly one char
    #: operand and an integer partner, landing in a char slot. The code point
    #: moves by an integer and stays a code point, so the value's own type IS
    #: the destination and the crossing at the slot is an identity; what the
    #: kind carries is the LOWERING — the fused shim
    #: `ev_check_char32_add_<sfx>`, which range-checks the exact result
    #: against the width's code-unit range (char8 0..0xFF, char16 0..0xFFFF,
    #: char32 0..0x10FFFF) and raises MathError outside it, exactly as the
    #: octet's offset does for 0x00..0xFF.
    CHAR_OFFSET_ADD = auto()
    #: As above for `-`, with the char operand on the LEFT (`char - integer`).
    #: There is no RSUB twin: `integer - char` is not an offset — subtracting a
    #: code point from a number names nothing — and is E2150.
    CHAR_OFFSET_SUB = auto()
    #: `_literal_mask_into_integer` — I.D.i(b.i)'s exempted shape: "an
    #: integer masked by a literal bit pattern that fits an octet, landing in
    #: an integer slot... [is] not a crossing[,] stay[s] implicit". Reported
    #: as WIDEN-by-shape (Brian's ruling) rather than a fourth mask kind —
    #: nothing here was ever a stored octet VALUE, so it is not a narrowing
    #: either; `shape.masked_by_literal_fitting_octet` names the case.
    #: (Folded into the WIDEN family; no separate enum member.)
    #: A compile-time constant that folds in range for the destination
    #: (the `_fold_const` clause of `_conversion_is_implicit`) — §28.3's
    #: range-check-by-value admission. Lowers as a plain cast/bare value,
    #: never a runtime check, because the value is already known.
    CONST_FITS = auto()
    #: A folded compile-time constant landing in a NON-numeric primitive slot
    #: (boolean, char*, opaque, …). Today's gate admits it unconditionally —
    #: the historical fallthrough — and the kernel relies on it (`typeLetter
    #: = 0` into a `char`, Formatter.ev:379/404/452/474). It is NOT a
    #: crossing: a literal adopts its slot (I.D), so the pass never wraps it
    #: and the value is emitted at the slot's type. Whether the ADMISSION is
    #: right is gh #274 (integer constants into boolean) and #285 (the char
    #: slots), to be decided in this one function, not re-derived elsewhere.
    #: (2026-09-09, split out of CONST_FITS so build_ir's coerce_pass can
    #: census this shape distinctly from a real range-checked numeric fit,
    #: without changing what `coercion_kind(...) is not None` reports for
    #: any input the analyzer can produce today.)
    CONST_ADOPTS = auto()
    #: `src == dst` verbatim. Never a wrap; included so a caller can ask
    #: about ANY pair (including two non-primitive names) and get a defined
    #: answer rather than having to special-case identity itself.
    IDENTITY = auto()
    #: An ENUM-typed source landing in an integer (`signed_int`/`unsigned_int`)
    #: destination — `int32 v = State.BEGIN` (2026-09-09, Phase 4d.2, split out
    #: of `DEFER_UPSTREAM` so the emitter's ONE enum→int decision —
    #: `static_cast<dst>(enum_value)`, C++20 `enum class` never widens to `int`
    #: for free — moves onto the IR instead of being re-derived a second time in
    #: the emitter). `shape.src_is_enum` is what tells this function the source
    #: is an enum (a bare name lookup can't: `primitives.get(<enum name>)` is
    #: always `None`). An enum into any OTHER primitive kind (`float`, `boolean`,
    #: `char`, …) stays `DEFER_UPSTREAM` — today's gate admits it unconditionally
    #: regardless of destination kind ("out of scope for V1"), so narrowing this
    #: one arm changes nothing about what `coercion_kind(...) is not None`
    #: reports for any input the analyzer produces today.
    ENUM_TO_INT = auto()
    #: The crossings today's gate admits WITHOUT deciding, because they are
    #: out of scope for a scalar conversion rule: an array/N-D type on
    #: either side, an unresolvable name, a non-primitive `src`/`dst` (class,
    #: interface, enum, `STATUS`, type-param), or a C-ABI boundary type
    #: (`C.size_t` & kin, I.D.x — widthless by contract, so no edge to name;
    #: the compiler converts at the FFI boundary instead, per
    #: `cxx_emit/emitter/call_core.py`). Recorded so Part B's `build_ir` pass
    #: can SKIP these positions rather than raise `IrBuildError` on a
    #: question this module was never meant to answer.
    DEFER_UPSTREAM = auto()


# The binary operators I.D.i(b.i) admits between an octet operand and its
# integer/octet partner without a conversion: the offset pair (`+`/`-`), the
# wrapping trio (`&+`/`&-`/`&*`), and the rest of the arithmetic set whose
# products/quotients/remainders are E2135 for a bare octet operand but still
# reach this admission when the DESTINATION slot is the octet (the folded
# path, and non-offset arithmetic with an octet result). The single source of
# truth — `analyze/expr_diagnostics` reads it by this name (its own
# `_OCTET_ARITH` alias is retired, 2026-09-10).
OCTET_ARITH: frozenset[str] = frozenset({"+", "-", "&+", "&-", "*", "/", "~/", "%", "^", "&*"})

# The wrapping trio never owes a runtime range check — a wrap cannot leave
# 0x00..0xFF by construction (I.D.i(b.i)).
_WRAP_OPS: frozenset[str] = frozenset({"&+", "&-", "&*"})


@dataclass(frozen=True)
class CrossingShape:
    """Everything about the VALUE expression that `coercion_kind` needs
    beyond the two type names — one small frozen record per crossing, built
    by whichever caller has the node in hand (the analyzer walks an AST
    `BinaryExpr`; `build_ir`'s Part B pass will read the same facts off an
    `IrExpr`). Every field defaults to the "plain scalar, nothing provable"
    shape, so a caller that has nothing to add may pass `CrossingShape()`."""

    #: The top-level binary operator of the value expression, if the value IS
    #: a `BinaryExpr` (`"+"`, `"-"`, `"&+"`, `"BAND"`, ...) — `None` for a
    #: bare variable/literal/call/etc.
    op: str | None = None
    #: How many of the binary op's two operands are octet (`binary`) typed:
    #: 0, 1, or 2. Meaningless when `op` is `None`.
    octet_operands: int = 0
    #: When `octet_operands == 1`, whether the octet operand is the LEFT one
    #: (`binary - int` vs `int - binary` read differently for `-`).
    octet_on_left: bool = False
    #: The primitive `kind` (`"signed_int"`, `"unsigned_int"`, `"float"`, …)
    #: of the non-octet operand, when `octet_operands == 1`. Unused today
    #: (the octet admission does not consult it) but carried so a future
    #: caller does not need a second walk to get it.
    partner_kind: str | None = None
    #: The whole value expression's compile-time-folded value, or `None` if
    #: it is not foldable. Mirrors `expr_diagnostics._fold_const`.
    folded_const: int | float | None = None
    #: The value expression is ITSELF a bare integer/bit literal (after
    #: peeling a leading unary minus) — `expr_diagnostics._is_bit_literal`.
    is_literal: bool = False
    #: The literal is a hex/binary spelling that names a bit pattern rather
    #: than a magnitude (I.D.i(b.i)'s literal rule) — reserved for a future
    #: caller; `coercion_kind` does not read it today.
    literal_is_bit_pattern: bool = False
    #: The provable upper bound on the expression's significant bits, from a
    #: constant mask/modulo/right-shift — `expr_diagnostics._value_upper_
    #: bound_bits`. `None` when nothing is provable.
    value_bits: int | None = None
    #: The op is a `+`/`-`/`*` with exactly one SIGNED and one UNSIGNED
    #: integer operand (Phase 8 family #2). `binary` and the `char*` family
    #: are deliberately not integers for this question — their rules are
    #: I.D.i(b.i) and (c.ii), already settled and different.
    mixed_sign_operands: bool = False
    #: The WIDER of the two operands' bit widths, when `mixed_sign_operands`.
    #: The destination must be at least this wide for the sign-cross
    #: admission to apply; below it the crossing is a narrowing and keeps its
    #: compile error.
    mixed_sign_max_width: int | None = None
    #: The `x BAND <literal that fits an octet>` shape with an integer `x`
    #: (I.D.i(b.i)'s "integer masked by a literal bit pattern... stays
    #: implicit" exemption) — `expr_diagnostics._literal_mask_into_integer`.
    masked_by_literal_fitting_octet: bool = False
    #: How many of the binary op's two operands are CHAR (`char8`/`char16`/
    #: `char32`) typed: 0, 1, or 2 — I.D.i(b.ii)'s offset (exactly 1) and
    #: distance (exactly 2, same width). Meaningless when `op` is `None`.
    char_operands: int = 0
    #: When `char_operands == 1`, whether the char operand is the LEFT one
    #: (`char - int` is an offset; `int - char` is not).
    char_on_left: bool = False
    #: The bit width of the char operand when `char_operands >= 1` (8/16/32),
    #: so a caller can name the code-unit range the offset owes a check
    #: against without a second walk. `None` when there is no char operand.
    char_width: int | None = None
    #: The VALUE expression's own type is an ENUM (`TypeKind.ENUM`, not a
    #: primitive) — Phase 4d.2's `ENUM_TO_INT`. `src` cannot say this by
    #: itself (`primitives.get(<enum name>)` is always `None`, same as any
    #: other non-primitive name), so the caller stamps it explicitly.
    src_is_enum: bool = False


def _octet_offset_kind(dprim: "primitives.Primitive", shape: CrossingShape) -> "CoerceKind | None":
    """Does:    names which octet lowering an octet operand's arithmetic owes when it lands in an
             octet-typed slot (I.D.i(b.i)'s offset-operator admission).
    When:    coercion_kind, after the folded-constant clause and before the mask clause.
    Expects: dprim: the destination's Primitive. shape: the value expression's CrossingShape.
    Returns: WRAP_TRUNC for `&+`/`&-`/`&*`; OCTET_OFFSET_ADD for `+` with one octet operand;
             OCTET_OFFSET_SUB or OCTET_OFFSET_RSUB for `-` with one octet operand on the left or the
             right; OCTET_RANGE for any other op in OCTET_ARITH (a two-octet `+`/`-`, or `* / ~/ %
             ^`). None when the destination is not `binary`, the op is not in OCTET_ARITH, or no
             operand is an octet.
    Mutates: nothing.
    Fails:   returns None when the admission does not apply, so coercion_kind asks its next clause.
    Errors:  never.

    The result "conforms to whatever slot receives it", checked as a bit pattern
    (`0x00..0xFF`) at runtime rather than as a number. The fused single-operand
    offset shim, the wrap (no check possible) and the general runtime range check
    are the lowerings the kinds name.
    """
    if dprim.kind != "binary":
        return None
    if shape.op is None or shape.op not in OCTET_ARITH or shape.octet_operands == 0:
        return None
    if shape.op in _WRAP_OPS:
        return CoerceKind.WRAP_TRUNC
    if shape.octet_operands == 1 and shape.op == "+":
        return CoerceKind.OCTET_OFFSET_ADD
    if shape.octet_operands == 1 and shape.op == "-":
        return CoerceKind.OCTET_OFFSET_SUB if shape.octet_on_left else CoerceKind.OCTET_OFFSET_RSUB
    return CoerceKind.OCTET_RANGE


def _char_offset_kind(dprim: "primitives.Primitive", shape: CrossingShape) -> "CoerceKind | None":
    """Does:    names the char OFFSET a code point plus or minus an integer owes when it lands in a
             char slot (I.D.i(b.ii)), the char's answer to _octet_offset_kind.
    When:    coercion_kind, before the folded-constant clause.
    Expects: dprim: the destination's Primitive. shape: the value expression's CrossingShape.
    Returns: CHAR_OFFSET_ADD for `+` with exactly one char operand and an integer or binary partner;
             CHAR_OFFSET_SUB for `-` with the char operand on the left. None when the destination is
             not a char, the op is not `+`/`-`, there is not exactly one char operand, the partner
             is not an integer kind, or it is `integer - char`.
    Mutates: nothing.
    Fails:   returns None when the admission does not apply, so coercion_kind asks its next clause.
    Errors:  never.

    A code point plus or minus an integer is still a code point, so it lands in a char
    slot with no conversion, range-checked at runtime against that width's code-unit
    range rather than at compile time as a number. The DISTANCE (`char - char`) never
    reaches here: it is typed `int32` by `expr_typing._char_arith_type` and takes the
    ordinary integer path. Everything else with a char operand is E2150, refused by
    analyze/octet_diagnostics before any slot is asked.
    """
    if dprim.kind != "char":
        return None
    if shape.op not in ("+", "-") or shape.char_operands != 1:
        return None
    if shape.partner_kind not in ("signed_int", "unsigned_int", "binary"):
        return None
    if shape.op == "+":
        return CoerceKind.CHAR_OFFSET_ADD
    return CoerceKind.CHAR_OFFSET_SUB if shape.char_on_left else None


def _mask_narrows(sprim: primitives.Primitive, dprim: primitives.Primitive) -> bool:
    """Does:    tests whether a masked crossing narrows in width.
    When:    coercion_kind, choosing NARROW_PROVEN over WIDEN for the literal-mask shape.
    Expects: sprim: the source's Primitive. dprim: the destination's Primitive.
    Returns: True when the destination is narrower than the source, or the same width with a signed
             source and an unsigned destination; False otherwise.
    Mutates: nothing.
    Fails:   returns False when either side has no fixed bit width.
    Errors:  never.

    Either way the mask, not the width, is what proves the value fits.
    """
    if sprim.bit_width is None or dprim.bit_width is None:
        return False
    if dprim.bit_width < sprim.bit_width:
        return True
    return (
        dprim.bit_width == sprim.bit_width
        and sprim.kind == "signed_int"
        and dprim.kind == "unsigned_int"
    )


def _narrowing_kind(
    sprim: "primitives.Primitive", dprim: "primitives.Primitive", shape: CrossingShape
) -> "CoerceKind | None":
    """Does:    applies constitution §28.3's "prove safety" clause to a narrowing crossing.
    When:    coercion_kind, after the octet, mask and mixed-sign clauses.
    Expects: sprim: the source's Primitive. dprim: the destination's Primitive. shape: the value
             expression's CrossingShape.
    Returns: REINTERPRET for a same-width pair among the unsigned-shaped families (`uint*`,
             `char*`), which moves no bits and changes no value; NARROW_PROVEN when
             `shape.value_bits` (a mask, modulo or shift bound) fits the destination's width; None
             otherwise.
    Mutates: nothing.
    Fails:   returns None when either side has no fixed width or either is `binary`, and when
             nothing is provable.
    Errors:  never.

    The octet takes NEITHER clause (I.D.i(b.i): "no implicit widening out" of
    `binary`, in or out). Both clauses answer a WIDTH question, and for an octet the
    bits always fit; what is missing is the developer saying a number is now read as
    a bit pattern, or the reverse, which `AS`/`INTO` is the door for.
    """
    if dprim.bit_width is None or sprim.bit_width is None:
        return None
    if sprim.kind == "binary" or dprim.kind == "binary":
        return None
    _unsigned_shaped = ("unsigned_int", "char")
    if (
        sprim.bit_width == dprim.bit_width
        and sprim.kind in _unsigned_shaped
        and dprim.kind in _unsigned_shaped
    ):
        return CoerceKind.REINTERPRET
    if shape.value_bits is not None and shape.value_bits <= dprim.bit_width:
        return CoerceKind.NARROW_PROVEN
    return None


def coercion_kind(
    src: str, dst: str, shape: CrossingShape, *, declaring_target: str | None = None
) -> "CoerceKind | None":
    """Does:    decides whether `src` -> `dst` needs no explicit conversion and, if so, names WHICH
             clause admits it.
    When:    every position that asks: analyze/expr_diagnostics (_conversion_is_implicit,
             _conversion_admitted, _check_numeric_coercion, _check_array_lit_elements) for a
             declaration, assignment, call argument, return or array element; build_ir's
             coerce_pass._wrap_for_slot, which stamps the kind on the IR.
    Expects: src, dst: canonical primitive names, or any other type name (a class, `String`, an
             enum). shape: the value expression's CrossingShape; `CrossingShape()` when the caller
             knows nothing more. declaring_target: the primitive a conversion operator declares as
             its target, when the crossing is inside that operator's body; else None.
    Returns: the first that applies: IDENTITY for equal names; DEFER_UPSTREAM for a non-primitive
             destination; for an enum source ENUM_TO_INT into an integer, else DEFER_UPSTREAM;
             DEFER_UPSTREAM for a non-primitive source; WIDEN or REINTERPRET from
             `primitives.admission_kind`; DEFER_UPSTREAM for a C-ABI type on either side; a
             CHAR_OFFSET kind; for a folded constant CONST_FITS (an in-range integer, or any
             float/decimal/number/complex slot), CONST_ADOPTS (any other primitive slot) or None (a
             float or out-of-range value into an integer); an octet kind; for the literal-mask shape
             NARROW_PROVEN or WIDEN; MIXED_SIGN_ARITH; REINTERPRET or NARROW_PROVEN by proof;
             NARROW_BY_OPERATOR. Otherwise None.
    Mutates: nothing.
    Fails:   returns None to refuse: the developer must write `AS`/`INTO`. Returns DEFER_UPSTREAM,
             not an answer, for a question outside a scalar primitive's contract.
    Errors:  never.

    DEFAULT-DENY (I.F / §28.3): identical, or admitted by one of the clauses. The
    array/N-D case is the one exception this function cannot see for itself (it has
    no shape or dims to inspect from two bare names), so a caller carrying AST/IR type
    info must intercept it upstream, as `expr_diagnostics._conversion_is_implicit`
    does before ever reaching here.
    """
    if src == dst:
        return CoerceKind.IDENTITY
    dprim = primitives.get(dst)
    if dprim is None:
        return CoerceKind.DEFER_UPSTREAM  # class / interface / STATUS target
    if shape.src_is_enum:
        # An enum name never resolves via `primitives.get` (it names no
        # primitive), so this has to be asked BEFORE the `sprim is None`
        # fallback below would otherwise catch it as DEFER_UPSTREAM. Only an
        # INTEGER destination gets the named kind; every other destination
        # kind keeps today's unconditional admission (see ENUM_TO_INT's own
        # docstring for why that leaves `is not None` unchanged).
        if dprim.kind in ("signed_int", "unsigned_int"):
            return CoerceKind.ENUM_TO_INT
        return CoerceKind.DEFER_UPSTREAM
    sprim = primitives.get(src)
    if sprim is None:
        return CoerceKind.DEFER_UPSTREAM  # enum / type-param / class source
    admitted = primitives.admission_kind(src, dst)
    if admitted == "widen":
        return CoerceKind.WIDEN
    if admitted == "reinterpret":
        return CoerceKind.REINTERPRET
    if admitted == "identity":
        return CoerceKind.IDENTITY  # unreachable: src == dst already handled above
    # I.D.x — the C-ABI boundary types are widthless by contract, so no edge
    # to or from one is derivable; the compiler converts at the FFI boundary
    # instead (see the DEFER_UPSTREAM docstring above).
    if dprim.kind == "c_abi" or sprim.kind == "c_abi":
        return CoerceKind.DEFER_UPSTREAM
    # A compile-time constant is range-checked BY VALUE, exactly as at a
    # declaration (§28.3) — decisive on its own; the shape/octet/narrowing
    # clauses below are not consulted for a folded value.
    #
    # NUMERIC destinations get CONST_FITS — a real range check against the
    # slot's width, exactly as before (2026-09-09, bisected from
    # smokes/overloadInitSmoke — see CONST_FITS's own history in the enum
    # above for why the int/binary branch is range-gated rather than
    # unconditional).
    #
    # Every OTHER primitive kind (boolean, char*, opaque, …) gets
    # CONST_ADOPTS, not a refusal — this is the historical fallthrough,
    # preserved so `coercion_kind(...) is not None` is UNCHANGED for every
    # input the analyzer can produce today (`typeLetter = 0` into a `char`
    # kernel-side, Formatter.ev:379/404/452/474, depends on this staying
    # admitted). Whether admitting it is actually RIGHT is gh #274 (integer
    # constants into boolean) and #285 (the char slots) — a design question
    # for this one function to answer later, never something a caller
    # (coerce_pass included) re-derives on its own.
    char_kind = _char_offset_kind(dprim, shape)
    if char_kind is not None:
        return char_kind
    if shape.folded_const is not None:
        if dprim.kind in ("signed_int", "unsigned_int", "binary"):
            if isinstance(shape.folded_const, float):
                return None  # a float into an integer is a conversion (#549)
            lo, hi = primitives.int_range(dprim)
            if lo is not None and hi is not None and lo <= shape.folded_const <= hi:
                return CoerceKind.CONST_FITS
            return None
        if dprim.kind in ("float", "decimal", "number", "complex"):
            return CoerceKind.CONST_FITS
        return CoerceKind.CONST_ADOPTS
    octet_kind = _octet_offset_kind(dprim, shape)
    if octet_kind is not None:
        return octet_kind
    # I.D.i(b.i)'s exempted mask shape — WIDEN-by-shape (Brian's ruling): the
    # masked expression was never a stored octet VALUE, so admitting it is not an
    # octet crossing. Which KIND it carries is a width question, answered by the
    # widths: an octet-typed mask into a wider integer (`binary` -> `uint64`)
    # widens and stays WIDEN, but a mask computed at a wider type landing in a
    # narrower one (`int32` -> `uint8`), or a signed one landing in an unsigned
    # slot of its own width, is admitted by the mask's proof that the value fits —
    # NARROW_PROVEN, the kind `_narrowing_kind` gives the same proof. A WIDEN label
    # on a narrowing promised a reader of the IR that no value could be lost by
    # the width (translate request bitwise_literal_adoption, 2026-10-27).
    if shape.masked_by_literal_fitting_octet and dprim.kind in ("signed_int", "unsigned_int"):
        if _mask_narrows(sprim, dprim):
            return CoerceKind.NARROW_PROVEN
        return CoerceKind.WIDEN
    # MIXED-SIGN `+ - *` — beside the octet offset above, and for the same
    # reason: the operator's exact result is checked into the slot at runtime
    # rather than the crossing being refused. Asked AFTER the octet arms (an
    # octet operand is not an integer here) and BEFORE `_narrowing_kind`, so a
    # destination too narrow to hold the operands still falls through to the
    # narrowing refusal that owns that question.
    if (
        shape.mixed_sign_operands
        and dprim.kind in ("signed_int", "unsigned_int")
        and dprim.bit_width is not None
        and shape.mixed_sign_max_width is not None
        and dprim.bit_width >= shape.mixed_sign_max_width
    ):
        return CoerceKind.MIXED_SIGN_ARITH
    narrow_kind = _narrowing_kind(sprim, dprim, shape)
    if narrow_kind is not None:
        return narrow_kind
    # Last resort: a crossing into a conversion operator's OWN declared
    # target, from inside that operator's body. INERT today — no caller
    # passes `declaring_target` yet (Phase 4d.1); the arm exists for Part B.
    if declaring_target is not None and dst == declaring_target:
        return CoerceKind.NARROW_BY_OPERATOR
    return None
