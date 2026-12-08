# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/literal_types.py — THE rule for "what type does this literal take?"
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.literal_types
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   One question, asked by two phases at two different times:
#
#       *What type does this literal take — with no context, in a slot of a
#        known type, or beside an operand of a known type?*
#
#   `analyze/expr_typing.py` asks it while typing the program, with the slot,
#   the overload candidates and the neighbouring operand all in hand, because
#   diagnostics are built on the answer. `evir/build_ir/lower_expr.py` asks it
#   for the few literals the analyzer never reached — a node synthesized after
#   analysis has no AST origin and so no analyzer answer to transport.
#
# ── Why the rule lives in the SHARED ROOT ────────────────────────────────────
#   Until 2026-09-08 the two phases each carried their own copy of this rule,
#   and the copies had drifted: the analyzer typed a context-free decimal
#   literal `int64` (the language default since 2026-08-25) while `build_ir`
#   re-derived `int32` from the value's magnitude — and `build_ir`'s answer is
#   the one that lands in the IR and the `.evir` sidecar. Clang re-derives the
#   type from the literal token and quietly produces the right code, which is
#   why 2,518 mis-stamped literals were never visible. Under LLVM there is no
#   clang, and whatever the IR says IS the answer. gh #268 was one symptom
#   (`HexCodec.toHex(0xAB)` recording `toHex(ByteBuffer)` for a `binary`
#   argument); the disease was the second authority.
#
#   Same shape as `compiler/common/retention.py`: one rule, in the root, that both
#   phases consult; each keeps a thin extractor for its own node vocabulary.
#   This module therefore imports only `primitives` and the AST literal
#   dataclasses — never `analyze/`, `evir/` or `verify/` — so either phase can
#   call it without opening an edge between them. `tests/test_literal_types.py`
#   pins that as a test.
#
# ── The rule (Brian's rulings, 2026-09-07 / 2026-09-08) ──────────────────────
#   Everything here traffics in primitive NAMES, not `TypeRef` or
#   `ResolvedType`: the two phases carry different type objects and the rule
#   must depend on neither. Callers convert at their own boundary.
#
#   default_type   decimal            -> int64, climbing to int128 / uint128
#                                        when the value cannot fit int64
#                  hex / bin, 0..255  -> binary   (I.D(c.i): an octet IS
#                                        written in hex or binary)
#                  hex / bin, wider   -> the smallest UNSIGNED type its WRITTEN
#                                        width fits (`0xFFFF` -> uint16), or
#                                        int64 when nothing was written (a
#                                        synthesized node)
#                  hex / bin, < 0     -> int64 (a negated pattern is not an
#                                        octet, and cannot be unsigned)
#                  char               -> char (char32); float -> float64;
#                  boolean; String; STATUS.
#   ctx_type       the slot's type when the value FITS it, else default_type.
#                  A char literal takes a char slot whose unit holds its code
#                  point WHOLE (the boundary is U+007F, not 0xFF — char8 is a
#                  UTF-8 code unit, not a small integer). A float literal
#                  takes any float slot: `0.5` is a number written in source,
#                  not a float64 that must then be narrowed.
#   adopts         the neighbouring operand's type when the literal fits it,
#                  else None. Only a literal moves; a typed variable never
#                  adopts anything.
#   fits           the single fit predicate every rule above uses.
#
#   `negated` (ctx_type, adopts): the literal sits under a unary minus. The
#   parser gives `-128` as UnaryExpr('-', IntLit(128)), and 128 does not fit
#   int8 while -128 does, so the fit is tested on the value the developer
#   wrote, not on the magnitude the parser happened to keep. (Phase 4,
#   2026-09-08.)
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import primitives
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    BinaryLit,
    BoolLit,
    CharLit,
    FloatLit,
    StatusLit,
    StringLit,
)

OCTET_MAX = 255

# The bit-spellings. Envzn has no octal (E1034 — a leading zero does not change
# the base), so these two are the whole set. Since Phase 4b (2026-09-08) the
# PARSER routes them to `BinaryLit`, and that node — not the `fmt` field — is
# what the rule reads; the tuple stays as the one place the spellings are named.
BIT_SPELLINGS = ("hex", "bin")

_INT_KINDS = ("signed_int", "unsigned_int", "binary")


# ── helpers ──────────────────────────────────────────────────────────────────


def _primitive(type_name: str | None):
    """Does:    looks up the Primitive a type name or alias denotes.
    When:    fits, _char_type_holds, _value_class_arm, ctx_type and adopts here.
    Expects: type_name: a type name or alias, or None or "".
    Returns: the Primitive entry; None for None, "" or a name that is not a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not type_name:
        return None
    return primitives.get(primitives.canonical(type_name) or type_name)


def _char_code_point(literal) -> int | None:
    """Does:    reads the scalar value of a CharLit.
    When:    ctx_type and adopts, before they ask whether a char type holds the literal.
    Expects: literal: a CharLit, whose `value` is a `str`.
    Returns: the code point (`ord`) of its one character; None when `value` is not a `str` of
             exactly one character.
    Mutates: nothing.
    Fails:   returns None rather than guessing: an empty or multi-character value is a parse-level
             problem, not a width one, and has no single code point to place on the ladder.
    Errors:  never.
    """
    value = getattr(literal, "value", None)
    if not isinstance(value, str) or len(value) != 1:
        return None
    return ord(value)


def _char_type_holds(type_name: str | None, code_point: int) -> bool:
    """Does:    tests whether a char primitive holds a code point in ONE code unit.
    When:    ctx_type and adopts, for a char literal.
    Expects: type_name: a type name or alias, or None. code_point: a Unicode scalar value.
    Returns: True when `type_name` is a char type at least as wide as
             `primitives.smallest_char_for(code_point)`; False otherwise.
    Mutates: nothing.
    Fails:   returns False for a non-char or widthless type, or when no char type is found for the
             code point.
    Errors:  never.
    """
    candidate = _primitive(type_name)
    if candidate is None or candidate.kind != "char" or candidate.bit_width is None:
        return False
    narrowest = primitives.get(primitives.smallest_char_for(code_point))
    if narrowest is None or narrowest.bit_width is None:
        return False
    return candidate.bit_width >= narrowest.bit_width


def _is_bit_spelling(literal) -> bool:
    """Does:    tests whether an integer literal was written as a bit pattern (hex or binary).
    When:    default_type, choosing between the bit-spelling and decimal defaults.
    Expects: literal: an integer literal node.
    Returns: True for a BinaryLit, or for any node whose `fmt` is "hex" or "bin"; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The node says so: a `BinaryLit` IS the spelling, and `fmt` is for rendering. A
    synthesized IntLit carrying a `fmt` is still honoured, so a node built by hand
    behaves like a parsed one.
    """
    return isinstance(literal, BinaryLit) or getattr(literal, "fmt", "") in BIT_SPELLINGS


# ── the contract ─────────────────────────────────────────────────────────────


def fits(value: int, type_name: str | None) -> bool:
    """Does:    tests whether an integer value fits a primitive type.
    When:    the single fit predicate every rule here uses: _decimal_default, _value_class_arm,
             ctx_type and adopts.
    Expects: value: an integer. type_name: a type name or alias, or None.
    Returns: True for any float type (an integer widens into it) and for an integer-family type
             (signed, unsigned, binary) whose range holds the value; False for everything else.
    Mutates: nothing.
    Fails:   returns False for None, a non-primitive, a non-integer kind, or an integer kind with no
             fixed width.
    Errors:  never.
    """
    target = _primitive(type_name)
    if target is None:
        return False
    if target.kind == "float":
        return True
    if target.kind not in _INT_KINDS:
        return False
    low, high = primitives.int_range(target)
    # BOTH bounds: `int_range` returns (None, None) for anything without a fixed
    # width, and guarding only `low` once left `high` as None in the comparison.
    if low is None or high is None:
        return False
    return low <= value <= high


def default_type(literal) -> str:
    """Does:    names the type a literal takes with NO context.
    When:    analyze/expr_typing._literal_default_type; build_ir's lower_expr._literal_type, for a
             literal the analyzer never stamped; ctx_type and adopts here, as their fallback.
    Expects: literal: a CharLit, FloatLit, BoolLit, StringLit, StatusLit or integer literal node.
    Returns: a primitive name: "char" (char32), "float64", "boolean", "String", "STATUS"; for an
             integer, _bit_spelling_default's answer when it is bit-spelled, else
             _decimal_default's.
    Mutates: nothing.
    Fails:   never.
    Errors:  TypeError when `literal` is not one of those nodes: a compiler bug, never a user error.

    No context means char32 for a char literal. The ladder narrows from a SLOT or an
    OPERAND only (ctx_type / adopts), never here. Narrowing the default instead
    re-points overload resolution: `r->append('0')` moves off `append(char32)`, the
    only char overload DynamicString has, onto `append(String)`. (2026-08-26,
    measured on kernel/src/DateTime.ev:271.)
    """
    if isinstance(literal, CharLit):
        # No context: char32. The ladder narrows from a SLOT or an OPERAND only
        # (`ctx_type` / `adopts`), never here. Narrowing the default instead
        # re-points overload resolution — `r->append('0')` moves off
        # `append(char32)`, the only char overload DynamicString has, onto
        # `append(String)`. (2026-08-26, measured on kernel/src/DateTime.ev:271.)
        return "char"
    if isinstance(literal, FloatLit):
        return "float64"
    if isinstance(literal, BoolLit):
        return "boolean"
    if isinstance(literal, StringLit):
        return "String"
    if isinstance(literal, StatusLit):
        return "STATUS"
    if not isinstance(literal, INTEGER_LITERALS):
        raise TypeError(f"not a literal: {type(literal).__name__}")

    value = int(literal.value)
    if _is_bit_spelling(literal):
        return _bit_spelling_default(value, int(getattr(literal, "bits", 0) or 0))
    return _decimal_default(value)


def _bit_spelling_default(value: int, written_bits: int) -> str:
    """Does:    names the context-free type of a hex or binary literal.
    When:    default_type, for a bit-spelled integer literal.
    Expects: value: the literal's value. written_bits: the width its spelling wrote, or 0 for a
             synthesized node that wrote none.
    Returns: "binary" for 0..255; the smallest unsigned type the written width fits (`0xFFFF` ->
             uint16); the decimal default for a negative value or when nothing was written.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    BINARY FIRST, THEN THE WIDTH LADDER (Brian, 2026-09-07). I.D(c.i) says a
    `binary` literal "is written in hexadecimal or binary (`0xC3`, `0b11000011`),
    never in decimal (W2136)". So a bit-spelled literal that fits an octet reads as a
    bit pattern, not as a small number; typing it `uint8` says the opposite of what
    the developer wrote, the very distinction I.D(b) draws when it keeps `binary` and
    `uint8` as separate types "because an octet and a small number are different
    things and the compiler is expected to say so". This is what gh #268 needed.

    Wider than an octet, the WRITTEN width decides (`0xFFFF` says "sixteen bits"),
    unsigned because a bit pattern is never a signed quantity: `0xFF` is 255, never
    -1. A synthesized node wrote nothing and has no width claim to make, so past the
    octet it takes the plain default. A NEGATIVE value is a negated pattern, not an
    octet and not representable unsigned, so it takes the decimal default too.
    """
    if 0 <= value <= OCTET_MAX:
        return "binary"
    if value < 0 or written_bits <= 0:
        return _decimal_default(value)
    return primitives.smallest_unsigned_for(written_bits)


def _decimal_default(value: int) -> str:
    """Does:    names the context-free type of a decimal integer literal.
    When:    default_type, and _bit_spelling_default for a negative or unwritten-width value.
    Expects: value: the literal's integer value.
    Returns: "int64" when it fits, else "int128", else "uint128"; "uint128" also for a value nothing
             holds.
    Mutates: nothing.
    Fails:   a value outside every type's range is still answered "uint128", which cannot hold it.
    Errors:  never.

    A decimal spelling says nothing about width, so it takes the language's default
    integer rather than a width inferred from magnitude: typing `1` by magnitude would
    make `count - 1` a sign-mix in every loop in the repo (I.F(a), corrected
    2026-09-07). The tail exists only for a value the default cannot hold: a literal
    must never be stamped a type narrower than itself (the 2026-08-25
    `_ev_checksub<int32_t>` PANIC).
    """
    for candidate in ("int64", "int128", "uint128"):
        if fits(value, candidate):
            return candidate
    return "uint128"


def _signed_value(literal, negated: bool) -> int:
    """Does:    gives the integer value the developer wrote, sign included.
    When:    ctx_type and adopts, for an integer literal.
    Expects: literal: an integer literal node. negated: True when it sits under a unary minus.
    Returns: the literal's value, negated when `negated`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    value = int(literal.value)
    return -value if negated else value


def _value_class_arm(value: int, type_name: str | None) -> str | None:
    """Does:    names the arm an integer literal takes in a `number` or `complex` position when
             int64 cannot hold it.
    When:    ctx_type and adopts, after an integer literal failed to fit the slot or operand.
    Expects: value: the literal's signed value. type_name: the slot's or operand's type name, or
             None.
    Returns: "uint64" when the value fits it, else "float64"; None when the position is not `number`
             or `complex`, or the value fits int64 and the ordinary rules apply.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `number` is a representation for a wide range of numbers that a developer should
    be able to use without thinking about width, and it stores exactly three arms:
    int64, uint64, float64 (its three INITs). So a literal is typed down that same
    ladder, the one `Number.classifyFromI128` runs at runtime, and one too large for
    any integer arm becomes a float64, exactly as `1.8446744073709552e19` would.
    Writing the value in plain digits rather than scientific notation must not change
    the answer.

    Until 2026-09-24 such a literal took its magnitude default (int128 or uint128),
    which the widen into `number` then cast to int64_t: `number n =
    18446744073709551615` held -1, and 2^64 held 0, with no diagnostic. A `complex`
    takes its real part through `number`, so it shares the ladder.
    """
    target = _primitive(type_name)
    if target is None or target.kind not in ("number", "complex"):
        return None
    if fits(value, "int64"):
        return None
    return "uint64" if fits(value, "uint64") else "float64"


def ctx_type(literal, slot_type_name: str | None, *, negated: bool = False) -> str:
    """Does:    names the type a literal takes in a slot of known type.
    When:    analyze/expr_typing._literal_ctx_type, while typing a declaration, argument or return;
             build_ir's lower_expr._literal_type, checking a literal against its slot.
    Expects: literal: a literal node. slot_type_name: the slot's type name, or None. negated: True
             when the literal sits under a unary minus, so `-128` is tested as -128.
    Returns: the slot's type name when the value fits it: any float slot for a float literal, a char
             slot that holds the code point whole for a char literal, a slot whose range holds the
             value for an integer. For an integer that fits neither, the `number` / `complex` arm
             (_value_class_arm). Otherwise default_type's answer.
    Mutates: nothing.
    Fails:   never: a slot that does not fit gets the context-free default.
    Errors:  TypeError, through default_type, when `literal` is not a literal node.

    This is `adopts`' rule applied from the slot rather than from a neighbouring
    operand, which is what lets it reach positions that have no neighbour
    (`int8 x = 5`, `RETURN (5)`). For a char, the slot is the developer's own
    statement of width, so it wins over the ladder: `char32 c = 'a'` stays char32.
    """
    if not slot_type_name:
        return default_type(literal)
    if isinstance(literal, FloatLit):
        slot = _primitive(slot_type_name)
        if slot is not None and slot.kind == "float":
            return slot_type_name
        return default_type(literal)
    if isinstance(literal, CharLit):
        # The slot is the developer's own statement of width, so it wins over
        # the ladder — `char32 c = 'a'` stays char32 rather than narrowing to
        # char8 and widening back. A non-char slot is not this rule's business.
        code_point = _char_code_point(literal)
        if code_point is not None and _char_type_holds(slot_type_name, code_point):
            return slot_type_name
        return default_type(literal)
    if isinstance(literal, INTEGER_LITERALS):
        value = _signed_value(literal, negated)
        if fits(value, slot_type_name):
            return slot_type_name
        arm = _value_class_arm(value, slot_type_name)
        if arm is not None:
            return arm
    return default_type(literal)


def adopts(literal, operand_type_name: str | None, *, negated: bool = False) -> str | None:
    """Does:    names the type an untyped literal takes from a neighbouring operand.
    When:    analyze/expr_typing._operand_adopts, for _literal_adopts on each side of a binary
             expression.
    Expects: literal: a literal node. operand_type_name: the other operand's type name, or None.
             negated: True when the literal sits under a unary minus.
    Returns: the operand's type name when the literal fits it: a float literal beside any float
             operand, unconditionally; a char literal beside a char type that holds its code point;
             an integer whose value fits. For an integer that does not fit, the `number` / `complex`
             arm (_value_class_arm). None otherwise.
    Mutates: nothing.
    Fails:   returns None when the operand is not a primitive, the literal does not fit, or it is
             another kind of literal: the literal then keeps its own type.
    Errors:  never.

    An integer literal has no inherent width: `0x41` is a VALUE. Giving it one by
    default is what made `0x41 + v` on a `binary` an int32 expression that could not
    be returned as `binary`: the compiler created the narrowing it then complained
    about. So a literal meeting a typed operand takes that operand's type when its
    value fits, the same treatment a constant INITIALIZER has always had. Fit is
    checked BY VALUE, so nothing unsound is admitted: `0x1FF + v` on a `binary` still
    types by itself and still reports. (2026-08-24.)
    """
    operand = _primitive(operand_type_name)
    if operand is None:
        return None
    if isinstance(literal, FloatLit):
        # A FLOAT literal adopts a float operand UNCONDITIONALLY. `0.0` is a
        # number written in source, not a float64 that must then be narrowed —
        # reporting `f = 0.0 - f` on a float32 would be the compiler objecting
        # to a width it chose itself.
        return operand_type_name if operand.kind == "float" else None
    if isinstance(literal, CharLit):
        # `text[i] == 'P'` on a `char8[]` compares two char8s instead of
        # reporting a width the literal never asked for.
        code_point = _char_code_point(literal)
        if code_point is not None and _char_type_holds(operand_type_name, code_point):
            return operand_type_name
        return None
    if isinstance(literal, INTEGER_LITERALS):
        value = _signed_value(literal, negated)
        if fits(value, operand_type_name):
            return operand_type_name
        # `n + 18446744073709551615`: the same ladder as a slot, or the literal
        # keeps its uint128 default and the widen into Number wraps it.
        return _value_class_arm(value, operand_type_name)
    return None
