# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/conversions.py — shared conversion-operator helpers
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""Shared conversion-operator helpers.

The `AS`/`INTO` conversion surface is resolved by a `(source-type, target-type)`
registry keyed on a canonical *token* for each type. Both build_ir (which
builds the registry, `indexers._build_conv_registry`, and resolves use sites)
and the analyzer coherence/orphan
pass (`analyze/conversion_coherence_diagnostics.py`, codes E2088/E2089) must
compute that token identically, or a pair that the analyzer treats as distinct
could collide in build_ir (or vice-versa). This module is the single source of truth
for the token so the two phases cannot drift.
"""

# Sentinel `conv_fn` marking a compiler-assembled conversion INTO decimal128 (from a
# String, float, number, complex, ByteBuffer, int128 or uint128; I.D): no kernel
# operator can construct the value-class primitive, so build_ir tags the IrConvert
# with this name, a kernel parts helper returns (DecimalParts | STATUS), and on
# SUCCESS the value is Decimal128(coefficient, exponent). The IrConvert states the
# helper's and the INIT's symbols and the fields read (stamp_symbols), so no backend
# derives them (translate/REQUEST_derived_e7_decimal_parse.md). Shared so the phases agree.
DECIMAL_PARSE_FN = "__ev_decimal_parse"

# The DecimalParts fields a DECIMAL_PARSE_FN conversion reads, in the order
# Decimal128's INIT(int128 coeff, int32 exp) takes them.
DECIMAL_PARTS_FIELDS = ("coefficient", "exponent")

# A conversion into or out of a FOREIGN_TYPE scalar (`n AS Nfds`,
# `f INTO int128`). The type is module-local, so no kernel CONVERSIONS
# host can declare it: build_ir tags the IrConvert with this name and the emitter
# renders the checked narrowing inline, the same round-trip + sign test as a `C.*`
# crossing, answering STATUS instead of raising.
FOREIGN_SCALAR_FN = "__ev_foreign_scalar"


class ConversionKind(str):
    """The use-site registry's VALUE: the operator keyword (`"AS"` / `"INTO"`)
    carrying the declaration's RETURN SHAPE alongside it.

    Constitution I.D.viii(d) puts the two axes in two different places — the
    keyword is the LOSS axis, the return shape is the FALLIBILITY axis — so a
    registry that records only the keyword can answer "may this lose data?" and
    cannot answer "must this be consumed as a condition?". The use-site rule of
    (e) needs the second question, and the value-position check in
    `analyze/pipe_caller_diagnostics` is where it is asked.

    It is a `str` SUBCLASS on purpose. Every existing reader treats the value as
    the kind string (`entry == "INTO"`, `registry[(s, t)]` printed in a
    diagnostic), and those readers stay correct verbatim — the shape of the
    registry is extended, not changed.
    """

    __slots__ = ("fallible",)

    fallible: bool

    def __new__(cls, kind: str, fallible: bool = False) -> "ConversionKind":
        """Does:    makes the operator keyword string, carrying the declaration's fallibility.
        When:    conversion_coherence_diagnostics._build_use_site_registry, recording each
                 declared conversion in the use-site registry.
        Expects: kind: the operator keyword, `"AS"` or `"INTO"`. fallible: whether the
                 declaration's return shape is fallible.
        Returns: a ConversionKind equal to `kind` as a string, with `fallible` coerced to
                 a bool.
        Mutates: nothing beyond the new object.
        Fails:   never.
        Errors:  never.
        """
        self = super().__new__(cls, kind)
        self.fallible = bool(fallible)
        return self

    def __repr__(self) -> str:
        """Does:    renders the kind with its fallibility, for debugging output.
        When:    repr() of a registry value; no caller in the compiler names it.
        Expects: nothing.
        Returns: `ConversionKind('INTO', fallible=True)`-style text. str() still gives the bare
                 keyword, which is what diagnostics print.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"ConversionKind({str.__repr__(self)}, fallible={self.fallible})"


def decompose_decimal_lexeme(text: str) -> "tuple[int, int] | None":
    """Does:    decomposes an UNSIGNED decimal/float literal lexeme into the EXACT
             `(coefficient, exponent)` with value = coefficient × 10^exponent, never
             through float64.
    When:    expr_diagnostics._check_decimal_literal_range, range-checking a `decimal128`
             literal's pair against int128/int32 (E1027).
    Expects: text: the literal's lexeme without a sign; the caller handles the sign.
    Returns: `(coefficient, exponent)`, folding a fractional part and a scientific-notation
             exponent into the scale. An empty mantissa (`"."`) counts as 0.
    Mutates: nothing.
    Fails:   returns None on a malformed lexeme: a non-numeric mantissa or exponent.
    Errors:  never.

    Examples:

        "1999"    -> (1999, 0)
        "19.99"   -> (1999, -2)
        "1.5e-30" -> (15, -31)      # frac scale -1, exponent -30
        "6.02e23" -> (602, 21)
        "1E5"     -> (1, 5)

    Written to be shared by `evir.build_ir` (which builds `Decimal128(coeff, exp)`)
    and `analyze` (which range-checks that pair, E1027) so the two phases cannot
    drift, the same contract as the token above. Only `analyze` calls it today.
    """
    exp_extra = 0
    for _sep in ("e", "E"):
        if _sep in text:
            mant_text, _, exp_text = text.partition(_sep)
            try:
                exp_extra = int(exp_text)
            except ValueError:
                return None
            text = mant_text
            break
    if "." in text:
        int_part, _, frac_part = text.partition(".")
        digits = (int_part + frac_part) or "0"
        exp = -len(frac_part) + exp_extra
    else:
        digits = text or "0"
        exp = exp_extra
    try:
        coeff = int(digits)
    except ValueError:
        return None
    return coeff, exp


def conversion_type_token(name, is_array) -> "str | None":
    """Does:    makes the canonical registry key token for a conversion's source or target
             type.
    When:    wherever the `(source, target)` conversion registry is built or asked:
             build_ir (indexers._build_conv_registry, lower_expr._lower_ConvertExpr,
             facts_build), analyze/conversion_coherence_diagnostics (E2088/E2089) and
             cxx_emit's decl_conversions.
    Expects: name: the type's name, or None. is_array: whether the type is an array.
    Returns: the name with a `[]` suffix for an array, `char` rewritten to `char32`; None
             when `name` is None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Encodes array-ness (`char32` vs `char32[]`) and canonicalizes the
    `char` ≡ `char32` alias (owned `char[]` fields type-resolve as bare
    `char`), so an array→scalar operator (`char32[] INTO String`) coexists
    with its scalar sibling (`char32 INTO String`) instead of colliding on the
    key.
    """
    if name is None:
        return None
    if name == "char":
        name = "char32"
    return f"{name}[]" if is_array else name


def conversion_type_label(type_ref) -> str:
    """Does:    renders a conversion type for a diagnostic message.
    When:    conversion_coherence_diagnostics.run, naming the types in a message.
    Expects: type_ref: a TypeRef-like object with `name` and `is_array`, read by getattr.
    Returns: the declared name plus `[]` for an array (`int32`, `char32[]`); `?` when there
             is no name. The name is as written in source (no `char`→`char32` rewrite), so
             the message echoes what the developer typed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(type_ref, "name", None) or "?"
    return f"{name}[]" if getattr(type_ref, "is_array", False) else name
