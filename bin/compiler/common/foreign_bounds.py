# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/foreign_bounds.py — how C learns where a FOREIGN BIND array ends
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.foreign_bounds
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A native array crosses a FOREIGN BIND as a bare element pointer,
#   and a pointer carries no length. This module is the ONE statement of the
#   rule that decides, from the binding alone, how the C side knows where each
#   1-D array argument ends — and therefore what the caller's side checks
#   before the call (ENVZN_CONSTITUTION.md §I.N.ii).
#
#   Pure: it reads a list of `BindParam` descriptors and returns one
#   `ArrayBound` per classified array. Both consumers adapt their own
#   representation to `BindParam` — the analyzer (an AST `TypeRef`, which
#   reports UNBOUNDED as E2154) and build_ir
#   (`normalize_foreign_ops.foreign_bind_facts`, an EvIR `ResolvedType`, which
#   records the bounds the backend lowers). Neither re-derives any part of it.
#
# ── The rule ─────────────────────────────────────────────────────────────────
#   1. A LENGTH is an integer-typed scalar parameter whose name says so
#      (`is_length_name`).
#   2. Association: walk left to right with `pending` = 1-D non-String arrays
#      seen since the previous length. A length bounds the pending arrays it
#      NAMES (name contained in, or a camelCase/underscore token shared with,
#      the length's name); if it names none it bounds ALL of them.
#   3. Unit: a length whose name contains "byte" or "size" counts BYTES,
#      otherwise ELEMENTS.
#   4. First match wins: BOUNDED · INT_BUFFER (integer elements) · C_STRING
#      (char8/binary, not LOAD) · LENGTH_ELSEWHERE (the binding has another
#      integer scalar or integer-element array) · UNBOUNDED.
#   N-D arrays and `String[]` are never classified.
# ─────────────────────────────────────────────────────────────────────────────
"""The FOREIGN BIND array-bounds rule, stated once."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from compiler.common import primitives


class Shape(Enum):
    """The parameter's storage shape, as far as the rule cares."""

    SCALAR = "scalar"  # anything that is not an array
    ARRAY = "array"  # 1-D native array: `T[]`, `T[N]`, `T[N+]`
    OTHER_ARRAY = "other"  # N-D (`T[,]`, `T[3,4]`) or chained (`T[2][3]`)


class BoundKind(Enum):
    BOUNDED = "bounded"  # a named length travels with it
    INT_BUFFER = "int_buffer"  # integer elements: must hold >= 1
    C_STRING = "c_string"  # char8/binary read: a NUL must occur
    LENGTH_ELSEWHERE = "length_elsewhere"  # another integer says it; unchecked
    UNBOUNDED = "unbounded"  # nothing says it: compile error


class Unit(Enum):
    BYTES = "bytes"
    ELEMENTS = "elements"


@dataclass(frozen=True)
class BindParam:
    """One FOREIGN BIND parameter, reduced to what the rule reads."""

    name: str
    element: str | None  # the primitive / element type name (aliases ok)
    shape: Shape
    is_load: bool = False


@dataclass(frozen=True)
class LengthCheck:
    """`params[length_index]` bounds the array, counted in `unit`."""

    length_index: int
    unit: Unit


@dataclass(frozen=True)
class ArrayBound:
    """The verdict for the 1-D array at `params[index]`."""

    index: int
    kind: BoundKind
    lengths: tuple[LengthCheck, ...] = ()


# Rule 1 — the names that mean "a count of something".
_LENGTH_NAMES = frozenset(
    {
        "length",
        "len",
        "count",
        "cnt",
        "n",
        "num",
        "nbyte",
        "nbytes",
        "bytes",
        "size",
        "sz",
        "cap",
        "capacity",
        "max",
        "maxlen",
        "nmemb",
        "nelem",
        "nelems",
        "elems",
        "bufsize",
        "buflen",
    }
)
_LENGTH_SUFFIXES = (
    "len",
    "length",
    "size",
    "count",
    "cap",
    "capacity",
    "nbyte",
    "nbytes",
    "bytes",
    "nmemb",
    "nelem",
    "nelems",
)
_COUNT_PREFIX_TOKENS = frozenset({"n", "num", "max"})

# The C-string element types: a `char8[]` or `binary[]` read by C to its NUL.
_C_STRING_ELEMENTS = frozenset({"char8", "binary"})


def name_tokens(name: str) -> list[str]:
    """Does:    splits a parameter name into lowercase camelCase and underscore tokens.
    When:    is_length_name and _names here.
    Expects: name: a parameter name.
    Returns: the tokens in order, empty ones dropped: `argvBlob` -> ['argv', 'blob'], `blob_len` ->
             ['blob', 'len'].
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    return [t for t in spaced.split("_") if t]


def is_integer_type(name: str | None) -> bool:
    """Does:    tests whether a type name is an integer primitive (any width, either signedness) or
             a C-ABI integer.
    When:    _is_length and classify here;
             analyze/foreign_bind_diagnostics.validate_foreign_bind_decls and build_ir's
             normalize_foreign_ops.foreign_bind_facts, for the `count` return that fills a LOAD
             array.
    Expects: name: a type name or alias, or None.
    Returns: True when the primitive's kind is in `primitives.INT_KINDS` or is `c_abi`; False
             otherwise.
    Mutates: nothing.
    Fails:   returns False for None and for a name that is not a primitive.
    Errors:  never.
    """
    if name is None:
        return False
    prim = primitives.get(primitives.canonical(name) or name)
    if prim is None:
        return False
    return prim.kind in primitives.INT_KINDS or prim.kind == "c_abi"


def is_length_name(name: str) -> bool:
    """Does:    tests rule 1: whether a parameter's name says it is a length.
    When:    _is_length, for each integer scalar parameter.
    Expects: name: a parameter name.
    Returns: True when the lowered name is one of the length words (`len`, `count`, `n`, `nbytes`,
             `bufsize`, ...), ends in a length suffix (`len`, `size`, `count`, ...), or has two or
             more tokens and starts with `n`, `num` or `max` (`numItems`); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    lowered = name.lower()
    if lowered in _LENGTH_NAMES or lowered.endswith(_LENGTH_SUFFIXES):
        return True
    tokens = name_tokens(name)
    return len(tokens) >= 2 and tokens[0] in _COUNT_PREFIX_TOKENS


def length_unit(name: str) -> Unit:
    """Does:    reads rule 3: the unit a length counts in, from its name.
    When:    classify, for each length it pairs with arrays.
    Expects: name: a length parameter's name.
    Returns: Unit.BYTES when the lowered name contains "byte" or "size"; Unit.ELEMENTS otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    lowered = name.lower()
    return Unit.BYTES if ("byte" in lowered or "size" in lowered) else Unit.ELEMENTS


def _is_length(p: BindParam) -> bool:
    """Does:    tests whether a parameter is a length: an integer-typed scalar with a length name.
    When:    classify, on its left-to-right walk.
    Expects: p: one BindParam.
    Returns: True when it is a SCALAR, is_integer_type and is_length_name all hold; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return p.shape is Shape.SCALAR and is_integer_type(p.element) and is_length_name(p.name)


def _is_classified_array(p: BindParam) -> bool:
    """Does:    tests whether a parameter is an array the rule classifies: 1-D and not `String[]`.
    When:    classify, on both of its walks.
    Expects: p: one BindParam.
    Returns: True for an ARRAY shape whose element is not "String"; False for a scalar, an N-D or
             chained array, or `String[]`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return p.shape is Shape.ARRAY and p.element != "String"


def _names(array: BindParam, length: BindParam) -> bool:
    """Does:    tests rule 2: whether a length's name refers to an array.
    When:    classify, choosing which pending arrays a length bounds.
    Expects: array: the array BindParam. length: the length BindParam.
    Returns: True when the array's lowered name is contained in the length's, or the two share a
             name token; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if array.name.lower() in length.name.lower():
        return True
    return bool(set(name_tokens(array.name)) & set(name_tokens(length.name)))


def classify(params: list[BindParam] | tuple[BindParam, ...]) -> tuple[ArrayBound, ...]:
    """Does:    applies rules 2-4 to one binding's parameters and gives each classified array its
             bound.
    When:    analyze/foreign_bind_diagnostics.validate_foreign_bind_decls, which reports an
             UNBOUNDED verdict as E2154; build_ir's normalize_foreign_ops.foreign_bind_facts, which
             stamps the checked verdicts on the IR for the emitter.
    Expects: params: the binding's BindParams, in declaration order.
    Returns: one ArrayBound per 1-D non-String array, in order; the first that applies: BOUNDED with
             its LengthChecks; INT_BUFFER for integer elements; C_STRING for a char8 or binary array
             that is not LOAD; LENGTH_ELSEWHERE when another parameter is an integer scalar or
             integer-element array; else UNBOUNDED. Empty when there is no such array.
    Mutates: nothing.
    Fails:   never: UNBOUNDED is a verdict, and the caller decides what it costs.
    Errors:  never.

    Association walks left to right with `pending` = the classified arrays seen since
    the previous length. A length bounds the pending arrays it NAMES (_names); if it
    names none it bounds ALL of them. Bounded arrays leave `pending`.
    """
    bounded: dict[int, list[LengthCheck]] = {}
    pending: list[int] = []
    for i, p in enumerate(params):
        if _is_classified_array(p):
            pending.append(i)
        elif _is_length(p):
            named = [a for a in pending if _names(params[a], p)]
            targets = named or list(pending)
            check = LengthCheck(i, length_unit(p.name))
            for a in targets:
                bounded.setdefault(a, []).append(check)
            pending = [a for a in pending if a not in targets]

    def _integer_bearing(q: BindParam) -> bool:
        """Does:    tests whether a parameter carries an integer: an integer scalar or an
                 integer-element 1-D array.
        When:    classify, deciding LENGTH_ELSEWHERE for an array no length named.
        Expects: q: one BindParam.
        Returns: True for a SCALAR or ARRAY whose element is_integer_type; False otherwise,
                 including any N-D array.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if q.shape is Shape.SCALAR:
            return is_integer_type(q.element)
        return q.shape is Shape.ARRAY and is_integer_type(q.element)

    out: list[ArrayBound] = []
    for i, p in enumerate(params):
        if not _is_classified_array(p):
            continue
        if i in bounded:
            out.append(ArrayBound(i, BoundKind.BOUNDED, tuple(bounded[i])))
        elif is_integer_type(p.element):
            out.append(ArrayBound(i, BoundKind.INT_BUFFER))
        elif (
            primitives.canonical(p.element or "") or p.element
        ) in _C_STRING_ELEMENTS and not p.is_load:
            out.append(ArrayBound(i, BoundKind.C_STRING))
        elif any(_integer_bearing(q) for j, q in enumerate(params) if j != i):
            out.append(ArrayBound(i, BoundKind.LENGTH_ELSEWHERE))
        else:
            out.append(ArrayBound(i, BoundKind.UNBOUNDED))
    return tuple(out)
