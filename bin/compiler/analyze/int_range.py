# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/int_range.py — exact-integer interval lattice.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The range engine behind `analyze/loop_elision.py`. Answers ONE question:
#   "what integers can this expression produce?" — as a closed interval over
#   Python's arbitrary-precision ints.
#
#   ARBITRARY PRECISION IS THE POINT. Computing the bound in the target width is
#   the classic self-defeating bug: you would be using the arithmetic whose
#   overflow you are trying to rule out. `hi()` may legitimately exceed int64
#   here; the CALLER compares it against the width and rejects.
#
#   FAIL-CLOSED. Anything not understood widens to TOP for its declared type,
#   and an unknown/absent type is TOP over the widest signed width. A caller
#   that cannot bound an operand must keep the check. A wrong ACCEPT is an
#   overflow-PANIC hole; an over-reject only leaves a check in place.
#
#   Deliberately NOT refined: array element values, call results, field reads.
#   Refining those needs interprocedural or flow-sensitive reasoning, which is
#   where a prover stops being an asset. `a[i]` is TOP for its element type —
#   which is why `a[i] * 3` does NOT elide, and that is correct: it can overflow.
# ─────────────────────────────────────────────────────────────────────────────
"""Exact-integer interval lattice for the loop-elision prover (I.F.ii(a.iii))."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.common import primitives
from compiler.common.ast_nodes import INTEGER_LITERALS, BinaryExpr, CharLit, UnaryExpr
from compiler.common.type_reading import head_name, is_dynamic_array
from compiler.analyze.resolve_names import resolved_of

# Integer-shaped primitive kinds — mirrors emitter `_INT_ARITH_KINDS`. FLOAT is
# absent on purpose: float overflow is IEEE inf, not a PANIC, so it is not ours.
_INT_KINDS = frozenset({"signed_int", "unsigned_int", "binary", "char"})


@dataclass(frozen=True)
class Range:
    """A closed interval [lo, hi] over the integers. Both bounds are exact."""

    lo: int
    hi: int

    def fits(self, lo: int, hi: int) -> bool:
        """Does:    tests whether this whole interval sits inside [lo, hi].
        When:    no caller in the compiler or its tests; kept as the interval's natural test.
        Expects: lo, hi: the bounds to fit inside.
        Returns: True when both of this interval's bounds lie within them.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.lo >= lo and self.hi <= hi


def width_bounds(t) -> tuple[int, int] | None:
    """Does:    gives the [min, max] of an integer-shaped primitive type.
    When:    loop_elision, bounding loops and accumulators; value_range, top_for and range_of.
    Expects: t: an expression's RESOLVED type, or None.
    Returns: (min, max); `byte`/`binary` carry `bit_width=None` but lower to `uint8_t`, so
             they are 8 bits. None for a float, a non-primitive, a dynamic array, `?` or no
             type.
    Mutates: nothing.
    Fails:   returns None for anything not integer-shaped.
    Errors:  never.

    Mirrors `shift_diagnostics._type_width`, the existing precedent for width reasoning over
    expression types (E2130/E2131).
    """
    name = head_name(t)
    if not name or name == "?" or is_dynamic_array(t):
        return None
    return _primitive_bounds(name)


def declared_width_bounds(type_ref) -> tuple[int, int] | None:
    """Does:    width_bounds for a DECLARED TypeRef, read from its written name: the slot a
             declaration states, not an expression's type.
    When:    loop_elision, for a local's written type.
    Expects: type_ref: a TypeRef, or None.
    Returns: (min, max) for an integer-shaped primitive; None for an array, `?`, no name or
             any other type.
    Mutates: nothing.
    Fails:   returns None for anything not integer-shaped.
    Errors:  never.
    """
    name = getattr(type_ref, "name", None)
    if not name or name == "?" or getattr(type_ref, "is_array", False):
        return None
    return _primitive_bounds(name)


def _primitive_bounds(name: str) -> tuple[int, int] | None:
    """Does:    gives the [min, max] of the integer-shaped primitive `name`.
    When:    width_bounds and declared_width_bounds.
    Expects: name: a primitive type name, possibly an alias.
    Returns: (min, max) from the canonical primitive's bit width, signed or unsigned; a
             `binary` with no bit width is 8 bits. None for a float, a non-integer kind, an
             unknown name or no width.
    Mutates: nothing.
    Fails:   returns None for anything not integer-shaped.
    Errors:  never.
    """
    p = primitives.get(primitives.canonical(name) or "")
    if p is None or p.kind not in _INT_KINDS:
        return None
    bits = p.bit_width or (8 if p.kind in ("binary",) else 0)
    if not bits:
        return None
    if p.kind == "signed_int":
        return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    return (0, (1 << bits) - 1)


def top_for(t) -> Range:
    """Does:    gives TOP for a type: its full declared width.
    When:    range_of, for anything it does not refine.
    Expects: t: a resolved type, or None.
    Returns: the type's width as a Range; for an unknown type, [-2^127, 2^127 - 1], wider
             than int64 on purpose so an unknown type can never satisfy a width test.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    b = width_bounds(t)
    if b is None:
        return Range(-(1 << 127), (1 << 127) - 1)
    return Range(b[0], b[1])


def const_int(e) -> int | None:
    """Does:    reads the compile-time value of an integer literal, peeling a unary minus (a
             negative literal arrives as UnaryExpr('-', IntLit)), or of a one-code-point
             character literal.
    When:    range_of; loop_elision, fixed_array_diagnostics and expr_diagnostics for constant
             bounds and indexes; tests/test_passes.py.
    Expects: e: an expression node.
    Returns: the int; a CharLit's code point (a code point is a compile-time constant
             exactly as an integer literal is); None for anything else, since nothing can be
             PROVEN about it.
    Mutates: nothing.
    Fails:   returns None for a non-literal.
    Errors:  never.

    Without the CharLit case the prover could not bound a char-initialised local, so a `char
    nearMax` set to the last code point (U+10FFFF) was TOP, `nearMax + one` learned nothing,
    and W10097 returned at its "nothing learned" guard while the addition provably left the
    range.
    """
    if isinstance(e, UnaryExpr) and e.op == "-" and isinstance(e.expr, INTEGER_LITERALS):
        return -e.expr.value
    if isinstance(e, INTEGER_LITERALS):
        return e.value
    if isinstance(e, CharLit) and isinstance(getattr(e, "value", None), str) and len(e.value) == 1:
        # A code point IS a compile-time constant — the point interval [cp, cp],
        # exactly as an integer literal is. Without this the prover could not
        # bound a char-initialised local, so `char nearMax = '\U0010FFFF'` was
        # TOP, `nearMax + one` learned nothing, and W10097 returned at its
        # "nothing learned" guard while the addition provably left the range.
        return ord(e.value)
    return None


def value_range(e, types, env=None) -> Range:
    """Does:    gives the values `e` can actually HOLD at runtime: range_of clamped to its own
             declared type.
    When:    loop_elision, for an OPERAND's value (what can this contribute?).
    Expects: e: an expression node. types: the program's resolved expression table. env: a
             variable name -> Range for values the caller has bounded, or None.
    Returns: the clamped Range; range_of's unclamped Range when the type has no integer
             width.
    Mutates: nothing.
    Fails:   never; an expression it cannot refine is TOP for its type.
    Errors:  never.

    Sound BECAUSE of the overflow-PANIC guarantee (I.F.ii(a.iii)): a checked integer
    operation either yields a value inside its declared width or panics, and an elided one
    was proven inside it, so any integer expression that is reached has an in-width value.
    The language's safety property is what makes this analysis cheap. Use `range_of`,
    unclamped, to prove an operation itself cannot overflow: clamping to the result type
    would assume the very thing being proven.
    """
    r = range_of(e, types, env)
    t = width_bounds(resolved_of(types, e))
    if t is None:
        return r
    return Range(max(r.lo, t[0]), min(r.hi, t[1]))


def _mul(a: Range, b: Range) -> Range:
    """Does:    multiplies two intervals from all four corner products; sign handling falls out.
    When:    range_of, for `*`.
    Expects: a, b: the operand Ranges.
    Returns: the product Range, exact.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    c = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    return Range(min(c), max(c))


def range_of(e, types, env=None) -> Range:
    """Does:    gives RANGE(e) as an exact interval over arbitrary-precision ints, refining
             literals, caller-bounded names, integer `+`, `-`, `*`, and `^` with a constant
             exponent.
    When:    value_range, and itself recursively; expr_diagnostics._check_arith_overflow,
             refined and unrefined, for W10097.
    Expects: e: an expression node. types: the program's resolved expression table
             (`program.expr_resolved_types`): AST nodes do NOT carry `.type`, it is keyed by
             nid, so every type read goes through it. env: a variable name -> Range for
             values the caller has already bounded (loop induction variables, an
             accumulator's initial value), or None.
    Returns: the Range; it may exceed the target width, which the CALLER compares against.
    Mutates: nothing.
    Fails:   returns TOP for its type for anything else (array element, call result, field
             read, cast, division, shift, bitwise), for an operation with a non-integer
             operand (a float operation cannot overflow-PANIC), and for `^` with a variable
             exponent, one above 64, or a base magnitude above 2^64.
    Errors:  never.

    The `^` bounds exist because this is arbitrary-precision Python: `bigBase ^ 64` would
    build a number with millions of digits to answer "does not fit". They exist for
    W10097, which could otherwise never see `int8 c = x ^ 10`.
    """
    env = env or {}
    ty = lambda n: resolved_of(types, n)

    c = const_int(e)
    if c is not None:
        return Range(c, c)

    # A name the caller bounded (e.g. a proven induction variable).
    name = getattr(e, "name", None)
    if name is not None and name in env:
        return env[name]

    if isinstance(e, BinaryExpr) and e.op in ("+", "-", "*"):
        lt, rt = ty(e.left), ty(e.right)
        # Only integer-shaped operands are ours; a float operand makes it a float
        # operation, which cannot overflow-PANIC.
        if width_bounds(lt) is None or width_bounds(rt) is None:
            return top_for(ty(e))
        a, b = range_of(e.left, types, env), range_of(e.right, types, env)
        if e.op == "+":
            return Range(a.lo + b.lo, a.hi + b.hi)
        if e.op == "-":
            return Range(a.lo - b.hi, a.hi - b.lo)
        return _mul(a, b)

    # `base ^ exp` with a NON-NEGATIVE CONSTANT exponent. Bounded hard: the
    # exponent must be <= 64 and each endpoint's magnitude <= 2^64 before the
    # power is taken, because this is arbitrary-precision Python and
    # `bigBase ^ 64` would happily build a number with millions of digits to
    # answer a question whose answer is "does not fit". A variable exponent, or
    # anything past those bounds, stays TOP. They exist for W10097, which
    # could otherwise never see `int8 c = x ^ 10`; it only ever NARROWS a range,
    # so `loop_elision` can only become more precise, never less sound.
    if isinstance(e, BinaryExpr) and e.op == "^":
        k = const_int(e.right)
        if isinstance(k, int) and 0 <= k <= 64:
            b = range_of(e.left, types, env)
            if max(abs(b.lo), abs(b.hi)) <= (1 << 64):
                ends = (b.lo**k, b.hi**k)
                # A negative base alternates sign with the exponent's parity, so
                # both endpoints are candidates for either bound.
                return Range(min(ends), max(ends))
    # Everything else — array element, call result, field read, cast, division,
    # shift, bitwise — is TOP for its declared type. See the header: refining
    # these is where a prover becomes a liability.
    return top_for(ty(e))
