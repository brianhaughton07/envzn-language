# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/operator_plan.py — what the analyzer decided an operator does.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Phase 9 of 11, step 1 (1A). An operator in Envzn is not always the C++
# operator it is spelled as. `a + b` on two `number`s is `Number.__op_plus__`,
# `a > b` on a `decimal128` is `b.isLessThan(a)`, `a <= b` on a handle class is
# `NOT (b < a)` when only `<` is declared, and a mixed `3 + n` first widens the
# 3 into a `number`. Until this step build_ir made every one of those decisions
# while it lowered the expression (`_lower_BinaryExpr`, ~250 lines), and the
# analyzer kept a copy of the tables only to type the result.
#
# The analyzer now makes the decision once, from the operand types it resolved,
# and publishes it per operator node (`program.operator_plans`, nid ->
# OperatorPlan, written by `analyze/operator_plans.record_operator_plans`).
# build_ir follows the plan and builds the nodes it names; it no longer reads an
# operand's type to choose. When the plan calls a method, the overload the
# analyzer chose is recorded with the calls (`program.call_resolutions`, under
# the operator's nid), so build_ir resolves nothing a second time either.
#
# NOT in the plan yet, and still build_ir's: the mixed-sign stamp (`sign_mode`),
# which reads the IR result type, and the `≈` tolerances, which are constants.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.common.operator_plan — the per-operator record the analyzer publishes,
and the type questions both the analyzer and build_ir ask of an operand."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from compiler.common.resolved_type import TypeKind

if TYPE_CHECKING:
    from compiler.common.resolved_type import ResolvedType

# ── the arms ─────────────────────────────────────────────────────────────────
# Binary operators, in the order the decision asks (the order is the rule: see
# `analyze/operator_plans.plan_binary`).
APPROX_NUMBER = "approx-number"  # `≈`/`≉` on number: Number.isClose(other, rtol, atol)
APPROX_DECIMAL = "approx-decimal"  # `≈`/`≉` on decimal128: Decimal128.closeTo(other)
COMPLEX = "complex"  # Complex's operator method; asked BEFORE number
NUMBER = "number"  # Number's operator method
DECIMAL = "decimal"  # Decimal128's arithmetic method
DECIMAL_COMPARE = "decimal-compare"  # Decimal128.equals / isLessThan, swapped or negated
HANDLE_ORDER = "handle-order"  # a handle class's declared (or `<`-derived) ordering
ND_OPERATOR = "nd-operator"  # a runtime-extent `T[,]`'s NativeNdArray operator
FIXED_ND_OPERATOR = "fixed-nd-operator"  # a fixed `T[M,N]`'s operator, through views
CLASS_OPERATOR = "class-operator"  # a class operand's `__op_plus__` &c.
INFIX = "infix"  # the operator stands as itself
# Unary.
NEGATE = "negate"  # unary `-` on a value-class-backed primitive: host.negate()

# The widening an operand takes before the plan applies (None: as it is).
WIDEN_NUMBER = "number"  # into a `number` (the Number value class)
WIDEN_COMPLEX = "complex"  # into a `complex` (the Complex value class)
WIDEN_DECIMAL = "decimal"  # into a `decimal128`, typed as the Decimal128 class
WIDEN_DECIMAL_COMPARE = "decimal-compare"  # the same, typed as the primitive `decimal128`


@dataclass(frozen=True)
class OperatorPlan:
    """One operator's lowering, decided by the analyzer.

    `arm` — which of the arms above. `owner` — the class whose method the
    operator calls, by name (`Number`, `Complex`, `Decimal128`, or the left
    operand's class for HANDLE_ORDER / CLASS_OPERATOR); None for INFIX and the
    array arms, whose owner is the array instance build_ir already holds.
    `method` — the method called; None for INFIX. `swap` — the method is called
    on the RIGHT operand with the left as its argument (`a > b` is
    `b.isLessThan(a)`). `negate` — the call's result is negated (`!=`, and an
    ordering derived from `<`). `widen_left` / `widen_right` — the widening each
    operand takes first (WIDEN_*), or None."""

    arm: str
    owner: Optional[str] = None
    method: Optional[str] = None
    swap: bool = False
    negate: bool = False
    widen_left: Optional[str] = None
    widen_right: Optional[str] = None


# ── the operand questions ────────────────────────────────────────────────────
# The value-class-backed primitives answer to two spellings: the PRIMITIVE
# surface (`number n`) and the backing VALUE_CLASS (what a literal, a CREATE or
# an arithmetic result carries). Both must count, or a chained `(a + b) * c`
# would not route. These were build_ir's `_is_*_t` methods; both stages ask them.


def is_number(t: "ResolvedType | None") -> bool:
    """Does:    tests whether `t` is the `number` primitive.
    When:    analyze/operator_plans: plan_binary choosing the NUMBER arm, and plan_unary
             choosing NEGATE.
    Expects: t: an operand's ResolvedType, or None.
    Returns: True only for the PRIMITIVE `number`. A `Number` class operand answers False: it
             is routed as CLASS_OPERATOR, which calls the same `Number` method.
    Mutates: nothing.
    Fails:   answers False for None or a type with no decl.
    Errors:  never.
    """
    return (
        t is not None
        and t.kind is TypeKind.PRIMITIVE
        and t.decl is not None
        and t.decl.name == "number"
    )


def is_complex(t: "ResolvedType | None") -> bool:
    """Does:    tests whether `t` is `complex`: the primitive, or its backing value class `Complex`.
    When:    analyze/operator_plans: plan_binary choosing the COMPLEX arm, and plan_unary
             choosing NEGATE.
    Expects: t: an operand's ResolvedType, or None.
    Returns: True for the PRIMITIVE `complex` or the VALUE_CLASS `Complex`; otherwise False.
    Mutates: nothing.
    Fails:   answers False for None or a type with no decl.
    Errors:  never.
    """
    if t is None or t.decl is None:
        return False
    if t.kind is TypeKind.PRIMITIVE and t.decl.name == "complex":
        return True
    return t.kind is TypeKind.VALUE_CLASS and t.decl.name == "Complex"


def is_decimal(t: "ResolvedType | None") -> bool:
    """Does:    tests whether `t` is `decimal128`: the primitive, or its backing value class
             `Decimal128`.
    When:    analyze/operator_plans: plan_binary choosing a DECIMAL arm, and plan_unary choosing
             NEGATE.
    Expects: t: an operand's ResolvedType, or None.
    Returns: True for the PRIMITIVE `decimal128` or the VALUE_CLASS `Decimal128`; otherwise
             False.
    Mutates: nothing.
    Fails:   answers False for None or a type with no decl.
    Errors:  never.
    """
    if t is None or t.decl is None:
        return False
    if t.kind is TypeKind.PRIMITIVE and t.decl.name == "decimal128":
        return True
    return t.kind is TypeKind.VALUE_CLASS and t.decl.name == "Decimal128"


def fixed_array_of(t: "ResolvedType | None") -> "ResolvedType | None":
    """Does:    finds the fixed-extent array type of an operand, looking through a REFERENCE.
    When:    analyze/operator_plans.plan_binary, choosing the FIXED_ND_OPERATOR arm.
    Expects: t: an operand's ResolvedType, or None.
    Returns: the FIXED_ARRAY or FIXED_NDARRAY type itself, or the one a REFERENCE (with type
             arguments) wraps.
    Mutates: nothing.
    Fails:   returns None for None and for every other kind.
    Errors:  never.
    """
    if t is not None and t.kind is TypeKind.REFERENCE and t.args:
        t = t.args[0]
    if t is not None and t.kind in (TypeKind.FIXED_ARRAY, TypeKind.FIXED_NDARRAY):
        return t
    return None


def is_runtime_ndarray(t: "ResolvedType | None") -> bool:
    """Does:    tests whether `t` is a runtime-extent `T[,]`, looking through a REFERENCE.
    When:    analyze/operator_plans.plan_binary, choosing the ND_OPERATOR arm.
    Expects: t: an operand's ResolvedType, or None.
    Returns: True when `t`, or the type a REFERENCE (with type arguments) wraps, is an NDARRAY.
    Mutates: nothing.
    Fails:   answers False for None and for every other kind.
    Errors:  never.
    """
    if t is None:
        return False
    base = t.inner if (t.kind is TypeKind.REFERENCE and t.args) else t
    return base is not None and base.kind is TypeKind.NDARRAY
