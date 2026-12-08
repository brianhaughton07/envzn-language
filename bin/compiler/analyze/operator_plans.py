# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/operator_plans.py — each operator's lowering, decided once.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.operator_plans
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Phase 9 of 11, step 1 (1A). Which method an operator calls, whether its
#   operands swap or widen, whether its result is negated: decided here, from the
#   operand types the analyzer resolved, and published per operator node:
#
#     program.operator_plans     BinaryExpr / UnaryExpr nid -> common.operator_plan.OperatorPlan
#     program.call_resolutions   the same nid -> the overload a method arm calls
#
#   build_ir follows the plan (`_lower_BinaryExpr`, `_lower_UnaryExpr`). The
#   decision is the one build_ir made before this step, arm for arm and in the
#   same order; it moved, it did not change. Where the two stages' operand types
#   differed (7 of 25,568 operators over the fallback-census corpus, 2026-11-17)
#   the analyzer's reading is the one that now stands.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.operator_plans — the operator-plan prepare."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from compiler.analyze.control_flow_scope import index_for
from compiler.analyze.resolve_names import resolved_table, run_universe
from compiler.common import operator_plan as op
from compiler.common.call_resolution import CallResolution
from compiler.common.operator_plan import OperatorPlan
from compiler.common.resolved_type import TypeKind

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program
    from compiler.common.resolved_type import ResolvedType

# ── the tables (moved from build_ir/lower_expr.py, unchanged) ────────────────
# number operator → backing Number value-class method. Equality → equals()
# (`!=` negated); arithmetic → the operator-mangled methods the parser emits for
# `operator +/-/*/~//^` on Number.
NUMBER_OP_METHOD: dict[str, str] = {
    "==": "equals",
    "!=": "equals",
    "<": "isLessThan",
    ">": "isLessThan",
    "<=": "isLessThanOrEqual",
    ">=": "isLessThanOrEqual",
    "+": "__op_plus__",
    "-": "__op_minus__",
    "*": "__op_times__",
    "/": "__op_divide__",
    "~/": "__op_floordiv__",
    "^": "__op_power__",
}
# Ordering ops whose operands SWAP: `a > b` is `b.isLessThan(a)` and `a >= b` is
# `b.isLessThanOrEqual(a)`. SWAP, NEVER NEGATE — a correctness rule: against a
# NaN every comparison must answer FALSE (what `float64` itself answers), and
# negating turns that into TRUE. Swapping is symmetric in NaN's falsity. See
# Number.isLessThan's header.
NUMBER_OP_SWAP = frozenset({">", ">="})
# decimal128 arithmetic → backing Decimal128 methods. `==`/`!=` and the orderings
# are DECIMAL_COMPARE's.
DECIMAL_OP_METHOD: dict[str, str] = {
    "+": "__op_plus__",
    "-": "__op_minus__",
    "*": "__op_times__",
    "/": "__op_divide__",
}
# decimal128 comparison → (method, swap operands, negate result). Negating is sound
# here, unlike number's float arm: a decimal128 has no NaN, so `a <= b` is exactly
# `NOT b.isLessThan(a)`.
DECIMAL_COMPARE: dict[str, tuple[str, bool, bool]] = {
    "==": ("equals", False, False),
    "!=": ("equals", False, True),
    "<": ("isLessThan", False, False),
    ">": ("isLessThan", True, False),
    "<=": ("isLessThan", True, True),
    ">=": ("isLessThan", False, True),
}
# complex operator → backing Complex methods. NO ordering: complex has no order,
# and the analyzer rejects `< > <= >=` on it.
COMPLEX_OP_METHOD: dict[str, str] = {
    "==": "equals",
    "!=": "equals",
    "+": "__op_plus__",
    "-": "__op_minus__",
    "*": "__op_times__",
    "/": "__op_divide__",
    "^": "__op_power__",
}
COMPARE_OPS = ("==", "!=", "<", "<=", ">", ">=")
# A class operand's arithmetic operator methods.
CLASS_OP_METHOD: dict[str, str] = {
    "+": "__op_plus__",
    "-": "__op_minus__",
    "*": "__op_times__",
    "/": "__op_divide__",
}
# A handle class's orderings, and how a missing one derives from `<` (I.F.ii(d)):
# `a > b` is `b < a`, `a <= b` is `NOT (b < a)`, `a >= b` is `NOT (a < b)`.
ORDER_METHODS: dict[str, str] = {
    "<": "__op_lt__",
    ">": "__op_gt__",
    "<=": "__op_lte__",
    ">=": "__op_gte__",
}


def plan_binary(
    o: str, lt: "ResolvedType | None", rt: "ResolvedType | None", declares
) -> OperatorPlan:
    """The plan for `left o right`, from the operands' resolved types.

    `declares(class_name, method)` answers whether a class declares (or
    inherits) an operator method; HANDLE_ORDER asks it. The ORDER of the arms is
    the rule: complex before number (`number` widens into `complex`, never the
    reverse, so a number/complex pair belongs to Complex in either order)."""
    num, cx, dec = op.is_number, op.is_complex, op.is_decimal
    if o in ("≈", "≉") and (num(lt) or num(rt)):
        return OperatorPlan(
            op.APPROX_NUMBER,
            owner="Number",
            method="isClose",
            negate=(o == "≉"),
            widen_left=None if num(lt) else op.WIDEN_NUMBER,
            widen_right=None if num(rt) else op.WIDEN_NUMBER,
        )
    if o in ("≈", "≉") and (dec(lt) or dec(rt)):
        return OperatorPlan(
            op.APPROX_DECIMAL,
            owner="Decimal128",
            method="closeTo",
            negate=(o == "≉"),
            widen_left=None if dec(lt) else op.WIDEN_DECIMAL,
            widen_right=None if dec(rt) else op.WIDEN_DECIMAL,
        )
    if o in COMPLEX_OP_METHOD and (cx(lt) or cx(rt)):
        return OperatorPlan(
            op.COMPLEX,
            owner="Complex",
            method=COMPLEX_OP_METHOD[o],
            negate=(o == "!="),
            widen_left=None if cx(lt) else op.WIDEN_COMPLEX,
            widen_right=None if cx(rt) else op.WIDEN_COMPLEX,
        )
    if o in NUMBER_OP_METHOD and (num(lt) or num(rt)):
        return OperatorPlan(
            op.NUMBER,
            owner="Number",
            method=NUMBER_OP_METHOD[o],
            swap=(o in NUMBER_OP_SWAP),
            negate=(o == "!="),
            widen_left=None if num(lt) else op.WIDEN_NUMBER,
            widen_right=None if num(rt) else op.WIDEN_NUMBER,
        )
    if o in DECIMAL_OP_METHOD and (dec(lt) or dec(rt)):
        return OperatorPlan(
            op.DECIMAL,
            owner="Decimal128",
            method=DECIMAL_OP_METHOD[o],
            widen_left=None if dec(lt) else op.WIDEN_DECIMAL,
            widen_right=None if dec(rt) else op.WIDEN_DECIMAL,
        )
    # A mixed integer/decimal128 comparison widens the integer side in; two
    # decimal128s then call the method DECIMAL_COMPARE names. The widen is the
    # primitive-typed one: `== / !=` with a class operand would not lower infix.
    widen_left = widen_right = None
    if o in COMPARE_OPS and dec(lt) != dec(rt):
        if dec(rt):
            widen_left = op.WIDEN_DECIMAL_COMPARE
        else:
            widen_right = op.WIDEN_DECIMAL_COMPARE
        if o in DECIMAL_COMPARE:
            method, swap, negate = DECIMAL_COMPARE[o]
            return OperatorPlan(
                op.DECIMAL_COMPARE,
                owner="Decimal128",
                method=method,
                swap=swap,
                negate=negate,
                widen_left=widen_left,
                widen_right=widen_right,
            )
    if o in COMPARE_OPS and dec(lt) and dec(rt) and o in DECIMAL_COMPARE:
        method, swap, negate = DECIMAL_COMPARE[o]
        return OperatorPlan(
            op.DECIMAL_COMPARE, owner="Decimal128", method=method, swap=swap, negate=negate
        )
    head = lt.head if lt is not None else None
    cname = getattr(getattr(head, "decl", None), "name", None)
    # gh #399 — an ordering on an owning-handle class (not a VALUE CLASS, whose C++
    # operator bridge works) calls the declared operator method; comparing the C++
    # handles compared pointers. A missing `>`/`<=`/`>=` is derived from `<`.
    if (
        o in ORDER_METHODS
        and head is not None
        and cname is not None
        and head.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    ):
        if declares(cname, ORDER_METHODS[o]):
            return OperatorPlan(op.HANDLE_ORDER, owner=cname, method=ORDER_METHODS[o])
        if declares(cname, "__op_lt__"):
            return OperatorPlan(
                op.HANDLE_ORDER,
                owner=cname,
                method="__op_lt__",
                swap=o in (">", "<="),
                negate=o in ("<=", ">="),
            )
    operator_method = CLASS_OP_METHOD.get(o)
    if operator_method is not None and lt is not None:
        if op.is_runtime_ndarray(lt):
            return OperatorPlan(op.ND_OPERATOR, method=operator_method)
        fixed = op.fixed_array_of(lt)
        if fixed is not None and fixed.kind is TypeKind.FIXED_NDARRAY:
            return OperatorPlan(op.FIXED_ND_OPERATOR, method=operator_method)
    if (
        operator_method is not None
        and head is not None
        and cname is not None
        and head.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
    ):
        return OperatorPlan(op.CLASS_OPERATOR, owner=cname, method=operator_method)
    return OperatorPlan(op.INFIX, widen_left=widen_left, widen_right=widen_right)


def plan_unary(o: str, t: "ResolvedType | None") -> OperatorPlan:
    """The plan for a unary operator: `-` on a value-class-backed primitive is its
    host's `negate()` (the value classes declare no C++ unary minus); everything
    else stands as itself."""
    if o == "-":
        host = (
            "Complex"
            if op.is_complex(t)
            else "Decimal128"
            if op.is_decimal(t)
            else "Number"
            if op.is_number(t)
            or (
                t is not None
                and t.kind is TypeKind.VALUE_CLASS
                and t.decl is not None
                and t.decl.name == "Number"
            )
            else None
        )
        if host is not None:
            return OperatorPlan(op.NEGATE, owner=host, method="negate")
    return OperatorPlan(op.INFIX)


def _declares_in(index, namespace):
    """Whether a class, read in the left operand's namespace, declares a method."""

    def declares(class_name: str, method: str) -> bool:
        key = (class_name, namespace) if namespace else class_name
        bucket = index.get(key) if index is not None else None
        return bool(bucket and bucket.get(method))

    return declares


def record_operator_plans(program: "Program", context=None) -> None:
    """Record every operator's plan on `program.operator_plans`, and the overload
    each method arm calls on `program.call_resolutions` under the operator's nid."""
    from compiler.analyze.support import Resolution, resolve_callee

    plans: dict = {}
    program.operator_plans = plans
    node_index = index_for(
        program, getattr(context, "node_index", None), getattr(program, "source_file", "") or ""
    )
    resolved = resolved_table(program, node_index)
    if resolved is None:
        return
    index = getattr(program, "callee_index", None)
    records = getattr(program, "call_resolutions", None)
    universe = run_universe(program)

    from compiler.common.type_reading import head_namespace

    for entry in node_index.nodes_of_kind("BinaryExpr"):
        e = entry.node
        lt, rt = resolved.get(e.left.nid), resolved.get(e.right.nid)

        declares = _declares_in(index, head_namespace(lt))

        plan = plan_binary(e.op, lt, rt, declares)
        plans[e.nid] = plan
        if records is not None and index is not None and plan.owner is not None:
            # The overload the method arm calls: its argument is the other operand,
            # as the plan leaves it (widened into the owner's class, or swapped).
            arg_t = lt if plan.swap else rt
            if (plan.widen_left if plan.swap else plan.widen_right) is not None:
                arg_t = _class_type(plan.owner, universe)
            arg_types: list[Any] = [arg_t]
            if plan.arm == op.APPROX_NUMBER:
                f64 = _class_type("float64", universe)
                arg_types = [arg_t, f64, f64]
            sig, why = resolve_callee(index, _owner_key(plan, lt), plan.method, arg_types, None)
            if why is Resolution.RESOLVED and getattr(sig, "decl", None) is not None:
                records[e.nid] = CallResolution(decl=sig.decl)
    for entry in node_index.nodes_of_kind("UnaryExpr"):
        e = entry.node
        plan = plan_unary(e.op, resolved.get(e.expr.nid))
        plans[e.nid] = plan
        if records is not None and index is not None and plan.owner is not None:
            sig, why = resolve_callee(index, plan.owner, plan.method, [], None)
            if why is Resolution.RESOLVED and getattr(sig, "decl", None) is not None:
                records[e.nid] = CallResolution(decl=sig.decl)


def _owner_key(plan: OperatorPlan, lt: "ResolvedType | None"):
    """The callee-index key of the class a method arm calls: a class operand's own
    type as `receiver_type_key` keys it (`(name, module)` when module-qualified,
    so a dependency's class is never answered by a same-named local one); the
    kernel's value classes by name."""
    if plan.arm in (op.HANDLE_ORDER, op.CLASS_OPERATOR):
        from compiler.common.type_reading import head_namespace

        namespace = head_namespace(lt)
        return (plan.owner, namespace) if namespace else plan.owner
    return plan.owner


def _class_type(name: str, universe) -> "ResolvedType | None":
    """The resolved type a bare type name names in this run's universe."""
    if universe is None:
        return None
    from compiler.common.ast_nodes import TypeRef
    from compiler.common.type_resolution import resolve_typeref

    return resolve_typeref(TypeRef(name), universe)
