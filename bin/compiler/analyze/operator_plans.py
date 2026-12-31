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
#   Which method an operator calls, whether its
#   operands swap or widen, whether its result is negated: decided here, from the
#   operand types the analyzer resolved, and published per operator node:
#
#     program.operator_plans     BinaryExpr / UnaryExpr nid -> common.operator_plan.OperatorPlan
#     program.call_resolutions   the same nid -> the overload a method arm calls
#
#   build_ir follows the plan (`_lower_BinaryExpr`, `_lower_UnaryExpr`) and does
#   not decide again. Where the two stages' operand types could differ (7 of
#   25,568 operators over the fallback-census corpus), the analyzer's reading is
#   the one that stands.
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
# A user class's orderings (handle or value class), and how a missing one derives
# from `<` (I.F.ii(d)):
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
    """Does:    decides the lowering of `left o right` from the operands' resolved types:
             which arm, which owner class and method, and whether the operands swap or
             widen and the result is negated.
    When:    record_operator_plans, for every BinaryExpr; qualifier_licence.licenses_binary,
             planning each operand expansion the way an instance's operator is planned;
             tests/test_operator_plans.py.
    Expects: o: the operator text. lt, rt: the operands' resolved types, either may be
             None. declares: `declares(class_name, method)` answers whether a class
             declares (or inherits) an operator method; only the HANDLE_ORDER arm asks it.
    Returns: an OperatorPlan. The ORDER of the arms is the rule: approximate equality,
             then complex before number (`number` widens into `complex`, never the
             reverse, so a number/complex pair belongs to Complex in either order), then
             number, decimal128 arithmetic, decimal128 comparison, a user class's
             ordering, handle or value class (a missing
             `>`/`<=`/`>=` derives from `<`), an nd-array operator, a class operator;
             anything else is INFIX, carrying a decimal128 comparison widen when one
             side is decimal128.
    Mutates: nothing.
    Fails:   never; an operand pair no arm claims answers INFIX.
    Errors:  never.
    """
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
    # An ordering on a user class calls the declared operator method, and a missing
    # `>`/`<=`/`>=` is derived from `<`, so the EvIR states every comparison as a call
    # (translate/REQUEST_value_class_operators). A handle class needs it because
    # comparing the C++ handles compared pointers; a VALUE CLASS needs it because a
    # backend without operator overloading (LLVM) has nothing else to read. The C++
    # header still bridges a value class's operators (`decl_class`), for the
    # standard algorithms that compare with `<`.
    if (
        o in ORDER_METHODS
        and head is not None
        and cname is not None
        and head.kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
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
    """Does:    decides the lowering of a unary operator: `-` on a value-class-backed
             primitive is its host's `negate()`, since the value classes declare no C++
             unary minus; everything else stands as itself.
    When:    record_operator_plans, for every UnaryExpr; tests/test_operator_plans.py.
    Expects: o: the operator text. t: the operand's resolved type, or None.
    Returns: a NEGATE plan owned by Complex, Decimal128 or Number (a `complex`,
             `decimal128` or `number` operand, or the Number value class itself); an
             INFIX plan otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    builds the `declares` callback plan_binary asks, reading classes in the
             left operand's namespace.
    When:    record_operator_plans, per BinaryExpr; qualifier_licence.licenses_binary.
    Expects: index: the program's callee index, or None. namespace: the left operand's
             head namespace, or a falsy value for an unqualified lookup.
    Returns: a function of (class_name, method) -> bool.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def declares(class_name: str, method: str) -> bool:
        """Does:    tells whether a class, keyed `(class_name, namespace)` when a namespace
                 is set and by bare name otherwise, has a callee-index entry for `method`.
        When:    plan_binary, choosing the HANDLE_ORDER arm.
        Expects: class_name: the class to ask. method: an operator method name such as
                 `__op_lt__`.
        Returns: True when the index bucket for the class lists the method.
        Mutates: nothing.
        Fails:   answers False when the index is None or has no bucket for the key.
        Errors:  never.
        """
        key = (class_name, namespace) if namespace else class_name
        bucket = index.get(key) if index is not None else None
        return bool(bucket and bucket.get(method))

    return declares


def record_operator_plans(program: "Program", context=None) -> None:
    """Does:    records every operator's plan, and the overload each method arm calls,
             keyed by the operator node's nid.
    When:    the `operator_plans` pass of the analyzer pipeline (pipeline_definition.py),
             after call_resolutions; tests/harness.py.
    Expects: program: the Program under analysis, with its callee index and resolved
             expression types. context: the analysis context, whose `node_index` is
             reused when present; None builds one.
    Returns: nothing.
    Mutates: program.operator_plans, set to a fresh dict of BinaryExpr / UnaryExpr nid ->
             OperatorPlan; program.call_resolutions, adding a CallResolution under the
             operator's nid when a method arm's overload resolves. The argument for that
             lookup is the other operand as the plan leaves it: widened into the owner
             class, or swapped; an APPROX_NUMBER arm adds two float64 arguments.
    Fails:   leaves program.operator_plans empty when no resolved-type table exists;
             records no call resolution when the program has no call records or callee
             index, or the overload does not resolve.
    Errors:  none of its own; whatever resolve_callee or the type readers raise propagates.
    """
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
    from compiler.analyze.support import home_of

    home = home_of(program)
    for entry in node_index.nodes_of_kind("BinaryExpr"):
        e = entry.node
        lt, rt = resolved.get(e.left.nid), resolved.get(e.right.nid)

        declares = _declares_in(index, head_namespace(lt, home))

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
            sig, why = resolve_callee(
                index, _owner_key(plan, lt, home), plan.method, arg_types, None
            )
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


def _owner_key(plan: OperatorPlan, lt: "ResolvedType | None", home: str):
    """Does:    gives the callee-index key of the class a method arm calls.
    When:    record_operator_plans, resolving a BinaryExpr's overload.
    Expects: plan: the operator's plan. lt: the left operand's resolved type, or None. home:
             the module being compiled (support.home_of).
    Returns: for HANDLE_ORDER and CLASS_OPERATOR, the operand class keyed as
             `receiver_type_key` keys it: `(name, module)` for a dependency's class, so a
             dependency's class is never answered by a same-named local one, else the
             bare name; for every other arm, plan.owner (a kernel value class by name).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if plan.arm in (op.HANDLE_ORDER, op.CLASS_OPERATOR):
        from compiler.common.type_reading import head_namespace

        namespace = head_namespace(lt, home)
        return (plan.owner, namespace) if namespace else plan.owner
    return plan.owner


def _class_type(name: str, universe) -> "ResolvedType | None":
    """Does:    resolves a bare type name to the type it names in this run's universe.
    When:    record_operator_plans: the owner class a widened argument becomes, and the
             float64 arguments of an APPROX_NUMBER call.
    Expects: name: a type name. universe: the run's type universe, or None.
    Returns: the ResolvedType; None when there is no universe.
    Mutates: nothing.
    Fails:   answers None when universe is None.
    Errors:  none of its own; whatever resolve_typeref raises propagates.
    """
    if universe is None:
        return None
    from compiler.common.ast_nodes import TypeRef
    from compiler.common.type_resolution import resolve_typeref

    return resolve_typeref(TypeRef(name), universe)
