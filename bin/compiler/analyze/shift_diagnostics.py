# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/shift_diagnostics.py — illegal-shift detection
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.shift_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The compile-time half of the shift-safety rule (constitution I.F.ii(c.iv)).
#   A shift count must lie in [0, W) where W is the DECLARED bit width of the
#   shifted operand. The emitter checks at runtime whatever cannot be proven
#   here (raising MathError, a PANIC); this pass refuses the cases that CAN be
#   decided statically, so they never reach a running program.
#
#     E2130 — a CONSTANT count outside [0, W). Complete and unambiguous:
#             `int32 b = a LSHIFT 40` (40 >= 32), `int8 d = c LSHIFT 10`.
#
#     E2131 — a BARE INTEGER LITERAL shifted by a count that is not a provable
#             constant, whose OWN WIDTH is narrower than the context it feeds.
#             The expression LOOKS as wide as its surroundings and is not — which
#             is exactly why this needs a diagnostic rather than a reader's
#             vigilance. The literal's width is READ, not assumed
#             to be int32: a decimal literal is int64, a hex/binary literal is the
#             smallest unsigned type its written width fits (so `0xFF` is EIGHT
#             bits wide, which is the sharper form of the s05 bug below).
#
#   Both real-world instances of this bug were of the E2131 shape:
#     * `uint64 w = (0xFF LSHIFT sh)` — s05 FINDINGS; the truncated mask
#       corrupted a SwissTable control byte and the probe loop never terminated
#       (100% CPU hang, no diagnostic).
#     * `(value BAND ((1 LSHIFT p) - 1))` in FloatFormat.multipleOfPowerOf2 —
#       guarded `p < 64`, so a 64-bit shift was plainly intended, but the `1`
#       made it 32-bit and `p` reaches 62. Live UB in the kernel, found by the
#       runtime check and fixed with `uint64 one = 1`.
#
#   NOTE the E2131 rule is deliberately keyed on the LITERAL, not on "operand
#   narrower than the assignment target". The FloatFormat bug has no assignment
#   target at all — the shift sits mid-expression inside a BAND — so a
#   target-width rule would have missed the very bug that motivates this pass.
#   Keying on the literal catches both instances and is near-false-positive-free:
#   a bare literal shifted by a runtime count is never what anyone means.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.shift_diagnostics — fire E2130 / E2131 on an illegal shift."""

from __future__ import annotations

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import enclosing_statement, index_for, owned

from compiler.common.ast_node_index import IndexedNode
from compiler.analyze.resolve_names import (
    ensure_expression_types_resolved,
    head_name,
    is_dynamic_array,
    resolved_of,
)

_E_COUNT_RANGE = 2130
_E_BARE_LITERAL = 2131

# The parser's spelling. NOT `expr_typing._BITWISE_OPS`, which spells the rotates
# ROTL/ROTR and so does not match what the parser produces — reusing it would have
# silently matched nothing.
_SHIFT_OPS = frozenset({"LSHIFT", "RSHIFT", "ASHIFT"})


def _const_int(expr, consts=None):
    """Does:    proves the compile-time value of an integer expression: an integer or binary
             literal, a negative literal (UnaryExpr('-', IntLit), never a negative IntLit), or a
             named class CONSTANT whose value is a literal.
    When:    _judge_shift, on each shift count; recursively.
    Expects: expr: an expression, or None. consts: the enclosing class's CONSTANTs by name, or None.
    Returns: the integer value; None when it cannot be PROVEN, None included.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.

    The CONSTANT arm is load-bearing, not a nicety. Without it the kernel's `m2 = (1 LSHIFT
    FLOAT_MANTISSA_BITS) BOR mantissa` was a FALSE POSITIVE: the count IS a compile-time constant
    (23, comfortably under 32) and the shift is provably safe — it just is not spelled as a literal.
    A prover that cannot see through a named constant would force developers to inline magic numbers
    to satisfy it, which is the opposite of the point. A UnaryExpr holds its operand in `expr`;
    reading `operand`, which no node has, let a negative count escape E2130.
    """
    if expr is None:
        return None
    t = type(expr).__name__
    if t == "UnaryExpr" and getattr(expr, "op", None) == "-":
        # A UnaryExpr holds its operand in `expr`; this read `operand`, which no
        # node has, so `-1` and `-CONST` were never constants and a negative shift
        # count escaped E2130.
        inner = _const_int(getattr(expr, "expr", None), consts)
        return None if inner is None else -inner
    if t in ("IntLit", "BinaryLit"):  # name-string dispatch: the subclass must be named
        return expr.value
    if t == "VarRef" and consts:
        fd = consts.get(getattr(expr, "name", None))
        if fd is not None:
            return _const_int(getattr(fd, "constant_value", None), None)
    return None


def _is_bare_int_literal(expr) -> bool:
    """Does:    tests whether an expression is a BARE integer literal, possibly negated.
    When:    _judge_shift, on the shifted operand (E2131).
    Expects: expr: an expression, or None.
    Returns: True for an IntLit or BinaryLit, or a `-` UnaryExpr over one; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately NOT `_const_int(...) is not None`: a named CONSTANT is a compile-time value too,
    but it carries a DECLARED TYPE (`CONSTANT uint64 MASK = 1`), so it is not the trap this rule
    exists to catch. Only a bare literal is. Its width is read, not assumed to be int32.
    """
    if expr is None:
        return False
    t = type(expr).__name__
    if t == "UnaryExpr" and getattr(expr, "op", None) == "-":
        # `expr`, not `operand` — see `_const_int`.
        inner = getattr(expr, "expr", None)
        return inner is not None and type(inner).__name__ in ("IntLit", "BinaryLit")
    return t in ("IntLit", "BinaryLit")


# A bare integer literal types as int32 (expr_typing._compute_type, unconditionally).
# WAS the hardcoded width of a bare literal, and the premise of the whole E2131
# rule: "a bare literal types as int32, unconditionally". That is no longer
# true — a DECIMAL literal defaults to int64 and a HEX/BINARY literal
# takes the smallest unsigned type its written width fits. The check now reads the
# literal's ACTUAL width (`_operand_width`, already computed for E2130), which
# keeps both motivating bugs and drops the false positive the change created:
#
#   `1 LSHIFT p` in a 64-bit context — `1` is int64 now, so the shift IS 64-bit.
#       Was firing on ~15 benchmark targets that are correct as written.
#   `0xFF LSHIFT sh` in a 64-bit context — `0xFF` is uint8, so the shift is
#       EIGHT bits wide. The s05 SwissTable hang, and now a sharper case than
#       when the literal was int32.
#
# Kept as a name so the retired constant is greppable rather than silently gone.
_INT_LITERAL_WIDTH_RETIRED = 32


def _width_of_name(name: "str | None") -> int | None:
    """Does:    reads the bit width of an integer primitive by name.
    When:    _type_width and _resolved_width.
    Expects: name: a type name, "?", "" or None.
    Returns: the primitive's bit width; 8 for `byte`/`binary`, which carry bit_width=None but lower
             to uint8_t; None for any other name, "?", "" or None.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    if not name or name == "?":
        return None
    p = primitives.get(primitives.canonical(name) or "")
    if p is None:
        return None
    if p.bit_width:
        return p.bit_width
    return 8 if p.kind in ("binary",) else None


def _type_width(t) -> int | None:
    """Does:    reads the declared bit width of a TypeRef.
    When:    diagnose_shifts, seeding a shift's context from its statement's declared target.
    Expects: t: a TypeRef, or None.
    Returns: the width; None for an array or a type that is not an integer primitive.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    if getattr(t, "is_array", False):
        return None
    return _width_of_name(getattr(t, "name", None))


def _resolved_width(resolved) -> int | None:
    """Does:    reads the bit width of a resolved expression type.
    When:    _operand_width; diagnose_shifts, widening the context over each enclosing expression.
    Expects: resolved: a resolved type, or None.
    Returns: the width; None for a dynamic array or a type that is not an integer primitive.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    if is_dynamic_array(resolved):
        return None
    return _width_of_name(head_name(resolved))


def _operand_width(expr, resolved_types) -> int | None:
    """Does:    reads the DECLARED bit width of a shift's operand.
    When:    _judge_shift; _vouch_count_legal.
    Expects: expr: the shifted operand. resolved_types: the resolved expression types.
    Returns: the width; None when unknown.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    return _resolved_width(resolved_of(resolved_types, expr))


def _judge_shift(expr, out, resolved_types, src, line, consts, ctx_width):
    """Does:    judges one shift against the width of the context it feeds.
    When:    diagnose_shifts, once per shift.
    Expects: expr: a shift BinaryExpr. out: the findings list. resolved_types: the resolved
             expression types. src, line: the location. consts: the class's CONSTANTs. ctx_width:
             the widest type the shift feeds, 0 when unknown.
    Returns: nothing.
    Mutates: out: appends (2130, src, line, expr) for a constant count outside [0, W), or (2131,
             src, line, expr) for a bare literal shifted by an unproven count whose result feeds a
             wider context than the literal's own width.
    Fails:   appends nothing when the operand's width is unknown or the shift is legal.
    Errors:  never; the findings are reported by diagnose_shifts.

    The context test separates a bug from ordinary code: `value BAND ((1 LSHIFT p) - 1)` with a
    uint64 `value` fires (FloatFormat.multipleOfPowerOf2), and so does `uint64 w = (0xFF LSHIFT sh)`
    (the s05 FINDINGS CPU hang); `RETURN (16 LSHIFT lvl)` from a `RETURNS int32` stays quiet
    (HashConstants.pow2CountAtLevel). The context is the max over ANCESTORS, not the immediate
    parent: in the FloatFormat case only the BAND two levels up reveals the 64-bit context.
    """
    left = getattr(expr, "left", None)
    right = getattr(expr, "right", None)
    width = _operand_width(left, resolved_types)
    count = _const_int(right, consts)

    if count is not None and width is not None:
        # E2130 — decidable, and decided.
        if count < 0 or count >= width:
            out.append((_E_COUNT_RANGE, src, line, expr))
    elif count is None and _is_bare_int_literal(left) and width is not None and ctx_width > width:
        # E2131 — a bare literal (int32) shifted by a count we cannot prove, whose
        # result feeds a WIDER context. The context test is what separates a bug from
        # ordinary code, and both halves are load-bearing:
        #
        #   FIRES  `value BAND ((1 LSHIFT p) - 1)` with `value: uint64` — the shift is
        #          int32 and it feeds a 64-BIT context, so the high bits are gone
        #          before the widening. Live UB in FloatFormat.multipleOfPowerOf2.
        #   FIRES  `uint64 w = (0xFF LSHIFT sh)` — the s05 FINDINGS CPU hang.
        #   QUIET  `RETURN (16 LSHIFT lvl)` from a `RETURNS int32`, with lvl clamped to
        #          [0,24] — int32 shift feeding an int32 context. Correct, deliberate,
        #          documented code (HashConstants.pow2CountAtLevel). Flagging it would
        #          be noise, and noise is how a diagnostic earns its way to being
        #          ignored.
        #
        # Note the max-over-ANCESTORS, not the immediate parent: in the FloatFormat
        # case the shift's direct parent is `(... - 1)`, itself int32. Only the BAND
        # two levels up reveals the 64-bit context.
        out.append((_E_BARE_LITERAL, src, line, expr))


def _vouch_count_legal(program, shift, resolved_types) -> None:
    """Does:    records SHIFT_COUNT_LEGAL for a shift E2130 and E2131 passed, whose operand width is
             known and whose octet count, if any, is a uint8 (E2137).
    When:    diagnose_shifts, for each shift that added no finding.
    Expects: program: the analyzed Program. shift: the shift BinaryExpr. resolved_types: the
             resolved expression types.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   does nothing when the operand's width is unknown, the octet count is illegal, no ledger
             is open, or the shift does not owe SHIFT_COUNT_LEGAL.
    Errors:  never.

    A count the compiler cannot prove in range is legal: the emitter checks it at run time
    (I.F.ii(c.iv)).
    """
    if _operand_width(shift.left, resolved_types) is None:
        return
    from compiler.analyze.octet_diagnostics import octet_shift_count_legal

    if not octet_shift_count_legal(shift, resolved_types):
        return
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(shift)
        or not ledger.entry_of(shift).owes("SHIFT_COUNT_LEGAL")
    ):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, shift, owed.SHIFT_COUNT_LEGAL, "shift_diagnostics")


def diagnose_shifts(program: "object", src: str = "", index=None) -> None:
    """Does:    rejects illegal shifts (I.F.ii(c.iv)): a constant count outside [0, W), and a bare
             literal shifted by an unproven count into a wider context.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index; tests/test_primitives_family_reach.py.
    Expects: program: the analyzed Program, with `expr_types`. src: the source path, or "" to use
             the program's. index: the node index, or None to build one through index_for.
    Returns: nothing.
    Mutates: the program's verdict ledger, through _vouch_count_legal; the resolved expression
             types, when ensure_expression_types_resolved has to build them.
    Fails:   does nothing without `expr_types` or when no shift is illegal.
    Errors:  E2130 and E2131, one per illegal shift, each spanning the shift; fatal, so the build
             fails. With no CES engine, one ValueError naming every fired code.

    Every shift in every executable body — METHOD, INIT, CONVERSIONS operator and CLEANUP — comes
    off the shared node index. The walk this replaced stopped at INIT + METHOD, and
    visited the expressions in an arm twice. Each shift is now judged once: its context is the
    widest of its enclosing statement's declared target and every expression from that statement
    down to the shift itself.
    """
    expr_types = getattr(program, "expr_types", None)
    if not expr_types:
        return
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []

    syms = getattr(program, "symbols", None)
    all_consts = getattr(syms, "class_constants", None) or {}

    # Every shift in every executable body — METHOD, INIT, CONVERSIONS operator
    # and CLEANUP — off the shared node index. The walk this
    # replaces stopped at INIT + METHOD, so a CLEANUP or operator shift was never
    # judged; and it re-entered each nested statement through its parent's
    # clauses (`if_clause`, `when_clauses`, …), visiting the expressions in an
    # arm twice. Each shift is now judged once, with the same context the walk
    # computed: the widest of its enclosing statement's declared target and every
    # expression from that statement down to the shift itself.
    index = index_for(program, index, source)
    # Each expression's resolved type.
    resolved_types = ensure_expression_types_resolved(program, index)
    for entry, _owner, c in owned(index, "BinaryExpr"):
        if getattr(entry.node, "op", None) not in _SHIFT_OPS:
            continue
        stmt = enclosing_statement(index, entry)
        # Expression nodes carry no line — only statements do — so the enclosing
        # statement's line is the location we can honestly report; its DECLARED
        # target seeds the context (`uint64 w = (0xFF LSHIFT sh)`, the FINDINGS bug).
        line, ctx_width = 0, 0
        if stmt is not None:
            line = getattr(stmt.node, "line", 0) or 0
            ctx_width = _type_width(getattr(stmt.node, "type", None)) or 0
        current: IndexedNode | None = entry
        while current is not None and current is not stmt:
            own = _resolved_width(resolved_of(resolved_types, current.node))
            if own:
                ctx_width = max(ctx_width, own)
            current = index.entry_of(current.parent) if current.parent is not None else None
        # The enclosing class's CONSTANTs are in scope unqualified (`FLOAT_MANTISSA_BITS`).
        consts = all_consts.get(getattr(c, "name", ""), {}) or {}
        before = len(findings)
        _judge_shift(
            entry.node,
            findings,
            resolved_types,
            entry.source_file or source,
            line,
            consts,
            ctx_width,
        )
        if len(findings) == before:
            _vouch_count_legal(program, entry.node, resolved_types)

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join(f"E{code}" for code, _, _, _ in findings)
        raise ValueError(f"illegal-shift [{codes}]")
    for code, f, line, node in findings:
        # `at=node` — the SHIFT is the offending construct (mandatory span;
        # run_span_census CHECK A ratchets at=-less sites downward). Without it the
        # caret sat at column 0 and the reader had to find the shift in the line
        # themselves.
        ces._ces.report_fatal(code, f, line, getattr(node, "col", 0) or 0, at=node)
