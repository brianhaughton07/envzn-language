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
#             vigilance. Since 2026-08-25 the literal's width is READ, not assumed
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
#       runtime check in 2026-07-13 and fixed with `uint64 one = 1`.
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

# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk below:
# from compiler.analyze.support import _iter_method_stmts_in_order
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
    """The compile-time value of an integer expression, or None when it cannot be PROVEN.

    Resolves three forms:
      * an integer literal;
      * a negative literal (which arrives as UnaryExpr('-', IntLit), never as a negative
        IntLit);
      * a named class CONSTANT whose value is a literal.

    The CONSTANT arm is load-bearing, not a nicety. Without it the kernel's
    `m2 = (1 LSHIFT FLOAT_MANTISSA_BITS) BOR mantissa` was a FALSE POSITIVE: the count IS
    a compile-time constant (23, comfortably under 32) and the shift is provably safe —
    it just is not spelled as a literal. A prover that cannot see through a named constant
    would force developers to inline magic numbers to satisfy it, which is the opposite of
    the point."""
    if expr is None:
        return None
    t = type(expr).__name__
    if t == "UnaryExpr" and getattr(expr, "op", None) == "-":
        # A UnaryExpr holds its operand in `expr`; this read `operand`, which no
        # node has, so `-1` and `-CONST` were never constants and a negative shift
        # count escaped E2130 (Phase 7 of 11, step 16).
        # inner = _const_int(getattr(expr, "operand", None), consts)   # DEAD-CANDIDATE 2026-10-10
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
    """A BARE integer literal — the operand whose type is silently int32.

    Deliberately NOT `_const_int(...) is not None`: a named CONSTANT is a compile-time
    value too, but it carries a DECLARED TYPE (`CONSTANT uint64 MASK = 1`), so it is not
    the silently-int32 trap this rule exists to catch. Only a bare literal is."""
    if expr is None:
        return False
    t = type(expr).__name__
    if t == "UnaryExpr" and getattr(expr, "op", None) == "-":
        # `expr`, not `operand` (Phase 7 of 11, step 16) — see `_const_int`.
        # inner = getattr(expr, "operand", None)   # DEAD-CANDIDATE 2026-10-10
        inner = getattr(expr, "expr", None)
        return inner is not None and type(inner).__name__ in ("IntLit", "BinaryLit")
    return t in ("IntLit", "BinaryLit")


# A bare integer literal types as int32 (expr_typing._compute_type, unconditionally).
# WAS the hardcoded width of a bare literal, and the premise of the whole E2131
# rule: "a bare literal types as int32, unconditionally". That stopped being true
# on 2026-08-25 — a DECIMAL literal defaults to int64 and a HEX/BINARY literal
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
    """The bit width of the integer primitive `name`, or None when it is not one.
    `byte`/`binary` carry bit_width=None but lower to uint8_t → 8."""
    if not name or name == "?":
        return None
    p = primitives.get(primitives.canonical(name) or "")
    if p is None:
        return None
    if p.bit_width:
        return p.bit_width
    return 8 if p.kind in ("binary",) else None


def _type_width(t) -> int | None:
    """The declared bit width of a TypeRef, or None when it is not an integer primitive."""
    if getattr(t, "is_array", False):
        return None
    return _width_of_name(getattr(t, "name", None))


def _resolved_width(resolved) -> int | None:
    """The bit width of a resolved expression type, or None when it is not an
    integer primitive (Phase 8 of 11, step 10)."""
    if is_dynamic_array(resolved):
        return None
    return _width_of_name(head_name(resolved))


def _operand_width(expr, resolved_types) -> int | None:
    """The DECLARED bit width of the shifted operand, or None when unknown."""
    return _resolved_width(resolved_of(resolved_types, expr))


def _judge_shift(expr, out, resolved_types, src, line, consts, ctx_width):
    """E2130 / E2131 on one shift, given the width of the context it feeds."""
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
    """SHIFT_COUNT_LEGAL holds for a shift E2130 and E2131 passed, whose operand width
    is known and whose octet count, if any, is a uint8 (E2137). A count the compiler
    cannot prove in range is legal: the emitter checks it at run time (I.F.ii(c.iv))."""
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
    """Fire E2130 / E2131 on illegal shifts (constitution I.F.ii(c.iv)).

    Two run contexts (analyzer convention): a real compile routes each finding
    through `ces._ces.report_fatal`; the pass-unit harness runs with
    `ces._ces is None` and RAISES a ValueError naming the fired codes."""
    expr_types = getattr(program, "expr_types", None)
    if not expr_types:
        return
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []

    syms = getattr(program, "symbols", None)
    all_consts = getattr(syms, "class_constants", None) or {}

    # Every shift in every executable body — METHOD, INIT, CONVERSIONS operator
    # and CLEANUP — off the shared node index (Phase 7 step 5). The walk this
    # replaces stopped at INIT + METHOD, so a CLEANUP or operator shift was never
    # judged; and it re-entered each nested statement through its parent's
    # clauses (`if_clause`, `when_clauses`, …), visiting the expressions in an
    # arm twice. Each shift is now judged once, with the same context the walk
    # computed: the widest of its enclosing statement's declared target and every
    # expression from that statement down to the shift itself.
    index = index_for(program, index, source)
    # Each expression's resolved type (Phase 8 of 11, step 10).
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
        # `at=node` — the SHIFT is the offending construct (mandatory span, Step 5
        # of adding-a-diagnostic.md; run_span_census CHECK A ratchets at=-less
        # sites downward). Without it the caret sat at column 0 and the reader had
        # to find the shift in the line themselves.
        ces._ces.report_fatal(code, f, line, getattr(node, "col", 0) or 0, at=node)


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walk E2130 / E2131 used before the node
# index (Phase 7 step 6). Replaced by `owned(index, "BinaryExpr")` + `_judge_shift`; remove
# after a clean full-suite run.
# for c in getattr(program, "classes", None) or []:
#     c_src = getattr(c, "source_file", "") or source
#     # The enclosing class's CONSTANTs are in scope unqualified (`FLOAT_MANTISSA_BITS`).
#     consts = all_consts.get(getattr(c, "name", ""), {}) or {}
#     for body in _bodies(c):
#         for stmt in _iter_method_stmts_in_order(body):
#             # Expression nodes carry no line/col — only statements do — so the
#             # enclosing statement's line is the location we can honestly report.
#             line = getattr(stmt, "line", 0) or 0
#             s_src = getattr(stmt, "source_file", "") or c_src
#             # Seed the context width from the statement's DECLARED target, when it has
#             # one: `uint64 w = (0xFF LSHIFT sh)` is the FINDINGS bug, and its 64-bit
#             # context lives on the VarDecl's type, not on any enclosing expression.
#             base = _type_width(getattr(stmt, "type", None)) or 0
#             for f in getattr(stmt, "__dataclass_fields__", {}):
#                 if f in ("body", "then_body", "else_body", "none_body",
#                          "finally_body", "default_body", "stmts", "block",
#                          "nid", "line", "col", "source_file", "type"):
#                     continue          # nested blocks come round via the stmt walk
#                 _walk_expr(getattr(stmt, f, None), findings, expr_types, s_src, line,
#                            consts, base)
#
# def _walk_expr(expr, out, expr_types, src, line, consts, ctx_width=0):
#     """Collect every illegal shift under `expr`.
#
#     `ctx_width` is the WIDEST type this subtree feeds — the enclosing declaration's
#     target width, widened by every ancestor expression's own type on the way down. That
#     running maximum is what makes E2131 precise; see the note on its use below.
#
#     Generic child walk (dataclass fields) so no expression shape is silently skipped."""
#     if expr is None or isinstance(expr, (str, int, float, bool)):
#         return
#     if isinstance(expr, (list, tuple)):
#         for x in expr:
#             _walk_expr(x, out, expr_types, src, line, consts, ctx_width)
#         return
#
#     # This node's own type widens the context for everything beneath it.
#     own = _type_width(type_by_nid(expr_types, expr))
#     if own:
#         ctx_width = max(ctx_width, own)
#
#     if type(expr).__name__ == "BinaryExpr" and getattr(expr, "op", None) in _SHIFT_OPS:
#         left = getattr(expr, "left", None)
#         right = getattr(expr, "right", None)
#         width = _operand_width(left, resolved_types)
#         count = _const_int(right, consts)
#
#         if count is not None and width is not None:
#             # E2130 — decidable, and decided.
#             if count < 0 or count >= width:
#                 out.append((_E_COUNT_RANGE, src, line, expr))
#         elif (count is None and _is_bare_int_literal(left)
#               and width is not None and ctx_width > width):
#             # E2131 — a bare literal (int32) shifted by a count we cannot prove, whose
#             # result feeds a WIDER context. The context test is what separates a bug from
#             # ordinary code, and both halves are load-bearing:
#             #
#             #   FIRES  `value BAND ((1 LSHIFT p) - 1)` with `value: uint64` — the shift is
#             #          int32 and it feeds a 64-BIT context, so the high bits are gone
#             #          before the widening. Live UB in FloatFormat.multipleOfPowerOf2.
#             #   FIRES  `uint64 w = (0xFF LSHIFT sh)` — the s05 FINDINGS CPU hang.
#             #   QUIET  `RETURN (16 LSHIFT lvl)` from a `RETURNS int32`, with lvl clamped to
#             #          [0,24] — int32 shift feeding an int32 context. Correct, deliberate,
#             #          documented code (HashConstants.pow2CountAtLevel). Flagging it would
#             #          be noise, and noise is how a diagnostic earns its way to being
#             #          ignored.
#             #
#             # Note the max-over-ANCESTORS, not the immediate parent: in the FloatFormat
#             # case the shift's direct parent is `(... - 1)`, itself int32. Only the BAND
#             # two levels up reveals the 64-bit context.
#             out.append((_E_BARE_LITERAL, src, line, expr))
#
#     for f in getattr(expr, "__dataclass_fields__", {}):
#         if f in ("nid", "line", "col", "source_file", "was_parenthesized"):
#             continue
#         _walk_expr(getattr(expr, f, None), out, expr_types, src, line, consts, ctx_width)
#
# def _bodies(cls):
#     init = getattr(cls, "init", None)
#     if init is not None:
#         yield getattr(init, "body", None) or []
#     for ei in getattr(cls, "extra_inits", None) or []:
#         yield getattr(ei, "body", None) or []
#     for m in getattr(cls, "methods", None) or []:
#         yield getattr(m, "body", None) or []
