# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/expr.py — recursive-descent parser
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.parse.parser
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Recursive-descent parser. Consumes a Token stream from `compiler.tokens`
#   and produces an AST rooted at a `Program` node (`compiler.common.ast_nodes`).
#   Sole source of truth for Envzn syntax acceptance.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `parse(tokens, headers_mode=, source_file=, single_file_mode=,
#   language_version=)` is the module-level public entry. It constructs a
#   `Parser`, runs `parse_program`, and returns the resulting `Program`.
#
#   The `Parser` class carries one-per-compile state: the token stream and
#   cursor; user-declared GROUP names (`_user_group_names`, used together
#   with `emitter.BAKED_GROUP_NAMES` for in-parse GROUP-typed `CREATE`
#   validation); depth counters used to gate diagnostics (`_loop_depth`,
#   `_method_depth`, `_cleanup_depth`, `_open_scopes`); and a
#   `_file_rule` classification driving §17 file-placement diagnostics.
#
#   Four free-function helpers above the class are reused by call sites that
#   need to lint format-template literals without a Parser instance:
#   `_count_bool_clauses` (W10011 style), `_scan_format_placeholders` +
#   `_lint_format_template` (E8005 / E8011 / E8017), and `_file_rule`.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `parse_X`   — top-level grammar productions (parse_program, parse_class,
#                 parse_method, parse_expr, parse_stmt, …).
#   `_parse_X`  — internal helpers (typerefs, lookaheads, dispatchers).
#   `_consume_X` / `_expect_X` — token-stream navigation primitives.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   Module-level free functions
#     _count_bool_clauses(expr)                — boolean-clause leaf count
#     _scan_format_placeholders(template)      — extract `$N` nums; `$$` literal
#     _lint_format_template(...)               — E8005 / E8011 / E8017
#     _file_rule(source_file, ...)             — §17 placement classification
#     parse(tokens, ...)                       — public entry (defined at file end)
#
#   class Parser
#     ─ Cursor primitives
#       __init__(...)
#       peek() / peek_ahead(offset) / advance() / expect(kind, value)
#
#     ─ Program + top-level declarations
#       parse_program()                        — module-level walker
#       parse_version()                        — `language_version "X.Y"` clause
#       parse_enum() / parse_interface() / parse_group() / parse_struct()
#       parse_class() / parse_primitive_decl()
#       _parse_deprecated_msg()                — `DEPRECATED("...")` tail
#
#     ─ REFERENCE prefix / returns / params
#       _consume_reference_prefix(...)
#       _check_reference_optionality(...)
#       _parse_returns(...)
#
#     ─ Methods, INIT, fields, locals
#       parse_method_sig() / parse_method() / parse_init() / parse_param()
#       parse_field_decl()
#       _is_constant_legal_type(t)
#       parse_local_constant()
#       _parse_constant_literal(field_name)
#       _validate_constant_type_compat(type_ref, lit_value, ...)
#       _check_constant_literal_trailer(field_name)
#
#     ─ FOREIGN / FOREIGN BIND (V1 Part E)
#       parse_foreign_decl() / _parse_foreign_sentinel()
#       parse_foreign_constant_decl() / parse_foreign_type_bind_decl()
#
#     ─ Type references
#       _consume_opt_q() / _expect_type_name() / _parse_qualified_name()
#       _consume_parent_generic_args(base_name)
#       _consume_optional_generic_tail()
#       _parse_member_name()
#       _parse_typeref_inner() / parse_typeref()
#       _parse_more_fixed_dims()
#       _reject_fixed_dims_at_position(tr, position, ...)
#       _typeref_to_const_dim(tr)
#
#     ─ Statements — dispatch
#       parse_stmt() / _parse_stmt_dispatch()
#       parse_return() / parse_call()
#
#     ─ Statements — locals, assignment forms
#       _lookahead_is_typeref_start()
#       _parse_local_typeref_with_reference()
#       parse_vardecl(_reference_consumed)
#       _peek_past_chained_brackets(start)
#       parse_indexed_assign()
#       _scan_existing_multi_assign_lookahead()
#       _parse_discard_leading_multi_assign()
#       _parse_existing_multi_assign(names)
#       parse_assign() / parse_compound_assign() / parse_self_assign()
#
#     ─ Statements — control flow
#       parse_if()
#       _check_decl_placement(decl_kind, t)
#       _enter_loop() / _exit_loop()
#       _render_tokens_verbatim(toks)
#       _capture_balanced(open_kind, close_kind)
#       _consume_open_paren()
#       _validate_compound_paren_rule(cond)
#       _parse_control_flow_cond(marker_keyword)
#       parse_while() / parse_synchronized()
#       parse_for() / _parse_cstyle_for(for_tok, had_paren)
#       parse_assert()
#       parse_loop_stmt() / parse_foreach()
#       parse_super_stmt()
#       parse_until_loop() / parse_do_while() / parse_repeat()
#       parse_match() / _parse_when_pattern(subject) / _parse_implicit_dot(subject)
#       parse_throw()
#       parse_when_implements() / _parse_when_do_else_tail(when_tok, cond)
#       parse_try()
#       _sync_to_class_member_or_end()
#       parse_block(scope_kind)
#
#     ─ Expression — precedence chain (high → low)
#       parse_expr()                            — parse_or, then E1164 on a `??` (not Envzn)
#       parse_or() / parse_and()                — `||`, `&&`
#       _check_bitwise_comparison_mix(op)
#       parse_bor() / parse_bxor() / parse_band() — bitwise `|`, `^`, `&`
#       parse_not()                             — `!`
#       parse_comparison()                      — `==`, `!=`, `<`, `<=`, `>`, `>=`
#       parse_shift()                           — `<<`, `>>`
#       parse_additive()                        — `+`, `-`, `++`, `--`
#       parse_multiplicative()                  — `*`, `/`, `%`
#       parse_hash()                            — `#` (size-of)
#       parse_unary()                           — unary `-`, `!`
#       parse_primary()                         — literals, names, parens, CREATE
#       _parse_postfix(expr)                    — `.field`, `->method()`, `[i]`, `()`
#       parse_lambda()
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.parser — recursive-descent parser.
Public entries: `parse(tokens, headers_mode=, source_file=)` and
the underlying `Parser` class. Parser tracks user-declared GROUPs in
`self._user_group_names` for in-parse type-validity checks; combined with
`emitter.BAKED_GROUP_NAMES` for the full set.
"""

from __future__ import annotations

from compiler.common import ces
from compiler.parse.tokens import TK
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING
from .support import _count_bool_clauses, _lint_format_template

# The three cell accessors of a native array's store, by spelling (ArrayCellExpr).
_ARRAY_CELL_OPS = {"_ev_getArrAt": "get", "_ev_setArrAt": "set", "_ev_takeArrAt": "take"}

if TYPE_CHECKING:
    from ._surface import ParserSurface

    _MixinBase = ParserSurface
else:
    _MixinBase = object


class ExprMixin(_MixinBase):
    # ── Expressions (precedence climbing) ────────────────────────────────────

    def parse_expr(self) -> Expr:
        """Does:    parses a full expression, the entry to the precedence chain, and refuses a `??`
                 after it.
        When:    every statement and declaration site that needs a value (assignments, RETURN,
                 conditions, call and CREATE arguments, subscripts, CONSTANT initialisers), and
                 parse_primary for a parenthesised group.
        Expects: nothing; the cursor is at the expression's first token.
        Returns: the expression tree parse_or builds.
        Mutates: self: consumes the expression; `_nest_depth` is raised by _enter_nest on entry and
                 lowered again on exit, also on an error.
        Fails:   never quietly.
        Errors:  E1118 through _enter_nest when nesting passes the limit (Bug #129). E1164 for `??`,
                 which is not an Envzn operator (Brian, 2026-10-26: absence is tested with IS VALID
                 / IS NOT VALID, I.D.iv(d)); it is reported with stop_compilation set, so it is
                 fatal and the build fails, and is a SyntaxError with no CES engine. The tiers'
                 diagnostics propagate.
        """
        self._enter_nest("expression", self.peek())
        try:
            left = self.parse_or()
            t = self.peek()
            if t.kind == TK.QCOALESCE:
                # `??` is not an Envzn operator (Brian, 2026-10-26): absence is tested
                # with IS VALID / IS NOT VALID (I.D.iv(d)). The lexer still knows the
                # pair so the developer gets this located E1164, not a stray `?`.
                if ces._ces:
                    ces._ces.report_error(
                        1164,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        situation="coalesce",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: `??` is not an Envzn operator — "
                    "test with IS VALID / IS NOT VALID."
                )
            return left
        finally:
            self._nest_depth -= 1

    def parse_or(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: boolean `OR` (normalised
                 to `||`) and `XOR` (kept as `XOR`; the emitter lowers it to `(a != b)`),
                 left-associative over parse_and. Each node is spanned from its left operand.
        When:    parse_expr.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  W10011 when the finished condition has four or more `&&` / `||` clauses
                 (_count_bool_clauses). The lower tiers' diagnostics propagate.
        """
        left = self.parse_and()
        # Boolean OR and XOR share the logical_expr tier (grammar Article V:
        # bool_op = "AND" | "OR" | "XOR"). OR normalizes to `||`; XOR keeps the
        # `XOR` op (emitter lowers boolean xor to `(a != b)`).
        while self.peek().kind == TK.KEYWORD and self.peek().value in ("OR", "XOR"):
            op = "||" if self.peek().value == "OR" else "XOR"
            self.advance()
            left = self.spanned(BinaryExpr(op, left, self.parse_and()), left)
        # 10011: complex boolean condition. Walks the final OR/AND tree and
        # counts non-OR/non-AND leaves; fires at every boolean subexpression
        # with 4+ clauses (matches catalog example `a AND b AND c AND d`).
        if ces._ces and _count_bool_clauses(left) >= 4:
            ces._ces.report_warning(
                10011,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        return left

    def parse_and(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: boolean `AND`, normalised
                 to `&&`, left-associative over parse_bor. Each node is spanned from its left
                 operand.
        When:    parse_or.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  none of its own; the lower tiers' diagnostics propagate.
        """
        left = self.parse_bor()
        while self.peek().kind == TK.KEYWORD and self.peek().value == "AND":
            self.advance()
            left = self.spanned(BinaryExpr("&&", left, self.parse_bor()), left)
        return left

    # Comparison ops at the equality / relational tier — used by the
    # bitwise-vs-comparison mix check below.
    _COMPARISON_BINARY_OPS = frozenset({"==", "!=", "<", "<=", ">", ">=", "BEQUALS", "BNEQUALS"})

    def _check_bitwise_comparison_mix(self, op: str, left, right, anchor_tok) -> None:
        """Does:    rejects a bitwise operator whose operand is an unparenthesised comparison
                 (E1116): Envzn does not inherit C's trap where `==` binds tighter than BAND / BOR /
                 BXOR, so `value BAND mask == 0` must be grouped explicitly.
        When:    parse_bor, parse_bxor and parse_band, after each right operand.
        Expects: op: the bitwise operator's name. left, right: its operands. anchor_tok: the
                 operator's token, the location when the operand has none.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when neither operand is a comparison-tier BinaryExpr (the
                 `_COMPARISON_BINARY_OPS` set) left without `was_parenthesized`.
        Errors:  E1116, fatal, so the build fails; reported without `at=`, so it carries a point
                 location rather than a span. A SyntaxError with no CES engine.

        Atomic comparison targets cannot occur: parse_comparison always returns a BinaryExpr for an
        actual `==` and the rest, so the check looks only at the two operands.
        """
        for side, operand in (("left", left), ("right", right)):
            if (
                isinstance(operand, BinaryExpr)
                and operand.op in self._COMPARISON_BINARY_OPS
                and not getattr(operand, "was_parenthesized", False)
            ):
                line = getattr(operand, "line", None) or anchor_tok.line
                col = getattr(operand, "col", None) or getattr(anchor_tok, "col", 0)
                if ces._ces:
                    ces._ces.report_fatal(1116, self.source_file, line, col)  # type: ignore[arg-type]
                raise SyntaxError(
                    f"Line {line}: bitwise op `{op}` mixed with comparison "
                    f"`{operand.op}` on its {side} operand without paren "
                    f"grouping. Write `({op}-expr) {operand.op} ...` or "
                    f"`... {op} ({operand.op}-expr)` explicitly. See "
                    f"ENVZN_CONSTITUTION.md §Control Flow."
                )

    # Bug #17: bitwise binary tier — BOR (loosest) → BXOR → BAND (tightest),
    # below logical AND/OR and above logical NOT.
    def parse_bor(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: bitwise `BOR`, the loosest
                 bitwise tier (Bug #17: BOR, then BXOR, then BAND, below logical AND / OR and above
                 NOT), left-associative over parse_bxor. Each node is spanned from its left operand.
        When:    parse_and.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  E1116 through _check_bitwise_comparison_mix; the lower tiers' diagnostics
                 propagate.
        """
        left = self.parse_bxor()
        while self.peek().kind == TK.KEYWORD and self.peek().value == "BOR":
            tok = self.advance()
            right = self.parse_bxor()
            self._check_bitwise_comparison_mix("BOR", left, right, tok)
            left = self.spanned(BinaryExpr("BOR", left, right), left)
        return left

    def parse_bxor(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: bitwise `BXOR`,
                 left-associative over parse_band. Each node is spanned from its left operand.
        When:    parse_bor.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  E1116 through _check_bitwise_comparison_mix; the lower tiers' diagnostics
                 propagate.
        """
        left = self.parse_band()
        while self.peek().kind == TK.KEYWORD and self.peek().value == "BXOR":
            tok = self.advance()
            right = self.parse_band()
            self._check_bitwise_comparison_mix("BXOR", left, right, tok)
            left = self.spanned(BinaryExpr("BXOR", left, right), left)
        return left

    def parse_band(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: bitwise `BAND`, the
                 tightest bitwise tier, left-associative over parse_not. Each node is spanned from
                 its left operand.
        When:    parse_bxor.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  E1116 through _check_bitwise_comparison_mix; the lower tiers' diagnostics
                 propagate.
        """
        left = self.parse_not()
        while self.peek().kind == TK.KEYWORD and self.peek().value == "BAND":
            tok = self.advance()
            right = self.parse_not()
            self._check_bitwise_comparison_mix("BAND", left, right, tok)
            left = self.spanned(BinaryExpr("BAND", left, right), left)
        return left

    def parse_not(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: the prefix `NOT` (built as
                 UnaryExpr `!`) and `BNOT`, which share one precedence (Bug #17) and nest to the
                 right.
        When:    parse_band, and itself for a repeated prefix.
        Expects: nothing; the cursor is at the prefix or the operand's first token.
        Returns: the UnaryExpr spanned from its prefix, or parse_comparison's result when no prefix
                 is at the cursor.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  W10018 for `NOT NOT x`, with a fix-it deleting through to the operand (#15 Phase 5;
                 None when the operand has no span). The lower tiers' diagnostics propagate.
        """
        # Bug #17: BNOT shares precedence with NOT (unary prefix).
        if self.peek().kind == TK.KEYWORD and self.peek().value == "BNOT":
            self.advance()
            _u = self.peek()
            return self.spanned(UnaryExpr("BNOT", self.parse_not()), _u)
        if self.peek().kind == TK.KEYWORD and self.peek().value == "NOT":
            not_tok = self.advance()
            inner = self.parse_not()
            # 10018: double negation (NOT NOT) collapses to the operand.
            if ces._ces and isinstance(inner, UnaryExpr) and inner.op == "!":
                # #15 Phase 5 — `NOT NOT x` collapses to `x`, so the fix deletes
                # the gap between the outer NOT and the surviving operand. The
                # operand is `inner.expr`, spanned in Phase 2; without that span
                # there is no way to know where the two keywords stop and the
                # expression starts, so the fix degrades to None.
                from compiler.common.fixits import delete_through

                ces._ces.report_warning(
                    10018,
                    self.source_file,
                    not_tok.line,
                    getattr(not_tok, "col", 0),
                    at=not_tok,
                    fix=delete_through(
                        not_tok, getattr(inner, "expr", None), "remove the double negation"
                    ),
                )
            return self.spanned(UnaryExpr("!", inner), not_tok)
        return self.parse_comparison()

    def parse_comparison(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: `==`, `!=`, `<`, `>`,
                 `<=`, `>=`, `≈`, `≉`, `BEQUALS` / `BNEQUALS` (Bug #15) and the `IS` forms: `IS
                 [NOT] VALID` (Bug #31) and the STATUS narrowings `IS SUCCESS` / `FAILURE` /
                 `PARTIAL_SUCCESS`, with `OK` and `PARTIAL` as aliases. Left-associative over
                 parse_shift. Each node is spanned from its left operand.
        When:    parse_not.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the chain of BinaryExpr, IsValidExpr and IsStatusExpr nodes;
                 `OK` and `PARTIAL` are stored as their canonical SUCCESS / PARTIAL_SUCCESS.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  E1164 for `IS NONE` / `IS NOT NONE` (NONE is retired, Brian, 2026-10-12) and E1176
                 for `IS NOT <status>`, each reported with stop_compilation set, so fatal; E1007 for
                 any other word after IS, fatal. Each is a SyntaxError with no CES engine, and each
                 fails the build.
        """
        left = self.parse_shift()
        cmp_ops = {
            TK.EQ: "==",
            TK.NEQ: "!=",
            TK.LT: "<",
            TK.GT: ">",
            TK.LTE: "<=",
            TK.GTE: ">=",
            TK.APPROX: "≈",
            TK.NAPPROX: "≉",  # number approximate-equality
        }
        # Bug #15: BEQUALS / BNEQUALS share the equality precedence tier.
        bit_eq_ops = {"BEQUALS": "BEQUALS", "BNEQUALS": "BNEQUALS"}
        while (
            self.peek().kind in cmp_ops
            or (self.peek().kind == TK.KEYWORD and self.peek().value == "IS")
            or (self.peek().kind == TK.KEYWORD and self.peek().value in bit_eq_ops)
        ):
            if self.peek().kind == TK.KEYWORD and self.peek().value == "IS":
                self.advance()
                # Optional `NOT` for Bug #31's `IS NOT VALID` / `IS NOT NONE`.
                negated = False
                if self.peek().kind == TK.KEYWORD and self.peek().value == "NOT":
                    self.advance()
                    negated = True
                kind_tok = self.peek()
                # Optional-presence forms (Bug #31).
                if kind_tok.kind == TK.KEYWORD and kind_tok.value == "VALID":
                    self.advance()
                    left = self.spanned(IsValidExpr(left, negated), left)
                elif kind_tok.kind == TK.KEYWORD and kind_tok.value == "NONE":
                    # `NONE` is retired; absence has one spelling, EMPTY (Brian,
                    # 2026-10-12). `IS NONE` reads as `IS NOT VALID`, so say that.
                    if ces._ces:
                        ces._ces.report_error(
                            1164,
                            self.source_file,
                            kind_tok.line,
                            getattr(kind_tok, "col", 0),
                            situation="is_none",
                            at=kind_tok,
                        )
                    raise SyntaxError(
                        f"Line {kind_tok.line}: `IS NONE` is retired — write "
                        f"`IS NOT VALID` (and `IS NOT NONE` as `IS VALID`)."
                    )
                    # DEAD-CANDIDATE 2026-10-12 the legacy `IS NONE` ≡ `IS NOT VALID`
                    # lowering, replaced by the E1164 report above.
                    # self.advance()
                    # left = self.spanned(IsValidExpr(left, not negated), left)
                # STATUS-narrowing forms — the `IS OK` / `IS PARTIAL`
                # spellings alias the verbose `IS SUCCESS` /
                # `IS PARTIAL_SUCCESS`. `IS NOT <status>` is rejected
                # for V1 (no negated STATUS narrowing today).
                elif kind_tok.kind == TK.KEYWORD and kind_tok.value in (
                    "SUCCESS",
                    "FAILURE",
                    "PARTIAL_SUCCESS",
                    "OK",
                    "PARTIAL",
                ):
                    if negated:
                        if ces._ces:
                            ces._ces.report_error(
                                1176,
                                self.source_file,
                                kind_tok.line,
                                getattr(kind_tok, "col", 0),
                                detail=f"IS NOT {kind_tok.value}",
                                at=kind_tok,
                            )
                        raise SyntaxError(
                            f"Line {kind_tok.line}: `IS NOT {kind_tok.value}` "
                            f"is not supported — STATUS narrowing only accepts "
                            f"`IS SUCCESS` / `IS OK` / `IS FAILURE` / "
                            f"`IS PARTIAL` / `IS PARTIAL_SUCCESS`. To check "
                            f"the negation, use the equality operator on the "
                            f"STATUS kind."
                        )
                    self.advance()
                    canonical = {"OK": "SUCCESS", "PARTIAL": "PARTIAL_SUCCESS"}.get(
                        kind_tok.value, kind_tok.value
                    )
                    left = self.spanned(IsStatusExpr(left, canonical), left)
                else:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1007,
                            self.source_file,
                            kind_tok.line,
                            getattr(kind_tok, "col", 0),
                            at=kind_tok,
                        )
                    raise SyntaxError(
                        f"Line {kind_tok.line}: expected one of "
                        f"VALID / NONE / SUCCESS / OK / FAILURE / "
                        f"PARTIAL / PARTIAL_SUCCESS after IS"
                    )
            elif self.peek().kind == TK.KEYWORD and self.peek().value in bit_eq_ops:
                op = bit_eq_ops[self.advance().value]
                left = self.spanned(BinaryExpr(op, left, self.parse_shift()), left)
            else:
                op = cmp_ops[self.advance().kind]
                left = self.spanned(BinaryExpr(op, left, self.parse_shift()), left)
        return left

    # Bug #17: shift / rotate tier — between comparison and additive.
    def parse_shift(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: `LSHIFT`, `RSHIFT`,
                 `ASHIFT`, `LROTATE` and `RROTATE` (Bug #17), between comparison and additive,
                 left-associative over parse_additive. Each node is spanned from its left operand.
        When:    parse_comparison.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain keyed by the keyword.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  none of its own; the lower tiers' diagnostics propagate.
        """
        left = self.parse_additive()
        shift_kws = {"LSHIFT", "RSHIFT", "ASHIFT", "LROTATE", "RROTATE"}
        while self.peek().kind == TK.KEYWORD and self.peek().value in shift_kws:
            op = self.advance().value
            left = self.spanned(BinaryExpr(op, left, self.parse_additive()), left)
        return left

    def parse_additive(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: `+`, `-`, the set
                 operators `|+|` and `|-|` (Bug #28) and the wrapping `&+` and `&-`,
                 left-associative over parse_multiplicative; a `+` / `-` between a real operand and
                 a pure-imaginary term fuses them into one ComplexLit, in either order (V1 Part D;
                 commutative since 2026-06-23).
        When:    parse_shift.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested chain of BinaryExpr and fused ComplexLit
                 nodes, each spanned from its left operand. For `4im - 3` the real part is the
                 negated right operand.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  W10037 when a `+` chain has three or more string-literal operands (prefer
                 `->format()`). The lower tiers' diagnostics propagate.
        """
        # Bug #28 set algebra: `|+|` (union) and `|-|` (difference) sit at
        # additive precedence alongside the arithmetic `+` / `-`.
        _additive = (TK.PLUS, TK.MINUS, TK.SET_UNION, TK.SET_DIFF, TK.WRAPADD, TK.WRAPSUB)
        _additive_op = {
            TK.PLUS: "+",
            TK.MINUS: "-",
            TK.SET_UNION: "|+|",
            TK.SET_DIFF: "|-|",
            TK.WRAPADD: "&+",
            TK.WRAPSUB: "&-",
        }
        left = self.parse_multiplicative()
        while self.peek().kind in _additive:
            tok = self.advance()
            op = _additive_op[tok.kind]
            right = self.parse_multiplicative()
            # Complex literal `real +|- coeff im` (V1 Part D): a numeric-literal
            # real part followed by `+`/`-` and a pure-imaginary term fuses into
            # one ComplexLit. The REAL-FIRST rule is enforced here — a leading
            # imaginary term (`4im + 3`) is a compile error, keeping the literal a
            # single left-to-right parse (write-equals-print canonical form).
            if op in ("+", "-"):
                # `real ± coeff im` fuses into one complex value. COMMUTATIVE
                # (decision 2026-06-23): `3 + 4im` and `4im + 3` both → (3, ±4),
                # because `im` is the complex constant (0,1) and the operands
                # commute like any arithmetic. The real part may be ANY non-
                # imaginary expression (a literal, a `number` var, a paren expr),
                # so the kernel writes `rp + ip im`.
                # Inline the isinstance checks (not boolean temporaries) so mypy
                # narrows `left`/`right` to ComplexLit before the `.imag` reads.
                _l_imag = isinstance(left, ComplexLit) and left.real is None
                _r_imag = isinstance(right, ComplexLit) and right.real is None
                if isinstance(right, ComplexLit) and right.real is None and not _l_imag:
                    # real-first: left is the real part, right the coefficient.
                    # #15 Phase 2 gap, closed in Phase 5: the composite spans
                    # from its LEFT child to the last consumed token, exactly
                    # like the BinaryExpr below — it was the only arm of this
                    # loop not routed through spanned(), so every two-part
                    # complex literal reached the analyzer with span 0:0. E2120
                    # then had no extent to parenthesise.
                    _start = left
                    left = self.spanned(
                        ComplexLit(real=left, imag=right.imag, imag_negated=(op == "-")), _start
                    )
                    continue
                if isinstance(left, ComplexLit) and left.real is None and not _r_imag:
                    # imaginary-first: `4im + 3` → (3, 4); `4im - 3` → (-3, 4).
                    # `-` negates the (real) right operand; the coefficient keeps
                    # the sign it already carried on the left.
                    real = self.spanned(UnaryExpr("-", right), right) if op == "-" else right
                    _start = left
                    left = self.spanned(
                        ComplexLit(real=real, imag=left.imag, imag_negated=left.imag_negated),
                        _start,
                    )
                    continue
            left = self.spanned(BinaryExpr(op, left, right), left)
        # 10037: 3+ string-literal operands in a `+` chain — prefer ->format().
        if ces._ces and isinstance(left, BinaryExpr) and left.op == "+":
            _count = 0
            _cur = left
            while isinstance(_cur, BinaryExpr) and _cur.op == "+":
                if isinstance(_cur.right, StringLit):
                    _count += 1
                _cur = _cur.left  # type: ignore[assignment]
            if isinstance(_cur, StringLit):
                _count += 1
            if _count >= 3:
                ces._ces.report_warning(
                    10037,
                    self.source_file,
                    self.tokens[self.pos - 1].line,
                    0,
                    at=self.tokens[self.pos - 1],
                )
        return left

    def parse_multiplicative(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: `*`, `/`, `~/`, `%`, the
                 set intersection `|&|` (Bug #28, tighter than union and difference) and the
                 wrapping `&*`, left-associative over parse_hash. Each node is spanned from its left
                 operand.
        When:    parse_additive.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  none of its own; the lower tiers' diagnostics propagate.
        """
        left = self.parse_hash()
        # Bug #28 set algebra: `|&|` (intersection) sits at multiplicative
        # precedence — like `*` over `+`, intersection binds tighter than
        # union/difference.
        mul_ops = {
            TK.STAR: "*",
            TK.SLASH: "/",
            TK.FLOORDIV: "~/",
            TK.PERCENT: "%",
            TK.SET_INTER: "|&|",
            TK.WRAPMUL: "&*",
        }
        while self.peek().kind in mul_ops:
            op = mul_ops[self.advance().kind]
            left = self.spanned(BinaryExpr(op, left, self.parse_hash()), left)
        return left

    def parse_hash(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: the binary `#`,
                 left-associative over parse_convert. Each node is spanned from its left operand.
        When:    parse_multiplicative.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested BinaryExpr chain with op `#`.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  none of its own; the lower tiers' diagnostics propagate.
        """
        left = self.parse_convert()
        while self.peek().kind == TK.HASH:
            self.advance()
            left = self.spanned(BinaryExpr("#", left, self.parse_convert()), left)
        return left

    def parse_convert(self) -> Expr:
        """Does:    parses one precedence tier of the expression grammar: the use-site conversions
                 `value AS Type` (lossy) and `value INTO Type` (lossless), V1 Part F piece 4. They
                 bind tighter than arithmetic (`x AS int32 + 1` is `(x AS int32) + 1`) and looser
                 than member access, call and index; the right operand is a type, not an expression.
        When:    parse_hash.
        Expects: nothing; the cursor is at the operand's first token.
        Returns: the operand alone, or the left-nested ConvertExpr chain, each spanned from its
                 operand.
        Mutates: self: consumes the tier's tokens.
        Fails:   never quietly.
        Errors:  none of its own; parse_unary's and parse_typeref's diagnostics propagate.
        """
        # V1 Part F piece 4 — use-site conversion operators `value AS Type`
        # (lossy) / `value INTO Type` (lossless). Binds tighter than
        # arithmetic (`x AS int32 + 1` == `(x AS int32) + 1`) but looser than
        # member access / call / index (`obj->f AS int32` == `(obj->f) AS
        # int32`, since those live in the postfix/primary tiers below). The
        # right operand is a TYPE, not an expression.
        left = self.parse_unary()
        while self.peek().kind == TK.KEYWORD and self.peek().value in ("AS", "INTO"):
            kw_tok = self.advance()
            target = self.parse_typeref()
            left = self.spanned(ConvertExpr(kw_tok.value, left, target), left)
        return left

    def parse_unary(self) -> Expr:
        """Does:    parses the prefix operators: unary `-` over a full power expression (so `-2 ^ 2`
                 is `-(2 ^ 2)`), unary `#` over a unary operand (the hash word, I.F.ii(a)), and
                 prefix `++` / `--` over a primary (Bug #11).
        When:    parse_convert; parse_power for an exponent; itself after a unary `#`;
                 _parse_duplicate_expr for its operand.
        Expects: nothing; the cursor is at the prefix or the operand's first token.
        Returns: a UnaryExpr (`-`, `#`, `++pre`, `--pre`) spanned from its prefix, or parse_power's
                 result when no prefix is at the cursor.
        Mutates: self: consumes the tokens.
        Fails:   never quietly.
        Errors:  none of its own; the operand parsers' diagnostics propagate.
        """
        _op = self.peek()  # #15 Phase 2 — the prefix operator
        if self.peek().kind == TK.MINUS:
            self.advance()
            # Unary minus's operand is a full power expression, so
            # `-2 ^ 2` parses as `-(2 ^ 2)` (math/Python convention).
            return self.spanned(UnaryExpr("-", self.parse_power()), _op)
        # Bug #11: prefix ++ / -- (binds tighter than `*`/`/`/`%`; same precedence
        # tier as unary `-`, looser than postfix ++/-- which lives in _parse_postfix).
        # Unary `#` (I.F.ii(a)): the operand's hash word, its value mod 2^64 as a
        # uint64. Like unary `-` it takes a full unary operand, so `#-x` and
        # `#a ^ 2` read as `#(-x)` and `#(a ^ 2)`. The binary `#` is parsed in
        # parse_hash, whose operands come through here: `#a # #b`.
        if self.peek().kind == TK.HASH:
            self.advance()
            return self.spanned(UnaryExpr("#", self.parse_unary()), _op)
        if self.peek().kind == TK.PLUSPLUS:
            self.advance()
            return self.spanned(UnaryExpr("++pre", self.parse_primary()), _op)
        if self.peek().kind == TK.MINUSMINUS:
            self.advance()
            return self.spanned(UnaryExpr("--pre", self.parse_primary()), _op)
        return self.parse_power()

    def parse_power(self) -> Expr:
        """Does:    parses a primary with its suffixes: the `im` juxtaposition that makes it a
                 pure-imaginary ComplexLit, a same-line factorial `!` chain, and a right-associative
                 `^` whose exponent comes through parse_unary (`2^3^2` is `2^(3^2)`, `2^-3`
                 allowed).
        When:    parse_unary, for the operand of a unary `-` and when no prefix is at the cursor.
        Expects: nothing; the cursor is at the primary's first token.
        Returns: the primary, wrapped as ComplexLit, UnaryExpr `!post` and BinaryExpr `^` as the
                 suffixes require, each spanned from the base.
        Mutates: self: consumes the tokens.
        Fails:   never quietly; a `!` on the next line is left alone.
        Errors:  none of its own; parse_primary's and parse_unary's diagnostics propagate.
        """
        # Power `^` — right-associative, binds tighter than `*` `/` `%` `#`
        # but looser than unary minus on the LEFT (parse_unary calls here, so
        # `-2^2 == -(2^2)`). The base is a postfix-inclusive primary (so a
        # factorial `3!` binds before `^`: `3!^2 == (3!)^2`); the exponent
        # parses through parse_unary, which yields right-associativity
        # (`2^3^2 == 2^(3^2)`) and admits a signed exponent (`2^-3`).
        base = self.parse_primary()
        # `<primary> im` — juxtaposition with the imaginary-unit constant `im`
        # makes the primary an imaginary coefficient → a pure-imaginary complex
        # value (real 0): `4im`, `ip im`, `(x)im`. Numeric literals already fused
        # in parse_primary (_maybe_imaginary); this generalises it to ANY primary
        # (a `number` var, a parenthesised expr) so the kernel's own operator
        # methods can write `rp + ip im`. The parens rule (a complex sub-operand
        # of a tighter op must be parenthesised) keeps `4im^2`-style ambiguity out.
        if (
            self.peek().kind == TK.KEYWORD
            and self.peek().value == "im"
            and not isinstance(base, ComplexLit)
        ):
            self.advance()
            # #15 Phase 6 — span from the BASE through the consumed `im`, the
            # same shape as a BinaryExpr. Found by test_span_population, which
            # parses instead of inspecting declared fields.
            base = self.spanned(ComplexLit(real=None, imag=base), base)
        # Postfix factorial `!` binds tighter than `^` and applies to ANY
        # primary (literals included — parse_primary returns literals without
        # routing through _parse_postfix, so factorial is handled here). Chains
        # left-to-right: `5!!` == `(5!)!`. Same-line guard avoids gobbling a
        # leading `!`-less next line.
        while self.peek().kind == TK.BANG and self.peek().line == self.tokens[self.pos - 1].line:
            self.advance()
            base = self.spanned(UnaryExpr("!post", base), base)
        if self.peek().kind == TK.CARET:
            self.advance()
            exp = self.parse_unary()
            return self.spanned(BinaryExpr("^", base, exp), base)
        return base

    def _parse_status_lit(self, t) -> "Expr | None":
        """Does:    parses a STATUS literal: `SUCCESS`, or `FAILURE` / `PARTIAL_SUCCESS` with an
                 optional `(msg[, code])`, the code being the int32 error code. Extracted from
                 parse_primary (T1-E.4).
        When:    parse_primary.
        Expects: t: the token at the cursor.
        Returns: the StatusLit spanned from `t` (message and code None when absent); None when `t`
                 is not a status keyword.
        Mutates: self: consumes the literal.
        Fails:   returns None, consuming nothing, when `t` is not SUCCESS, FAILURE or
                 PARTIAL_SUCCESS.
        Errors:  SyntaxError from expect for an unclosed argument list; parse_expr's diagnostics
                 propagate.
        """
        if t.kind == TK.KEYWORD and t.value == "SUCCESS":
            self.advance()
            return self.spanned(StatusLit("SUCCESS", None), t)
        if t.kind == TK.KEYWORD and t.value in ("FAILURE", "PARTIAL_SUCCESS"):
            kind = t.value
            self.advance()
            if self.peek().kind == TK.LPAREN:
                self.advance()
                msg = self.parse_expr()
                # Optional second argument — the int32 error code.
                code = None
                if self.peek().kind == TK.COMMA:
                    self.advance()
                    code = self.parse_expr()
                self.expect(TK.RPAREN)
                return self.spanned(StatusLit(kind, msg, code), t)
            return self.spanned(StatusLit(kind, None), t)
        return None

    def _parse_foreign_primary(self, t) -> "Expr | None":
        """Does:    parses a FOREIGN expression: an inline `FOREIGN { cpp }` block (Bug #22), a
                 `FOREIGN::name(args)` or generic `FOREIGN::name[T](args)` call (§16), or a
                 `FOREIGN::NAME` bound-constant reference (V1 Part E). Extracted from parse_primary
                 (T1-E.4).
        When:    parse_primary.
        Expects: t: the token at the cursor.
        Returns: a ForeignBlockExpr; a MethodCallExpr on the synthetic receiver VarRef("FOREIGN")
                 (used_arrow=True, Bug #19); or a FieldAccess on it for a constant; the last two
                 pass through _parse_postfix. None when `t` is not FOREIGN.
        Mutates: self: consumes the expression.
        Fails:   returns None, consuming nothing, when `t` is not FOREIGN.
        Errors:  SyntaxError from expect on a malformed form; the argument and type parsers'
                 diagnostics propagate.

        The synthetic `FOREIGN` receiver is deliberately never spanned (#15 Phase 2): it is not a
        name the developer wrote, and stamping it made the analyzer try to resolve it and fire E2051
        across the kernel. The ForeignBlockExpr carries only a line.
        """
        if t.kind == TK.KEYWORD and t.value == "FOREIGN":
            # Bug #22: inline FOREIGN { ... } expression block — embeds a
            # raw C++ expression. The lexer captures the body as a single
            # TK.RAW_TEXT token (see tokens.py FOREIGN-block raw mode).
            if self.peek_ahead(1).kind == TK.LBRACE:
                fb_tok = self.advance()  # consume FOREIGN
                self.expect(TK.LBRACE)
                cpp_text = self.expect(TK.RAW_TEXT).value
                self.expect(TK.RBRACE)
                return ForeignBlockExpr(cpp_text.strip(), line=fb_tok.line)
            # §17 FOREIGN call site: `FOREIGN::name(args)`. We build this as
            # `MethodCallExpr(VarRef("FOREIGN"), name, args)`; the emitter
            # recognises the `FOREIGN` sentinel and produces the qualified
            # free-function call in C++.
            self.advance()
            self.expect(TK.DOUBLE_COLON)
            name = self.expect(TK.IDENT).value
            # V1 Part E: `FOREIGN::NAME` with no `(` is a FOREIGN BIND
            # CONSTANT reference, built as FieldAccess(VarRef("FOREIGN"),
            # NAME); the emitter lowers it to the bound constant.
            if self.peek().kind != TK.LPAREN and not (
                self.peek().kind == TK.LBRACKET and self._foreign_generic_call_ahead()
            ):
                # #15 Phase 2 — synthetic receiver unstamped (see the FOREIGN::
                # call note below); the FieldAccess itself is real source.
                return self._parse_postfix(self.spanned(FieldAccess(VarRef("FOREIGN"), name), t))
            # `FOREIGN::name[T](args)` — a call of a generic FOREIGN BIND (§16).
            ftype_args: list[TypeRef] = []
            if self.peek().kind == TK.LBRACKET:
                self.advance()
                ftype_args.append(self.parse_typeref())
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    ftype_args.append(self.parse_typeref())
                self.expect(TK.RBRACKET)
            self.expect(TK.LPAREN)
            fargs: list[Expr] = []
            while self.peek().kind != TK.RPAREN:
                fargs.append(self.parse_expr())
                if self.peek().kind == TK.COMMA:
                    self.advance()
            self.expect(TK.RPAREN)
            return self._parse_postfix(
                # Bug #19: synthetic FOREIGN call. Source uses `FOREIGN::name(...)`
                # (no source `.`), so used_arrow=True bypasses the dot-vs-arrow check.
                # #15 Phase 2 — DO NOT STAMP THE SYNTHETIC RECEIVER. `FOREIGN` is
                # not a variable the developer wrote; it has no source extent.
                # Stamping it gave it a real position and the analyzer then tried
                # to RESOLVE it, firing E2051 across the kernel (AtomicBoolean.ev
                # :42 and 40 more). The outer MethodCallExpr is stamped — that
                # one does correspond to source text.
                self.spanned(
                    MethodCallExpr(
                        VarRef("FOREIGN"), name, fargs, used_arrow=True, type_args=ftype_args
                    ),
                    t,
                )
            )
        return None

    def _foreign_generic_call_ahead(self) -> bool:
        """Does:    tells whether the `[` after `FOREIGN::name` opens call-site type arguments,
                 without consuming anything.
        When:    _parse_foreign_primary, deciding between a generic call and a constant reference.
        Expects: nothing; the cursor is at the `[`.
        Returns: True when the matching `]` is followed by `(`, a generic call
                 `FOREIGN::name[T](…)`; False when it is not, or when EOF comes first.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        depth, i = 0, 0
        while True:
            tok = self.peek_ahead(i)
            if tok.kind == TK.EOF:
                return False
            if tok.kind == TK.LBRACKET:
                depth += 1
            elif tok.kind == TK.RBRACKET:
                depth -= 1
                if depth == 0:
                    return self.peek_ahead(i + 1).kind == TK.LPAREN
            i += 1

    def _parse_create_expr(self, t) -> "Expr | None":
        """Does:    parses a CREATE expression: the shortcut `CREATE(args)`, the named `CREATE
                 [mod::]Class(args)`, the parametric `CREATE Foo[T1, T2](args)`, and the array form
                 `CREATE T[](args)`. Extracted from parse_primary (T1-E.4).
        When:    parse_primary.
        Expects: t: the token at the cursor.
        Returns: the CreateExpr spanned from CREATE: the class name is "" for the shortcut and array
                 forms (parse_vardecl fills it from the declared type) and was_shortcut is True for
                 them; the `mod::` qualifier is stored apart in class_namespace; array_element holds
                 T for `T[]`. None when `t` is not CREATE.
        Mutates: self: consumes the expression.
        Fails:   returns None, consuming nothing, when `t` is not CREATE.
        Errors:  E6027 for an anonymous class (`ABSTRACT` or `CLASS`) inside the parentheses, fatal,
                 so the build fails. SyntaxError from expect on a malformed form; the argument and
                 type parsers' diagnostics propagate.
        """
        if t.kind == TK.KEYWORD and t.value == "CREATE":
            create_tok = self.advance()
            # New syntax: CREATE(args) — class name inferred from LHS type in VarDecl
            # Old syntax (kept for bootstrap compat): CREATE ClassName(args)
            # Module-qualified: CREATE modname::ClassName(args)
            # DEMAGIC C1: parametric form: CREATE Foo[T1, T2, ...](args).
            was_shortcut = False
            type_args: list[TypeRef] = []
            # The target's module qualifier, stored apart from the bare name
            # (TypeRef.namespace's convention, Phase 8 step 4).
            class_namespace: str | None = None
            array_element = None
            if self.peek().kind == TK.LPAREN:
                class_name = ""  # filled in by parse_vardecl (emit compat)
                was_shortcut = True  # but remember the original form for the analyzer
            else:
                class_name = self._parse_qualified_name()
                if "::" in class_name:
                    class_namespace, _, class_name = class_name.rpartition("::")
                # `CREATE T[](args)`: an array of T, the named form of the
                # `CREATE(args)` shortcut, not an empty type-argument list (see
                # CreateExpr.array_element).
                array_element = None
                if self.peek().kind == TK.LBRACKET and self.peek_ahead(1).kind == TK.RBRACKET:
                    self.advance()
                    self.advance()
                    array_element = TypeRef(class_name, namespace=class_namespace)
                    class_name, class_namespace, was_shortcut = "", None, True
                # Optional type-arg list: `CREATE Foo[int32, String](...)`.
                elif self.peek().kind == TK.LBRACKET:
                    self.advance()
                    if self.peek().kind != TK.RBRACKET:
                        type_args.append(self.parse_typeref())
                        # DEAD-CANDIDATE 2026-10-12 the colon type-arg form `Foo[K: V]`
                        # is replaced by the comma form `Foo[K, V, H]` (Brian, 2026-10-12;
                        # every Constitution example uses commas). No live .ev writes it.
                        # if self.peek().kind == TK.COLON:
                        #     self.advance()  # consume :
                        #     type_args.append(self.parse_typeref())
                        # else:
                        while self.peek().kind == TK.COMMA:
                            self.advance()
                            type_args.append(self.parse_typeref())
                    self.expect(TK.RBRACKET)
            self.expect(TK.LPAREN)
            # 6027: anonymous CLASS declaration inside CREATE — `CREATE(ABSTRACT CLASS { ... })`.
            if (
                ces._ces
                and self.peek().kind == TK.KEYWORD
                and self.peek().value in ("ABSTRACT", "CLASS")
            ):
                ces._ces.report_fatal(
                    6027,
                    self.source_file,
                    create_tok.line,
                    getattr(create_tok, "col", 0),
                    at=create_tok,
                )
            cargs: list[Expr] = []
            while self.peek().kind != TK.RPAREN:
                cargs.append(self.parse_expr())
                if self.peek().kind == TK.COMMA:
                    self.advance()
            self.expect(TK.RPAREN)
            return self.spanned(
                CreateExpr(
                    class_name,
                    cargs,
                    was_shortcut=was_shortcut,
                    type_args=type_args,
                    class_namespace=class_namespace,
                    array_element=array_element,
                ),
                create_tok,
            )
        return None

    def _parse_array_lit(self, t) -> "Expr | None":
        """Does:    parses a `[...]` array literal. Extracted from parse_primary (T1-E.4).
        When:    parse_primary.
        Expects: t: the token at the cursor.
        Returns: the ArrayLit spanned from `[`; None when `t` is not `[`.
        Mutates: self: consumes the literal.
        Fails:   returns None, consuming nothing, when `t` is not `[`.
        Errors:  W10020 for a single-element literal. E5005 when two or more elements are literals
                 of different kinds (integer, string, bool, char), fatal, so the build fails.
                 parse_expr's diagnostics propagate.
        """
        if t.kind == TK.LBRACKET:
            self.advance()
            elems: list[Expr] = []
            while self.peek().kind != TK.RBRACKET:
                elems.append(self.parse_expr())
                if self.peek().kind == TK.COMMA:
                    self.advance()
            self.expect(TK.RBRACKET)
            if ces._ces and len(elems) == 1:
                ces._ces.report_warning(10020, self.source_file, t.line, t.col, at=t)
            # 5005: array literal with mixed literal types — all elements must be the same kind.
            if ces._ces and len(elems) >= 2:
                _kinds = set()
                for _e in elems:
                    if isinstance(_e, INTEGER_LITERALS):
                        _kinds.add("int")
                    elif isinstance(_e, StringLit):
                        _kinds.add("str")
                    elif isinstance(_e, BoolLit):
                        _kinds.add("bool")
                    elif isinstance(_e, CharLit):
                        _kinds.add("char")
                if len(_kinds) > 1:
                    ces._ces.report_fatal(5005, self.source_file, t.line, t.col, at=t)
            return self.spanned(ArrayLit(elems), t)
        return None

    def _parse_duplicate_expr(self, t) -> "Expr | None":
        """Does:    parses `DUPLICATE <expr>`, the prefix value operator for a deep copy typed the
                 same as its operand (T -> T). The operand is parsed at the unary tier, so
                 `DUPLICATE -x` is `DUPLICATE(-x)` and `DUPLICATE a.b` takes the whole postfix
                 chain.
        When:    parse_primary.
        Expects: t: the token at the cursor.
        Returns: the DuplicateExpr spanned from DUPLICATE; None when `t` is not DUPLICATE.
        Mutates: self: consumes the expression.
        Fails:   returns None, consuming nothing, when `t` is not DUPLICATE.
        Errors:  none of its own; parse_unary's diagnostics propagate.
        """
        if t.kind == TK.KEYWORD and t.value == "DUPLICATE":
            self.advance()  # consume DUPLICATE
            operand = self.parse_unary()
            return self.spanned(DuplicateExpr(value=operand), t)
        return None

    def _parse_identity_expr(self, t) -> "Expr | None":
        """Does:    parses `IDENTITY(subject)`, the compile-time reflection intrinsic (family of
                 CREATE and DUPLICATE; identity-reflection-design.md). The subject is a bare or
                 `mod::` name (value, type or type parameter), a type with arguments
                 (`Array[int32]`), or a value data-field path (`person.spouse`).
        When:    parse_primary.
        Expects: t: the token at the cursor.
        Returns: the IdentityExpr spanned from IDENTITY and passed through _parse_postfix, so a
                 trailing `.field` builds a FieldAccess; None when `t` is not IDENTITY. A subject
                 that is not name-headed (a literal and the like) is parsed as an expression into
                 subject_expr, for the analyzer to reject with a located diagnostic.
        Mutates: self: consumes the expression.
        Fails:   returns None, consuming nothing, when `t` is not IDENTITY.
        Errors:  SyntaxError from expect when the subject is not closed by `)`: a call or `->`
                 subject is not accepted. The type and expression parsers' diagnostics propagate.
        """
        if not (t.kind == TK.KEYWORD and t.value == "IDENTITY"):
            return None
        id_tok = self.advance()  # consume IDENTITY
        self.expect(TK.LPAREN)
        subject_name = None
        subject_namespace = ""  # what precedes `::` in a qualified subject
        subject_expr = None
        type_args: list[TypeRef] = []
        head = self.peek()
        if head.kind == TK.IDENT:
            # bare `Foo` or `Mod::Foo`; the qualifier is stored apart (Phase 8 step 6b).
            subject_namespace, _separator, name = self._parse_qualified_name().rpartition("::")
            nxt = self.peek()
            if nxt.kind == TK.LBRACKET:
                # A generic *type* subject: `Array[int32]`, `Foo[K, V]`.
                self.advance()
                if self.peek().kind != TK.RBRACKET:
                    type_args.append(self.parse_typeref())
                    # DEAD-CANDIDATE 2026-10-12 colon type-arg form `Foo[K: V]`,
                    # replaced by the comma form (see _parse_create_expr).
                    # if self.peek().kind == TK.COLON:
                    #     self.advance()
                    #     type_args.append(self.parse_typeref())
                    # else:
                    while self.peek().kind == TK.COMMA:
                        self.advance()
                        type_args.append(self.parse_typeref())
                self.expect(TK.RBRACKET)
                subject_name = name
            elif nxt.kind == TK.DOT:
                # A value data-field path: `person.spouse.city`. Only `.field`
                # steps are admitted — no `->method()`, `[i]`, or `()`.
                expr: object = self.spanned(VarRef(name, qualifier=subject_namespace or None), head)
                while self.peek().kind == TK.DOT:
                    self.advance()
                    field_name = self.expect(TK.IDENT).value
                    expr = self.spanned(FieldAccess(expr, field_name), expr)
                subject_expr = expr
            else:
                # A bare name — value var / type / type-param; the analyzer
                # classifies which. Must be immediately closed by `)`.
                subject_name = name
        else:
            # Not a name-headed subject (a literal, etc.). Parse it as a value
            # expression so the analyzer can reject it with a located diagnostic
            # rather than crashing the parser.
            subject_expr = self.parse_expr()
        self.expect(TK.RPAREN)
        return self._parse_postfix(
            self.spanned(
                IdentityExpr(
                    subject_name=subject_name,
                    subject_expr=subject_expr,
                    type_args=type_args,
                    subject_namespace=subject_namespace or None,
                ),
                id_tok,
            )
        )

    def _maybe_imaginary(self, lit):
        """Does:    turns a numeric literal followed by the `im` keyword into a pure-imaginary
                 `complex` literal (real 0): `4im` is `4 * im`.
        When:    parse_primary, after an integer or float literal.
        Expects: lit: the numeric literal just parsed.
        Returns: a ComplexLit with `lit` as its imaginary part, spanned from `lit`; otherwise `lit`
                 unchanged.
        Mutates: self: consumes the `im` when present.
        Fails:   returns `lit` unchanged when no `im` follows.
        Errors:  never.
        """
        if self.peek().kind == TK.KEYWORD and self.peek().value == "im":
            self.advance()
            return self.spanned(ComplexLit(real=None, imag=lit), lit)
        return lit

    def parse_primary(self) -> Expr:
        """Does:    parses an atom of the expression grammar: the pipe-return tokens `$=`, `$!` and
                 the errcode token, `SIZE OF T` / `ALIGNMENT OF T`, the native-array cell accessors
                 `_ev_getArrAt` / `_ev_setArrAt` / `_ev_takeArrAt`, literals (char, string, integer,
                 float, `im`, TRUE / FALSE, EMPTY, STATUS), FOREIGN, CREATE, DUPLICATE, IDENTITY,
                 LAMBDA, `SUPER->method(args)`, the leading-dot SELF forms, `opaque[T]`, names,
                 parenthesised groups and array literals.
        When:    parse_power for a base; parse_unary for the operand of prefix `++` / `--`.
        Expects: nothing; the cursor is at the atom's first token.
        Returns: the atom's node, spanned; names, pipe-return tokens, leading-dot forms, `opaque[T]`
                 and parenthesised groups also pass through _parse_postfix. A parenthesised group
                 and its postfix result are both marked `was_parenthesized`. A `0x` / `0b` integer
                 is a BinaryLit, any other an IntLit (Phase 4b, 2026-09-08). `SUPER->m(args)` is a
                 MethodCallExpr on the unspanned synthetic receiver VarRef("__super__").
        Mutates: self: consumes the atom.
        Fails:   never quietly.
        Errors:  E1164 for `NONE` (retired, Brian, 2026-10-12), E1177 for `.iterator`, each reported
                 with stop_compilation set, so fatal. E1085 for a bare SELF; E4026 for SUPER in a
                 class with no EXTENDS; E4029 for `SUPER.field`; E2072 when `opaque[T]` is not
                 followed by `->`; E2071 for a bare `opaque`; E1023 for `=>`; E1136 for `$?`; E1009
                 for any other token. Each is fatal, so the build fails, and most are a SyntaxError
                 with no CES engine. The helpers' diagnostics propagate.
        """
        t = self.peek()

        # Phase 4: pipe-return caller tokens `$=` and `$!`. The parser
        # produces the AST node here; analyzer-level passes validate that
        # the use site is inside a qualifying THEN / ELSE / WHILE-DO body
        # and resolve the read's type.
        if t.kind == TK.PIPE_RESULT:
            self.advance()
            # `$=` may head a postfix chain — `$=->method()`, `$=.field`,
            # `$=[i]` — so route through `_parse_postfix` like any other
            # primary (Bug #79).
            return self._parse_postfix(self.spanned(PipeResultExpr(kind="slot"), t))
        if t.kind == TK.PIPE_STATUS:
            self.advance()
            return self._parse_postfix(self.spanned(PipeResultExpr(kind="status"), t))
        if t.kind == TK.PIPE_ERRCODE:
            self.advance()
            return self._parse_postfix(self.spanned(PipeResultExpr(kind="errcode"), t))

        # `SIZE OF T` / `ALIGNMENT OF T` — the layout of one stored value of T.
        if (
            t.kind == TK.IDENT
            and t.value in ("SIZE", "ALIGNMENT")
            and self.peek_ahead(1).kind == TK.KEYWORD
            and self.peek_ahead(1).value == "OF"
        ):
            self.advance()
            self.advance()
            return self.spanned(
                LayoutOfExpr(kind=t.value.lower(), of_type=self.parse_typeref(), line=t.line), t
            )
        # `_ev_getArrAt(s, i)` / `_ev_setArrAt(s, i, v)` / `_ev_takeArrAt(s, i)` — a slot of a
        # native array's store (ArrayCellExpr).
        if (
            t.kind == TK.IDENT
            and t.value in _ARRAY_CELL_OPS
            and self.peek_ahead(1).kind == TK.LPAREN
        ):
            self.advance()
            self.expect(TK.LPAREN)
            store = self.parse_expr()
            self.expect(TK.COMMA)
            index = self.parse_expr()
            value = None
            if _ARRAY_CELL_OPS[t.value] == "set":
                self.expect(TK.COMMA)
                value = self.parse_expr()
            self.expect(TK.RPAREN)
            return self.spanned(
                ArrayCellExpr(
                    op=_ARRAY_CELL_OPS[t.value], store=store, index=index, value=value, line=t.line
                ),
                t,
            )
        if t.kind == TK.CHAR_LIT:
            self.advance()
            return self.spanned(CharLit(t.value), t)
        if t.kind == TK.STRING_LIT:
            self.advance()
            return self.spanned(StringLit(t.value), t)
        if t.kind == TK.INT_LIT:
            self.advance()
            # A `0x`/`0b` spelling is a BinaryLit (Phase 4b, 2026-09-08): the
            # spelling decides the node, the value decides the type.
            literal_class = BinaryLit if t.fmt in ("hex", "bin") else IntLit
            return self._maybe_imaginary(
                self.spanned(
                    literal_class(
                        int(t.value), text=t.value, fmt=t.fmt, digits=t.digits, bits=t.bits
                    ),
                    t,
                )
            )
        if t.kind == TK.FLOAT_LIT:
            # Float literals at general expression position. The lexer
            # has recognised the `<int>.<frac>` form since the CONSTANT
            # work (2026-04-30); the parser previously only consumed
            # them at CONSTANT initializer sites, so a float literal in
            # any other expression position fired E1009. Surfaced by
            # `Math.ev` / `Convert.ev` calling `.sqrt(2.0)` etc.
            self.advance()
            return self._maybe_imaginary(self.spanned(FloatLit(float(t.value), text=t.value), t))
        # `im` alone — the imaginary unit, the `complex` value 0 + 1im (V1 Part D).
        if t.kind == TK.KEYWORD and t.value == "im":
            self.advance()
            return self.spanned(ComplexLit(real=None, imag=IntLit(1)), t)
        if t.kind == TK.KEYWORD and t.value in ("TRUE", "FALSE"):
            self.advance()
            return self.spanned(BoolLit(t.value == "TRUE"), t)

        if t.kind == TK.KEYWORD and t.value == "EMPTY":
            self.advance()
            return self.spanned(NoneLit(), t)
        if t.kind == TK.KEYWORD and t.value == "NONE":
            # `NONE` is retired; absence has one spelling, EMPTY (Brian, 2026-10-12).
            if ces._ces:
                ces._ces.report_error(
                    1164,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    situation="none_to_empty",
                    at=t,
                )
            raise SyntaxError(f"Line {t.line}: `NONE` is retired — write `EMPTY`.")
            # DEAD-CANDIDATE 2026-10-12 `NONE` as a synonym of EMPTY, replaced by
            # the E1164 report above.
            # self.advance(); return self.spanned(NoneLit(), t)

        r = self._parse_status_lit(t)
        if r is not None:
            return r

        r = self._parse_foreign_primary(t)
        if r is not None:
            return r

        r = self._parse_create_expr(t)
        if r is not None:
            return r

        r = self._parse_duplicate_expr(t)
        if r is not None:
            return r

        r = self._parse_identity_expr(t)
        if r is not None:
            return r

        if t.kind == TK.KEYWORD and t.value == "LAMBDA":
            return self.parse_lambda()

        if t.kind == TK.KEYWORD and t.value == "SELF":
            # Bare `SELF` as an expression is reserved — it would let the
            # user pass the receiver as an owning class-typed value
            # (e.g. `CREATE Foo(SELF)`), which has no safe meaning since
            # SELF isn't movable. Field access uses `.field`; sibling
            # method calls use `->method()`; receiver-anchored handles
            # are passed via `.field` rather than SELF itself.
            if ces._ces:
                ces._ces.report_fatal(1085, self.source_file, t.line, getattr(t, "col", 0), at=t)
            raise SyntaxError(
                f"Line {t.line}: SELF is a compiler reserved word and cannot be used here."
            )

        if t.kind == TK.KEYWORD and t.value == "SUPER":
            # Subgroup 9 (4026): SUPER is only valid in a class that EXTENDS.
            if ces._ces and self._class_extends is None:
                ces._ces.report_fatal(4026, self.source_file, t.line, t.col, at=t)
            self.advance()
            # `SUPER.field` — a parent DATA field is reached with plain `.field`.
            # Envzn forbids field shadowing (E6026), so a class has exactly one
            # field of each name; SUPER is only for `SUPER(args)` and
            # `SUPER->method(...)`. Reject the `.` form with an explaining code.
            if self.peek().kind == TK.DOT:
                nxt = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        4029, self.source_file, nxt.line, getattr(nxt, "col", 0), at=nxt
                    )
                raise SyntaxError(
                    f"Line {nxt.line}: SUPER.field is not valid — reach a parent "
                    f"data field with `.field` directly. Envzn forbids field "
                    f"shadowing, so a class has exactly one field of each name and "
                    f"SUPER is only for SUPER(args) and SUPER->method(...)."
                )
            self.expect(TK.ARROW)
            mname = self.expect(TK.IDENT).value
            self.expect(TK.LPAREN)
            margs: list = []
            while self.peek().kind != TK.RPAREN:
                margs.append(self.parse_expr())
                if self.peek().kind == TK.COMMA:
                    self.advance()
            self.expect(TK.RPAREN)
            # Bug #19: synthetic SUPER call. Source uses `SUPER->method(...)`
            # (no source `.`), so used_arrow=True bypasses the dot-vs-arrow check.
            # #15 Phase 2 — synthetic receiver, deliberately unstamped; see the
            # FOREIGN:: note above. `__super__` is not a source name.
            return self.spanned(
                MethodCallExpr(VarRef("__super__"), mname, margs, used_arrow=True), t
            )

        # Leading dot = self-field read: .field or .field->method(...)
        if t.kind == TK.DOT:
            dot_tok = self.advance()
            fname = self.expect(TK.IDENT).value
            if fname == "iterator":
                if ces._ces:
                    ces._ces.report_error(
                        1177,
                        self.source_file,
                        dot_tok.line,
                        getattr(dot_tok, "col", 0),
                        situation="on_name",
                        at=dot_tok,
                    )
                raise SyntaxError(
                    f"Line {dot_tok.line}: `.iterator` is no longer valid — "
                    f"`iterator` is a method. Use `->iterator()` (or "
                    f"`<expr>->iterator()`) and switch `=` to `:=` on the "
                    f"binding line. See ENVZN_CONSTITUTION.md §Iterator."
                )
            # gh #402: `.echo[int32](5)` — the SELF form of `p->echo[int32](5)`.
            _self = self.spanned(SelfRef(), t)
            _tcall = self._type_args_call(_self, fname, True)
            if _tcall is not None:
                return self._parse_postfix(_tcall)
            return self._parse_postfix(self.spanned(FieldAccess(_self, fname), t))

        # V1 Part G: `opaque[T]->wrap(value)` / `opaque[T]->unwrap(d)`.
        # Template-call-site syntax for the two static operations on the
        # type-erasure primitive. The bracket carries T as a TypeRef; the
        # only legal continuation is `->wrap(...)` / `->unwrap(...)`.
        # (Instance methods `->loaded()` / `->clone()` are called on a
        # `opaque` value, parsed via the normal IDENT/postfix path.)
        if t.kind == TK.IDENT and t.value == "opaque":
            if self.peek_ahead(1).kind == TK.LBRACKET:
                self.advance()  # consume `opaque`
                self.expect(TK.LBRACKET)
                T = self.parse_typeref()
                self.expect(TK.RBRACKET)
                # 2072: opaque[T] must be followed by `->wrap(...)` or `->unwrap(d)`.
                if ces._ces and self.peek().kind != TK.ARROW:
                    ces._ces.report_fatal(
                        2072,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        at=self.peek(),
                    )
                return self._parse_postfix(self.spanned(OpaqueReceiver(T), t))
            # 2071: bare `opaque` in value position — must include `[T]->method(...)`.
            if ces._ces:
                ces._ces.report_fatal(2071, self.source_file, t.line, getattr(t, "col", 0), at=t)

        if t.kind == TK.IDENT:
            self.advance()
            # Qualified identifier (e.g. `Networking::HttpMethod`) in expression
            # position — one VarRef, its qualifier in `qualifier`, so the postfix
            # chain can handle `.MEMBER` (enum access) uniformly.
            if self.peek().kind == TK.DOUBLE_COLON:
                self.advance()
                suffix = self.expect(TK.IDENT).value
                # The qualifier is stored apart from the name (Phase 8 of 11, step 6b).
                return self._parse_postfix(self.spanned(VarRef(suffix, qualifier=t.value), t))
            return self._parse_postfix(self.spanned(VarRef(t.value), t))

        if t.kind == TK.LPAREN:
            self.advance()
            expr = self.parse_expr()
            self.expect(TK.RPAREN)
            # Tag the INNER expression too, before any postfix wraps it, so a
            # paren-sensitive check sees the parens even when the group is the
            # receiver of a postfix chain — e.g. `(1 + 0im)->phase()`, where the
            # ComplexLit receiver must read as parenthesized for the E2120 rule.
            expr.was_parenthesized = True
            result = self._parse_postfix(expr)
            # Tag the result so the control-flow compound-paren validator
            # (constitution §Control Flow) can detect that this expression
            # was paren-wrapped at its outer boundary. Pure parser metadata;
            # ignored by the analyzer and emitter.
            result.was_parenthesized = True
            return result

        r = self._parse_array_lit(t)
        if r is not None:
            return r

        # Bug #14: reserved-token discipline — `=>` only valid after `ASSERT(...)`.
        if t.kind == TK.FAT_ARROW:
            if ces._ces:
                ces._ces.report_fatal(
                    1023,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    detail="`=>` is reserved for ASSERT; use LAMBDA for a lambda",
                    at=t,
                )
            raise SyntaxError(
                f"Line {t.line}, col {t.col}: `=>` is reserved for ASSERT "
                f'(`ASSERT(cond) => "msg"`). For lambdas use `LAMBDA x: …` '
                f"or `LAMBDA(x, y) {{ … }}`."
            )
        # `$?` is a return-discard marker, not a value — reaching an atom in
        # expression position (a call argument `obj->foo($?)`, or a sub-expr)
        # is a compile error (E1136). It is legal only in return position
        # (`$? := call()` / `a, $? := f()`), handled in the statement dispatch
        # / multi-assign LHS before parse_expr is reached.
        if t.kind == TK.DISCARD:
            if ces._ces:
                ces._ces.report_fatal(1136, self.source_file, t.line, getattr(t, "col", 0), at=t)
            raise SyntaxError(
                f"Line {t.line}: `$?` is a return-discard, not a value — it "
                f"cannot be a call argument; it may only discard a return "
                f"(`$? := call()` or `$?, name := f()`)"
            )
        # 1009: unexpected token in expression position.
        if ces._ces:
            ces._ces.report_fatal(1009, self.source_file, t.line, getattr(t, "col", 0), at=t)
        raise SyntaxError(
            f"Line {t.line}, col {t.col}: expected expression, got {t.kind.value} ({t.value!r})"
        )

    def _type_args_call(self, recv, fname: str, used_arrow: bool):
        """Does:    parses `name[T, …](args)` after a `.`: a call with call-site type arguments.
                 Legal because Envzn has no first-class functions, so `name[...](` can only be
                 type-args-then-call, never index-then-call (that is E1178).
        When:    _parse_postfix for the infix `.` (`Codec.parse[Person](text)`, 3C.0 / #84);
                 parse_primary for the leading-dot SELF form (`.echo[int32](5)`, gh #402).
        Expects: recv: the receiver expression. fname: the name after the `.`. used_arrow: the
                 MethodCallExpr's used_arrow flag.
        Returns: the MethodCallExpr spanned from `recv`; None when no `[` is at the cursor or the
                 bracket is not followed by `(`.
        Mutates: self: consumes the call; on None the cursor is where it was.
        Fails:   returns None and rewinds when the bracket is an ordinary index: a SyntaxError while
                 reading the bracket is caught and treated the same way.
        Errors:  none of its own once the call is recognised; the argument parsers' diagnostics and
                 expect's SyntaxError propagate. A diagnostic reported while reading the type
                 arguments is not undone by the rewind.
        """
        if self.peek().kind != TK.LBRACKET:
            return None
        save = self.pos
        targs: list = []
        try:
            self.advance()  # `[`
            if self.peek().kind != TK.RBRACKET:
                targs.append(self.parse_typeref())
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    targs.append(self.parse_typeref())
            self.expect(TK.RBRACKET)
            is_call = self.peek().kind == TK.LPAREN
        except SyntaxError:
            is_call = False
        if not is_call:
            self.pos = save  # ordinary index — rewind
            return None
        self.expect(TK.LPAREN)
        args: list[Expr] = []
        while self.peek().kind != TK.RPAREN:
            args.append(self.parse_expr())
            if self.peek().kind == TK.COMMA:
                self.advance()
        self.expect(TK.RPAREN)
        return self.spanned(
            MethodCallExpr(recv, fname, args, used_arrow=used_arrow, type_args=targs), recv
        )

    def _parse_postfix(self, expr: Expr) -> Expr:
        """Does:    parses the postfix chain after an expression: `++` / `--` (Bug #11), `(args)`,
                 `[i]`, the slice `[start:length]` (desugared to `->substring`, Phase 8.5), the
                 multi-index `[i, j, …]` (#31), `.field`, `.name[T](args)` and `->method[T](args)`.
                 Each step chains only when its operator is on the same line as the token before it,
                 so a next line's leading `.field` is not taken.
        When:    parse_primary, for names, pipe-return tokens, leading-dot forms, `opaque[T]` and
                 parenthesised groups; _parse_foreign_primary; _parse_identity_expr.
        Expects: expr: the expression the chain starts from.
        Returns: the expression with every postfix step applied, each spanned from its receiver. A
                 call on a VarRef is an implicit-self MethodCallExpr, except bare `print` /
                 `printline`, which call the `Stdio` singleton and are marked io_shortcut
                 (stdio-spec.md §5). A call on a FieldAccess becomes a MethodCallExpr keeping
                 used_arrow False, except on SELF.
        Mutates: self: consumes the chain.
        Fails:   never quietly; a postfix operator on the next line ends the chain.
        Errors:  E1178 for a call on anything but a name or a field, and E1177 for
                 `<expr>.iterator`, each reported with stop_compilation set, so fatal (a SyntaxError
                 with no CES engine). E8005 / E8011 / E8017 / E8021 through _lint_format_template
                 for a literal template passed to `format` or `formatPrint*`. W10030 for a chain of
                 four or more method calls. The argument parsers' diagnostics propagate.
        """
        # Bug #11: postfix ++ / -- (binds tighter than prefix; only fires when
        # the operator is on the same line as the preceding token to avoid
        # gobbling a leading ++ on a following line).
        while (
            self.peek().kind in (TK.PLUSPLUS, TK.MINUSMINUS)
            and self.peek().line == self.tokens[self.pos - 1].line
        ):
            tok = self.advance()
            op = "++post" if tok.kind == TK.PLUSPLUS else "--post"
            expr = self.spanned(UnaryExpr(op, expr), expr)
        while self.peek().kind in (TK.DOT, TK.ARROW, TK.LBRACKET, TK.LPAREN):
            if self.peek().line != self.tokens[self.pos - 1].line:
                break
            if self.peek().kind == TK.LPAREN:
                lparen = self.advance()
                fargs: list[Expr] = []
                while self.peek().kind != TK.RPAREN:
                    fargs.append(self.parse_expr())
                    if self.peek().kind == TK.COMMA:
                        self.advance()
                self.expect(TK.RPAREN)
                if isinstance(expr, VarRef):
                    if expr.qualifier is None and expr.name in ("print", "printline"):
                        # stdio-spec.md §5: bare `print` / `printline` are
                        # the one shorthand — they resolve to the `Stdio`
                        # singleton (not an implicit-self call) and carry an
                        # implicit `$?` discard so the fire-and-forget
                        # statement form needs no explicit consumption.
                        _mc = self.spanned(
                            MethodCallExpr(VarRef("Stdio"), expr.name, fargs, used_arrow=True), expr
                        )
                        _mc.io_shortcut = True  # type: ignore[attr-defined]
                        expr = _mc
                    else:
                        # greet("World") → implicit self method call.
                        # Bug #19: synthetic implicit-self call (no source `.`),
                        # so used_arrow=True bypasses the dot-vs-arrow check.
                        # The method is the reference as written: a qualified
                        # `Util::ping(...)` keeps its qualifier in the method name,
                        # which E1109 reads (cross_module_diagnostics).
                        expr = self.spanned(
                            MethodCallExpr(
                                self.spanned(SelfRef(), expr),
                                expr.qualified_name,
                                fargs,
                                used_arrow=True,
                            ),
                            expr,
                        )
                elif isinstance(expr, FieldAccess):
                    # `obj.method(val)` — parsed earlier as FieldAccess, now
                    # promoted to MethodCallExpr. used_arrow stays False to
                    # preserve the fact that the source used `.`, not `->`.
                    # Bug #19: exception for the leading-dot SELF shortcut —
                    # `.method(args)` is shorthand for `SELF->method(args)`,
                    # not a receiver-method dot. Mark used_arrow=True so the
                    # dot-vs-arrow check doesn't fire.
                    is_self_shortcut = isinstance(expr.obj, SelfRef)
                    expr = self.spanned(
                        MethodCallExpr(expr.obj, expr.field, fargs, used_arrow=is_self_shortcut),
                        expr,
                    )
                else:
                    if ces._ces:
                        # At the `(`, not `self.peek()`: the arguments are already
                        # consumed, so the next token is the NEXT statement (gh #402).
                        ces._ces.report_error(
                            1178,
                            self.source_file,
                            lparen.line,
                            getattr(lparen, "col", 0),
                            detail=f"called a {type(expr).__name__}",
                            at=lparen,
                        )
                    raise SyntaxError(f"unexpected call expression on {type(expr).__name__}")
            elif self.peek().kind == TK.LBRACKET:
                self.advance()
                index = self.parse_expr()
                # Phase 8.5: `recv[start:length]` slice form — desugars to
                # `recv->substring(start, length)`. Detected by a COLON in
                # the trailing position after the first expression. The
                # type-position `Dictionary[K: V]` form is parsed elsewhere;
                # here the receiver is a value-position expression so the
                # slice reading is unambiguous.
                if self.peek().kind == TK.COLON:
                    self.advance()
                    length_expr = self.parse_expr()
                    self.expect(TK.RBRACKET)
                    expr = self.spanned(
                        MethodCallExpr(expr, "substring", [index, length_expr], used_arrow=True),
                        expr,
                    )
                    continue
                # #31 `a[i, j, …]` — dense N-D multi-coordinate subscript. A
                # top-level comma (parse_expr is comma-free) marks the multi-index
                # form; collect coordinates into MultiIndexExpr, not 1-D IndexExpr.
                if self.peek().kind == TK.COMMA:
                    indices = [index]
                    while self.peek().kind == TK.COMMA:
                        self.advance()
                        indices.append(self.parse_expr())
                    self.expect(TK.RBRACKET)
                    expr = self.spanned(MultiIndexExpr(expr, indices), expr)  # type: ignore[assignment]
                    continue
                self.expect(TK.RBRACKET)
                # E5018 (statically-negative subscript, `arr[-1]`) is checked in the
                # ANALYZER (analyze/expr_diagnostics.py), not here: the parser can't
                # see the receiver's type, and a negative literal is only illegal on a
                # genuine indexed sequence — a user `operator[]` KEY of -1 is valid
                # (Bug #285). Firing it here false-positived on dict subscripts.
                expr = self.spanned(IndexExpr(expr, index), expr)
            elif self.peek().kind == TK.DOT:
                dot_tok = self.advance()
                fname = self.expect(TK.IDENT).value
                # 3C.0 (#84): call-site type arguments on a `.`-form call —
                # `Codec.parse[Person](text)`. A NAMESPACE is reached with `.`
                # (I.F.i), so the serde facade cannot use the `->` form. Legal by
                # the same argument the arrow branch relies on: Envzn has no
                # first-class functions, so `name[...](` can only be
                # type-args-then-call, never index-then-call. Speculative — a
                # bracket NOT followed by `(` is an ordinary index, so we rewind.
                _tcall = self._type_args_call(expr, fname, isinstance(expr, SelfRef))
                if _tcall is not None:
                    expr = _tcall
                    continue
                if fname == "iterator":
                    if ces._ces:
                        ces._ces.report_error(
                            1177,
                            self.source_file,
                            dot_tok.line,
                            getattr(dot_tok, "col", 0),
                            situation="on_expression",
                            at=dot_tok,
                        )
                    raise SyntaxError(
                        f"Line {dot_tok.line}: `<expr>.iterator` is no longer valid — "
                        f"`iterator` is a method. Use `<expr>->iterator()` instead "
                        f"(and switch `=` to `:=` on the binding line, since the method "
                        f"returns a fresh class instance). "
                        f"See ENVZN_CONSTITUTION.md §Iterator."
                    )
                expr = self.spanned(FieldAccess(expr, fname), expr)
            else:
                # ARROW branch: `obj->method(args)` — record used_arrow=True
                # so the analyzer can enforce §19's singleton-access rule.
                arrow_tok = self.peek()
                self.advance()
                mname = self.expect(TK.IDENT).value
                # Optional call-site type arguments: `obj->method[int32](args)`
                # (mirrors CREATE's `Foo[int32](...)`). Unambiguous because Envzn
                # has no first-class functions, so `ident[...](` can only be
                # type-args-then-call, never index-then-call.
                mtype_args: list = []
                if self.peek().kind == TK.LBRACKET:
                    self.advance()
                    if self.peek().kind != TK.RBRACKET:
                        mtype_args.append(self.parse_typeref())
                        while self.peek().kind == TK.COMMA:
                            self.advance()
                            mtype_args.append(self.parse_typeref())
                    self.expect(TK.RBRACKET)
                self.expect(TK.LPAREN)
                margs: list[Expr] = []
                while self.peek().kind != TK.RPAREN:
                    margs.append(self.parse_expr())
                    if self.peek().kind == TK.COMMA:
                        self.advance()
                self.expect(TK.RPAREN)
                # Subgroup 8 (8005/8011/8017): format-template validation,
                # applied when the template is a string literal. Three
                # shapes share one linter: `("literal")->format(args)`
                # (String.format — template is the receiver), a Formatter
                # `fmt->format("literal", args)`, and `Stdio->formatPrint*(
                # "literal", args)` (template is the first argument). `$$`
                # is an escaped literal `$`, not a placeholder.
                _FMT_PRINT = (
                    "formatPrint",
                    "formatPrintline",
                    "formatPrintErr",
                    "formatPrintlineErr",
                )
                if mname == "format" and isinstance(expr, StringLit):
                    _lint_format_template(
                        expr.value,
                        len(margs),
                        self.source_file,
                        arrow_tok.line,
                        arrow_tok.col,
                        at=expr,
                    )
                elif mname == "format" and margs and isinstance(margs[0], StringLit):
                    _lint_format_template(
                        margs[0].value,
                        len(margs) - 1,
                        self.source_file,
                        arrow_tok.line,
                        arrow_tok.col,
                        at=margs[0],
                    )
                elif mname in _FMT_PRINT and margs and isinstance(margs[0], StringLit):
                    _lint_format_template(
                        margs[0].value,
                        len(margs) - 1,
                        self.source_file,
                        arrow_tok.line,
                        arrow_tok.col,
                    )
                expr = self.spanned(
                    MethodCallExpr(expr, mname, margs, used_arrow=True, type_args=mtype_args), expr
                )
        # 10030: long method chain (4+ calls) — count MethodCallExpr nodes
        # along the receiver spine. Fires once per outermost chain; nested
        # chains inside arguments fire independently for their own depth.
        if ces._ces and isinstance(expr, MethodCallExpr):
            _depth = 0
            _cur = expr
            while isinstance(_cur, MethodCallExpr):
                _depth += 1
                _cur = _cur.obj  # type: ignore[assignment]
            if _depth >= 4:
                ces._ces.report_warning(
                    10030,
                    self.source_file,
                    self.tokens[self.pos - 1].line,
                    0,
                    at=self.tokens[self.pos - 1],
                )
        return expr

    def parse_lambda(self) -> LambdaExpr:
        """Does:    parses a LAMBDA: the block form `LAMBDA (x, y) { body }`, the parenthesised
                 expression form `LAMBDA (x, y): expr` and the bare form `LAMBDA x, y: expr` (zero
                 or more parameters; Bug #12). Parameters are names alone; their types come from the
                 call (I.F).
        When:    parse_primary, at the LAMBDA keyword.
        Expects: nothing; the cursor is at LAMBDA.
        Returns: the LambdaExpr spanned from LAMBDA, with is_block True for the block form.
        Mutates: self: consumes the lambda; `_lambda_depth` is raised for the lambda's extent and
                 lowered again on exit, also on an error.
        Fails:   never quietly.
        Errors:  E1023 for a head that is not `(`, a name or `:`, for a typed parameter such as
                 `LAMBDA (int32 v)`, and for `: {` after the list; E7022 for a block with more than
                 one RETURN and E7023 for one with none. Each is fatal, so the build fails. W10023
                 for a lambda nested in another, and W10045 for a block body of more than ten
                 statements (the catalog says lines; logged in detector-wiring/catalog-drift.md).
        """
        lambda_tok = self.expect(TK.KEYWORD, "LAMBDA")
        # 1023: invalid lambda syntax — head must be `(` (block), IDENT (single-param expr), or `:` (no-param expr).
        if ces._ces and self.peek().kind not in (TK.LPAREN, TK.IDENT, TK.COLON):
            ces._ces.report_fatal(
                1023,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        # 10023: nested-lambda. Fire at the inner lambda (the one crossing
        # the threshold), not the outer. Check BEFORE incrementing so the
        # outermost lambda (depth 0 → 1) does not trigger.
        if ces._ces and self._lambda_depth >= 1:
            ces._ces.report_warning(
                10023,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        self._lambda_depth += 1
        try:
            params: list[str] = []
            # Paren-wrapped param list — could be block form OR parenthesized
            # expression form. Disambiguate after the RPAREN by peeking COLON
            # (expression body) vs LBRACE (block body).
            if self.peek().kind == TK.LPAREN:
                self.advance()
                while self.peek().kind != TK.RPAREN:
                    params.append(self.expect(TK.IDENT).value)
                    if self.peek().kind == TK.COMMA:
                        self.advance()
                    elif self.peek().kind != TK.RPAREN and ces._ces:
                        # 1023: `LAMBDA (int32 v)` read as two untyped parameters,
                        # `int32` and `v`. Parameters are names, comma-separated;
                        # their types come from the call (I.F).
                        bad = self.peek()
                        ces._ces.report_fatal(
                            1023,
                            self.source_file,
                            bad.line,
                            getattr(bad, "col", 0),
                            at=bad,
                            detail=f"`{params[-1]} {bad.value}`: a LAMBDA parameter is a name "
                            f"alone, its type comes from the call — write "
                            f"`LAMBDA ({bad.value}) {{ … }}`; separate several with commas",
                        )
                self.expect(TK.RPAREN)
                # Bug #12: parenthesized expression form: LAMBDA(x): expr or LAMBDA(x, y): expr.
                if self.peek().kind == TK.COLON:
                    self.advance()
                    if self.peek().kind == TK.LBRACE and ces._ces:
                        # 1023: `LAMBDA (a, b): { … }` — a colon takes an
                        # expression; a block body follows the list directly.
                        bad = self.peek()
                        ces._ces.report_fatal(
                            1023,
                            self.source_file,
                            bad.line,
                            getattr(bad, "col", 0),
                            at=bad,
                            detail="a block body follows the parameter list with no colon — "
                            "write `LAMBDA (a, b) { RETURN (…) }`, or `LAMBDA (a, b): "
                            "expr` for an expression body",
                        )
                    expr = self.parse_expr()
                    return self.spanned(LambdaExpr(params, expr, is_block=False), lambda_tok)
                # Block form: LAMBDA(x, y) { body }
                body = self.parse_block()
                # 10045: lambda block body too long. Counts statements (what
                # the AST exposes) — catalog text says "lines"; logged as
                # drift in catalog-drift.md.
                if ces._ces and len(body) > 10:
                    ces._ces.report_warning(
                        10045,
                        self.source_file,
                        self.tokens[self.pos - 1].line,
                        0,
                        at=self.tokens[self.pos - 1],
                    )
                # 7022: lambda block must have exactly one RETURN.
                # 7023: lambda block must have a RETURN.
                if ces._ces:
                    _ret_count = sum(1 for _s in body if isinstance(_s, ReturnStmt))
                    _lline = self.tokens[self.pos - 1].line
                    if _ret_count > 1:
                        ces._ces.report_fatal(7022, self.source_file, _lline, 0)
                    elif _ret_count == 0:
                        ces._ces.report_fatal(7023, self.source_file, _lline, 0)
                return self.spanned(LambdaExpr(params, body, is_block=True), lambda_tok)
            # Bug #12: Expression form: LAMBDA [x [, y, ...]]: expr  (zero or more comma-separated params).
            if self.peek().kind == TK.IDENT:
                params.append(self.advance().value)
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    params.append(self.expect(TK.IDENT).value)
            self.expect(TK.COLON)
            expr = self.parse_expr()
            return self.spanned(LambdaExpr(params, expr, is_block=False), lambda_tok)
        finally:
            self._lambda_depth -= 1
