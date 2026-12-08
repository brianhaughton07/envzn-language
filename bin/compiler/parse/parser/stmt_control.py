# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/stmt_control.py — recursive-descent parser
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
from compiler.parse.tokens import TK, Token
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._surface import ParserSurface

    _MixinBase = ParserSurface
else:
    _MixinBase = object


class StmtControlMixin(_MixinBase):
    def parse_if(self) -> IfStmt:
        """Does:    parses `IF cond THEN { } [ELSE IF cond THEN { }]* [ELSE { }]`.
        When:    _parse_keyword_leading_stmt, on IF.
        Expects: nothing; the cursor is at IF.
        Returns: an IfStmt: the first clause, the ELSE IF clauses (each spanned from its ELSE), and
                 the ELSE body or None.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E1123 through _check_continuation_layout for an ELSE cuddled after a multi-line
                 block (AMB-009). SyntaxError from expect; _parse_control_flow_cond's and
                 parse_block's diagnostics propagate.

        Empty IF / ELSE / ELSE IF bodies are a lint advisory (W10060 / W10061,
        analyze/empty_block_diagnostics.py), not a parse rule.
        """
        if_tok = self.expect(TK.KEYWORD, "IF")
        # W10085 (nested-IF-depth) — RETIRED 2026-06-25. Disabled 2026-05-20
        # (fired too often on legitimately-nested guards in numeric/parser code,
        # and the interactive prompt was more friction than lint value), then
        # formally retired as a subjective style nag. The `_if_depth` counter
        # that fed it (and the analyzer's `_max_if_depth` helper) are removed;
        # live W10001 (empty-block, below) is unaffected.
        cond = self._parse_control_flow_cond("THEN")
        body = self.parse_block(scope_kind="IF then-arm")
        # Empty IF / ELSE / ELSE-IF bodies are a semantic smell owned by
        # `envzn lint` (W10060/W10061, analyze/empty_block_diagnostics.py),
        # not a parse rule — keeps Envzn rules out of the parser.

        elif_clauses: list[IfClause] = []
        else_body: list[Stmt] | None = None

        while self.peek().kind == TK.KEYWORD and self.peek().value == "ELSE":
            self._check_continuation_layout(self.peek())  # AMB-009 (ELSE / ELSE IF)
            _ec_tok = self.peek()  # #15 Phase 2 — the ELSE token
            self.advance()
            if self.peek().kind == TK.KEYWORD and self.peek().value == "IF":
                self.advance()
                ec_cond = self._parse_control_flow_cond("THEN")
                ec_body = self.parse_block(scope_kind="ELSE IF arm")
                elif_clauses.append(self.spanned(IfClause(ec_cond, ec_body), _ec_tok))
            else:
                else_body = self.parse_block(scope_kind="ELSE arm")
                break

        return IfStmt(self.spanned(IfClause(cond, body), if_tok), elif_clauses, else_body)

    def _check_decl_placement(self, decl_kind: str, t) -> None:
        """Does:    checks a top-level declaration against the role of the file it is in (§17).
        When:    decl_toplevel.parse_program, at each CLASS, ENUM, INTERFACE, GROUP and STRUCT
                 keyword.
        Expects: decl_kind: 'CLASS', 'ENUM', 'INTERFACE', 'GROUP' or 'STRUCT'. t: the declaration's
                 keyword token, for the line.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing with no CES engine, when the file has no placement rule, or when the
                 declaration belongs in the file.
        Errors:  through report_error, which stops the pass, so the build fails: E9003 for a CLASS
                 or ENUM in interfaces.ev; E9004 for anything but a STRUCT in structs.ev; E9031 for
                 anything but an ENUM in enums.ev; E9007 for a GROUP in a regular file. Each is
                 reported at column 0, one fire site per code.

        How many declarations a regular file holds, and in what company, is decided once the whole
        file is read, by `_check_regular_file_layout` (E9005 / E9008 / E9031, I.N (g.i)).
        """
        if not ces._ces:
            return
        rule = self._file_placement_rule
        if rule is None:
            return
        if rule == "interfaces" and decl_kind in ("CLASS", "ENUM"):
            ces._ces.report_error(9003, self.source_file, t.line, 0, at=t)
        elif rule == "structs" and decl_kind in ("CLASS", "ENUM", "INTERFACE", "GROUP"):
            ces._ces.report_error(9004, self.source_file, t.line, 0, at=t)
        elif rule == "enums" and decl_kind in ("CLASS", "INTERFACE", "GROUP", "STRUCT"):
            # Enums.ev mirrors interfaces.ev / structs.ev: only the
            # designated decl kind allowed. CLASS / INTERFACE / GROUP /
            # STRUCT must move out.
            ces._ces.report_error(9031, self.source_file, t.line, 0, at=t)
        elif rule == "regular" and decl_kind == "GROUP":
            # A GROUP lives only in interfaces.ev. Every other kind may appear in
            # a regular file; how many and in what company (one principal, a lone
            # STRUCT or ENUM, a class file's own structs and enums) is decided
            # once the whole file is read, by `_check_regular_file_layout`
            # (E9005 / E9008 / E9031, I.N (g.i)).
            ces._ces.report_error(9007, self.source_file, t.line, 0, at=t)

    def _enter_loop(self) -> None:
        """Does:    enters a loop body: raises the loop depth and warns about deep loop nesting.
        When:    every loop parser (FOR in its forms, WHILE, UNTIL, DO, REPEAT, LOOP) before its
                 body, paired with _exit_loop in a try/finally.
        Expects: nothing; the loop header has been consumed.
        Returns: nothing.
        Mutates: self._loop_depth: incremented.
        Fails:   never.
        Errors:  W10015, a warning, at every loop entered at depth 4 or more (not only the first
                 crossing), at the last consumed token's line.
        """
        self._loop_depth += 1
        if ces._ces and self._loop_depth >= 4:
            ces._ces.report_warning(
                10015,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )

    def _exit_loop(self) -> None:
        """Does:    leaves a loop body.
        When:    every loop parser, in the finally that pairs with _enter_loop.
        Expects: nothing.
        Returns: nothing.
        Mutates: self._loop_depth: decremented.
        Fails:   never.
        Errors:  never.
        """
        self._loop_depth -= 1

    @staticmethod
    def _render_tokens_verbatim(toks: list["Token"]) -> str:
        """Does:    rebuilds approximate source text from a token slice (Bug #22).
        When:    _capture_balanced, for FOREIGN_TYPE (...) verbatim capture.
        Expects: toks: the captured tokens, in order.
        Returns: the text: word-like tokens (IDENT, KEYWORD, INT_LIT) separated by one space,
                 everything else tight against its neighbours, string and char literals re-quoted
                 (their decoded values, not their source escapes); "" for no tokens.
        Mutates: nothing.
        Fails:   never; original whitespace is not recovered.
        Errors:  never.

        Sufficient for the kernel C++ patterns that motivate Bug #22; if more exotic whitespace ever
        matters, switch to source-offset slicing.
        """
        out: list[str] = []
        word_kinds = (TK.IDENT, TK.KEYWORD, TK.INT_LIT)
        for i, t in enumerate(toks):
            if i > 0:
                prev = toks[i - 1]
                if prev.kind in word_kinds and t.kind in word_kinds:
                    out.append(" ")
            if t.kind == TK.STRING_LIT:
                out.append(f'"{t.value}"')
            elif t.kind == TK.CHAR_LIT:
                out.append(f"'{t.value}'")
            else:
                out.append(t.value)
        return "".join(out)

    def _capture_balanced(self, open_kind: "TK", close_kind: "TK") -> str:
        """Does:    consumes tokens up to the matching close delimiter, balancing nested pairs, and
                 returns the text between (Bug #22).
        When:    decl_class (a field's FOREIGN_TYPE (...)) and
                 decl_toplevel.parse_foreign_type_bind_decl, after the opening `(`.
        Expects: open_kind, close_kind: the delimiter pair; the opening one is already consumed.
        Returns: the reconstructed text between the delimiters, stripped, without the closing
                 delimiter.
        Mutates: self.pos: advanced past the matching close.
        Fails:   never quietly.
        Errors:  E1156 through report_error, which stops the pass, so the build fails, when EOF
                 comes first; then a SyntaxError.
        """
        depth = 1
        captured: list["Token"] = []
        while True:
            tk = self.peek()
            if tk.kind == TK.EOF:
                if ces._ces:
                    ces._ces.report_error(
                        1156, self.source_file, tk.line, getattr(tk, "col", 0), at=tk
                    )
                raise SyntaxError(
                    f"Line {tk.line}: unterminated FOREIGN block — expected {close_kind.value}."
                )
            if tk.kind == open_kind:
                depth += 1
                captured.append(self.advance())
                continue
            if tk.kind == close_kind:
                depth -= 1
                if depth == 0:
                    self.advance()  # consume the matching close
                    break
                captured.append(self.advance())
                continue
            captured.append(self.advance())
        return self._render_tokens_verbatim(captured).strip()

    def _consume_open_paren(self) -> bool:
        """Does:    consumes an optional `(` after a control-flow keyword (Bug #10).
        When:    parse_for, parse_loop_stmt and parse_synchronized, right after their keyword.
        Expects: nothing; the keyword is consumed.
        Returns: True when a `(` was consumed, and the caller must then `expect(RPAREN)` before the
                 block; False otherwise.
        Mutates: self.pos: advanced past the `(` when there is one.
        Fails:   never.
        Errors:  never.

        The conditional keywords (IF, WHILE, UNTIL, DO/WHILE, DO/UNTIL) do not use this: they go
        through _parse_control_flow_cond, which applies the §Control Flow compound-paren rule.
        """
        if self.peek().kind == TK.LPAREN:
            self.advance()
            return True
        return False

    # BinaryExpr.op strings for the boolean operators that trigger the
    # compound-paren rule. AND lowers to "&&" and OR lowers to "||" at parse
    # time; the bitwise booleans keep their keyword name.
    _COMPOUND_BOOL_OPS = frozenset({"&&", "||", "XOR", "BAND", "BOR", "BXOR"})

    def _validate_compound_paren_rule(self, cond) -> bool:
        """Does:    enforces the §Control Flow compound-paren rule on a parsed condition.
        When:    _parse_control_flow_cond, right after it parses the condition.
        Expects: cond: the condition expression.
        Returns: True when the condition's top level is itself a boolean operator (AND / OR / XOR /
                 BAND / BOR / BXOR), which tells the caller it is the compound form; False
                 otherwise.
        Mutates: nothing.
        Fails:   never quietly.
        Errors:  E1091, fatal, so the build fails, when a boolean operator has an operand that is a
                 BinaryExpr or UnaryExpr of a different operator and was not parenthesised; then a
                 SyntaxError. Reported at column 0.

        The rule disambiguates precedence between boolean operators and embedded comparison or
        arithmetic. Atomic operands (a name, a literal, a field access, a method call) need no wrap.
        A same-operator chain is associative (`A AND B AND C` reads as a flat 3-way AND), so the
        inner pair needs no wrap of its own. Outer parens around the whole compound are optional.
        The walk goes through boolean BinaryExprs and through UnaryExpr (`NOT (x AND y)` checks the
        inner `x AND y`), never into call arguments or field accesses.
        """
        from compiler.common.ast_nodes import BinaryExpr, UnaryExpr

        def walk(e) -> None:
            """Does:    walks a condition's boolean structure, checking each operand of a boolean
                     operator.
            When:    _validate_compound_paren_rule, from the condition's root; itself, recursively.
            Expects: e: an expression node.
            Returns: nothing.
            Mutates: nothing.
            Fails:   never quietly; any node that is not a boolean BinaryExpr or a UnaryExpr is a
                     leaf.
            Errors:  E1091, fatal, so the build fails, for an unparenthesised mixed-operator
                     operand, at the operand's line (else the current token's); then a SyntaxError.
            """
            if isinstance(e, BinaryExpr) and e.op in self._COMPOUND_BOOL_OPS:
                for side, operand in (("left", e.left), ("right", e.right)):
                    # Same-op chain: AND-chains and OR-chains are
                    # associative, so flatten — descend without demanding
                    # the inner same-op pair carry its own paren-wrap.
                    # (If the inner is already paren-wrapped that's fine
                    # too; it falls through the same-op branch and lands
                    # on the atomic/needs-wrap check below as paren=True.)
                    is_same_op_chain = (
                        isinstance(operand, BinaryExpr)
                        and operand.op == e.op
                        and not getattr(operand, "was_parenthesized", False)
                    )
                    if is_same_op_chain:
                        walk(operand)
                        continue
                    # Atomic operands (Ident, literals, FieldAccess,
                    # MethodCallExpr, etc.) introduce no precedence
                    # ambiguity — only operands that are themselves a
                    # different-op BinaryExpr or UnaryExpr do.
                    needs_wrap = isinstance(operand, (BinaryExpr, UnaryExpr))
                    if needs_wrap and not getattr(operand, "was_parenthesized", False):
                        line = getattr(operand, "line", None) or self.peek().line
                        if ces._ces:
                            ces._ces.report_fatal(1091, self.source_file, line, 0)
                        raise SyntaxError(
                            f"Line {line}: compound condition: non-atomic "
                            f"clause must be paren-wrapped. {side.capitalize()} "
                            f"operand of `{e.op}` is not paren-wrapped. "
                            f"See ENVZN_CONSTITUTION.md §Control Flow."
                        )
                    walk(operand)
            elif isinstance(e, UnaryExpr):
                walk(e.expr)
            # Other expression types are leaves for this rule.

        walk(cond)
        return isinstance(cond, BinaryExpr) and cond.op in self._COMPOUND_BOOL_OPS

    def _parse_control_flow_cond(self, marker_keyword: str | None):
        """Does:    parses the condition of IF / ELSE IF, WHILE, UNTIL or a DO-loop tail, applying
                 the compound-paren rule and the marker-keyword requirement.
        When:    parse_if and its ELSE IF ("THEN"), parse_while and parse_until_loop ("DO"),
                 parse_do_while's WHILE / UNTIL tail (None).
        Expects: marker_keyword: "THEN", "DO", or None for a DO-loop tail, where the leading WHILE /
                 UNTIL is itself the marker.
        Returns: the condition expression.
        Mutates: self.pos: advanced past the condition and the marker, when present.
        Fails:   never quietly.
        Errors:  E1090, fatal, so the build fails, when a bare simple condition (no outer parens,
                 no top-level boolean operator) is not followed by the marker; then a SyntaxError.
                 E1091 through _validate_compound_paren_rule; parse_expr's diagnostics propagate.

        The marker is mandatory in the bare simple form and optional in the paren-leading and
        compound forms; it is consumed whenever it appears.
        """
        cond = self.parse_expr()
        is_compound = self._validate_compound_paren_rule(cond)

        if marker_keyword is None:
            return cond

        is_paren_leading = getattr(cond, "was_parenthesized", False)
        if not is_paren_leading and not is_compound:
            # Bare simple — marker required.
            tok = self.peek()
            if not (tok.kind == TK.KEYWORD and tok.value == marker_keyword):
                if ces._ces:
                    ces._ces.report_fatal(1090, self.source_file, tok.line, 0, at=tok)
                raise SyntaxError(
                    f"Line {tok.line}: bare simple condition requires "
                    f"`{marker_keyword}` keyword before `{{`. Either wrap "
                    f"the condition in parens or insert `{marker_keyword}`. "
                    f"See ENVZN_CONSTITUTION.md §Control Flow."
                )
            self.advance()
        else:
            # Marker optional in paren-leading and compound forms.
            if self.peek().kind == TK.KEYWORD and self.peek().value == marker_keyword:
                self.advance()
        return cond

    def parse_hotloop(self):
        """Does:    parses `HOTLOOP FOR ... { }` / `HOTLOOP WHILE ... { }`, the
                 bounds-check-hoisting loop (I.H), and marks the loop `hot`.
        When:    _parse_keyword_leading_stmt, on HOTLOOP.
        Expects: nothing; the cursor is at HOTLOOP.
        Returns: the ForStmt, CStyleForStmt, WhileStmt or NdForEachStmt, with `hot` set.
        Mutates: self.pos: advanced past the loop.
        Fails:   never quietly.
        Errors:  E1149, fatal, so the build fails: situation not_a_loop when FOR or WHILE does not
                 follow immediately, not_counted when the FOR is a FOR-IN; then a SyntaxError.
                 parse_for's and parse_while's diagnostics propagate.

        The analyzer proves each affine array access in range once, up front, and the body runs
        unchecked. HOTLOOP is a suggestion (I.H.iii(f), 2026-10-09): one the analyzer cannot prove
        keeps its checks rather than failing, so the floor is kept either way. It applies to a
        counted loop, or to the N-D coordinate iterator `FOR (i, j) IN g` (2026-09-24, D5 of
        proven-at-elision-design.md), whose bounds ARE the extents. E1149 is the one HOTLOOP error
        left.
        """
        hot_tok = self.expect(TK.KEYWORD, "HOTLOOP")
        nxt = self.peek()
        if not (nxt.kind == TK.KEYWORD and nxt.value in ("FOR", "WHILE")):
            if ces._ces:
                ces._ces.report_fatal(
                    1149,
                    self.source_file,
                    hot_tok.line,
                    getattr(hot_tok, "col", 0),
                    at=hot_tok,
                    situation="not_a_loop",
                )
            raise SyntaxError(
                f"Line {hot_tok.line}: HOTLOOP must be immediately followed by FOR or WHILE."
            )
        loop = self.parse_for() if nxt.value == "FOR" else self.parse_while()
        if not isinstance(loop, (ForStmt, CStyleForStmt, WhileStmt, NdForEachStmt)):
            if ces._ces:
                ces._ces.report_fatal(
                    1149,
                    self.source_file,
                    hot_tok.line,
                    getattr(hot_tok, "col", 0),
                    at=hot_tok,
                    situation="not_counted",
                )
            raise SyntaxError(
                f"Line {hot_tok.line}: HOTLOOP applies to a counted FOR "
                f"(`i = 0 UNTIL n`, or the C-style form), a WHILE, or the N-D "
                f"coordinate walk `FOR (i, j) IN g` — not FOR-IN / FOREACH "
                f"(there is no index range to hoist)."
            )
        loop.hot = True
        return loop

    # #69 LABEL — the statements it may prefix. Every loop form plus a bare
    # block (Brian re-confirmed the full set 2026-08-18): a loop that can be
    # BREAK-ed normally but not labelled would be an inconsistency a developer
    # hits by accident, and the bare block is the early-exit ladder that replaces
    # C's `goto cleanup`. FOREACH is absent because it was withdrawn (#68).
    _LABELLABLE = ("LOOP", "REPEAT", "FOR", "WHILE", "UNTIL", "DO")

    def parse_label_stmt(self):
        """Does:    parses `LABEL <name> <loop-or-block>` and sets `.label` on the statement, so
                 `BREAK <name>` / `CONTINUE <name>` can target it (#69, I.H.iii(e)).
        When:    _parse_keyword_leading_stmt, on LABEL.
        Expects: nothing; the cursor is at LABEL.
        Returns: the loop statement (LOOP, REPEAT, FOR, WHILE, UNTIL or DO), or a BlockStmt for a
                 bare `{ }`, with `label` set.
        Mutates: self.pos: advanced past the statement. self._label_stack: the name is pushed for
                 the statement's extent and popped after, also on a raise.
        Fails:   never quietly.
        Errors:  E4039 through report_error, which stops the pass, so the build fails: when no name
                 follows LABEL, or (situation not_labellable) when no loop keyword or `{` follows
                 the name; then a SyntaxError. The loop parsers' diagnostics propagate.

        The shape follows HOTLOOP: the following statement parses normally, so the common case gains
        no wrapper and no indentation. The label stack is what lets the analyzer resolve a jump to a
        lexically enclosing label. Only BREAK can target a labelled bare block (rule 6: there is no
        "top" to CONTINUE to).
        """
        self.expect(TK.KEYWORD, "LABEL")
        name_tok = self.peek()
        if name_tok.kind != TK.IDENT:
            if ces._ces:
                ces._ces.report_error(
                    4039, self.source_file, name_tok.line, getattr(name_tok, "col", 0), at=name_tok
                )
            raise SyntaxError(
                f"Line {name_tok.line}: LABEL needs a name — `LABEL <name> <loop or block>`."
            )
        name = self.advance().value

        nxt = self.peek()
        is_block = nxt.kind == TK.LBRACE
        if not is_block and not (nxt.kind == TK.KEYWORD and nxt.value in self._LABELLABLE):
            if ces._ces:
                ces._ces.report_error(
                    4039,
                    self.source_file,
                    nxt.line,
                    getattr(nxt, "col", 0),
                    at=nxt,
                    situation="not_labellable",
                )
            raise SyntaxError(
                f"Line {nxt.line}: LABEL prefixes a loop or a block — "
                f"LOOP / REPEAT / FOR / WHILE / UNTIL / DO, or `{{`."
            )

        self._label_stack.append(name)
        try:
            if is_block:
                # A labelled BARE BLOCK. BlockStmt is a real statement, so the
                # body parses through the ordinary path; only BREAK can target it
                # (rule 6 — there is no "top" to CONTINUE to).
                stmt = BlockStmt(self.parse_block(scope_kind="LABEL block"))
            elif nxt.value == "LOOP":
                stmt = self.parse_loop_stmt()
            elif nxt.value == "REPEAT":
                stmt = self.parse_repeat()
            elif nxt.value == "FOR":
                stmt = self.parse_for()
            elif nxt.value == "WHILE":
                stmt = self.parse_while()
            elif nxt.value == "UNTIL":
                stmt = self.parse_until_loop()
            else:
                stmt = self.parse_do_while()
        finally:
            self._label_stack.pop()

        stmt.label = name
        return stmt

    def parse_while(self) -> WhileStmt:
        """Does:    parses `WHILE cond DO { body }`.
        When:    _parse_keyword_leading_stmt, on WHILE; parse_hotloop and parse_label_stmt.
        Expects: nothing; the cursor is at WHILE.
        Returns: a WhileStmt.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored.
        Fails:   never quietly.
        Errors:  W10019, a warning, when the condition is a boolean literal (the loop runs forever
                 or never). _parse_control_flow_cond's, _enter_loop's and parse_block's diagnostics
                 propagate.
        """
        while_tok = self.expect(TK.KEYWORD, "WHILE")
        cond = self._parse_control_flow_cond("DO")
        # 10019: WHILE/UNTIL with a constant boolean — loop runs forever or never.
        if ces._ces and isinstance(cond, BoolLit):
            ces._ces.report_warning(10019, self.source_file, while_tok.line, 0, at=while_tok)
        self._enter_loop()
        try:
            body = self.parse_block(scope_kind="WHILE body")
        finally:
            self._exit_loop()
        return WhileStmt(cond, body)

    def parse_synchronized(self) -> SynchronizedStmt:
        # Bug #38: SYNCHRONIZED <mutex-expr> { body }.
        # The mutex-expression evaluates to a Mutex (or REFERENCE Mutex)
        # whose `native` _cxxmutex field becomes the std::lock_guard target
        # at emit time. Body parses as a normal block; not a loop, so no
        # _enter_loop / _exit_loop guard.
        """Does:    parses `SYNCHRONIZED <mutex-expr> { body }`, with optional parens around the
                 expression (Bug #38).
        When:    _parse_keyword_leading_stmt, on SYNCHRONIZED.
        Expects: nothing; the cursor is at SYNCHRONIZED.
        Returns: a SynchronizedStmt of the mutex expression and the body.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_expr's and parse_block's diagnostics propagate.

        The expression evaluates to a Mutex (or REFERENCE Mutex) whose `native` _cxxmutex field
        becomes the std::lock_guard target at emit time. Not a loop, so the loop depth is untouched.
        """
        self.expect(TK.KEYWORD, "SYNCHRONIZED")
        had_paren = self._consume_open_paren()
        mutex_expr = self.parse_expr()
        if had_paren:
            self.expect(TK.RPAREN)
        body = self.parse_block()
        return SynchronizedStmt(mutex_expr, body)

    def parse_concurrent(self) -> ConcurrentStmt:
        # V1 Part H: CONCURRENT { body }. Structured-concurrency scope.
        # The body executes on the calling thread; each PARALLEL { ... }
        # statement within the body spawns a task. On block exit, every
        # spawned task has joined or been cancelled. First-task failure
        # cancels siblings and propagates. Spec at
        # ENVZN_CONSTITUTION.md §12 + §28.6.
        """Does:    parses `CONCURRENT { body }`, a structured-concurrency scope (V1 Part H).
        When:    _parse_keyword_leading_stmt, on CONCURRENT.
        Expects: nothing; the cursor is at CONCURRENT.
        Returns: a ConcurrentStmt, spanned from the keyword.
        Mutates: self.pos: advanced past the block.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_block's diagnostics propagate.

        The body runs on the calling thread; each PARALLEL { ... } inside it spawns a task, and on
        block exit every task has joined or been cancelled. The first task failure cancels its
        siblings and propagates (ENVZN_CONSTITUTION.md §12 + §28.6).
        """
        tok = self.expect(TK.KEYWORD, "CONCURRENT")
        body = self.parse_block()
        return self.spanned(ConcurrentStmt(body), tok)

    def parse_unsafe_block(self) -> "UnsafeStmt":
        # V1 Part E: `UNSAFE { body }`. A compile-time gate — the body
        # emits as a plain C++ scope. Every read of an UNSAFE.HANDLE value
        # or a FOREIGN_TYPE-struct field must sit inside one (E3036).
        """Does:    parses `UNSAFE { body }` (V1 Part E).
        When:    _parse_keyword_leading_stmt, on UNSAFE followed by `{`.
        Expects: nothing; the cursor is at UNSAFE.
        Returns: an UnsafeStmt, spanned from the keyword.
        Mutates: self.pos: advanced past the block.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_block's diagnostics propagate.

        A compile-time gate: the body emits as a plain C++ scope, and every read of an UNSAFE.HANDLE
        value or a FOREIGN_TYPE-struct field must sit inside one (E3036).
        """
        tok = self.expect(TK.KEYWORD, "UNSAFE")
        body = self.parse_block()
        return self.spanned(UnsafeStmt(body), tok)

    def parse_concurrent_detached(self) -> ConcurrentStmt:
        # V1 Part H.2.6 (2026-05-27): DETACHED CONCURRENT is deferred to V2.
        # The DETACHED keyword stays reserved so user code can't rebind the
        # name; the parser rejects any use with a V2-reserved diagnostic so
        # the surface is visible even though the semantics aren't lifted.
        """Does:    rejects `DETACHED CONCURRENT`, which is reserved for V2 (V1 Part H.2.6,
                 2026-05-27).
        When:    _parse_keyword_leading_stmt, on DETACHED.
        Expects: nothing; the cursor is at DETACHED.
        Returns: never.
        Mutates: self.pos: advanced past DETACHED.
        Fails:   never returns.
        Errors:  E4109, fatal, so the build fails; then a SyntaxError (the only error without a CES
                 engine).

        DETACHED stays reserved so user code cannot rebind the name, and the surface is visible even
        though the semantics are not lifted.
        """
        tok = self.expect(TK.KEYWORD, "DETACHED")
        if ces._ces:
            ces._ces.report_fatal(4109, self.source_file, tok.line, getattr(tok, "col", 0), at=tok)
        raise SyntaxError(
            f"Line {tok.line}: `DETACHED CONCURRENT` is reserved for V2. "
            f"Every task in V1 is bound to a structured `CONCURRENT {'{ … }'}` "
            f"scope; the escape-hatch for tasks that outlive their parent "
            f"scope ships in V2. [E4109]"
        )

    def parse_parallel(self) -> ParallelStmt:
        # V1 Part H.2.6 (2026-05-27): PARALLEL { body } task-launch statement.
        # Only legal inside a (transitively) enclosing CONCURRENT block —
        # the analyzer enforces this with E4105. The body runs as a task
        # on a new OS thread; the spawned task registers with the
        # innermost enclosing CONCURRENT scope (flat join model). Spec at
        # ENVZN_CONSTITUTION.md §12.
        """Does:    parses `PARALLEL { body }`, a task launch (V1 Part H.2.6, 2026-05-27).
        When:    _parse_keyword_leading_stmt, on PARALLEL.
        Expects: nothing; the cursor is at PARALLEL.
        Returns: a ParallelStmt, spanned from the keyword.
        Mutates: self.pos: advanced past the block.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_block's diagnostics propagate.

        Legal only inside an enclosing CONCURRENT block, which the analyzer enforces (E4105). The
        body runs as a task on a new OS thread and registers with the innermost CONCURRENT scope
        (flat join model, ENVZN_CONSTITUTION.md §12).
        """
        tok = self.expect(TK.KEYWORD, "PARALLEL")
        body = self.parse_block()
        return self.spanned(ParallelStmt(body), tok)

    def parse_for(self) -> "ForStmt | ForInStmt | CStyleForStmt | NdForEachStmt":
        """Does:    parses every FOR form: the range `FOR i = lo TO|UNTIL hi [STEP s]`,
                 `FOR x IN c`, the N-D coordinate walk `FOR (i, j) IN g` (#31), and the C-style
                 `FOR T i = init; cond; step` (Bug #10), each with optional parens.
        When:    _parse_keyword_leading_stmt, on FOR; parse_hotloop and parse_label_stmt.
        Expects: nothing; the cursor is at FOR.
        Returns: a ForStmt (exclusive for UNTIL, step or None), a ForInStmt, an NdForEachStmt, or
                 the CStyleForStmt from _parse_cstyle_for.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored.
        Fails:   never quietly.
        Errors:  E5009 for FOR IN over a scalar literal, E5022 over a String literal, E1022 when
                 neither IN nor `=` follows the loop variable, E4025 when integer-constant bounds
                 and STEP count in opposite directions; each fatal, so the build fails. A
                 SyntaxError from expect; parse_expr's, _enter_loop's and parse_block's
                 diagnostics propagate.

        The C-style form is told apart by its second token: a range or IN form has `=` or IN after
        the variable, the C-style form has the variable name after a type.
        """
        for_tok = self.expect(TK.KEYWORD, "FOR")
        had_paren = self._consume_open_paren()  # Bug #10: optional parens
        # Bug #10: disambiguate C-style FOR `FOR <typeref> <ident> = ...; ...; ...`
        # from range/in form `FOR <ident> = ...` / `FOR <ident> IN ...`. The
        # first token after FOR (and any optional `(`) is either a typeref or a
        # var name; we look at the second token to decide. Range/in forms have
        # `=` or `IN` at position 2; C-style has IDENT (the var name).
        nxt2 = self.peek_ahead(1)
        is_cstyle = self.peek().kind in (TK.IDENT, TK.KEYWORD) and nxt2.kind == TK.IDENT
        if is_cstyle:
            return self._parse_cstyle_for(for_tok, had_paren)
        var = self.expect(TK.IDENT).value
        # #31 dense N-D coordinate iterator `FOR (i, j) IN grid` — a comma after
        # the first loop var marks the multi-coordinate form (one var per axis,
        # walked column-major). The leading `(` was eaten as the optional Bug-#10
        # paren; close it here before `IN`.
        if self.peek().kind == TK.COMMA:
            coords = [var]
            while self.peek().kind == TK.COMMA:
                self.advance()
                coords.append(self.expect(TK.IDENT).value)
            if had_paren:
                self.expect(TK.RPAREN)
            self.expect(TK.KEYWORD, "IN")
            nd_receiver = self.parse_expr()
            self._enter_loop()
            try:
                nd_body = self.parse_block()
            finally:
                self._exit_loop()
            return NdForEachStmt(coords, nd_receiver, nd_body)
        if self.peek().kind == TK.KEYWORD and self.peek().value == "IN":
            in_tok = self.advance()
            iterable = self.parse_expr()
            if had_paren:
                self.expect(TK.RPAREN)
            # 5009: FOR IN with literal scalar — non-iterable.
            if ces._ces and isinstance(iterable, (*INTEGER_LITERALS, BoolLit, CharLit)):
                ces._ces.report_fatal(
                    5009, self.source_file, in_tok.line, getattr(in_tok, "col", 0), at=in_tok
                )
            # 5022: FOR IN with literal String — String not iterable in FOR IN.
            if ces._ces and isinstance(iterable, StringLit):
                ces._ces.report_fatal(
                    5022, self.source_file, in_tok.line, getattr(in_tok, "col", 0), at=in_tok
                )
            self._enter_loop()
            try:
                body = self.parse_block()
            finally:
                self._exit_loop()
            return ForInStmt(var, iterable, body)
        # 1022: invalid FOR loop syntax — after FOR <ident>, must be IN or `=`.
        if ces._ces and self.peek().kind != TK.ASSIGN:
            ces._ces.report_fatal(
                1022,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        self.expect(TK.ASSIGN)
        from_expr = self.parse_expr()
        if self.peek().kind == TK.KEYWORD and self.peek().value == "UNTIL":
            self.advance()
            exclusive = True
        else:
            self.expect(TK.KEYWORD, "TO")
            exclusive = False
        to_expr = self.parse_expr()
        step = None
        step_line = self.peek().line
        if self.peek().kind == TK.KEYWORD and self.peek().value == "STEP":
            step_line = self.peek().line
            self.advance()
            step = self.parse_expr()
        # Subgroup 9 (4025): STEP direction must match counting direction
        # when from/to/step are all integer constants. We treat
        # `IntLit(n)` as `n` and `UnaryExpr("-", IntLit(n))` as `-n`.
        if ces._ces and step is not None:

            def _int_const(e):
                """Does:    reads an expression as an integer constant: an integer literal, or `-`
                         applied to one.
                When:    parse_for, on the bounds and STEP of a range FOR, for the E4025 direction
                         check.
                Expects: e: a parsed expression.
                Returns: the integer value; None for anything else or a literal whose value does not
                         convert.
                Mutates: nothing.
                Fails:   returns None for a non-constant.
                Errors:  never.
                """
                if isinstance(e, INTEGER_LITERALS):
                    try:
                        return int(e.value)
                    except (TypeError, ValueError):
                        return None
                if (
                    isinstance(e, UnaryExpr)
                    and e.op == "-"
                    and isinstance(e.expr, INTEGER_LITERALS)
                ):
                    try:
                        return -int(e.expr.value)
                    except (TypeError, ValueError):
                        return None
                return None

            _f = _int_const(from_expr)
            _t = _int_const(to_expr)
            _s = _int_const(step)
            if _f is not None and _t is not None and _s is not None:
                if (_f < _t and _s <= 0) or (_f > _t and _s >= 0):
                    ces._ces.report_fatal(4025, self.source_file, step_line, 0)
        if had_paren:
            self.expect(TK.RPAREN)
        self._enter_loop()
        try:
            body = self.parse_block()
        finally:
            self._exit_loop()
        return ForStmt(var, from_expr, to_expr, body, exclusive, step)

    def _parse_cstyle_for(self, for_tok, had_paren: bool) -> CStyleForStmt:
        """Does:    parses the C-style `FOR <type> <name> = <init>; <cond>; <step> { body }`
                 (Bug #10).
        When:    parse_for, once the second token after FOR shows a typed declaration.
        Expects: for_tok: the FOR token, whose line the header must stay on. had_paren: True when
                 parse_for consumed a `(` after FOR.
        Returns: a CStyleForStmt of the init VarDecl, the condition, the step statement and the
                 body.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored.
        Fails:   never quietly.
        Errors:  E1022, fatal, so the build fails, when any header token (init, condition, step,
                 both `;`) leaves the FOR line; then a SyntaxError. parse_vardecl's, parse_expr's,
                 parse_stmt's and parse_block's diagnostics propagate.

        The init clause is a typed declaration; the step is a statement (an assignment or `++` /
        `--`).
        """
        line = for_tok.line

        def _check_same_line(label: str):
            """Does:    checks that the next token is still on the FOR line.
            When:    _parse_cstyle_for, after each part of the header.
            Expects: label: which header position this is; not used in the message.
            Returns: nothing.
            Mutates: nothing.
            Fails:   does nothing when the token is on the FOR line.
            Errors:  E1022, fatal, so the build fails, otherwise; then a SyntaxError.
            """
            t = self.peek()
            if t.line != line:
                if ces._ces:
                    ces._ces.report_fatal(
                        1022,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        detail="C-style FOR header must fit on one source line",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: C-style FOR header must fit on one source line "
                    f"(FOR keyword on line {line}). Split init/cond/step onto "
                    f"a single line or use the range form `FOR i = lo TO hi`."
                )

        # Init: typed declaration with initializer.
        init = self.parse_vardecl()
        _check_same_line("after init")
        self.expect(TK.SEMICOLON)
        _check_same_line("after first semicolon")
        cond = self.parse_expr()
        _check_same_line("after condition")
        self.expect(TK.SEMICOLON)
        _check_same_line("after second semicolon")
        step = self.parse_stmt()
        _check_same_line("after step")
        if had_paren:
            self.expect(TK.RPAREN)
        self._enter_loop()
        try:
            body = self.parse_block()
        finally:
            self._exit_loop()
        return CStyleForStmt(init, cond, step, body)

    def parse_assert(self) -> AssertStmt:
        """Does:    parses `ASSERT(<cond>) => <msg>` and the always-on `ASSERT!(<cond>) => <msg>`
                 (Bug #14 / #4).
        When:    _parse_keyword_leading_stmt, on ASSERT or ASSERT!.
        Expects: nothing; the cursor is at ASSERT or ASSERT!.
        Returns: an AssertStmt of the condition, the message and the keyword's line; `always_on`
                 set for ASSERT!.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E1150, fatal, so the build fails: situation multiline_condition when a token of
                 the parenthesised condition leaves the keyword's line, missing_message when `=>`
                 does not follow the `)`; then a SyntaxError. SyntaxError from expect; parse_expr's
                 diagnostics propagate.

        Both forms halt on failure; ASSERT! survives `-prod`, plain ASSERT is stripped under
        `-prod`. The message may begin on a continuation line.
        """
        assert_tok = self.advance()  # ASSERT or ASSERT! (guaranteed by dispatch)
        always_on = assert_tok.value == "ASSERT!"
        line = assert_tok.line
        self.expect(TK.LPAREN)
        # Single-line condition: every token from here through the matching
        # RPAREN must share `line`. Walk the token stream tracking paren depth.
        depth = 1
        scan_pos = self.pos
        while scan_pos < len(self.tokens):
            tk = self.tokens[scan_pos]
            if tk.kind == TK.LPAREN:
                depth += 1
            elif tk.kind == TK.RPAREN:
                depth -= 1
                if depth == 0:
                    break
            if tk.line != line:
                if ces._ces:
                    ces._ces.report_fatal(
                        1150,
                        self.source_file,
                        tk.line,
                        getattr(tk, "col", 0),
                        situation="multiline_condition",
                        at=tk,
                    )
                raise SyntaxError(
                    f"Line {tk.line}: ASSERT condition must fit on one source "
                    f"line (ASSERT keyword on line {line}). Move the condition "
                    f"onto a single line; only the message after `=>` may continue."
                )
            scan_pos += 1
        cond = self.parse_expr()
        self.expect(TK.RPAREN)
        if self.peek().kind != TK.FAT_ARROW:
            t = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1150,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    situation="missing_message",
                    at=t,
                )
            raise SyntaxError(
                f"Line {t.line}: ASSERT requires `=> <message>` after the "
                f"parenthesized condition. Got `{t.value!r}`."
            )
        self.advance()  # consume =>
        message = self.parse_expr()
        return AssertStmt(cond, message, line, always_on=always_on)

    def parse_unreachable(self) -> "UnreachableStmt":
        """Does:    parses `UNREACHABLE!` with an optional `=> <message>` (#4).
        When:    _parse_keyword_leading_stmt, on UNREACHABLE!.
        Expects: nothing; the cursor is at UNREACHABLE!.
        Returns: an UnreachableStmt of the message (or None) and the keyword's line.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_expr's diagnostics propagate.

        The always-on, unconditional, diverging impossible-marker: it halts, and the analyzer treats
        it as a CFG terminator (it satisfies definite-return and exhaustiveness in a branch that
        cannot produce a value).
        """
        tok = self.expect(TK.KEYWORD, "UNREACHABLE!")
        message = None
        if self.peek().kind == TK.FAT_ARROW:
            self.advance()  # consume =>
            message = self.parse_expr()
        return UnreachableStmt(message, tok.line)

    def parse_snapshot(self) -> "SnapshotStmt":
        """Does:    parses a bare `SNAPSHOT` statement (§28.7).
        When:    _parse_keyword_leading_stmt, on SNAPSHOT.
        Expects: nothing; the cursor is at SNAPSHOT.
        Returns: a SnapshotStmt carrying the keyword's line and the source file.
        Mutates: self.pos: advanced past SNAPSHOT.
        Fails:   never quietly.
        Errors:  SyntaxError from expect.

        The emitter renders the in-scope variables at this location, gated on `-debug`.
        """
        tok = self.expect(TK.KEYWORD, "SNAPSHOT")
        return SnapshotStmt(source_line=tok.line, source_file=self.source_file)

    def parse_stacktrace(self) -> "StacktraceStmt":
        """Does:    parses a bare `STACKTRACE` statement (§28.7).
        When:    _parse_keyword_leading_stmt, on STACKTRACE.
        Expects: nothing; the cursor is at STACKTRACE.
        Returns: a StacktraceStmt carrying the keyword's line and the source file.
        Mutates: self.pos: advanced past STACKTRACE.
        Fails:   never quietly.
        Errors:  SyntaxError from expect.

        The emitter prints the call chain from the `-debug`-only shadow stack at this location,
        gated on `-debug`.
        """
        tok = self.expect(TK.KEYWORD, "STACKTRACE")
        return StacktraceStmt(source_line=tok.line, source_file=self.source_file)

    # DEAD-CANDIDATE 2026-08-18 (#67) — dead from birth. Written to be called by
    # each loop parser before its block, then superseded IN THE SAME CHANGE by the
    # `parse_block` choke-point guard below, which covers every loop with one site.
    # Never called, and it was one of the reporter sites that raised the #15 span
    # ratchet. Commented out rather than deleted per the never-delete rule.
    # def _reject_with_index(self, kw: str) -> None:
    #     t = self.peek()
    #     if t.kind == TK.KEYWORD and t.value == "WITH":
    #         if ces._ces:
    #             ces._ces.report_error(4034, self.source_file, t.line,
    #                                   getattr(t, "col", 0), at=t,
    #                                   detail=f"`WITH INDEX` cannot be attached to {kw}")
    #         raise SyntaxError(
    #             f"Line {t.line}: `WITH INDEX` belongs to LOOP only, not to {kw}. "
    #             f"Write `LOOP <element> IN <collection> WITH INDEX <index>`.")

    def parse_loop_stmt(self) -> "ForInStmt":
        """Does:    parses LOOP's one form, `LOOP <element> IN <collection> WITH INDEX <index> { }`
                 (#67, 2026-08-18), with optional parens around the header.
        When:    _parse_keyword_leading_stmt, on LOOP; parse_label_stmt.
        Expects: nothing; the cursor is at LOOP.
        Returns: a ForInStmt carrying `index_var`.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored.
        Fails:   never quietly.
        Errors:  E4033 for the comma pair `LOOP i, row IN c`; E1151 for a withdrawn form (situation
                 counter for `LOOP i = 0 TO 10`, iterator_handle for `LOOP it = c->iterator()`,
                 told apart by a TO / UNTIL before the block) or a missing `WITH INDEX` (situation
                 missing_with_index); each through report_error, which stops the pass, so the build
                 fails, then a SyntaxError. parse_expr's and parse_block's diagnostics propagate.

        Both clauses are mandatory (locked rule 1). The element binds as a non-owning REFERENCE and
        the collection is locked against mutation for the body, exactly as `FOR ... IN` does (rule
        2), which is why this returns a ForInStmt rather than a node of its own. The index is a
        zero-based int32 (rule 3), read-only (rule 4, E4032 in analyze), and both names are scoped
        to the block (rule 5). The three prior forms are WITHDRAWN (rule 8): the iterator-handle
        form (gh #158), the bare named for-in, and `LOOP $_ IN` (gh #159, which dies at E1003 in
        the lexer). The comma-pair diagnostic is load-bearing: it is the mitigation for not choosing
        the comma pair, which would spend the multi-bind slot the LOOP v3 zip form needs. Design:
        docs/specifications-implemented/loop-with-index-design.md
        """
        self.expect(TK.KEYWORD, "LOOP")
        had_paren = self._consume_open_paren()
        var_tok = self.peek()
        var = self.expect(TK.IDENT).value

        # The comma-pair guess — `LOOP i, row IN c`. Nine of ten peer languages
        # spell index-with-element this way, so this is the single most likely
        # thing a developer arriving from Go/Python/Rust/Swift/Kotlin will write.
        # The design calls this diagnostic load-bearing: it is the mitigation for
        # deliberately NOT choosing the comma pair (which would spend the
        # multi-bind slot the LOOP v3 zip form needs).
        if self.peek().kind == TK.COMMA:
            t = self.peek()
            if ces._ces:
                ces._ces.report_error(4033, self.source_file, t.line, getattr(t, "col", 0), at=t)
            raise SyntaxError(
                f"Line {t.line}: LOOP does not take a comma pair. Write "
                f"`LOOP <element> IN <collection> WITH INDEX <index>` — the "
                f"index is a trailing modifier, not a second binding."
            )

        if not (self.peek().kind == TK.KEYWORD and self.peek().value == "IN"):
            # `LOOP i = 0 TO 10` (counter) or `LOOP it = c->iterator()` (handle).
            t = self.peek()
            # BOTH withdrawn forms spell `LOOP <ident> =` — the counter
            # (`LOOP i = 0 TO 10`) and the iterator handle
            # (`LOOP it = c->iterator()`) — so the ASSIGN token alone cannot tell
            # them apart, and picking one blind hands half the users the wrong
            # remedy. Look ahead for the range keyword that only a counter has,
            # stopping at the block so a `->iterator()` argument list cannot be
            # mistaken for one.
            situation = "counter"
            if t.kind == TK.ASSIGN:
                situation = "iterator_handle"
                for _k in range(1, 24):
                    _t = self.peek_ahead(_k)
                    if _t.kind in (TK.LBRACE, TK.EOF):
                        break
                    if _t.kind == TK.KEYWORD and _t.value in ("TO", "UNTIL"):
                        situation = "counter"
                        break
            if ces._ces:
                ces._ces.report_error(
                    1151,
                    self.source_file,
                    var_tok.line,
                    getattr(var_tok, "col", 0),
                    at=var_tok,
                    situation=situation,
                )
            # Build the fallback text FIRST and raise once at this level. A raise
            # nested inside a second `if` is invisible to run_diagnostic_protocol
            # CHECK A, which walks one statement list looking for the sanctioned
            # report-then-raise pair — it counted this as an uncoded user-facing
            # failure even though the report above covers both branches.
            _msg = (
                f"Line {t.line}: the LOOP iterator-handle form is withdrawn. "
                f"Hold a kernel iterator and consume `next()` in a WHILE."
                if situation == "iterator_handle"
                else f"Line {t.line}: LOOP is not a counter loop. Use "
                f"`FOR i = lo TO hi` (range) or `FOR T i = init; cond; step`."
            )
            raise SyntaxError(_msg)

        self.advance()  # IN
        iterable = self.parse_expr()
        if had_paren:
            self.expect(TK.RPAREN)

        if not (self.peek().kind == TK.KEYWORD and self.peek().value == "WITH"):
            t = self.peek()
            if ces._ces:
                ces._ces.report_error(
                    1151,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    at=t,
                    situation="missing_with_index",
                )
            raise SyntaxError(
                f"Line {t.line}: LOOP requires a `WITH INDEX <name>` clause. If "
                f"you do not need the position, use `FOR {var} IN ...` instead."
            )
        self.advance()  # WITH
        self.expect(TK.KEYWORD, "INDEX")
        index_var = self.expect(TK.IDENT).value

        self._enter_loop()
        try:
            body = self.parse_block()
        finally:
            self._exit_loop()
        return ForInStmt(var, iterable, body, index_var=index_var)

    # DEAD-CANDIDATE 2026-10-12 FOREACH was withdrawn 2026-08-18 (Constitution
    # I.H.iii(a), grammar `for_in_stmt` note) and is rejected at parse by E1163, so
    # nothing calls this; the whole-corpus coverage trace never entered it.
    # def parse_foreach(self) -> ForEachStmt:
    #     self.expect(TK.KEYWORD, "FOREACH")
    #     had_paren = self._consume_open_paren()  # Bug #10: optional parens
    #     var = self.expect(TK.IDENT).value
    #     self.expect(TK.KEYWORD, "IN")
    #     iterable = self.parse_expr()
    #     if had_paren:
    #         self.expect(TK.RPAREN)
    #     self._enter_loop()
    #     try:
    #         body = self.parse_block()
    #     finally:
    #         self._exit_loop()
    #     return ForEachStmt(var, iterable, body)

    def parse_super_stmt(self) -> SuperInitStmt:
        # Subgroup 9 (4026): SUPER() in a class with no EXTENDS is illegal.
        # Fire before consuming SUPER so the diagnostic points at the keyword.
        """Does:    parses `SUPER(args)`, the call to the parent's INIT.
        When:    _parse_keyword_leading_stmt, on SUPER followed by `(`.
        Expects: nothing; the cursor is at SUPER.
        Returns: a SuperInitStmt of the arguments.
        Mutates: self.pos: advanced past the closing `)`.
        Fails:   never quietly.
        Errors:  E4026, fatal, so the build fails, in a class with no EXTENDS, at the SUPER keyword.
                 SyntaxError from expect; parse_expr's diagnostics propagate.
        """
        _super_tok = self.peek()
        if ces._ces and self._class_extends is None:
            ces._ces.report_fatal(
                4026, self.source_file, _super_tok.line, _super_tok.col, at=_super_tok
            )
        self.expect(TK.KEYWORD, "SUPER")
        self.expect(TK.LPAREN)
        args: list = []
        while self.peek().kind != TK.RPAREN:
            args.append(self.parse_expr())
            if self.peek().kind == TK.COMMA:
                self.advance()
        self.expect(TK.RPAREN)
        return SuperInitStmt(args)

    def parse_until_loop(self) -> UntilStmt:
        """Does:    parses `UNTIL cond DO { body }`.
        When:    _parse_keyword_leading_stmt, on UNTIL; parse_label_stmt.
        Expects: nothing; the cursor is at UNTIL.
        Returns: an UntilStmt.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored.
        Fails:   never quietly.
        Errors:  W10019, a warning, when the condition is a boolean literal (the loop runs forever
                 or never). _parse_control_flow_cond's, _enter_loop's and parse_block's diagnostics
                 propagate.
        """
        until_tok = self.expect(TK.KEYWORD, "UNTIL")
        cond = self._parse_control_flow_cond("DO")
        # 10019: UNTIL with a constant boolean — loop runs forever or never.
        if ces._ces and isinstance(cond, BoolLit):
            ces._ces.report_warning(10019, self.source_file, until_tok.line, 0, at=until_tok)
        self._enter_loop()
        try:
            body = self.parse_block()
        finally:
            self._exit_loop()
        return UntilStmt(cond, body)

    def parse_do_while(self) -> DoWhileStmt:
        """Does:    parses `DO { body } WHILE cond` and `DO { body } UNTIL cond`.
        When:    _parse_keyword_leading_stmt, on DO; parse_label_stmt.
        Expects: nothing; the cursor is at DO.
        Returns: a DoWhileStmt; `negate=True` for the UNTIL tail.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored.
        Fails:   never quietly.
        Errors:  E1030, fatal, so the build fails, for `DO { } REPEAT` (REPEAT is a separate count
                 loop, not a DO terminator). E1123 through _check_continuation_layout for a tail
                 cuddled after a multi-line body (AMB-009). SyntaxError from expect when neither
                 WHILE nor UNTIL follows; _parse_control_flow_cond's diagnostics propagate.
        """
        self.expect(TK.KEYWORD, "DO")
        self._enter_loop()
        try:
            body = self.parse_block()
        finally:
            self._exit_loop()
        if self.peek().kind == TK.KEYWORD and self.peek().value == "UNTIL":
            self._check_continuation_layout(self.peek())  # AMB-009 (DO-loop tail)
            self.advance()
            # Trailing condition — leading WHILE/UNTIL keyword acts as
            # the marker, so no second marker is required.
            cond = self._parse_control_flow_cond(None)
            return DoWhileStmt(body, cond, negate=True)
        # Subgroup 9 (1030): `DO { } REPEAT` — REPEAT is a separate count-loop
        # form, not a DO terminator. Catch this exact malformation before the
        # generic `expect(WHILE)` failure so the user gets the catalog message.
        if ces._ces and self.peek().kind == TK.KEYWORD and self.peek().value == "REPEAT":
            _t = self.peek()
            ces._ces.report_fatal(1030, self.source_file, _t.line, _t.col, at=_t)
        self._check_continuation_layout(self.peek())  # AMB-009 (DO-loop tail)
        self.expect(TK.KEYWORD, "WHILE")
        cond = self._parse_control_flow_cond(None)
        return DoWhileStmt(body, cond, negate=False)

    def parse_repeat(self) -> RepeatStmt:
        """Does:    parses `REPEAT <count> { body }` and the bare infinite loop `REPEAT { body }`
                 (#69).
        When:    _parse_keyword_leading_stmt, on REPEAT; parse_label_stmt.
        Expects: nothing; the cursor is at REPEAT.
        Returns: a RepeatStmt; count None for the infinite form, which lowers to `for (;;)`.
        Mutates: self.pos: advanced past the loop. self._loop_depth: raised for the body, restored,
                 so BREAK / CONTINUE inside it do not trip E4004 / E4005.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_expr's, _enter_loop's and parse_block's diagnostics
                 propagate.

        A count expression can never start with `{`, so one token decides the form. Chosen over a
        new FOREVER keyword so the form costs no surface budget (I.A.g); `LOOP { }` is unavailable
        since #67 made LOOP one form requiring WITH INDEX.
        """
        self.expect(TK.KEYWORD, "REPEAT")
        # #69: `REPEAT { }` with no count is the BARE INFINITE loop. One-token
        # disambiguation — a count expression can never start with `{`. Chosen
        # over a new FOREVER keyword so the form costs no surface budget (I.A.g),
        # and `LOOP { }` is unavailable since #67 made LOOP one form requiring
        # WITH INDEX. Lowers to `for (;;)`.
        count = None if self.peek().kind == TK.LBRACE else self.parse_expr()
        # REPEAT is a loop form per §6 — bump _loop_depth so that BREAK /
        # CONTINUE inside its body don't trip E4004 / E4005. Pairs with the
        # same try/finally pattern FOR/WHILE/LOOP use.
        self._enter_loop()
        try:
            body = self.parse_block(scope_kind="REPEAT body")
        finally:
            self._exit_loop()
        return RepeatStmt(count, body)

    def _parse_type_check_match(self, subject):
        """Does:    desugars a type-check MATCH, `MATCH subj { WHEN IS|IMPLEMENTS [NOT] <Type>: ...
                 DEFAULT: ... }`, into a nested WhenImplementsStmt chain.
        When:    parse_match, when the first arm begins `WHEN IS` or `WHEN IMPLEMENTS`.
        Expects: subject: the parsed MATCH subject; the cursor is just past the `{`.
        Returns: the outermost WhenImplementsStmt. Each arm is one node (one `if constexpr`),
                 spanned from its WHEN to the end of its body; the DEFAULT body, or an empty list,
                 is the innermost ELSE.
        Mutates: self.pos: advanced past the closing `}`.
        Fails:   never quietly.
        Errors:  E1157 when the subject is not a simple variable (V1); E1158 when an arm is not
                 `WHEN IS` / `WHEN IMPLEMENTS` (situation not_is_form) or names no type
                 (not_a_type); each through report_error, which stops the pass, so the build fails,
                 then a SyntaxError. CompilerInvariantError when there are no arms: a compiler bug,
                 never a user error. SyntaxError from expect; parse_typeref's and parse_block's
                 diagnostics propagate.

        An arm may name PRIMITIVE or FOREIGN_TYPE (the categories a type parameter is tested
        against) or a type, bare, scoped (`ENVZN::Shape`) or with `[args]`; the qualifier is kept
        apart from the name (Phase 8 step 4).
        """
        from compiler.common.ast_nodes import VarRef as _VarRef, WhenImplementsStmt as _WIS

        if not isinstance(subject, _VarRef):
            if ces._ces:
                ces._ces.report_error(1157, self.source_file, self.peek().line, 0, at=self.peek())
            raise SyntaxError(
                f"Line {self.peek().line}: a type-check MATCH "
                f"(`WHEN IS`/`WHEN IMPLEMENTS`) requires a simple variable "
                f"subject in V1 — bind the subject to a local first."
            )
        subj = subject.name
        arms: list = []  # (predicate, negated, type_name, type_namespace, type_args, body, span)
        default_body: list = []
        while self.peek().kind != TK.RBRACE:
            if self.peek().kind == TK.KEYWORD and self.peek().value == "DEFAULT":
                self.advance()
                self.expect(TK.COLON)
                default_body = self.parse_block()
                continue
            when_tok = self.expect(TK.KEYWORD, "WHEN")
            ptok = self.peek()
            if ptok.kind == TK.KEYWORD and ptok.value == "IMPLEMENTS":
                self.advance()
                predicate, negated = "IMPLEMENTS", False
            elif ptok.kind == TK.KEYWORD and ptok.value == "IS":
                self.advance()
                predicate, negated = "IS", False
                if self.peek().kind == TK.KEYWORD and self.peek().value == "NOT":
                    self.advance()
                    negated = True
            else:
                if ces._ces:
                    ces._ces.report_error(
                        1158,
                        self.source_file,
                        ptok.line,
                        getattr(ptok, "col", 0),
                        situation="not_is_form",
                        at=ptok,
                    )
                raise SyntaxError(
                    f"Line {ptok.line}: type-check MATCH arms must be "
                    f"`WHEN IS <Type>:` or `WHEN IMPLEMENTS <Iface>:`; "
                    f"got {ptok.value!r}."
                )
            ntok = self.peek()
            type_namespace: str | None = None  # the `Module::` of a scoped type
            # PRIMITIVE, and the shape category FOREIGN_TYPE (a keyword too; ARRAY is
            # an ordinary name): the categories a type parameter is tested against.
            if ntok.kind == TK.KEYWORD and ntok.value in ("PRIMITIVE", "FOREIGN_TYPE"):
                self.advance()
                type_name, type_args = ntok.value, []
            elif ntok.kind == TK.IDENT:
                # bare name / scoped `Module::Type` (e.g. ENVZN::Shape) / `[args]`.
                # The qualifier is kept apart from the name (Phase 8 step 4).
                _tref = self.parse_typeref()
                type_name = _tref.name
                type_namespace = getattr(_tref, "namespace", None) or None
                type_args = list(getattr(_tref, "params", None) or [])
            else:
                if ces._ces:
                    ces._ces.report_error(
                        1158,
                        self.source_file,
                        ntok.line,
                        getattr(ntok, "col", 0),
                        situation="not_a_type",
                        at=ntok,
                    )
                raise SyntaxError(
                    f"Line {ntok.line}: expected a type name or PRIMITIVE "
                    f"after `WHEN {predicate}`; got {ntok.value!r}."
                )
            self.expect(TK.COLON)
            body = self.parse_block()
            # Each arm becomes a WHEN of its own: its span is the arm's, from its
            # `WHEN` to the end of its body (an arm's node had none, so every
            # lowered IrWhenImplements carried no file or line).
            arm_end = self.tokens[self.pos - 1]
            arms.append(
                (
                    predicate,
                    negated,
                    type_name,
                    type_namespace,
                    type_args,
                    body,
                    (when_tok, arm_end),
                )
            )
        self.expect(TK.RBRACE)
        if not arms:
            # UNREACHABLE by construction, so no diagnostic code: parse_match
            # only routes here when the FIRST arm is `WHEN IS` / `WHEN
            # IMPLEMENTS` (stmt_control.py:975), and that arm is appended
            # before the loop can end. A DEFAULT-only MATCH never enters.
            raise ces.CompilerInvariantError(
                "_parse_type_check_match reached the end with no arms; entry "
                "requires a leading WHEN IS / WHEN IMPLEMENTS arm"
            )
        # Nest from the last arm inward; DEFAULT (or empty) is the innermost ELSE.
        else_body: list = default_body
        for predicate, negated, type_name, type_namespace, type_args, body, (t0, t1) in reversed(
            arms
        ):
            node = _WIS(
                subj,
                type_name,
                body,
                else_body,
                interface_name_namespace=type_namespace,
                interface_type_args=type_args,
                predicate=predicate,
                negated=negated,
            )
            for _f, _v in (
                ("line", t0.line),
                ("col", t0.col),
                ("end_line", t1.end_line or t1.line),
                ("end_col", t1.end_col or t1.col),
                ("source_file", self.source_file),
            ):
                if hasattr(node, _f):
                    setattr(node, _f, _v)
            else_body = [node]
        return else_body[0]

    def parse_match(self) -> MatchStmt | ValueMatchStmt:
        """Does:    parses `MATCH subj { ... }` in one of its three forms: type-check (delegated),
                 optional (`WHEN Type name:` arms), or value (enum case / STATUS kind arms).
        When:    _parse_keyword_leading_stmt, on MATCH.
        Expects: nothing; the cursor is at MATCH.
        Returns: the WhenImplementsStmt chain from _parse_type_check_match; a MatchStmt of
                 WhenClauses (its none body always None); or a ValueMatchStmt of WhenValueClauses
                 (its default body always None).
        Mutates: self.pos: advanced past the closing `}`.
        Fails:   never quietly.
        Errors:  E4030, fatal, so the build fails, then a SyntaxError, for the forms REMOVED
                 2026-08-02 (I.H.v.a.i): a MATCH with no subject, `WHEN EMPTY:` / `WHEN NONE:`, and
                 `DEFAULT:` in a value MATCH. E1013, fatal, when an arm's `:` is missing. E2005
                 through report_error in interactive mode only, when the first arm is `WHEN Ident
                 Ident` (the answer A picks the optional form). SyntaxError from expect;
                 _parse_type_check_match's, _parse_when_pattern's and parse_block's diagnostics
                 propagate.

        The optional form is chosen by lookahead at the first arm: `WHEN Foo[T] name` or (outside
        interactive mode) `WHEN Type name`. E4003, W10046 and W10021 retired with the removed forms;
        dereference safety is enforced at the point of use by E2080.
        """
        self.expect(TK.KEYWORD, "MATCH")
        # REMOVED 2026-08-02 (I.H.v.a.i): the subject-less condition role
        # `MATCH { WHEN <cond>: … }`. A bare boolean is not a closed set, so it
        # was never dispatch — it was an IF/ELSE-IF chain wearing MATCH syntax,
        # and it lowered to exactly that. Write it as IF/ELSE IF.
        if self.peek().kind == TK.LBRACE:
            if ces._ces:
                ces._ces.report_fatal(
                    4030,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    at=self.peek(),
                )
            raise SyntaxError(
                f"Line {self.peek().line}: MATCH requires a subject. The "
                f"subject-less condition form was removed — use IF / ELSE IF."
            )

        # Has target expression
        expr = self.parse_expr()
        self.expect(TK.LBRACE)
        # Type-check MATCH: implicit-subject arms `WHEN IS|IMPLEMENTS [NOT]
        # <Type>:` over the match subject — compile-time type checks. Desugar
        # to a nested standalone `WHEN <subj> IS/IMPLEMENTS <Type> { } ELSE { }`
        # chain (WhenImplementsStmt), reusing the standalone lowering. Detected
        # by the first arm beginning `WHEN IS` / `WHEN IMPLEMENTS`.
        if (
            self.peek().kind == TK.KEYWORD
            and self.peek().value == "WHEN"
            and self.peek_ahead(1).kind == TK.KEYWORD
            and self.peek_ahead(1).value in ("IS", "IMPLEMENTS")
        ):
            return self._parse_type_check_match(expr)

        # Peek at the first WHEN to disambiguate optional vs value form
        # Save position for lookahead
        saved_pos = self.pos
        is_optional_form = False
        if self.peek().kind == TK.KEYWORD and self.peek().value == "WHEN":
            self.advance()  # consume WHEN
            # REMOVED 2026-08-02 (I.H.v.a.i): `WHEN EMPTY:` no longer marks the
            # optional form. Absence is tested at the point of USE by E2080 /
            # `IS VALID`, not by branch shape.
            if self.peek().kind == TK.IDENT and self.peek_ahead(1).kind == TK.LBRACKET:
                # Generic-typed pattern: `WHEN Foo[T] name:` is also
                # optional form. Skip ahead past the matched brackets to
                # find the bind name.
                _i = 2
                _depth = 1
                while _depth > 0 and self.pos + _i < len(self.tokens):
                    _t = self.tokens[self.pos + _i]
                    if _t.kind == TK.LBRACKET:
                        _depth += 1
                    elif _t.kind == TK.RBRACKET:
                        _depth -= 1
                    _i += 1
                if self.pos + _i < len(self.tokens) and self.tokens[self.pos + _i].kind == TK.IDENT:
                    is_optional_form = True
            elif self.peek().kind == TK.IDENT and self.peek_ahead(1).kind == TK.IDENT:
                ln = self.peek().line
                if ces._ces and ces._ces.is_interactive:
                    self.pos = saved_pos
                    resp = ces._ces.report_error(2005, self.source_file, ln, 0)
                    self.pos = saved_pos
                    is_optional_form = resp == "A"
                else:
                    is_optional_form = True
            self.pos = saved_pos  # restore position

        if is_optional_form:
            # Original optional match form
            when_clauses_opt: list[WhenClause] = []
            none_body: list[Stmt] | None = None
            while self.peek().kind != TK.RBRACE:
                self.expect(TK.KEYWORD, "WHEN")
                if self.peek().kind == TK.KEYWORD and self.peek().value in ("NONE", "EMPTY"):
                    # REMOVED 2026-08-02 (I.H.v.a.i).
                    if ces._ces:
                        ces._ces.report_fatal(
                            4030,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            at=self.peek(),
                        )
                    raise SyntaxError(
                        f"Line {self.peek().line}: `WHEN EMPTY:` was removed. "
                        f"Test absence at the point of use with `IS VALID`."
                    )
                else:
                    # Parse the WHEN type via parse_typeref so generic
                    # args (`Atomic[boolean]`, `Array[T]`, etc.) are
                    # captured properly. Stringify to preserve the
                    # existing WhenClause.type_name shape used by the
                    # emitter — generic args render via emit_type-style
                    # C++ template syntax.
                    _type_ref = self.parse_typeref()
                    if _type_ref.params:
                        _inner = ", ".join(_p.name for _p in _type_ref.params)
                        type_name = f"{_type_ref.name}<{_inner}>"
                    else:
                        type_name = _type_ref.name
                    bind_name = self.expect(TK.IDENT).value
                    if ces._ces and self.peek().kind != TK.COLON:
                        ces._ces.report_fatal(
                            1013,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            at=self.peek(),
                        )
                    self.expect(TK.COLON)
                    wc_body = self.parse_block()
                    # The `mod::` qualifier rides beside the bare name, the value
                    # `_type_ref.namespace` holds (Phase 8 step 4).
                    when_clauses_opt.append(
                        WhenClause(
                            type_name,
                            bind_name,
                            wc_body,
                            _type_ref,
                            type_name_namespace=_type_ref.namespace or None,
                        )
                    )
            self.expect(TK.RBRACE)
            # E4003 (optional-match-incomplete) and W10046 (empty-when-none)
            # RETIRED 2026-08-02 with `WHEN EMPTY:` — they policed a branch
            # shape. Dereference safety is enforced at the point of use by
            # E2080, which is where it was always actually decided.
            return MatchStmt(expr, when_clauses_opt, none_body)
        else:
            # Value match form
            value_clauses: list[WhenValueClause] = []
            default_body = None
            while self.peek().kind != TK.RBRACE:
                if self.peek().kind == TK.KEYWORD and self.peek().value == "DEFAULT":
                    # REMOVED 2026-08-02 (I.H.v.a.i): a closed set is exhausted
                    # by naming its members, so a catch-all arm has nothing left
                    # to catch. (`DEFAULT` survives only on the compile-time
                    # `WHEN IS`/`IMPLEMENTS` form, whose ELSE is mandatory.)
                    if ces._ces:
                        ces._ces.report_fatal(
                            4030,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            at=self.peek(),
                        )
                    raise SyntaxError(
                        f"Line {self.peek().line}: `DEFAULT:` was removed from "
                        f"MATCH — name every case of the closed set."
                    )
                else:
                    self.expect(TK.KEYWORD, "WHEN")
                    # Bug #18: implicit-subject WHEN forms (operator-prefix,
                    # leading-dot, NOT-leading-dot). Each rewrites the WHEN
                    # pattern into a full boolean condition referencing the
                    # MATCH subject `expr`, with is_condition=True so the
                    # emitter treats the pattern as a condition rather than
                    # comparing `expr == pattern`.
                    pattern, is_cond = self._parse_when_pattern(expr)
                    if ces._ces and self.peek().kind != TK.COLON:
                        ces._ces.report_fatal(
                            1013,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            at=self.peek(),
                        )
                    self.expect(TK.COLON)
                    wc_body = self.parse_block()
                    # Spans from the PATTERN (already stamped) through the
                    # arm's block — the same left-child shape as BinaryExpr.
                    value_clauses.append(
                        self.spanned(
                            WhenValueClause(pattern, wc_body, is_condition=is_cond), pattern
                        )
                    )
            self.expect(TK.RBRACE)
            # W10021 (match-single-arm) RETIRED 2026-08-02: it counted arms
            # against a DEFAULT that no longer exists.
            return ValueMatchStmt(expr, value_clauses, default_body)

    # `_fresh_subject` DELETED 2026-08-02: it existed only to de-alias the
    # subject node the removed forms embedded into every arm's comparison.
    # An enum/STATUS arm names a case; it never re-embeds the subject.

    def _parse_when_pattern(self, subject: "Expr") -> tuple["Expr", bool]:
        """Does:    parses the pattern of one arm of a value MATCH.
        When:    parse_match, for each WHEN arm of the value form.
        Expects: subject: the MATCH subject; not read.
        Returns: `(pattern, False)`: the pattern is an enum case (VarRef, `WHEN NORTH:`), a
                 qualified case (FieldAccess, `WHEN Direction.NORTH:`) or a STATUS kind (StatusLit,
                 `WHEN FAILURE(msg):`, msg a binder name). The False `is_condition` is kept only so
                 the WhenValueClause shape is unchanged for one release.
        Mutates: self.pos: advanced past the pattern.
        Fails:   never quietly.
        Errors:  E4030, fatal, so the build fails, then a SyntaxError: for an operator-prefix,
                 leading-dot or `NOT .` opener (caught before parse_expr, which would fail with a
                 generic E1009); for a pattern that is not one of the three kinds; for a trailing TO
                 (range) or IF (guard). parse_expr's diagnostics propagate.

        A pattern may name ONE of the two closed sets this form dispatches over (I.H.v(a)). REMOVED
        2026-08-02 (I.H.v.a.i), each rewritten as IF / ELSE IF: operator-prefix `WHEN == 0:`,
        leading-dot `WHEN .ok():`, NOT leading-dot `WHEN NOT .x:`, range `WHEN 1 TO 10:`, literal
        patterns `WHEN 5:`, and IF guards on an arm. They shared one property: the subject was an
        open-ended value, so the arms could not be enumerated and the construct was an if-chain in
        disguise, which is precisely what it lowered to.
        """
        tk = self.peek()
        # Catch the removed implicit-subject openers BEFORE parse_expr, which
        # would otherwise fail on the leading operator with a generic E1009 and
        # tell the reader nothing about what replaced the form.
        _removed = (
            tk.kind in (TK.EQ, TK.NEQ, TK.LT, TK.GT, TK.LTE, TK.GTE)
            or (tk.kind == TK.KEYWORD and tk.value in ("BEQUALS", "BNEQUALS"))
            or (tk.kind == TK.DOT and self.peek_ahead(1).kind == TK.IDENT)
            or (tk.kind == TK.KEYWORD and tk.value == "NOT" and self.peek_ahead(1).kind == TK.DOT)
        )
        if _removed:
            if ces._ces:
                ces._ces.report_fatal(4030, self.source_file, tk.line, getattr(tk, "col", 0), at=tk)
            raise SyntaxError(
                f"Line {tk.line}: implicit-subject WHEN patterns "
                f"(`WHEN == x:`, `WHEN .method():`, `WHEN NOT .field:`) were "
                f"removed — write the comparison as IF / ELSE IF."
            )
        pattern = self.parse_expr()
        kindname = type(pattern).__name__
        if kindname not in ("VarRef", "FieldAccess", "StatusLit"):
            if ces._ces:
                ces._ces.report_fatal(4030, self.source_file, tk.line, getattr(tk, "col", 0), at=tk)
            raise SyntaxError(
                f"Line {tk.line}: a MATCH pattern must name an enum case or a "
                f"STATUS kind — `{kindname}` is not a member of a closed set. "
                f"Dispatch on an open-ended value is written IF / ELSE IF."
            )
        # `WHEN <case> TO <case>` / `WHEN <case> IF <guard>` — the range and
        # guard forms are gone; catch them here rather than letting the caller
        # fail on the missing COLON with a confusing E1013.
        if self.peek().kind == TK.KEYWORD and self.peek().value in ("TO", "IF"):
            bad = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    4030, self.source_file, bad.line, getattr(bad, "col", 0), at=bad
                )
            raise SyntaxError(
                f"Line {bad.line}: `{bad.value}` is no longer valid in a MATCH "
                f"arm — range patterns and arm guards were removed."
            )
        return pattern, False

    # `_parse_implicit_dot` DELETED 2026-08-02 with the leading-dot WHEN form.

    def parse_throw(self) -> PanicStmt:
        # #4: the surface keyword is now `PANIC` (THROW→PANIC rename); the AST
        # node stays `PanicStmt` (same mechanism, internal name unchanged).
        """Does:    parses `PANIC Type(args)` or `PANIC Module::Type(args)` (#296).
        When:    _parse_keyword_leading_stmt, on PANIC.
        Expects: nothing; the cursor is at PANIC.
        Returns: a PanicStmt of the class name, the arguments and the namespace (or None).
        Mutates: self.pos: advanced past the closing `)`.
        Fails:   never quietly.
        Errors:  E4022, fatal, so the build fails, when a string, int or char literal follows PANIC
                 instead of a class invocation. SyntaxError from expect; parse_expr's diagnostics
                 propagate.

        The surface keyword is PANIC since the THROW -> PANIC rename (#4); the AST node keeps its
        PanicStmt name. The `Module::` qualifier mirrors the RECOVER catch-type qualifier (#280) and
        is stored apart from the bare name (Phase 8 step 4).
        """
        throw_tok = self.expect(TK.KEYWORD, "PANIC")
        # 4022: PANIC argument must be a class invocation, not a literal.
        if ces._ces and self.peek().kind in (TK.STRING_LIT, TK.INT_LIT, TK.CHAR_LIT):
            ces._ces.report_fatal(
                4022, self.source_file, throw_tok.line, getattr(throw_tok, "col", 0), at=throw_tok
            )
        class_name = self.expect(TK.IDENT).value
        # #296: accept a dependency-qualified error type (`PANIC Module::Type(...)`),
        # the raise-side mirror of the RECOVER catch-type qualifier (#280). The
        # qualifier is stored apart from the bare name (Phase 8 step 4).
        class_namespace: str | None = None
        if self.peek().kind == TK.DOUBLE_COLON:
            self.advance()  # consume ::
            class_namespace, class_name = class_name, self.expect(TK.IDENT).value
        self.expect(TK.LPAREN)
        args: list = []
        while self.peek().kind != TK.RPAREN:
            args.append(self.parse_expr())
            if self.peek().kind == TK.COMMA:
                self.advance()
        self.expect(TK.RPAREN)
        return PanicStmt(class_name, args, class_namespace=class_namespace)

    def parse_when_implements(self) -> "WhenImplementsStmt | IfStmt":
        """Does:    parses a standalone `WHEN <subject> ...` statement: `WHEN T IMPLEMENTS X { }
                 ELSE { }` (Bug #49), `WHEN x IS [NOT] <Type> | PRIMITIVE | FOREIGN_TYPE | CLASS |
                 VALUE CLASS [DO] { } ELSE { }`, or the presence sugar `WHEN x IS [NOT] VALID DO { }
                 ELSE { }` and `WHEN .field.path IS VALID DO { } ELSE { }`.
        When:    _parse_keyword_leading_stmt, on WHEN; _parse_when_else_arm, for an `ELSE WHEN`.
        Expects: nothing; the cursor is at WHEN.
        Returns: a WhenImplementsStmt for the compile-time checks (predicate "IS" with `negated`,
                 or IMPLEMENTS with the interface's type args); an IfStmt with an IsValidExpr
                 condition for the IS VALID sugar.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E1160 when the leading-dot subject is not an IS VALID test (situation
                 leading_dot), when IS is followed by nothing it accepts (after_is), or when the
                 name is followed by neither IS nor IMPLEMENTS (after_name); E1161 for a missing DO
                 and E1162 for a missing ELSE in the IS VALID sugar (after_valid); each through
                 report_error, which stops the pass, so the build fails, then a SyntaxError. E1095,
                 fatal, for a compile-time WHEN with no ELSE (mandatory in V1); then a SyntaxError.
                 _parse_when_do_else_tail's, parse_typeref's, parse_block's and parse_expr's
                 diagnostics propagate.

        The IMPLEMENTS form lowers to C++17 `if constexpr (std::is_base_of_v<X, T>)`; its type args
        (`Comparable[T]` or `Comparable OF T`) are parsed by the same helper as a class's IMPLEMENTS
        clause (2026-09-24). A parametric interface named bare is E6092 in the analyzer
        (`cross_module_diagnostics._walk_when`), not a parse error. `IS CLASS` names a class or an
        interface (gh #571); `IS VALUE CLASS` the value classes (2026-11-10). The IS VALID sugar
        lowers at parse time to `IF x IS VALID THEN`, with identical narrowing.
        """
        when_tok = self.expect(TK.KEYWORD, "WHEN")
        # NEW (b'): leading-dot field-access subject:
        # `WHEN .field.path IS VALID DO {...} ELSE {...}`. `parse_expr`
        # already consumes `IS VALID` as a postfix and returns an
        # IsValidExpr; use it directly as the IF condition. Then
        # parse the DO/ELSE arms.
        if self.peek().kind == TK.DOT:
            parsed = self.parse_expr()
            if not isinstance(parsed, IsValidExpr):
                if ces._ces:
                    ces._ces.report_error(
                        1160,
                        self.source_file,
                        when_tok.line,
                        0,
                        situation="leading_dot",
                        at=when_tok,
                    )
                raise SyntaxError(
                    f"Line {when_tok.line}: WHEN with leading-dot subject "
                    f"must use the `IS VALID` predicate; the parser returned "
                    f"a {type(parsed).__name__}."
                )
            return self._parse_when_do_else_tail(when_tok, parsed)
        tp_tok = self.expect(TK.IDENT)
        type_param_name = tp_tok.value
        next_tok = self.peek()
        # (b) `WHEN <subj> IS ...` — either the IS VALID presence sugar, or the
        # compile-time type-check `IS [NOT] <Type>` (predicate="IS"; the named
        # type is a class / abstract class / group / PRIMITIVE — abstract
        # parents match via is_base_of). `<subj>` may be a type parameter or a
        # value. (2026-05-29; runtime narrowing on a polymorphic value is V2.)
        if next_tok.kind == TK.KEYWORD and next_tok.value == "IS":
            self.advance()  # consume IS
            negated = False
            if self.peek().kind == TK.KEYWORD and self.peek().value == "NOT":
                self.advance()  # consume NOT
                negated = True
            after = self.peek()
            # (b.1) IS [NOT] VALID presence sugar → IfStmt. Requires DO.
            if after.kind == TK.KEYWORD and after.value == "VALID":
                self.advance()  # consume VALID
                # The condition `x IS [NOT] VALID` ends here, before DO.
                subj = VarRef(
                    type_param_name,
                    line=tp_tok.line,
                    col=tp_tok.col,
                    end_line=tp_tok.end_line,
                    end_col=tp_tok.end_col,
                    source_file=self.source_file,
                )
                cond = self.spanned(IsValidExpr(subj, negated), tp_tok)
                do_tok = self.peek()
                if not (do_tok.kind == TK.KEYWORD and do_tok.value == "DO"):
                    if ces._ces:
                        ces._ces.report_error(
                            1161,
                            self.source_file,
                            do_tok.line,
                            getattr(do_tok, "col", 0),
                            situation="after_valid",
                            at=do_tok,
                        )
                    raise SyntaxError(
                        f"Line {do_tok.line}: expected DO after `WHEN "
                        f"{type_param_name} IS{' NOT' if negated else ''} VALID` "
                        f"(sugar form requires the `DO` marker before `{{...}}`); "
                        f"got {do_tok.kind.value} ({do_tok.value!r})."
                    )
                self.advance()  # consume DO
                do_body = self.parse_block()
                if not (self.peek().kind == TK.KEYWORD and self.peek().value == "ELSE"):
                    if ces._ces:
                        ces._ces.report_error(
                            1162,
                            self.source_file,
                            when_tok.line,
                            0,
                            situation="after_valid",
                            at=when_tok,
                        )
                    raise SyntaxError(
                        f"Line {when_tok.line}: `WHEN {type_param_name} IS VALID "
                        f"DO {{ ... }}` requires a mandatory ELSE arm — add "
                        f"`ELSE {{ ... }}` (may be empty)."
                    )
                self.advance()  # consume ELSE
                else_body = self.parse_block()
                return IfStmt(IfClause(cond, do_body), [], else_body)
            # (b.2) `WHEN <subj> IS [NOT] <TypeName>[args] [DO] {...} ELSE {...}`
            # — compile-time type check. Named type: PRIMITIVE (keyword) or a
            # class / abstract / group name (IDENT, with optional `[args]`).
            is_type_namespace: str | None = None  # the `Module::` of a scoped type
            if after.kind == TK.KEYWORD and after.value in ("PRIMITIVE", "FOREIGN_TYPE"):
                self.advance()
                is_type_name = after.value
                is_type_args: list = []
            elif after.kind == TK.KEYWORD and after.value == "CLASS":
                # `WHEN T IS CLASS` — the category the qualifier atom CLASS names: a
                # class or an interface (gh #571: a copy that may not reach one that
                # is not Cloneable).
                self.advance()
                is_type_name = "CLASS"
                is_type_args = []
            elif after.kind == TK.KEYWORD and after.value == "VALUE":
                # `WHEN T IS VALUE CLASS` — the category of value classes (2026-11-10:
                # a generic fills a value-class slot with its default, and nothing else).
                self.advance()
                self.expect(TK.KEYWORD, "CLASS")
                is_type_name = "VALUE CLASS"
                is_type_args = []
            elif after.kind == TK.IDENT:
                # `parse_typeref` handles a bare name, a scoped `Module::Type`
                # (e.g. `ENVZN::Shape`), and `[args]` uniformly. The qualifier is
                # kept apart from the name (Phase 8 step 4).
                _tref = self.parse_typeref()
                is_type_name = _tref.name
                is_type_namespace = getattr(_tref, "namespace", None) or None
                is_type_args = list(getattr(_tref, "params", None) or [])
            else:
                if ces._ces:
                    ces._ces.report_error(
                        1160,
                        self.source_file,
                        after.line,
                        getattr(after, "col", 0),
                        situation="after_is",
                        at=after,
                    )
                raise SyntaxError(
                    f"Line {after.line}: expected VALID, a type name, or "
                    f"PRIMITIVE after `WHEN {type_param_name} IS"
                    f"{' NOT' if negated else ''}`; got {after.kind.value} "
                    f"({after.value!r})."
                )
            if self.peek().kind == TK.KEYWORD and self.peek().value == "DO":
                self.advance()  # optional DO
            if_body = self.parse_block()
            if not (self.peek().kind == TK.KEYWORD and self.peek().value == "ELSE"):
                if ces._ces:
                    ces._ces.report_fatal(
                        1095,
                        self.source_file,
                        when_tok.line,
                        getattr(when_tok, "col", 0),
                        at=when_tok,
                    )
                raise SyntaxError(
                    f"Line {when_tok.line}: WHEN {type_param_name} IS "
                    f"{is_type_namespace + '::' if is_type_namespace else ''}"
                    f"{is_type_name} requires both branches in V1 — add "
                    f"ELSE {{ ... }} (may be empty)."
                )
            self.advance()  # consume ELSE
            else_body = self._parse_when_else_arm()
            return WhenImplementsStmt(
                type_param_name,
                is_type_name,
                if_body,
                else_body,
                interface_name_namespace=is_type_namespace,
                interface_type_args=is_type_args,
                predicate="IS",
                negated=negated,
            )
        impl_tok = next_tok
        if not (impl_tok.kind == TK.KEYWORD and impl_tok.value == "IMPLEMENTS"):
            if ces._ces:
                ces._ces.report_error(
                    1160,
                    self.source_file,
                    impl_tok.line,
                    getattr(impl_tok, "col", 0),
                    situation="after_name",
                    at=impl_tok,
                )
            raise SyntaxError(
                f"Line {impl_tok.line}: expected IMPLEMENTS or `IS` "
                f"after `WHEN {type_param_name}`; got {impl_tok.kind.value} "
                f"({impl_tok.value!r})."
            )
        self.advance()  # consume IMPLEMENTS
        interface_name = self.expect(TK.IDENT).value
        # Type-args ADJACENT to the name: `WHEN T IMPLEMENTS Comparable[T]` or
        # `WHEN T IMPLEMENTS Comparable OF T`. Parsed by the same helper as a
        # class's IMPLEMENTS clause (2026-09-24), so an interface is spelled the
        # same way in every position that names one; this used to hand-parse the
        # bracket form only. Empty for a non-parametric interface (`Cloneable`).
        # A parametric interface named BARE is not a parse error — the parser
        # cannot know which names are parametric — it is E6092 in the analyzer
        # (`cross_module_diagnostics._walk_when`).
        _full, _args, interface_type_args = self._parent_generic_args(interface_name)
        if_body = self.parse_block()
        # ELSE is mandatory in V1.
        if not (self.peek().kind == TK.KEYWORD and self.peek().value == "ELSE"):
            if ces._ces:
                ces._ces.report_fatal(
                    1095, self.source_file, when_tok.line, getattr(when_tok, "col", 0), at=when_tok
                )
            raise SyntaxError(
                f"Line {when_tok.line}: WHEN {type_param_name} IMPLEMENTS "
                f"{interface_name} requires both branches in V1 — add "
                f"ELSE {{ ... }} (may be empty)."
            )
        self.advance()  # consume ELSE
        else_body = self._parse_when_else_arm()
        return WhenImplementsStmt(
            type_param_name,
            interface_name,
            if_body,
            else_body,
            interface_type_args=interface_type_args,
        )

    def _parse_when_else_arm(self) -> list:
        """Does:    parses the ELSE arm of a compile-time WHEN: a block, or `ELSE WHEN ...`.
        When:    parse_when_implements, after it consumes ELSE.
        Expects: nothing; the ELSE is consumed.
        Returns: the arm's statements; for `ELSE WHEN`, a one-element list holding that WHEN,
                 spanned from its token, so every later phase sees the nested form it always has.
        Mutates: self.pos: advanced past the arm.
        Fails:   never quietly.
        Errors:  none of its own; parse_when_implements's and parse_block's diagnostics propagate.
        """
        if self.peek().kind == TK.KEYWORD and self.peek().value == "WHEN":
            when_tok = self.peek()
            return [self.spanned(self.parse_when_implements(), when_tok)]
        return self.parse_block()

    def _parse_when_do_else_tail(self, when_tok, cond) -> "IfStmt":
        """Does:    parses the `DO { } ELSE { }` tail of `WHEN <cond> DO { } ELSE { }`; both arms
                 are mandatory.
        When:    parse_when_implements, for the leading-dot `WHEN .field IS VALID` form.
        Expects: when_tok: the WHEN token, for the missing-ELSE report. cond: the parsed condition
                 (an IsValidExpr).
        Returns: an IfStmt of the condition, the DO body and the ELSE body.
        Mutates: self.pos: advanced past the ELSE body.
        Fails:   never quietly.
        Errors:  E1161 for a missing DO and E1162 for a missing ELSE (situation after_condition);
                 each through report_error, which stops the pass, so the build fails, then a
                 SyntaxError. parse_block's diagnostics propagate.
        """
        do_tok = self.peek()
        if not (do_tok.kind == TK.KEYWORD and do_tok.value == "DO"):
            if ces._ces:
                ces._ces.report_error(
                    1161,
                    self.source_file,
                    do_tok.line,
                    getattr(do_tok, "col", 0),
                    situation="after_condition",
                    at=do_tok,
                )
            raise SyntaxError(
                f"Line {do_tok.line}: expected DO after WHEN condition; "
                f"got {do_tok.kind.value} ({do_tok.value!r})."
            )
        self.advance()  # consume DO
        do_body = self.parse_block()
        if not (self.peek().kind == TK.KEYWORD and self.peek().value == "ELSE"):
            if ces._ces:
                ces._ces.report_error(
                    1162,
                    self.source_file,
                    when_tok.line,
                    0,
                    situation="after_condition",
                    at=when_tok,
                )
            raise SyntaxError(
                f"Line {when_tok.line}: WHEN ... DO {{...}} requires a "
                f"mandatory ELSE arm — add `ELSE {{...}}` (may be empty)."
            )
        self.advance()  # consume ELSE
        else_body = self.parse_block()
        return IfStmt(IfClause(cond, do_body), [], else_body)

    def parse_try(self) -> TryStmt:
        # Syntax: TRY { ... } RECOVER (Type bind) { ... } [RECOVER (...) {...}]* [FINALLY { ... }]
        # Parens around (Type bind) are required. TRY+FINALLY without RECOVER is valid.
        # #4: the handler clause keyword is now `RECOVER` (CATCH→RECOVER rename);
        # `TRY`/`FINALLY` and the internal `RecoverClause` node are unchanged.
        """Does:    parses `TRY { } [RECOVER (Type bind) { }]* [FINALLY { }]`.
        When:    _parse_keyword_leading_stmt, on TRY.
        Expects: nothing; the cursor is at TRY.
        Returns: a TryStmt of the body, the RecoverClauses (each spanned from its type token, so
                 E4027 / E2103 point at the clause, #15 Phase 3) and the FINALLY body or None.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E4016 through report_error with stop_compilation, so the build fails unless a
                 `.evrc` answer skips it, for RECOVER of the bare base `Error`. E4017, fatal, for a
                 TRY with neither RECOVER nor FINALLY. W10013, a warning, for an empty RECOVER body;
                 W10042, a warning, for a RECOVER body that only PANICs the caught type again. E1123
                 through _check_continuation_layout for a cuddled RECOVER / FINALLY (AMB-009).
                 SyntaxError from expect; parse_block's diagnostics propagate.

        The handler keyword is RECOVER since the CATCH -> RECOVER rename (#4). `RECOVER
        (Module::Type e)` catches a dependency module's PANIC-ed error type (Bug #280); the
        qualifier is stored apart from the bare name (Phase 8 step 4). TRY with FINALLY alone is
        valid.
        """
        self.expect(TK.KEYWORD, "TRY")
        body = self.parse_block()
        catches = []
        finally_body = None
        while self.peek().kind == TK.KEYWORD and self.peek().value == "RECOVER":
            self._check_continuation_layout(self.peek())  # AMB-009
            self.advance()  # consume RECOVER
            self.expect(TK.LPAREN)
            error_type_tok = self.peek()
            error_type = self.expect(TK.IDENT).value
            # Cross-module qualified error type: `RECOVER (Module::Type e)` (Bug
            # #280). The RECOVER slot now accepts a `Module::Type` name so a caller
            # can catch a dependency module's PANIC-ed error type; the qualifier is
            # stored apart from the bare name (Phase 8 step 4), build_ir puts it
            # on the TypeId and the emitter qualifies the catch.
            error_type_namespace: str | None = None
            if self.peek().kind == TK.DOUBLE_COLON:
                self.advance()  # consume ::
                error_type_namespace, error_type = error_type, self.expect(TK.IDENT).value
            # 4016: CATCH catches base `Error` — too broad; prefer specific type.
            # Use report_error (not report_fatal) so a `.evrc` "= A" skip is honored.
            # Only the bare spelling: a qualified `mod::Error` never matched here.
            if ces._ces and error_type == "Error" and error_type_namespace is None:
                ces._ces.report_error(
                    4016,
                    self.source_file,
                    error_type_tok.line,
                    getattr(error_type_tok, "col", 0),
                    stop_compilation=True,
                    at=error_type_tok,
                )
            bind_name = self.expect(TK.IDENT).value
            self.expect(TK.RPAREN)
            catch_body = self.parse_block()
            if ces._ces and len(catch_body) == 0:
                ces._ces.report_warning(
                    10013,
                    self.source_file,
                    self.tokens[self.pos - 1].line,
                    0,
                    at=self.tokens[self.pos - 1],
                )
            # 10042: CATCH body is a single THROW of the same class as the caught error.
            if (
                ces._ces
                and len(catch_body) == 1
                and isinstance(catch_body[0], PanicStmt)
                and catch_body[0].class_name == error_type
                and catch_body[0].class_namespace == error_type_namespace
            ):
                ces._ces.report_warning(
                    10042,
                    self.source_file,
                    self.tokens[self.pos - 1].line,
                    0,
                    at=self.tokens[self.pos - 1],
                )
            # #15 Phase 3 — stamp from the catch TYPE token so E4027/E2103
            # point at `RECOVER (Widget e)` rather than the enclosing TRY.
            # recovery_diagnostics.py:248 already prefers the clause when it
            # has a line; this is what finally gives it one.
            catches.append(
                self.spanned(
                    RecoverClause(
                        error_type, bind_name, catch_body, error_type_namespace=error_type_namespace
                    ),
                    error_type_tok,
                )
            )
        if self.peek().kind == TK.KEYWORD and self.peek().value == "FINALLY":
            self._check_continuation_layout(self.peek())  # AMB-009
            self.advance()
            finally_body = self.parse_block()
        # 4017: TRY block has no CATCH and no FINALLY — errors would propagate
        # with no cleanup. (TRY+FINALLY alone is a valid pattern.)
        if ces._ces and not catches and finally_body is None:
            ces._ces.report_fatal(
                4017,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        return TryStmt(body, catches, finally_body)

    # Class-level declaration leaders — the set the parser uses both to
    # detect the missing-`}` symptom (Bug #98) and to find sync points
    # during multi-error recovery (Bug #98 follow-up).
    _CLASS_MEMBER_LEADERS: frozenset[str] = frozenset(
        {
            "METHOD",
            "INIT",
            "CLEANUP",
            "FOREIGN",
            "FOREIGN_TYPE",
            "OVERRIDE",
            "FINAL",
            "ABSTRACT",
            "DEPRECATED",
            "AUTO",
            "PRIVATE",
            "PROTECTED",
            "INTERNAL",
            "CONSTANT",
            "MODIFY",
            "SHARED",
            "REFERENCE",
            "MUTABLE",
        }
    )

    def _sync_to_class_member_or_end(self) -> None:
        """Does:    skips tokens after a recovered error to the next class-member leader keyword or
                 the end of the broken member's body (Bug #98 follow-up).
        When:    decl_class's class-body loop, when a RecoverableError unwinds to it.
        Expects: nothing; the cursor is somewhere inside the broken member.
        Returns: nothing.
        Mutates: self.pos: advanced. A `}` at net depth 0 is consumed (it closes the method / INIT /
                 CLEANUP body that was open when the error fired); a leader keyword at depth 0 is
                 not consumed.
        Fails:   stops at EOF without consuming it.
        Errors:  never.

        Two starting conditions are possible: inside a body, whose open `{` was consumed and whose
        `}` is still ahead; or at class-member level (a malformed field or CONSTANT), with no extra
        `{` to close. Tracking net brace depth from the scan's start handles both.
        """
        depth = 0
        while True:
            t = self.peek()
            if t.kind == TK.EOF:
                return
            if t.kind == TK.LBRACE:
                depth += 1
                self.advance()
                continue
            if t.kind == TK.RBRACE:
                if depth == 0:
                    # Extra `}` — closes the enclosing method/INIT/CLEANUP
                    # body that the parser had open when the error fired.
                    # Consume it; we're now at class-member level. The
                    # parse_class loop's next iteration checks for the
                    # class's `}` separately.
                    self.advance()
                    return
                depth -= 1
                self.advance()
                continue
            if depth == 0 and t.kind == TK.KEYWORD and t.value in self._CLASS_MEMBER_LEADERS:
                # Already at class-member level — return without consuming
                # so the next loop iteration picks up here.
                return
            self.advance()

    # Bug #129: max structural nesting depth on any single recursive-descent
    # axis (expression / block / type). 200 is far past any hand-written
    # program; the entry script raises the CPython recursion limit high enough
    # that 200 expression levels (the deepest-per-level axis, ~12 frames each)
    # trip this guard before the interpreter's RecursionError.
    _MAX_NEST_DEPTH = 200

    def _enter_nest(self, kind: str, tok) -> None:
        """Does:    raises the shared nesting counter and stops a too-deep nesting (Bug #129).
        When:    parse_block ('block'), typeref._parse_typeref_unspanned ('type') and the
                 expression parser in expr.py ('expression'); each pairs it with
                 `self._nest_depth -= 1` in a finally.
        Expects: kind: 'expression', 'block' or 'type', for the message only. tok: the token to
                 report at.
        Returns: nothing.
        Mutates: self._nest_depth: incremented.
        Fails:   with no CES engine, never stops: the depth passes the maximum silently.
        Errors:  E1118, fatal, so the build fails, when the depth passes _MAX_NEST_DEPTH (200); then
                 a SyntaxError.

        200 is far past any hand-written program; the entry script raises the CPython recursion
        limit high enough that 200 expression levels (~12 frames each) trip this guard before the
        interpreter's RecursionError.
        """
        self._nest_depth += 1
        if self._nest_depth > self._MAX_NEST_DEPTH and ces._ces:
            line = getattr(tok, "line", 0)
            col = getattr(tok, "col", 0)
            ces._ces.report_fatal(1118, self.source_file, line, col)
            raise SyntaxError(
                f"Line {line}: {kind} nesting exceeds the maximum supported "
                f"depth ({self._MAX_NEST_DEPTH}). [E1118]"
            )

    def parse_block(self, scope_kind: str = "block") -> list[Stmt]:
        # #67: `WITH INDEX` is LOOP's alone (locked rule 1). LOOP consumes its
        # own clause before it ever gets here, so a `WITH` still standing where a
        # block should open means it was attached to something else — FOR, WHILE,
        # UNTIL, REPEAT, DO. Reported HERE rather than in each loop parser
        # because this is the one point they all funnel through; without it the
        # developer gets `expected {` naming a brace they did not write.
        """Does:    parses `{ statement* }`.
        When:    every block-bodied statement in stmt_control and stmt_simple; method, INIT and
                 CLEANUP bodies (decl_method, decl_class); conversion operators (decl_toplevel);
                 LAMBDA bodies (expr).
        Expects: scope_kind: what the block is ("IF then-arm", "method body", ...), recorded for the
                 E1117 missing-brace report.
        Returns: the block's statements, in order; empty for `{ }`.
        Mutates: self.pos: advanced past the `}`. self._open_scopes: the block is pushed for its
                 extent and popped after (Bug #98). self._nest_depth: raised and restored.
                 self._last_block_span: set to the block's (open line, close line) for AMB-009.
        Fails:   never quietly.
        Errors:  E4034 through report_error, which stops the pass, so the build fails, when `WITH`
                 stands where the block should open (#67: WITH INDEX is LOOP's alone); then a
                 SyntaxError. E1012, fatal, when EOF comes before the `}`. E1118 through
                 _enter_nest; E1184 through _check_one_statement_per_line. SyntaxError from expect;
                 parse_stmt's diagnostics propagate.

        The WITH check sits here because every loop parser funnels through this point; without it
        the developer gets `expected {` naming a brace they did not write. `_last_block_span` is set
        after the inner statements, so as recursion unwinds the outer block's span wins, which is
        the block a continuation keyword attaches to. Dead code after a terminator is the analyzer's
        E4001 (analyze/unreachable_diagnostics.py), not a parser warning.
        """
        _w = self.peek()
        if _w.kind == TK.KEYWORD and _w.value == "WITH":
            if ces._ces:
                ces._ces.report_error(4034, self.source_file, _w.line, getattr(_w, "col", 0), at=_w)
            raise SyntaxError(
                f"Line {_w.line}: `WITH INDEX` belongs to LOOP only. Write "
                f"`LOOP <element> IN <collection> WITH INDEX <index>`."
            )
        # Bug #98: record this block's open position on `_open_scopes`
        # so a downstream dispatch can point at it if a class-leader
        # keyword shows up mid-block (the canonical "missing `}` ate
        # the outer block's close" pattern).
        open_tok = self.expect(TK.LBRACE)
        self._open_scopes.append((open_tok.line, getattr(open_tok, "col", 0), scope_kind))
        self._enter_nest("block", open_tok)
        try:
            body: list[Stmt] = []
            while self.peek().kind not in (TK.RBRACE, TK.EOF):
                body.append(self.parse_stmt())
                self._check_one_statement_per_line()
            # 1012: unexpected EOF — block opened but never closed.
            if ces._ces and self.peek().kind == TK.EOF:
                ces._ces.report_fatal(
                    1012,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    at=self.peek(),
                )
            # Dead code after a terminator is now the analyzer's E4001 (a
            # build error over the full terminator set — RETURN/THROW/
            # UNREACHABLE!/BREAK/CONTINUE), superseding the old parser-fired
            # W10003. Kept out of the parser per the phase-responsibility
            # contract (analyze/unreachable_diagnostics.py).
            close_tok = self.expect(TK.RBRACE)
            # AMB-009 (I.C.c): record this block's line span so a following
            # continuation keyword can check its layout. Set AFTER the inner
            # statements are parsed (and after expect(RBRACE)), so as recursion
            # unwinds the OUTER — continued — block's span wins over any nested
            # block's, which is exactly the block the continuation attaches to.
            self._last_block_span = (open_tok.line, close_tok.line)
            return body
        finally:
            self._nest_depth -= 1
            if self._open_scopes:
                self._open_scopes.pop()

    def _check_one_statement_per_line(self) -> None:
        """Does:    reports a statement that starts on the line the previous one ended on
                 (I.C(c), gh #572).
        When:    parse_block, after each statement.
        Expects: nothing; the cursor is just past a statement.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing at a `}` or EOF (so the one-line block `{ a = 1 }` stays legal), at
                 position 0, or with no CES engine.
        Errors:  E1184 through report_error with stop_compilation=False: reported and counted, and
                 parsing continues, so every site in a file is reported in one pass.
        """
        nxt = self.peek()
        if nxt.kind in (TK.RBRACE, TK.EOF) or self.pos == 0 or not ces._ces:
            return
        last = self.tokens[self.pos - 1]
        if nxt.line == last.line:
            ces._ces.report_error(
                1184,
                self.source_file,
                nxt.line,
                getattr(nxt, "col", 0),
                stop_compilation=False,
                at=nxt,
            )

    def _check_continuation_layout(self, kw_tok) -> None:
        """Does:    checks that a continuation keyword (ELSE, ELSE IF, RECOVER, FINALLY, a DO-loop's
                 WHILE / UNTIL tail) after a multi-line block starts its own line (AMB-009, I.C.c).
        When:    parse_if, parse_do_while and parse_try, at each continuation keyword.
        Expects: kw_tok: the continuation keyword token.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when no block span is recorded, with no CES engine, after a one-line
                 block, or when the keyword is not on the block's closing line.
        Errors:  E1123 through report_error with stop_compilation=False: reported and counted, and
                 parsing continues, so every violation in a file is reported in one pass.
        """
        span = self._last_block_span
        if span is None or not ces._ces:
            return
        open_line, close_line = span
        if open_line != close_line and kw_tok.line == close_line:
            ces._ces.report_error(
                1123,
                self.source_file,
                kw_tok.line,
                getattr(kw_tok, "col", 0),
                stop_compilation=False,
                at=kw_tok,
            )
