# parse/parser/support.py — module-level constants + free helpers, verbatim
# from the pre-split parser.py (no Parser state involved).
# ─────────────────────────────────────────────────────────────────────────────
# compiler/parser.py — recursive-descent parser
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
import os

from compiler.common import ces
from compiler.common.ast_nodes import *


# #4: failure-vocabulary keywords reserved in the lexer but with no V1
# semantics — using any in source is a clean parse error (not an identifier
# collision). Maps each to the short "why reserved" note shown to the user.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_RESERVED_UNIMPLEMENTED_KEYWORDS = {
    "NO_RETURN": "the verified-divergence method modifier is deferred to V3",
    "FREEZE":    "reserved low-level LLVM vocabulary (UNSAFE-boundary poison discharge)",
    "POISON":    "reserved low-level LLVM vocabulary (deferred-UB; likely never surfaced)",
    "FENCE":     "reserved low-level LLVM vocabulary (kernel-internal atomic ordering)",
    "FOREACH":   "withdrawn from V1 and reserved for V3 -- use `FOR ... IN` instead "
                 "(it was a bare synonym; DESIGN_QUEUE #68)",
}
# fmt: on


# ── Parser ─────────────────────────────────────────────────────────────────────


def _count_bool_clauses(expr) -> int:
    """Does:    counts the clauses of a boolean condition, splitting only at `&&` and `||`.
    When:    parse_or, deciding whether a condition is complex enough for W10011.
    Expects: expr: a parsed expression.
    Returns: the clause count; anything that is not an `&&` / `||` BinaryExpr counts as one
             clause (a name, a comparison, a NOT, a parenthesised group).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(expr, BinaryExpr) and expr.op in ("&&", "||"):
        return _count_bool_clauses(expr.left) + _count_bool_clauses(expr.right)
    return 1


def _scan_format_placeholders(template: str) -> list[int]:
    """Does:    lists the `$N` placeholders in a format template, in the order they appear.
    When:    _lint_format_template, before it checks the placeholders against the arguments.
    Expects: template: the literal template text.
    Returns: the number after each `$`, duplicates kept; `$$` is an escaped `$` and yields
             none (stdio-spec.md §4.1).
    Mutates: nothing.
    Fails:   never. A lone `$` with no digit after it is skipped and left to the
             dollar-plain handling.
    Errors:  never.
    """
    nums: list[int] = []
    i = 0
    n = len(template)
    while i < n:
        if template[i] != "$":
            i += 1
            continue
        if i + 1 < n and template[i + 1] == "$":
            i += 2  # escaped literal `$`
            continue
        j = i + 1
        while j < n and template[j].isdigit():
            j += 1
        if j > i + 1:
            nums.append(int(template[i + 1 : j]))
            i = j
        else:
            i += 1
    return nums


def _lint_format_template(
    template: str, arg_count: int, source_file: str, line: int, col: int, at=None
) -> None:
    """Does:    checks a literal format template against the arguments passed with it.
    When:    _parse_postfix, parsing `String.format`, `Formatter.format` or
             `Stdio->formatPrint*` with a literal template.
    Expects: template: the literal's text. arg_count: the arguments supplied.
             source_file, line, col: the call's location. at: the template's StringLit,
             or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no CES engine is active.
    Errors:  E8005 for a `$N` outside 1..9, E8011 for arguments with no placeholder, E8017
             for a placeholder with no argument, E8021 for an argument no placeholder uses;
             each is fatal, so the build fails.

    Every report is anchored on `at`, so `span_of` sizes the caret to the literal rather
    than the bare point these sites rendered before (#15): the template is the offending
    text, and a fix-it needs its extent.
    """
    if not ces._ces:
        return
    # Anchor the report on the TEMPLATE, not the `->` token the callers pass.
    # `span_of(at)` supplies only the END coordinates; the start stays whatever
    # `line`/`col` say. With the arrow as the start and the literal as the end the
    # range runs BACKWARDS (the template precedes the arrow) and degrades to a
    # bare point — which is what these sites rendered. Taking both ends from the
    # same node makes the caret cover the literal, which is the offending text.
    if at is not None:
        line = getattr(at, "line", 0) or line
        col = getattr(at, "col", 0) or col
    nums = _scan_format_placeholders(template)
    if nums and any(x < 1 or x > 9 for x in nums):
        ces._ces.report_fatal(8005, source_file, line, col, at=at)
    if not nums and arg_count > 0:
        ces._ces.report_fatal(8011, source_file, line, col, at=at)
    # ARITY, both directions. I.D's rule is that `$1`-`$9` "are filled, IN ORDER,
    # by the method's arguments" — a positional correspondence, so `N` arguments
    # answer to `$1..$N` and each side must account for the other.
    #
    # The old test compared the COUNT OF DISTINCT placeholders against the argument
    # count, which is a different question and coincides with the right one only by
    # accident (gh #199). It accepted `("only: $9")->format(42)` — one distinct
    # placeholder, one argument — where `$9` has no ninth argument, so it rendered
    # as the literal text `$9` and the 42 was dropped. `format` returns a String
    # with no failure channel, so nothing downstream could notice: a log line or a
    # user-facing message simply shipped reading `$9`. It also REJECTED
    # `("$2 then $2")->format(7, 8)` and `("$5 only")->format(1,2,3,4,5)`, where
    # the counts merely failed to coincide.
    #
    # Asking it as two questions instead catches both directions and no longer
    # depends on the counts lining up:
    valid = [x for x in nums if 1 <= x <= 9]
    if valid:
        referenced = set(valid)
        # (1) TOO FEW ARGUMENTS — a placeholder with nothing to fill it. It reaches
        #     the output as literal `$N` text.
        if max(referenced) > arg_count:
            ces._ces.report_fatal(8017, source_file, line, col, at=at)
        # (2) UNREFERENCED ARGUMENT — a value passed and never rendered. Covers the
        #     trailing extra (`$1` given two args) AND the GAP (`("$1 $3")` given
        #     three, where the second is silently dropped). The gap is why this is
        #     a membership test rather than `arg_count > max(...)`: the old check
        #     caught gaps by accident, and a max-only replacement would have
        #     regressed them into silent drops.
        elif any(i not in referenced for i in range(1, arg_count + 1)):
            ces._ces.report_fatal(8021, source_file, line, col, at=at)


def _file_rule(source_file: str, headers_mode: bool, single_file_mode: bool = False) -> str | None:
    """Does:    classifies a source file by name for the §17 file-placement rules.
    When:    parse_program, before it checks where each declaration may appear
             (E9003-E9008, E9031).
    Expects: source_file: the file's path, or "". headers_mode: parsing a `.headers` file.
             single_file_mode: a `--single` build.
    Returns: "interfaces", "enums" or "structs" for those three file names, "regular" for
             any other, and None when no rule applies: headers mode, no file name, or
             `--single`, where the module file-organisation rules are not enforced.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if headers_mode or not source_file or single_file_mode:
        return None
    fname = os.path.basename(source_file)
    if fname == "interfaces.ev":
        return "interfaces"
    if fname == "enums.ev":
        return "enums"
    if fname == "structs.ev":
        return "structs"
    return "regular"
