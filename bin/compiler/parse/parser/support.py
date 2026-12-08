# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/support.py — module-level constants and free helpers
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The parser's state-free pieces: the reserved-keyword table and the helpers
#   that need no Parser instance, so other phases can lint a format template
#   or classify a file without building one.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   _RESERVED_UNIMPLEMENTED_KEYWORDS     — reserved words with no V1 meaning
#   _count_bool_clauses(expr)            — boolean-clause leaf count (W10011)
#   _scan_format_placeholders(template)  — extract `$N` nums; `$$` literal
#   _lint_format_template(...)           — E8005 / E8011 / E8017 / E8021
#   _file_rule(source_file, ...)         — I.N.g file-placement classification
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.parse.parser.support — the parser's state-free constants and helpers."""

from __future__ import annotations
import os

from compiler.common import ces
from compiler.common.ast_nodes import *


# Failure-vocabulary keywords reserved in the lexer but with no V1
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
             none.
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
    than a bare point: the template is the offending text, and a fix-it needs its extent.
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
    # accident. It accepted `("only: $9")->format(42)` — one distinct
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
    """Does:    classifies a source file by name for the I.N.g file-placement rules.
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
