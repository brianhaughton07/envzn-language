# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/diagnostic_messages.py — static catalog of E-codes and W-codes
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.diagnostic_messages
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Single source of truth for every Envzn diagnostic — error codes (E1001
#   through E9099) and warning codes (W8001, W10001 through W10099). Pure
#   data; no logic. Each entry carries severity, category, message text, an
#   example of the failure, the corrected form, an optional CES prompt, and
#   a constitution back-reference.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Two module-level dicts, both keyed by integer code:
#
#     ERROR_MESSAGES   — E1001..E9099 (compilation-blocking).
#     WARNING_MESSAGES — W8001 + W10001..W10099 (non-blocking).
#
#   `ErrorMessage` is the shared dataclass — the warning catalog re-uses it
#   with `severity="info"` or `severity="warn"` rather than carrying a
#   separate type. Codes are intentionally non-contiguous; pick the next
#   free integer in the intended range when adding a new diagnostic.
#
#   Consumers never import the dicts directly. `ces.Compiler` wraps each in
#   an `ErrorCatalog` facade exposed as `compiler.error_catalog` /
#   `compiler.warning_catalog`; every diagnostic emission flows through
#   `ces._ces.report_error()` / `report_fatal()` / `report_warning()`.
#
#   Retired or not-yet-wired entries are flagged in the body text — the
#   integer is held reserved so it can't be re-issued for a different
#   diagnostic.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   E-code range allocation:
#     1000–1099   parse / syntax / lexer
#     2000–2099   type system (incl. 2090–2099 FOREIGN BIND / V1 Part E)
#     3000–3099   ownership / memory
#     4000–4099   control flow
#     5000–5099   collections / iteration
#     6000–6099   class / interface / struct / group / OOP
#     7000–7099   method signatures
#     8000–8099   string / format-template linter (hard errors)
#     9000–9099   module / file organization
#   W-code range allocation:
#     W8001                 — single-entry string-concat warning
#     W10001 – W10099       — style warnings / info
#
#   Body sections within each dict are separated by `# ── NNNN–NNNN ──`
#   comment banners; additional follow-on banners (`# ── Nxxx additional ──`)
#   collect later-added codes in the same range.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ErrorMessage                      — dataclass: code, severity, category,
#                                       message, example, corrected, prompt,
#                                       constitution, style_reference
#
#   ERROR_MESSAGES: dict[int, ErrorMessage]
#                                     — the error catalog (E1001..E9099).
#                                       Body is organised by range banners as
#                                       listed under Conventions; this file is
#                                       large because it carries every Envzn
#                                       error message — do not enumerate every
#                                       code here. Grep the file for `NNNN:`
#                                       to jump to a specific code.
#
#   WARNING_MESSAGES: dict[int, ErrorMessage]
#                                     — the warning catalog (W8001 + W10001..
#                                       W10099). Same shape as ERROR_MESSAGES,
#                                       reusing ErrorMessage with severity
#                                       "warn" / "info".
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.common.diagnostic_messages — static catalog of every E-code and W-code.

This module holds pure-data diagnostic definitions, separated from
`compiler.common.ces` (which holds the dispatch logic) so the catalog can be
edited and audited without scrolling through 3k lines of unrelated
code. Convention parallels `compiler.tokens` (KEYWORDS) and
`compiler.common.primitives` (PRIMITIVES) — pure-data sibling modules that
other compiler modules import from.

Adding a new diagnostic: append an entry to the appropriate dict.
Codes are not strictly contiguous; pick the next free integer in the
intended range:
  - 1001–9099  errors (block compilation)
  - 8001, 10001–10099  warnings (non-blocking)

Consumers should not import the dicts directly. `ces.Compiler`
wraps each in an `ErrorCatalog` facade exposed as `compiler.error_catalog`
and `compiler.warning_catalog`; all diagnostic emission flows through
`ces._ces.report_error()` / `report_fatal()` / `report_warning()`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ErrorMessage:
    code: int
    severity: str
    category: str
    message: str
    example: str
    corrected: str
    prompt: Optional[str] = None
    constitution: str = ""
    style_reference: Optional[str] = None
    # ── Diagnostic CLASS (Brian's ruling, 2026-09-23) ──────────────────────────
    # Two classes of error exist and they render differently.
    #
    #   "source"   (the default, and nearly every code) — about a TOKEN. It has a
    #              file, a 1-based line and column, usually a range, and #15
    #              spans draw a caret under it. Owes an `at=` at every fire site.
    #   "resource" — about a file, folder or tool that is ABSENT or unreadable:
    #              no manifest in this folder, no `clang++` on PATH, a dependency
    #              that is not on disk. There is no token to point at because
    #              there is no text, so it renders `in <path>` and owes no span.
    #
    # DECLARED, not inferred. A `line == 0` test would have been cheaper and was
    # the first cut, but ~84 fire sites pass a hardcoded 0 today and most are
    # ORDINARY SOURCE diagnostics that simply owe a span (E2042 fixed-array,
    # E1100..E1103 singleton, E2050 cxx-wrapper). Rendering those as `in <file>`
    # would have dressed the #15 spans debt up as a deliberate format and made
    # it invisible — the debt would stop looking like debt. Marking the class on
    # the code keeps the two apart: a resource code says so, and a source code
    # missing its span still renders the ugly `:0:0` that says it owes one.
    scope: str = "source"
    # ── Teaching layer (2026-06-25, error-uniformity Phase B) ──────────────────
    # `situations` — one analysis, a FAMILY of situation-specific messages. The
    #   analyzer passes a situation key at the fire site (`report_*(…, situation=k)`);
    #   the render selects `situations[k]`, falling back to `message` when absent.
    #   Keys are validated against fire sites by `tests/test_diagnostic_catalog.py`.
    # `options` — a multi-choice remedy; rendered as a numbered list when present
    #   (else `corrected`). The structured form of the (d) "what to replace it with".
    situations: dict[str, str] = field(default_factory=dict)
    options: tuple[str, ...] = ()
    # ── Auto-fix (2026-08-08, #15 Phase 5 / S4) ───────────────────────────────
    # `fixable` — this code CAN produce a machine-applicable edit. It is a claim
    #   about the CODE, not about any one firing: a fixable code still yields no
    #   fix at a site that cannot compute one, and that is not a defect.
    #
    #   It is deliberately NOT inferred from `corrected` being non-empty. Nearly
    #   every code has a `corrected` string, but that string is PROSE written for
    #   a human ("declare/spell the variable correctly") — applying it as text
    #   would produce garbage. `fixable` is a per-code judgement recorded in the
    #   triage ledger, and the honest answer for most of the catalog is False
    #   (`feedback_world_class_no_silent_limits`: mark the non-fixable majority,
    #   never over-claim).
    fixable: bool = False


# ── Lint severity vocabulary (linter-design.md §4) ────────────────────────────
#   The catalog stores internal severity strings — `major`/`minor` for errors,
#   `warn`/`info` for warnings. The `envzn lint` surface (config overrides +
#   `--strict`) exposes a clean, user-facing set instead. `off` is config-only
#   (a code turned off); the catalog never carries it.
LINT_SEVERITIES = ("off", "info", "warn", "error")


def normalize_severity(catalog_severity: str) -> str:
    """Does:    maps an `ErrorMessage.severity` (`major`/`minor`/`warn`/`info`) onto the
             user-facing lint vocabulary (`error`/`warn`/`info`).
    When:    Compiler._effective_severity in common/ces.py, before manifest overrides
             and `--strict` apply.
    Expects: catalog_severity: a catalog entry's severity string.
    Returns: "error" for `major` or `minor`; `warn` and `info` unchanged; "warn" for any
             other string.
    Mutates: nothing.
    Fails:   an unknown string degrades to "warn" rather than silently vanishing.
    Errors:  never.
    """
    if catalog_severity in ("major", "minor"):
        return "error"
    if catalog_severity in ("warn", "info"):
        return catalog_severity
    return "warn"


# ── Errors (codes 1001–9099) ──────────────────────────────────────────────────

ERROR_MESSAGES: dict[int, ErrorMessage] = {
    10096: ErrorMessage(
        10096,
        "error",
        "type:implicit-conversion",
        "implicit conversion may lose or reinterpret the value",
        "int32 n = 0\n    n = big              // assignment\n"
        "    matchesAt(big)       // argument, param is int32\n"
        "    RETURN (big)         // return, declared int32",
        "n = big AS int32   // state the conversion (see docs/CONVERSIONS.md)",
        None,
        "I.F",
    ),
    # ── 1000–1099  Parse / Syntax ──────────────────────────────────────────────
    1001: ErrorMessage(
        1001,
        "major",
        "parse:declaration",
        "expected a type declaration at top level",
        "start() { }  // bare function not allowed",
        "CLASS App { METHOD start(String[] argv) RETURNS (int32 code) { } }",
        None,
        "I.E",
    ),
    1002: ErrorMessage(
        1002,
        "major",
        "parse:literal",
        "Unterminated char literal — missing closing quote",
        "char c = 'a",
        "char c = 'a'",
        None,
        "I.C",
    ),
    1003: ErrorMessage(
        1003,
        "major",
        "parse:lexer",
        "Unexpected character — not a valid token",
        "int32 x = 5 @ 3",
        "int32 x = 5 + 3",
        None,
        "I.C",
    ),
    # 1004 — RETIRED 2026-05-26 (CES gate cohort C9). Too generic — the
    # specific unexpected-token cases are owned by 1001 (top level),
    # 1003 (unexpected character), 1008 (in class body), 1009 (in
    # expression position), 1012 (mid-block EOF). Code is available
    # for reuse.
    1005: ErrorMessage(
        1005,
        "major",
        "parse:assignment",
        # WIDENED (#57): every fire site tests the same three-operator set
        # (ASSIGN / DEEP_ASSIGN / REBIND), so the old text was already wrong to
        # omit `=@`, and four more positions — indexed, field-chain, indexed
        # self, self-field — were raising uncoded prose for the identical rule.
        # One rule, one code; `corrected` states the rule rather than
        # transcribing one position's fix, and `situation` names the position.
        "expected an assignment operator — `=`, `:=`, or `=@`",
        "int32 a, b  5",
        "// insert the operator: `=` value · `:=` ownership · `=@` reference",
        None,
        "I.G",
        situations={
            "multi_assign": "expected an operator after multi-assignment names",
            "discard_slot": "unexpected token where a slot name belongs",
            "discard_multi": "expected an operator after `$?`-leading names",
            "indexed_self": "expected an operator after an indexed self LHS",
            "self_field": "expected an operator in a self-field assignment",
        },
    ),
    1006: ErrorMessage(
        1006,
        "major",
        "parse:exception",
        "expected 'as' after error type in CATCH",
        "CATCH (IOException) { }",
        "CATCH (IOException as e) { }",
        None,
        "I.M",
    ),
    1007: ErrorMessage(
        1007,
        "major",
        "parse:status",
        "Expected SUCCESS, FAILURE, or PARTIAL_SUCCESS after IS",
        "IF result IS done { }",
        "IF result IS SUCCESS { }",
        None,
        "I.M",
    ),
    1008: ErrorMessage(
        1008,
        "major",
        "parse:class-body",
        # `situations` added (#57) so the PRIMITIVE body — which parses to a
        # ClassDecl and admits the same members — can share this rule instead
        # of spending a second code on it. The two pre-existing fire sites
        # carry no situation, which is legal and reads as the generic case.
        "Unexpected token in class body",
        "CLASS Foo { ??? }",
        "CLASS Foo { int32 x\n  METHOD run() { } }",
        None,
        "I.K",
        situations={
            "class_body": "expected a field, METHOD, or INIT",
            "primitive_body": "a PRIMITIVE body takes INIT, METHOD, CLEANUP or field declarations",
            "member_name": "expected a member name here",
        },
    ),
    1009: ErrorMessage(
        1009,
        "major",
        "parse:expression",
        "Unexpected token in expression",
        "int32 x = + * 3",
        "int32 x = 2 * 3",
        None,
        "I.F",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 2 — superseded by E1008 parse:class-body and, at true EOF, E1012 parse:eof.
    # The survivors are WORSE: generic, and E1008 points at the parser's failure position
    # rather than the opening brace. Recorded as gh #228, which proposes reinstating THIS
    # message from the unclosed-brace path.
    # 1010: ErrorMessage(
    #     1010, "major", "parse:brace",
    #     'Missing closing brace — block never closed',
    #     'METHOD run() { IF a { }',
    #     'METHOD run() { IF a { } }',
    #     None, "I.G",
    # ),
    1011: ErrorMessage(
        1011,
        "major",
        "parse:method-sig",
        "method signature — expected a parameter list",
        "METHOD run { }",
        "METHOD run() { }",
        None,
        "I.K",
    ),
    1012: ErrorMessage(
        1012,
        "major",
        "parse:eof",
        "unexpected end of file",
        "CLASS Foo {",
        "CLASS Foo { }",
        None,
        "I.E",
    ),
    1013: ErrorMessage(
        1013,
        "major",
        "parse:when",
        "Expected colon after WHEN pattern",
        "WHEN Status s { }",
        "WHEN Status s: { }",
        None,
        "I.H",
    ),
    1014: ErrorMessage(
        1014,
        "major",
        "parse:identifier",
        "Expected identifier here",
        "CLASS 123 { }",
        "CLASS MyClass { }",
        None,
        "I.E",
    ),
    1015: ErrorMessage(
        1015,
        "major",
        "parse:type",
        "Expected type reference here",
        "METHOD run() RETURNS () { }",
        "METHOD run() RETURNS (int32 result) { }",
        None,
        "I.D",
    ),
    # 1016 — RETIRED 2026-05-26 (CES gate cohort C9). Superseded by
    # E8002 (string:unterminated). The string-literal family lives in
    # the 8xxx range; the 1xxx duplicate was catalog-only and never
    # wired. Code is available for reuse.
    # 1017 — RETIRED 2026-05-26 (CES gate cohort C9). Superseded by
    # E8003 (string:escape). Same reason as 1016 — string-literal
    # family is 8xxx-owned; the 1xxx duplicate was catalog-only and
    # never wired. Code is available for reuse.
    1018: ErrorMessage(
        1018,
        "major",
        "parse:params",
        "Unexpected token in method parameter list",
        "METHOD run(int32 x,) { }",
        "METHOD run(int32 x) { }",
        None,
        "I.K",
    ),
    1019: ErrorMessage(
        1019,
        "major",
        "parse:keyword",
        "Reserved keyword used as identifier",
        "int32 CLASS = 5",
        "int32 myClass = 5",
        None,
        "I.E",
    ),
    1020: ErrorMessage(
        1020,
        "major",
        "parse:underscore",
        "leading '_' is reserved for compiler identifiers",
        "int32 _count = 0",
        "int32 count = 0",
        None,
        "I.E",
    ),
    1021: ErrorMessage(
        1021,
        "major",
        "parse:enum-case",
        "Invalid ENUM case syntax",
        'ENUM Color { RED = "red", }',
        "ENUM Color { RED, GREEN, BLUE }",
        None,
        "I.K",
        situations={
            "out_of_range": "an ENUM case value must fit int64",
        },
    ),
    1022: ErrorMessage(
        1022,
        "major",
        "parse:for",
        "Invalid FOR loop syntax",
        "FOR i { }",
        "FOR i = 0 TO 10 { }",
        None,
        "I.H",
    ),
    1023: ErrorMessage(
        1023,
        "major",
        "parse:lambda",
        "lambda needs a parameter list or block",
        "String[] items = items->filter(LAMBDA:)",
        "String[] items = items->filter(LAMBDA x: x.length() > 0)",
        None,
        "I.F",
    ),
    1024: ErrorMessage(
        1024,
        "major",
        "parse:duplicate-field",
        "Duplicate field declaration in class body",
        "CLASS Foo { int32 x\n  int32 x }",
        "CLASS Foo { int32 x\n  int32 y }",
        None,
        "I.K",
    ),
    1025: ErrorMessage(
        1025,
        "major",
        "parse:match",
        "invalid MATCH — expected target or brace",
        "MATCH { WHEN 1: { } }",
        "MATCH value { WHEN 1: { } }",
        None,
        "I.H",
    ),
    # ── 2000–2099  Type System ─────────────────────────────────────────────────
    # 2001 — RETIRED 2026-05-04. Previously fired on optional types in
    # multi-return. The constitutional rule that motivated this diagnostic
    # ("Multi-return types may not contain optionals") was based on a
    # misunderstanding of absence semantics — a return slot describes value
    # content, not slot presence — and has been removed. The pipe form
    # `RETURNS (T value | STATUS status)` is the canonical shape for
    # non-throwing accessors that may have nothing to return. Code is
    # available for reuse.
    2002: ErrorMessage(
        2002,
        "major",
        "type:mismatch",
        "RHS type incompatible with declared type",
        'int32 x = "hello"',
        "int32 x = 42",
        None,
        "I.D",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 1 — superseded by E2103 type:undefined-type (4 fire sites; this had none).
    # A dead duplicate that outlived its replacement's arrival.
    # 2003: ErrorMessage(
    #     2003, "major", "type:undefined",
    #     'Undefined type',
    #     'Widget w = CREATE Widget()',
    #     'MyClass w = CREATE MyClass()',
    #     None, "I.D",
    # ),
    # 2004 — RETIRED 2026-06-26 (error-uniformity Phase E). `NONE` literal,
    # optional assignment, and `WHEN NONE` are all removed syntax — absence is the
    # bare-type-with-EMPTY model (I.D.iv). The rule referenced a dead concept and
    # had no fire site. Disposition A2.2 = RETIRE.
    2005: ErrorMessage(
        2005,
        "critical",
        "ambiguity:match-form",
        "ambiguous MATCH — EMPTY vs GROUP dispatch",
        "MATCH cfg { WHEN Type1 t: {} WHEN Type2 t: {} }",
        "MATCH cfg { WHEN EMPTY: {} WHEN Type1 t: {} }",
        "(A) Absence form — 'cfg' may be EMPTY; add WHEN EMPTY to handle the absent case\n"
        "(B) Group form — Type1/Type2 are GROUP variants; code is valid (DEFAULT recommended)\n"
        "(X) Exit and fix offline",
        "I.H",
        options=(
            "Add `WHEN EMPTY` — 'cfg' may be absent",
            "GROUP dispatch — Type1/Type2 are variants; code is valid",
        ),
    ),
    # 2006 — RETIRED 2026-05-26 (CES gate cohort C9). The `T?`
    # type-suffix that motivated this diagnostic was removed from
    # the language in §4.4 (bare-type-with-EMPTY model). The
    # parser now rejects `?` anywhere a type may appear via
    # E1031 (parse:optional-suffix). The CREATE-on-optional case
    # this diagnostic guarded is structurally unreachable. Code
    # is available for reuse.
    2007: ErrorMessage(
        2007,
        "major",
        "type:narrowing",
        "narrowing conversion requires IS or Convert",
        "int8 small = bigValue",
        "IF bigValue AS int8 THEN { int8 small = $RETURNED }",
        None,
        "I.D",
    ),
    # 2008 — RETIRED 2026-05-26 (CES gate cohort C9). Companion-class
    # access on primitives (`Integer.toString(x)` etc.) is not part
    # of the Envzn grammar — primitives are not class-typed and
    # have no `.` companion. `parse_primary` does not accept type
    # names as expression-position receivers, so the construct that
    # would have fired this diagnostic doesn't parse. Code is
    # available for reuse.
    2009: ErrorMessage(
        2009,
        "major",
        "type:reserved-complex",
        "complex_* types are reserved for V2",
        "complex_float x = CREATE complex_float(1.0, 2.0)",
        "// Use float64 for now; complex types arrive in V2",
        None,
        "I.D",
    ),
    # 2010, 2011 — RETIRED 2026-10-28 (translate REQUEST_remove_coalesce.md).
    # They typed the two sides of `??`, which no longer parses (E1164).
    # Codes are available for reuse.
    # 2012 — RETIRED 2026-05-26 (CES gate cohort C9). Envzn has no
    # cast syntax — `(T) expr` is not a grammar production. The
    # construct this diagnostic guarded doesn't parse. The Convert
    # singleton is the canonical conversion surface; misuse of it
    # surfaces through method-not-found / arg-type diagnostics on
    # the receiver, not as a casting violation. Code is available
    # for reuse.
    2013: ErrorMessage(
        2013,
        "major",
        "type:box-null",
        "Box[T] field accessed before assignment",
        "Box[Node] next\nNode n = next.value",
        "Box[Node] next = CREATE Node()\nNode n = next.value",
        None,
        "I.J",
    ),
    2014: ErrorMessage(
        2014,
        "major",
        "type:box-optional",
        "Box[T] always holds a value",
        "Box[Node]? next = EMPTY",
        "Box[Node] next := CREATE Node()   // Box is always present; drop the `?`",
        None,
        "I.J",
    ),
    2015: ErrorMessage(
        2015,
        "major",
        "type:enum-case",
        "Enum case used as wrong type",
        "Color c = CIRCLE  // CIRCLE is from Shape, not Color",
        "Color c = RED",
        None,
        "I.K",
    ),
    2016: ErrorMessage(
        2016,
        "critical",
        "type:class-inference",
        "Cannot CREATE a GROUP type",
        "Status result = CREATE(SUCCESS)",
        "Status result = SUCCESS",
        "(A) Assign the value directly — no CREATE needed for GROUP variants\n"
        "(B) CREATE a concrete class that belongs to this GROUP\n"
        "(X) Exit and fix offline",
        "I.K",
        options=(
            "Assign the variant directly — no CREATE for a GROUP",
            "CREATE a concrete class that belongs to the GROUP",
        ),
    ),
    2017: ErrorMessage(
        2017,
        "major",
        "type:return-mismatch",
        "returned type does not match declared type",
        'METHOD getCount() RETURNS (int32 n) { RETURN "five" }',
        "METHOD getCount() RETURNS (int32 n) { RETURN 5 }",
        None,
        "I.K",
        None,
        situations={
            "string_for_primitive": "returned a String where a primitive is declared",
            "string_for_class": "returned a String where a class is declared",
            "primitive_for_string": "returned a primitive where a String is declared",
            "primitive_for_class": "returned a primitive where a class is declared",
            "class_for_string": "returned a class where a String is declared",
            "class_for_primitive": "returned a class where a primitive is declared",
            # gh #469: a STATUS method returned something else. `RETURN ($!)` in a
            # pipe's ELSE is the usual one — `$!` is the failure's MESSAGE.
            "string_for_status": "returned a String where a STATUS is declared",
            "primitive_for_status": "returned a primitive where a STATUS is declared",
            "class_for_status": "returned a class where a STATUS is declared",
        },
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 1 — superseded by E7018 method:arg-count-mismatch, which is BETTER: it carries
    # situations distinguishing 'too few arguments' from 'too many arguments'.
    # 2018: ErrorMessage(
    #     2018, "major", "type:arg-count",
    #     "Wrong number of arguments in method call",
    #     'obj->draw(10, 20, "red", true)  // draw takes 2 args',
    #     'obj->draw(10, 20)',
    #     None, "I.K",
    # ),
    # Phase 8 family #3 (2026-09-19) — GENERALIZED from the String operand to
    # every type that does not define the operator, which now includes the three
    # VALUE-CLASS-BACKED primitives. Brian's ruling R1: `number` defines
    # `+ - * / ~/`, `decimal128` and `complex` define `+ - * /`, and NONE of them
    # defines `%`. The typer answered UNKNOWN for the rest, and every
    # slot-conformance arm returns early on an UNKNOWN type — so `number r = f % n`
    # was admitted in all four slots and clang answered `no viable conversion`.
    # A NEW code was not minted: "this operator is not an operation on this type"
    # is exactly the sentence this code has said since it was written, and the
    # example set is what needed widening.
    2019: ErrorMessage(
        2019,
        "major",
        "type:operator",
        "Operator not valid for this type",
        'bool result = "hello" - "world"\n'
        "    number r = n % 2                // `%` is not an operation on a number\n"
        "    complex z = c ~/ 2              // ℂ has no floor division",
        'bool result = "hello" == "world"\n'
        "    int32 r = (n AS int32) % 2      // say which domain the remainder is in",
        None,
        "I.F",
    ),
    2020: ErrorMessage(
        2020,
        "critical",
        "type:assignment",
        "String '=' needs a literal RHS",
        "String greeting = greet()",
        "String greeting := greet()",
        "(A) Use ':=' — for values computed at runtime (method calls, expressions)\n"
        "(B) Replace with a string literal and keep '=' — for compile-time constants\n"
        "(X) Exit and fix offline",
        "I.G",
        options=(
            "Use `:=` for a runtime-computed value",
            "Assign a string literal and keep `=`",
        ),
    ),
    2021: ErrorMessage(
        2021,
        "major",
        "type:arg-type",
        "Argument type does not match parameter type",
        "print(42)  // print expects String",
        "print(Convert->toString(42))",
        None,
        "I.K",
    ),
    2022: ErrorMessage(
        2022,
        "major",
        "type:collection-element",
        "collection elements must share one type",
        'int32[] nums = [1, "two", 3]',
        "int32[] nums = [1, 2, 3]",
        None,
        "I.J",
    ),
    # 2023 — RETIRED 2026-05-26 (CES gate cohort C9). Envzn has no
    # callable-value construct — every call is `recv->method(...)`
    # / `recv.method(...)` / implicit-self `method(...)`, all of
    # which parse as MethodCallExpr against a specific method name.
    # Bare `myInt()` parses as `MethodCallExpr(SelfRef(), 'myInt')`
    # which routes through method-not-found (E7019) when the name
    # is not a method. The "callable value" surface this diagnostic
    # imagined doesn't exist in the grammar. Code is available for
    # reuse.
    2023: ErrorMessage(
        2023,
        "major",
        "type:method-on-primitive",
        "cannot call a method on a primitive",
        "int32 a = 5\nint32 b = a->foo()      // primitives have no methods",
        "int32 a = 5\nString b := Convert->toString(a)   // use the Convert singleton",
        None,
        "I.D",
    ),
    2024: ErrorMessage(
        2024,
        "major",
        "type:non-object",
        "cannot access a member on a non-object",
        "int32 x = 5\nint32 y = x.value",
        "MyClass x = CREATE MyClass()\nint32 y = x.value",
        None,
        "I.K",
    ),
    2025: ErrorMessage(
        2025,
        "major",
        "type:comparison",
        "Incompatible types in comparison",
        'bool ok = 5 == "five"',
        'bool ok = Convert->toString(5) == "five"',
        None,
        "I.F",
    ),
    # ── 3000–3099  Ownership / Memory ─────────────────────────────────────────
    # 3001 — RETIRED 2026-05-26 (CES gate cohort C9). Superseded by
    # E3010 (memory:use-after-move) which fires from `analyzer.py`'s
    # legacy move-tracker and from the new `move_analysis.py` CFG-
    # aware pass shipped with the analyzer-pass infra (2026-05-02).
    # Code is available for reuse.
    # 3002 — RETIRED 2026-05-26 (CES gate cohort C9). Superseded by
    # E3011 (analyzer.py iterator-lock detector). Same semantic; the
    # 3xxx range was de-duplicated when the analyzer pass shipped.
    # Code is available for reuse.
    3003: ErrorMessage(
        3003,
        "major",
        "memory:ref-outlives-owner",
        "'&' reference may outlive its owner",
        "METHOD getRef() RETURNS (&MyClass r) { RETURN &localObj }",
        "// Return by value or use Box[T] for heap-allocated sharing",
        None,
        "I.I",
        options=(
            "Return by value",
            "Use `Box[T]` for heap-allocated sharing",
        ),
    ),
    # 3004 — RETIRED 2026-06-20 (orphan sweep, Bug #227). Superseded by E2079/E2080 (recursive-type construction diagnostics).
    3005: ErrorMessage(
        3005,
        "major",
        "memory:cleanup-missing",
        "Resource type requires CLEANUP block",
        "CLASS File { METHOD open() { handle = openFile() } }",
        "CLASS File { METHOD open() { handle = openFile() } CLEANUP { closeFile(handle) } }",
        None,
        "I.I",
    ),
    3006: ErrorMessage(
        3006,
        "major",
        "memory:box-uninitialized",
        "Box[T] field used before assignment",
        "CLASS Tree { Box[Node] root\n  METHOD get() { RETURN root.value } }",
        "CLASS Tree { Box[Node] root\n  METHOD init() { root = CREATE Node() } }",
        None,
        "I.J",
    ),
    3007: ErrorMessage(
        3007,
        "major",
        "memory:thread-capture-ref",
        "Thread lambda cannot capture variables by reference",
        "int32 count = 0\nThread t = Thread({ count += 1 })",
        "// Pass via CHANNEL instead of capturing",
        None,
        "I.L",
    ),
    3008: ErrorMessage(
        3008,
        "major",
        "memory:thread-capture-volatile",
        "Thread lambda cannot capture enclosing VOLATILE fields",
        "SHARED VOLATILE int32 state = 0\nThread t = Thread({ state = 1 })",
        "// Use CHANNEL to communicate state changes",
        None,
        "I.L",
    ),
    3009: ErrorMessage(
        3009,
        "major",
        "memory:current-thread-stored",
        "currentThread cannot be assigned, stored, or passed",
        "Thread self = currentThread",
        "// Use currentThread->sleep() and currentThread->isCancelled() directly",
        None,
        "I.L",
    ),
    3010: ErrorMessage(
        3010,
        "major",
        "memory:moved-var",
        "Variable accessed after being consumed",
        "nodes->append(item)\nprint(item.name)  // item was moved",
        "print(item.name)\nnodes->append(item)",
        None,
        "I.I",
    ),
    3011: ErrorMessage(
        3011,
        "critical",
        "memory:field-shadow",
        "local variable shadows a class field",
        "CLASS Counter { int32 count = 0\n  METHOD reset() { int32 count = 0 } }",
        "CLASS Counter { int32 count = 0\n  METHOD reset() { SELF.count = 0 } }",
        "(A) Keep as a new local variable — I intentionally want a local named '{name}'\n"
        "(B) Assign to the field instead — I meant: SELF.{name} = ...\n"
        "(X) Exit and fix offline",
        "I.E",
        options=(
            "Assign the field — `SELF.<field> = ...`",
            "Keep a new local — rename it to clear the shadow",
        ),
    ),
    3012: ErrorMessage(
        3012,
        "critical",
        "memory:redeclaration",
        # "in this scope" OVERCLAIMED: both fire sites test membership of
        # `declared_names`, which accumulates across the whole METHOD, so the
        # prior declaration is as often in an enclosing scope as in this one —
        # and the enclosing case is the commoner of the two, since Envzn forbids
        # shadowing anywhere. A developer told "this scope" looks for a
        # duplicate beside the line and finds none. (2026-08-28; pinned by
        # compiler-battery/e3012_redeclarationNestedScope.)
        "Name already declared in this or an enclosing scope",
        'String str := "outer"\n    WHILE i < 5 DO {\n        String str := "inner"   // redeclared\n    }',
        'String str := "outer"\n    WHILE i < 5 DO {\n        str := "inner"          // reassignment (no type)\n    }',
        "(A) Replace the second declaration with a plain assignment (remove the type)\n"
        "(B) Rename the second variable — I need two distinct variables\n"
        "(X) Exit and fix offline",
        "I.E",
        options=(
            "Reassign without a type — `x = ...`",
            "Rename — you need two distinct variables",
        ),
    ),
    3013: ErrorMessage(
        3013,
        "major",
        "memory:iterator-scope",
        "iterator accessed outside its creating block",
        "Iterator it := items->iterator()\n}\nit->next()",
        "{ Iterator it := items->iterator()\n  it->next() }",
        None,
        "I.J",
    ),
    # 3014 — RETIRED 2026-05-26 (CES gate cohort C9). Covered by the
    # E3010 / E3011 / E3012 iterator-lock family in `analyzer.py`.
    # The 3014 message is identical in semantics to 3011 ("Collection
    # is locked for iteration — mutation not allowed"); the catalog
    # carried both as a historical artifact. Code is available for
    # reuse.
    3015: ErrorMessage(
        3015,
        "major",
        "memory:group-recursion",
        "GROUP member type contains a GROUP-typed field",
        "CLASS Branch { Tree child }  // Tree is a GROUP",
        "CLASS Branch { Box[Tree] child }",
        None,
        "I.J",
    ),
    # ── 4000–4099  Control Flow ────────────────────────────────────────────────
    4001: ErrorMessage(
        4001,
        "major",
        "control:unreachable",
        "unreachable code after a RETURN/PANIC/UNREACHABLE!/BREAK/CONTINUE",
        'RETURN 0\nprint("done")  // unreachable',
        'print("done")\nRETURN 0',
        None,
        "I.H",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 1 — superseded by E1119 analyze:definite-return, which is BETTER: situations
    # 'IF without ELSE — the unguarded path falls through' / 'method reaches its end with
    # no RETURN or PANIC'. Independently reported as gh #11.
    # 4002: ErrorMessage(
    #     4002, "major", "control:missing-return",
    #     'non-void method can reach end without RETURN',
    #     'METHOD getValue() RETURNS (int32 v) { IF cond { RETURN 1 } }',
    #     'METHOD getValue() RETURNS (int32 v) { IF cond { RETURN 1 } RETURN 0 }',
    #     None, "I.K",
    # ),
    # 4003 — RETIRED 2026-08-02 (I.H.v.a.i, MATCH closed-set rule).
    # Policed `WHEN EMPTY:`, which was removed. Dereference safety is enforced at the point of USE by E2080.
    4004: ErrorMessage(
        4004,
        "major",
        "control:break-outside-loop",
        "BREAK used outside of a loop",
        "METHOD run() { BREAK }",
        "METHOD run() { FOR i = 0 TO 10 { IF done { BREAK } } }",
        None,
        "I.H",
    ),
    4005: ErrorMessage(
        4005,
        "major",
        "control:continue-outside-loop",
        "CONTINUE used outside of a loop",
        "METHOD run() { CONTINUE }",
        "METHOD run() { FOR i = 0 TO 10 { IF skip { CONTINUE } } }",
        None,
        "I.H",
    ),
    4006: ErrorMessage(
        4006,
        "major",
        "control:finally-after-return",
        "FINALLY must be declared before any RETURN or PANIC",
        "METHOD run() { RETURN 0\n  FINALLY { cleanup() } }",
        "METHOD run() { FINALLY { cleanup() }\n  RETURN 0 }",
        None,
        "I.M",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 2 — superseded by E1032 parse:grammar ('source does not match the grammar here'),
    # a generic parse error for a specific, nameable mistake.
    # 4007: ErrorMessage(
    #     4007, "major", "control:multiple-finally",
    #     'at most one FINALLY block per method',
    #     'METHOD run() { FINALLY { a() } FINALLY { b() } }',
    #     'METHOD run() { FINALLY { a()\n  b() } }',
    #     None, "I.M",
    # ),
    # 4008 — RETIRED 2026-06-20 (orphan sweep, Bug #214). Superseded by the parser's RETURN-in-FINALLY rejection (parse error).
    4009: ErrorMessage(
        4009,
        "major",
        "control:throw-in-finally",
        "PANIC is not allowed in FINALLY",
        'FINALLY { PANIC MyError("oops") }',
        "FINALLY { cleanup() }",
        None,
        "I.M",
        # FINALLY runs on every exit path, so it may not start one of its own
        # (I.M (b) of the TRY rules). E4008 owned RETURN until its 2026-06-20
        # retirement named a parser rejection that never existed; RETURN rides
        # here as a situation rather than reviving a retired number.
        situations={
            "return": "RETURN is not allowed in FINALLY",
        },
    ),
    # 4010 — RETIRED 2026-12-01 (Brian): an ELSE on a STATUS IS check is legal
    # (I.M.i (a.ii)). The code was never raised; MATCH stays the only way to bind
    # the message and code.
    # 4010: ErrorMessage(
    #     4010, "major", "control:status-else",
    #     'ELSE is invalid after STATUS IS',
    #     'IF s IS SUCCESS { } ELSE IF s IS FAILURE { }',
    #     'MATCH s { WHEN SUCCESS: { } WHEN FAILURE: { } }',
    #     None, "I.M",
    # ),
    4011: ErrorMessage(
        4011,
        "major",
        "control:nested-loop-anon",
        "Nested anonymous LOOP blocks are ambiguous",
        "LOOP $_ { LOOP $_ { } }",
        "LOOP $_ { LOOP $item { } }",
        None,
        "I.H",
    ),
    4012: ErrorMessage(
        4012,
        "major",
        "control:match-void",
        "MATCH target expression cannot be void",
        'MATCH print("hi") { }',
        "MATCH getStatus() { }",
        None,
        "I.H",
    ),
    # 4013 KEPT through the 2026-08-02 closed-set cut. Its two fire sites
    # police the type-narrowing form and the enum form — both retained — so a
    # duplicate `WHEN NORTH:` is still unreachable code. Only the example
    # moved off the removed literal-pattern syntax.
    4013: ErrorMessage(
        4013,
        "major",
        "control:when-unreachable",
        "Duplicate WHEN pattern",
        "MATCH d { WHEN NORTH: { } WHEN NORTH: { } }",
        "MATCH d { WHEN NORTH: { } WHEN SOUTH: { } }",
        None,
        "I.H",
    ),
    4030: ErrorMessage(
        4030,
        "major",
        "control:match-not-closed-set",
        "MATCH pattern must name an enum case, GROUP member, or STATUS kind",
        "MATCH n { WHEN 5: { } WHEN 1 TO 9: { } DEFAULT: { } }",
        "IF n == 5 THEN { } ELSE IF (n >= 1) AND (n <= 9) THEN { } ELSE { }",
        None,
        "I.H",
    ),
    4040: ErrorMessage(
        4040,
        "major",
        "control:match-not-exhaustive",
        "MATCH does not cover every case",
        "ENUM Hue { RED, GREEN, BLUE }\nMATCH h {\nWHEN RED: { }\n}   // GREEN and BLUE have no arm",
        "MATCH h {\nWHEN RED: { }\nWHEN GREEN: { }\nWHEN BLUE: { }\n}",
        None,
        "I.H",
    ),
    4031: ErrorMessage(
        4031,
        "major",
        "control:match-type-arm-needs-bind",
        "a MATCH arm naming a TYPE must bind it",
        "MATCH shape { WHEN Circle: { } }",
        "MATCH shape { WHEN Circle c: { } }",
        None,
        "I.H",
    ),
    # ── #67 LOOP ... WITH INDEX (2026-08-18) ────────────────────────────────
    # Control family, NOT 41xx: the design doc proposed 4117-4121 on the reading
    # that "control family max is 4110", but 4101-4110 is the CONCURRENCY family.
    # `control:*` tops at 4031, so the block continues here. (Brian, 2026-08-18.)
    # A LOOP over a non-iterable needs no code of its own: LOOP accepts exactly
    # what FOR ... IN accepts (locked rule 6) and rides ForInStmt, so E5013
    # already fires on it.
    # ── #69 LABEL — labelled blocks and multi-level exit (2026-08-18) ───────
    # Control family, continuing after #67's 4032-4034. NOT the design's proposed
    # 4122-4126: that range is the CONCURRENCY family (4101-4110), which the
    # design misread as the control ceiling.
    4035: ErrorMessage(
        4035,
        "major",
        "control:continue-names-non-loop",
        "CONTINUE needs a label that names a loop",
        "LABEL attempt { CONTINUE attempt }",
        "LABEL attempt { BREAK attempt }       // a block has no next iteration",
        None,
        "I.H",
    ),
    4036: ErrorMessage(
        4036,
        "major",
        "control:label-crosses-boundary",
        "a labelled jump cannot cross this boundary",
        "LABEL outer FOR a IN xs { PARALLEL { BREAK outer } }",
        "LABEL outer FOR a IN xs { PARALLEL { } }   // signal the outer loop instead",
        None,
        "I.H",
        situations={
            "parallel": "a PARALLEL body may outlive the labelled block",
            "concurrent": "a CONCURRENT body may run on another thread",
            "lambda": "a LAMBDA may outlive the labelled block",
        },
    ),
    4037: ErrorMessage(
        4037,
        "major",
        "control:label-jump-in-finally",
        "a labelled jump cannot appear in a FINALLY",
        "FINALLY { BREAK outer }",
        "FINALLY { }                            // as with RETURN and PANIC",
        None,
        "I.H",
    ),
    # A label's EXTENT is the block it prefixes, but its NAME is claimed for the
    # whole class file (Brian, 2026-08-18) — stricter than the extent on purpose,
    # so searching a class for a label finds exactly one declaration and no
    # reader has to work out which one a jump means.
    4038: ErrorMessage(
        4038,
        "major",
        "control:label-name-collides",
        "that label name is already used in this class",
        "LABEL scan FOR x IN xs { }   // ...and LABEL scan again in another METHOD",
        "LABEL rows FOR x IN xs { }   // one name, one place, per class",
        None,
        "I.H",
        situations={
            "duplicate": "one label name per class, not per block",
            "shadows_name": "the name is already a variable or parameter here",
        },
    ),
    4039: ErrorMessage(
        4039,
        "major",
        "control:label-malformed",
        "LABEL takes a name then a loop or block",
        "LABEL { }",
        "LABEL rows FOR x IN xs { }",
        None,
        "I.H",
        situations={
            "not_labellable": "LABEL prefixes a loop or a block only",
        },
    ),
    4032: ErrorMessage(
        4032,
        "major",
        "control:loop-index-readonly",
        "the LOOP index is read-only",
        "LOOP row IN orders WITH INDEX i { i = i + 1 }",
        "LOOP row IN orders WITH INDEX i { }   // i is the loop's own state",
        None,
        "I.H",
    ),
    4033: ErrorMessage(
        4033,
        "major",
        "control:loop-comma-pair",
        "LOOP does not take a comma pair",
        "LOOP i, row IN orders { }",
        "LOOP row IN orders WITH INDEX i { }",
        None,
        "I.H",
    ),
    4034: ErrorMessage(
        4034,
        "major",
        "control:with-index-on-non-loop",
        "WITH INDEX belongs to LOOP only",
        "FOR row IN orders WITH INDEX i { }",
        "LOOP row IN orders WITH INDEX i { }",
        None,
        "I.H",
    ),
    # Phase 8 family #3, Brian's ruling R7c (2026-09-19) — REWORDED. The text
    # was SELF-REFUTING: "must be numeric" was the sentence a `float` bound got,
    # and a float IS numeric, while a `char8` bound — not numeric at all — passed
    # the check in silence because `_INTEGER_TYPES` carries the char widths. The
    # code has always demanded an INTEGER; only the text said otherwise. It now
    # says what a FOR loop actually needs, and the char/octet half is deferred to
    # E2144, which owns the counter-position sentence for those kinds.
    4014: ErrorMessage(
        4014,
        "major",
        "control:for-bounds",
        "a FOR loop counts, so its bounds must be whole numbers",
        'FOR i = "a" TO "z" { }        // a String is not a count\n'
        "    FOR i = 0 UNTIL rate { }      // `rate` is a float64 — 2.5 iterations?",
        "FOR i = 0 TO 26 { }\n"
        "    FOR i = 0 UNTIL (rate AS int32) { }   // say how the float becomes a count",
        None,
        "I.H",
    ),
    # ── 5000–5099  Collections / Iteration ────────────────────────────────────
    # 5001 — RETIRED 2026-06-20 (orphan sweep, Bug #222). By design: String indexing is supported, so s[0] is valid.
    # 5002 — RETIRED 2026-06-20 (orphan sweep, Bug #223). By design: out-of-bounds is a runtime bounds check; no static past-the-end diagnostic.
    5003: ErrorMessage(
        5003,
        "major",
        "collections:mutation-lock",
        "source is locked by a live borrow",
        'StringView w := b->view(0, 5)   STATUS s = b->append("x")',
        '{ StringView w := b->view(0, 5)  use(w) }   STATUS s = b->append("x")',
        None,
        "I.J",
    ),
    # 5004 — RETIRED 2026-05-26 (CES gate cohort C9). Superseded by
    # E3013 (memory:iterator-scope) which is the canonical code for
    # "iterator accessed outside the block where it was created".
    # The 5xxx duplicate was catalog-only and never wired; the
    # `memory:` family in 3xxx is the home for iteration-lifetime
    # diagnostics. Code is available for reuse.
    5027: ErrorMessage(
        5027,
        "major",
        "collections:fixed-index-out-of-bounds",
        "constant index is outside the fixed array",
        "int32[4] primes\nint32 x = primes[9]       // a fixed array of 4 has indices 0 to 3",
        "int32[4] primes\nint32 x = primes[3]",
        None,
        "I.J.i",
    ),
    5005: ErrorMessage(
        5005,
        "major",
        "collections:mixed-types",
        "Array literal contains mixed types",
        'int32[] arr = [1, "two", 3.0]',
        "int32[] arr = [1, 2, 3]",
        None,
        "I.J",
    ),
    5006: ErrorMessage(
        5006,
        "major",
        "absence:empty-non-object",
        "EMPTY applies only to an object handle",
        "int32 count = EMPTY        // primitive is never absent\n"
        'String name = EMPTY        // String is always present — use ""',
        'int32 count = 0\nString name = ""',
        None,
        "I.D",
    ),
    # 5007 — RETIRED 2026-06-20 (orphan sweep, Bug #210). Superseded by E2037 (the live Hashable/Equatable type-constraint check).
    5008: ErrorMessage(
        5008,
        "major",
        "collections:set-equatable",
        "Set element type must implement Equatable",
        "{MyClass} items = EMPTY",
        "{String} items = EMPTY  // String is Equatable",
        None,
        "I.J",
    ),
    5009: ErrorMessage(
        5009,
        "major",
        "collections:for-in-non-iterable",
        "FOR IN target is not iterable",
        "FOR x IN 42 { }",
        "FOR x IN myArray { }",
        None,
        "I.H",
    ),
    # 5010 retired 2026-05-04. The append-semantics ambiguity prompt
    # predated the canonical method-name pair (`append` = owns,
    # `appendCopy` = COPY). The pair itself disambiguates structurally;
    # asking the dev to confirm intent after they typed `append` was
    # just friction (every kernel collection that called `data->append`
    # tripped a fatal-no-prompt in non-interactive mode and required
    # an `.evrc` answer). Removed entirely; analyzer now consumes the
    # arg unconditionally on `->append(x)`.
    # 5011 — RETIRED 2026-05-26 (CES gate cohort C9). Superseded by
    # E4011 (control:nested-loop-anon) which is the canonical code
    # for "nested anonymous LOOP blocks are ambiguous". The 5xxx
    # duplicate was catalog-only; the `control:` family in 4xxx is
    # the home for loop-shape diagnostics. Code is available for
    # reuse.
    # DEAD-CANDIDATE 2026-08-18 — E5012 RESERVED FOR FOREACH IN V3.
    # E5012 was the FOREACH arm of the shared iterability gate; E5013 is the
    # FOR-IN arm (analyze/expr_diagnostics.py, `_check_iterable_receiver`) —
    # one check, two codes, one per spelling, which is the synonym duplication
    # FOREACH's withdrawal removes. FOREACH was withdrawn from V1 2026-08-18
    # (Brian) and is rejected at parse by E1163, so no ForEachStmt can be
    # constructed and this code cannot fire.
    #
    # COMMENTED OUT rather than deleted, and deliberately NOT added to the
    # battery-coverage allowlist: leaving the catalog entry live would need an
    # allowlist slot and push uncovered errors 98 -> 99, RAISING a ratchet
    # ceiling for a code that can no longer exist. Removing it from the code
    # set instead holds the count at 98.
    #
    # RESTORE THIS ENTRY when DESIGN_QUEUE #68 (`FOREACH ... STEP`, V3,
    # post-LLVM) relights FOREACH — together with `_check_foreach_iterable`
    # and its dispatch in expr_diagnostics.py, the parser dispatch in
    # parse/parser/stmt_simple.py, and `parse_foreach` in stmt_control.py, all
    # commented out under this same date. The number 5012 stays reserved in the
    # meantime so it is never re-issued for a different meaning.
    #     5012: ErrorMessage(
    #         5012, "major", "collections:foreach-non-iterable",
    #         "FOREACH requires a collection type",
    #         'FOREACH x IN 42 { }',
    #         'FOREACH x IN myList { }',
    #         None, "I.H",
    #     ),
    5013: ErrorMessage(
        5013,
        "major",
        "collections:for-in-non-array",
        "FOR IN target is not an array",
        "FOR x IN myDict { }",
        "FOR x IN myArray { }",
        None,
        "I.H",
    ),
    # ── 6000–6099  Class / Interface / Struct / Group ─────────────────────────
    6001: ErrorMessage(
        6001,
        "critical",
        "oop:empty-interface",
        "INTERFACE declares no methods",
        "INTERFACE Runnable { }",
        "INTERFACE Runnable { METHOD run() }",
        "(A) I'll add method declarations — stop so I can add them\n"
        "(B) Change to GROUP — I want a type classifier with no methods\n"
        "(X) Exit and fix offline",
        "I.K",
        options=(
            "Add method declarations to the INTERFACE",
            "Change to GROUP — a classifier with no methods",
        ),
    ),
    6002: ErrorMessage(
        6002,
        "major",
        "oop:empty-group",
        "GROUP declares no member types",
        "GROUP Shape { }",
        # NOT `{ SUCCESS, FAILURE, PARTIAL_SUCCESS }`, which this entry taught
        # until 2026-08-11: those are STATUS kinds, not types, and a GROUP is a
        # set of TYPES — E6081 now rejects exactly that shape.
        "GROUP Shape { Circle, Square }",
        None,
        "I.K",
    ),
    6003: ErrorMessage(
        6003,
        "major",
        "oop:struct-object-field",
        "STRUCT fields must be primitives or String",
        "STRUCT Point { MyClass obj }",
        "STRUCT Point { int32 x\n  int32 y }",
        None,
        "I.K",
    ),
    6004: ErrorMessage(
        6004,
        "major",
        "oop:struct-method",
        "STRUCT may not have methods",
        "STRUCT Point { int32 x\n  METHOD move() { } }",
        "CLASS Point { int32 x\n  METHOD move() { } }",
        None,
        "I.K",
    ),
    6005: ErrorMessage(
        6005,
        "major",
        "oop:struct-extends",
        "STRUCT may not use EXTENDS or IMPLEMENTS",
        "STRUCT Point EXTENDS Shape { }",
        "CLASS Point EXTENDS Shape { }",
        None,
        "I.K",
    ),
    6006: ErrorMessage(
        6006,
        "major",
        "oop:abstract-not-implemented",
        "Abstract method not implemented in subclass",
        "CLASS Dog EXTENDS Animal { }  // Animal.speak() is abstract",
        'CLASS Dog EXTENDS Animal { METHOD speak() { print("woof") } }',
        None,
        "I.K",
    ),
    6007: ErrorMessage(
        6007,
        "major",
        "oop:final-class",
        "Cannot extend a FINAL CLASS",
        "CLASS Child EXTENDS FinalParent { }",
        "// Remove FINAL from parent, or do not extend it",
        None,
        "I.K",
        options=(
            "Remove `FINAL` from the parent",
            "Do not extend it",
        ),
    ),
    6008: ErrorMessage(
        6008,
        "major",
        "oop:final-method",
        "Cannot override a FINAL METHOD",
        "OVERRIDE FINAL METHOD run() { }",
        "// Remove FINAL from parent method, or do not override it",
        None,
        "I.K",
        options=(
            "Remove `FINAL` from the parent method",
            "Do not override it",
        ),
    ),
    6009: ErrorMessage(
        6009,
        "major",
        "oop:private-field",
        "Class field is private",
        "int32 x = obj.privateField",
        "// Add an accessor method to the class, or declare field as SHARED",
        None,
        "I.K",
        options=(
            "Add an accessor method to the class",
            "Declare the field `SHARED`",
        ),
    ),
    6010: ErrorMessage(
        6010,
        "major",
        "oop:shared-field-mutation",
        "SHARED field mutable only within its hierarchy",
        "SHARED int32 count\n// from outside: obj.count = 5",
        "// Use SHARED VOLATILE to allow mutation from subclasses",
        None,
        "I.K",
    ),
    6011: ErrorMessage(
        6011,
        "major",
        "oop:missing-super-init",
        "subclass INIT must call SUPER() first",
        "CLASS Child EXTENDS Parent { METHOD init() { setup()\n  SUPER() } }",
        "CLASS Child EXTENDS Parent { METHOD init() { SUPER()\n  setup() } }",
        None,
        "I.K",
    ),
    6012: ErrorMessage(
        6012,
        "major",
        "oop:super-not-first",
        "SUPER() must be the first INIT statement",
        "CLASS Child EXTENDS Parent { METHOD init() { int32 x = 5\n  SUPER() } }",
        "CLASS Child EXTENDS Parent { METHOD init() { SUPER()\n  int32 x = 5 } }",
        None,
        "I.K",
    ),
    # 6013 — RETIRED 2026-09-15. It required an enum carrying methods to declare
    # `IMPLEMENTS`, which presumed an enum could have methods at all. It cannot:
    # an ENUM is a named, ordered list of cases with numbers attached, and
    # `EnumDecl` has always carried `cases` alone — no `implements`, no
    # `methods`. The rule described a language feature the compiler never built,
    # so this code had no fire site and could never have been reached. The
    # Constitution's I.K.ii(c) prose that mandated it was excised in the same
    # change; Article III's grammar had said `enum_decl = "ENUM", identifier,
    # "{", enum_case, {...}, "}"` all along, so the two articles disagreed and
    # the grammar was the one telling the truth.
    #
    # THE NUMBER IS RESERVED for repurposing (Brian, 2026-09-15) — reuse it for
    # an unrelated rule rather than treating 6013 as permanently spent.
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 2 — superseded by E1021 parse:enum-case ('Invalid ENUM case syntax'), which points
    # its caret at the offending value but explains nothing about the rule.
    # 6014: ErrorMessage(
    #     6014, "major", "oop:enum-mixed-raw-values",
    #     'enum raw values need one primitive type',
    #     'ENUM Status { OK = 200, ERR = "error" }',
    #     'ENUM Status { OK = 200, ERR = 500 }',
    #     None, "I.K",
    # ),
    6015: ErrorMessage(
        6015,
        "major",
        "oop:group-member-recursion",
        "GROUP member field has the GROUP's type",
        "CLASS Branch { Tree subtree }  // Tree is the GROUP",
        "CLASS Branch { Box[Tree] subtree }",
        None,
        "I.J",
    ),
    6016: ErrorMessage(
        6016,
        "major",
        "oop:struct-no-fields",
        "STRUCT must declare at least one field",
        "STRUCT Empty { }",
        "STRUCT Point { int32 x\n  int32 y }",
        None,
        "I.K",
    ),
    # 6017 — RETIRED 2026-05-26 (CES gate cohort C9). The VOLATILE
    # field-modifier rule this diagnostic guarded was retired
    # 2026-05-13 — `parse_struct` no longer accepts VOLATILE as a
    # field modifier (the keyword is reserved for future use per
    # CONSTITUTION §Memory Model > Reference Checker > Reserved).
    # See `parser.py:1110` for the parser-side retirement comment.
    # Code is available for reuse.
    6018: ErrorMessage(
        6018,
        "major",
        "oop:multiple-extends",
        "CLASS may EXTENDS at most one parent",
        "CLASS C EXTENDS A, B { }",
        "CLASS C EXTENDS A IMPLEMENTS B { }  // or use interfaces",
        None,
        "I.K",
    ),
    6019: ErrorMessage(
        6019,
        "major",
        "oop:enum-extends",
        "ENUM may use neither EXTENDS nor IMPLEMENTS",
        "ENUM Color IMPLEMENTS Colorable { RED GREEN }",
        "ENUM Color { RED GREEN }   // an enum is a list of cases, nothing more",
        None,
        "I.K",
    ),
    6020: ErrorMessage(
        6020,
        "major",
        "oop:interface-not-implemented",
        "class does not implement all interface methods",
        "CLASS Dog IMPLEMENTS Runnable { }  // run() not implemented",
        "CLASS Dog IMPLEMENTS Runnable { METHOD run() { } }",
        None,
        "I.K",
    ),
    6021: ErrorMessage(
        6021,
        "major",
        "oop:interface-method-body",
        "Interface method may not have a body",
        'INTERFACE I { METHOD run() { print("hi") } }',
        "INTERFACE I { METHOD run() }",
        None,
        "I.K",
    ),
    6022: ErrorMessage(
        6022,
        "critical",
        "oop:override-on-abstract",
        "OVERRIDE not needed for an abstract method",
        "OVERRIDE METHOD speak() { }  // parent speak() is abstract",
        "METHOD speak() { }  // no OVERRIDE needed for abstract implementations",
        "(A) Remove OVERRIDE — it is not required when implementing abstract methods\n"
        "(B) Show me why — explain the OVERRIDE rule\n"
        "(X) Exit and fix offline",
        "I.K",
    ),
    6023: ErrorMessage(
        6023,
        "major",
        "oop:interface-conflict",
        "Interface inheritance conflict",
        "INTERFACE C EXTENDS A AND B { }  // A and B both declare run() with different types",
        "// Resolve conflict by declaring a merged run() signature in C",
        None,
        "I.K",
    ),
    6024: ErrorMessage(
        6024,
        "major",
        "oop:enum-non-exhaustive-method",
        "enum method must MATCH all cases",
        "ENUM Color { RED, GREEN, BLUE }\n// method only handles RED and GREEN",
        "// Add WHEN BLUE or DEFAULT to cover all cases",
        None,
        "I.K",
        options=(
            "Add a `WHEN` for the missing variant",
            "Add a `DEFAULT` branch",
        ),
    ),
    6025: ErrorMessage(
        6025,
        "major",
        "oop:field-group-type",
        "a recursive GROUP-typed class field must use Box[T]",
        "CLASS Node { Tree parent }  // Tree is a GROUP",
        "CLASS Node { Box[Tree] parent }",
        None,
        "I.J",
    ),
    6026: ErrorMessage(
        6026,
        "major",
        "oop:duplicate-field-name",
        "field name conflicts with an inherited field",
        "CLASS Child EXTENDS Parent { int32 sharedField }  // Parent already has sharedField",
        "// Rename the field in Child or use the inherited one directly",
        None,
        "I.K",
        options=(
            "Rename the field in the child",
            "Use the inherited field directly",
        ),
    ),
    # ── 7000–7099  Method Signatures ──────────────────────────────────────────
    # 7001 — RETIRED 2026-06-20 (orphan sweep, Bug #208). Param default values
    # are not a V1 feature — the parser rejects ALL param defaults (even a valid
    # primitive literal like `int32 x = 5`) with a parse error, so there is no
    # accepted default for this semantic check to constrain. Reinstate alongside
    # the param-defaults feature (tracked separately) if/when it lands.
    7002: ErrorMessage(
        7002,
        "major",
        "method:variadic-not-last",
        "variadic parameter must come last",
        "METHOD run(String... args, int32 count) { }",
        "METHOD run(int32 count, String... args) { }",
        None,
        "I.K",
    ),
    7003: ErrorMessage(
        7003,
        "major",
        "method:multiple-variadic",
        "at most one variadic parameter per method",
        "METHOD run(String... names, int32... ids) { }",
        "METHOD run(String... names) { }",
        None,
        "I.K",
    ),
    7004: ErrorMessage(
        7004,
        "major",
        "method:variadic-non-array",
        "variadic parameter type must be an array",
        "METHOD run(String... s) { }  // String... is treated as String[]",
        "METHOD run(String... args) { }",
        None,
        "I.K",
    ),
    7005: ErrorMessage(
        7005,
        "major",
        "method:named-return-missing",
        "named return not assigned on all paths",
        "METHOD run() RETURNS (int32 result) { IF cond { result = 5 } }",
        "METHOD run() RETURNS (int32 result) { IF cond { result = 5 } ELSE { result = 0 } RETURN (result) }",
        None,
        "I.K",
    ),
    # 7006 — RETIRED 2026-06-20 (orphan sweep, Bug #224). Superseded by
    # E2052/E2053 (Bug #134 return-arity family). The single-value-for-multi-slot
    # hole this code described (`RETURNS (int32 a, String b) { RETURN (1) }`) was
    # closed by extending the E2053 ReturnStmt check, so the live code now fully
    # covers return-count mismatch.
    7007: ErrorMessage(
        7007,
        "major",
        "method:override-param-mismatch",
        "override parameter types differ from the parent",
        "OVERRIDE METHOD run(String x) { }  // parent run(int32 x)",
        "OVERRIDE METHOD run(int32 x) { }",
        None,
        "I.K",
    ),
    7008: ErrorMessage(
        7008,
        "major",
        "method:override-return-mismatch",
        "override return type differs from the parent",
        "OVERRIDE METHOD getValue() RETURNS (String s) { }  // parent returns int32",
        "OVERRIDE METHOD getValue() RETURNS (int32 n) { }",
        None,
        "I.K",
    ),
    7009: ErrorMessage(
        7009,
        "major",
        "method:ref-in-signature",
        "'&' is not valid in method signatures",
        "METHOD keep(&Array[int32] xs) { }",
        "METHOD keep(Array[int32] xs) { }  // the declared type says how it is passed — plain (own) / REFERENCE / MUTABLE REFERENCE",
        None,
        "I.I.vi",
        fixable=True,
    ),
    7010: ErrorMessage(
        7010,
        "major",
        "method:interface-incompatible",
        "method signature incompatible with the implemented interface",
        "CLASS Dog IMPLEMENTS Animal { METHOD speak(int32 n) { } }  // Animal.speak() takes no args",
        "CLASS Dog IMPLEMENTS Animal { METHOD speak() { } }",
        None,
        "I.K",
    ),
    7011: ErrorMessage(
        7011,
        "major",
        "method:param-shadows-field",
        "Method parameter name shadows a class field",
        "CLASS C { int32 count\n  METHOD add(int32 count) { } }",
        "CLASS C { int32 count\n  METHOD add(int32 amount) { count += amount } }",
        None,
        "I.E",
    ),
    7012: ErrorMessage(
        7012,
        "major",
        "method:param-shadows-return",
        "parameter name duplicates a named return",
        "METHOD run(int32 result) RETURNS (int32 result) { }",
        "METHOD run(int32 input) RETURNS (int32 result) { }",
        None,
        "I.E",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 2 — superseded by E9015 module:no-entry-point ('Executable module has no entry
    # class'), which is WORSE: the developer DID write start(), so being told there is no
    # entry class sends them looking for the wrong thing.
    # 7013: ErrorMessage(
    #     7013, "critical", "method:start-signature",
    #     'start() method found but has wrong signature',
    #     'METHOD start(String[] argv) RETURNS (int32 code) { ... }',
    #     'METHOD start() RETURNS STATUS { ... }    // INIT(String[] argv) receives argv',
    #     "(A) This is my entry point — fix the signature to match start() RETURNS STATUS\n"
    #     "(B) This is not the entry point — I will rename this method\n"
    #     "(X) Exit and fix offline",
    #     "I.N",
    #     options=(
    #         "Entry point — make it `start() RETURNS STATUS`",
    #         "Not the entry point — rename the method",
    #     ),
    # ),
    # 7014 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: start() returns STATUS by the TaskStarter interfaces, checked as any interface method; the old int32 rule has no fire site.
    # 7014: ErrorMessage(
    #     7014, "major", "method:start-return",
    #     'start() must return int32',
    #     'METHOD start(String[] argv) RETURNS (String msg) { }',
    #     'METHOD start(String[] argv) RETURNS (int32 code) { }',
    #     None, "I.N",
    # ),
    7015: ErrorMessage(
        7015,
        "major",
        "method:local-shadows-param",
        "Local variable name shadows a method parameter",
        "METHOD run(int32 count) { int32 count = 0 }",
        "METHOD run(int32 count) { int32 localCount = 0 }",
        None,
        "I.E",
    ),
    7016: ErrorMessage(
        7016,
        "major",
        "method:consumed-after-append",
        "Variable passed to ->append() is consumed",
        "items->append(obj)\nprint(obj.name)  // obj was consumed",
        "print(obj.name)\nitems->append(obj)",
        None,
        "I.I",
    ),
    7017: ErrorMessage(
        7017,
        "major",
        "method:deprecated",
        "This method is deprecated — see suggestion for replacement",
        "",
        "// See DEPRECATED message on the method for guidance",
        None,
        "I.K",
    ),
    7018: ErrorMessage(
        7018,
        "major",
        "method:arg-count-mismatch",
        "Method call has wrong number of arguments",
        "result = obj->compute(1, 2, 3)  // compute takes 2 args",
        "result = obj->compute(1, 2)",
        None,
        "I.K",
        None,
        situations={
            "too_few": "too few arguments for this method",
            "too_many": "too many arguments for this method",
            "count_mismatch": "argument count matches no overload of this method",
        },
    ),
    # 7019 — RETIRED 2026-06-20 (orphan sweep, Bug #213). Superseded by E6065 (method-not-found, de-collided in Bug #200).
    # 7020 (method:missing-override) is a WARNING per I.K.vi(c) — moved to
    # WARNING_MESSAGES so it fires via report_warning (non-blocking). The integer
    # stays reserved here so it is not re-issued as an error.
    # RESERVED / NOT YET ENFORCED (no fire site). Mandatory return-consumption
    # is not wired — a bare fire-and-forget call is legal today. The discard
    # marker is `$?` (single `$? := call()` or a multi-return slot `a, $? := f()`);
    # the earlier `$_` spelling was never tokenized. Text kept in sync with `$?`.
    7021: ErrorMessage(
        7021,
        "major",
        "method:return-value-discarded",
        "Return value discarded without '$?'",
        "obj->parse(data)  // parse returns (int32, String) but result ignored",
        "int32 code, String msg := obj->parse(data)\n// or discard it: $? := obj->parse(data)",
        None,
        "I.M",
    ),
    7022: ErrorMessage(
        7022,
        "major",
        "method:lambda-multi-return",
        "lambda block needs exactly one RETURN",
        "items->map(LAMBDA(x) { IF x > 0 { RETURN (x) } RETURN (-x) })",
        "items->map(LAMBDA(x) { int32 result = IF x > 0 { x } ELSE { -x }\n  RETURN (result) })",
        None,
        "I.F",
    ),
    7023: ErrorMessage(
        7023,
        "major",
        "method:lambda-no-return",
        "lambda block needs a RETURN statement",
        "items->map(LAMBDA(x) { int32 y = x * 2 })",
        "items->map(LAMBDA(x) { int32 y = x * 2\n  RETURN (y) })",
        None,
        "I.F",
    ),
    # Bug #59 — LAMBDA signature-inference diagnostics (I.F.v). The expected
    # signature is inferred from how the receiving method invokes the parameter;
    # these fire on a mismatch or when it cannot be inferred.
    7027: ErrorMessage(
        7027,
        "major",
        "method:lambda-arity",
        "lambda parameter count mismatch",
        "items->map(LAMBDA(x, y): x + y)",
        "items->map(LAMBDA x: x + 1)",
        None,
        "I.F",
    ),
    7028: ErrorMessage(
        7028,
        "major",
        "method:lambda-return-type",
        "lambda return type mismatch",
        "items->filter(LAMBDA x: x + 1)",
        "items->filter(LAMBDA x: x > 0)",
        None,
        "I.F",
    ),
    7030: ErrorMessage(
        7030,
        "major",
        "method:lambda-uninferable",
        "lambda signature cannot be inferred",
        "METHOD run(LAMBDA f) RETURNS int32 { RETURN (0) }",
        "METHOD run(LAMBDA f) RETURNS int32 { RETURN (f(0)) }",
        None,
        "I.F",
    ),
    # 7033 — param-modes G5 (docs/specifications-implemented/param-modes-design.md
    # §4.5, Constitution I.I.vi(a.iv)). A closure is invoked, never read or
    # written through its caller, so a lambda parameter has one mode: plain.
    7033: ErrorMessage(
        7033,
        "major",
        "method:lambda-param-mode",
        "a LAMBDA parameter is always plain",
        "METHOD map(REFERENCE LAMBDA func) RETURNS Array[T]",
        "METHOD map(LAMBDA func) RETURNS Array[T]   // the callee owns the closure",
        None,
        "I.I.vi",
    ),
    7031: ErrorMessage(
        7031,
        "major",
        "method:lambda-non-parameter",
        "LAMBDA allowed only as parameter type",
        "METHOD make() RETURNS LAMBDA { ... }",
        "METHOD apply(LAMBDA f) RETURNS int32 { RETURN (f(0)) }",
        None,
        "I.F",
    ),
    # ── 8000–8099  String / Formatting (hard errors only; W8001 is a warning) ─
    8002: ErrorMessage(
        8002,
        "major",
        "string:unterminated",
        "Unterminated string — missing closing quote",
        'String s = "hello world',
        'String s = "hello world"',
        None,
        "I.D",
    ),
    8003: ErrorMessage(
        8003,
        "major",
        "string:escape",
        "Invalid escape sequence in string literal",
        r'String s = "\q"',
        r'String s = "\n"  // or "\\q" for literal backslash-q',
        None,
        "I.D",
        situations={
            "char_literal": "Invalid escape sequence in char literal",
        },
    ),
    8004: ErrorMessage(
        8004,
        "major",
        "string:dollar-plain",
        "'$' in a plain string is a literal character",
        'String msg = "Hello $name"',
        'String msg := ("Hello $1")->format(name)',
        None,
        "I.D",
    ),
    8005: ErrorMessage(
        8005,
        "major",
        "string:format-placeholder",
        "->format() placeholder out of range ($1–$9)",
        '("$1 $2 $3 $4 $5 $6 $7 $8 $9 $10")->format(a,b,c,d,e,f,g,h,i,j)',
        "// Split into multiple format calls for > 9 args",
        None,
        "I.D",
    ),
    8006: ErrorMessage(
        8006,
        "major",
        "string:char-overflow",
        "Char literal value exceeds Unicode range (U+0000–U+10FFFF)",
        "char c = '\\U+200000'",
        "char c = '\\U+1F600'",
        None,
        "I.D",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # OBSOLETE — the rule was REVERSED, not superseded. String gained `operator []`, so `s[0]`
    # now compiles; there is nothing left to reject.
    # 8007: ErrorMessage(
    #     8007, "major", "string:index-access",
    #     'String has no [] indexing',
    #     'char c = str[0]',
    #     'char c = str->charAt(0)',
    #     None, "I.D",
    # ),
    8008: ErrorMessage(
        8008,
        "major",
        "string:method-on-non-string",
        "String method called on a non-String type",
        "int32 len = myInt->length()",
        "int32 len = myString->length()",
        None,
        "I.D",
    ),
    8009: ErrorMessage(
        8009,
        "major",
        "string:multiline-delimiter",
        'Multi-line string must use the /" delimiter',
        'String s = "line one\nline two"',
        'String s = /"\nline one\nline two\n"/',
        None,
        "I.D",
    ),
    8010: ErrorMessage(
        8010,
        "major",
        "string:format-type-mismatch",
        "->format() argument type mismatches its placeholder",
        '("Value: $1")->format(myObject)',
        '("Value: $1")->format(Convert->toString(myObject))',
        None,
        "I.D",
    ),
    # ── 9000–9099  Module / File Organization ─────────────────────────────────
    9001: ErrorMessage(
        9001,
        "critical",
        "module:name-mismatch",
        "manifest filename does not match module name",
        '// folder: my_app/  my_app.json: { "name": "myApp" }',
        '// Either rename file to myApp.json or update json field to "my_app"',
        "(A) The json field is wrong — I will update the name field to match the filename stem\n"
        "(B) The filename is wrong — I will rename the json file to match the name field\n"
        "(X) Exit and fix offline",
        "I.N",
        options=(
            "Update the json `name` to match the filename",
            "Rename the json file to match the `name`",
        ),
    ),
    9002: ErrorMessage(
        9002,
        "major",
        "module:dependency-not-found",
        "dependency path not found",
        '{ "path": "../nonexistent_module" }',
        '{ "path": "../existing_module" }',
        None,
        "I.N",
        scope="resource",
    ),
    9003: ErrorMessage(
        9003,
        "major",
        "module:interfaces-ev-content",
        "interfaces.ev holds only INTERFACE, GROUP, STRUCT",
        "// interfaces.ev: CLASS MyHelper { }",
        "// Move CLASS MyHelper to MyHelper.ev",
        None,
        "I.N",
    ),
    9004: ErrorMessage(
        9004,
        "major",
        "module:structs-ev-content",
        "structs.ev must contain only STRUCT declarations",
        "// structs.ev: CLASS Config { }",
        "// Move CLASS Config to Config.ev",
        None,
        "I.N",
    ),
    9005: ErrorMessage(
        9005,
        "major",
        "module:multiple-top-level",
        "each .ev file holds one class, interface or namespace",
        "// MyFile.ev: CLASS A { } CLASS B { }",
        "// Split into A.ev and B.ev",
        None,
        "I.N",
    ),
    # 9006 — RETIRED 2026-06-20 (orphan sweep, Bug #231). By design: a lone INTERFACE in a non-grouping file is the W1003 warning, not an error.
    9007: ErrorMessage(
        9007,
        "major",
        "module:group-wrong-file",
        "GROUP declarations must go in interfaces.ev",
        "// Dog.ev: GROUP Status { SUCCESS, FAILURE }",
        "// Move GROUP Status to interfaces.ev",
        None,
        "I.N",
    ),
    9008: ErrorMessage(
        9008,
        "major",
        "module:struct-shares-file",
        "STRUCT belongs in structs.ev, its own file, or its class's file",
        "// Codec.ev: INTERFACE Codec { ... }  +  STRUCT Frame { int32 n }",
        "// Put STRUCT Frame in its own Frame.ev, in structs.ev, or in the file of the one class that uses it",
        None,
        "I.N",
    ),
    9009: ErrorMessage(
        9009,
        "major",
        "module:no-ev-files",
        "No .ev files found in module folder",
        "// my_module/ contains only my_module.json",
        "// Add at least one .ev file with a CLASS or ENUM declaration",
        None,
        "I.N",
    ),
    9010: ErrorMessage(
        9010,
        "major",
        "module:duplicate-symbol",
        "duplicate type name in the module",
        "// A.ev and B.ev both declare CLASS Config",
        "// Rename one of them",
        None,
        "I.N",
        situations={
            "foreign_twice": "a FOREIGN binding is declared twice in one file",
        },
    ),
    9011: ErrorMessage(
        9011,
        "major",
        "module:circular-dependency",
        "circular module dependency detected",
        "// A depends on B, B depends on A",
        "// Introduce a shared third module C with no dependency on A or B",
        None,
        "I.N",
    ),
    9012: ErrorMessage(
        9012,
        "major",
        "module:unknown-target",
        "build target must be executable or shared_library",
        '{ "target": "lib" }',
        '{ "target": "shared_library" }',
        None,
        "I.N",
    ),
    9013: ErrorMessage(
        9013,
        "major",
        "module:manifest-malformed",
        "<ModuleName>.json is missing a required field (name, version, target)",
        '{ "name": "myapp" }',
        '{ "name": "myapp", "version": "1.0.0", "target": "executable" }',
        None,
        "I.N",
    ),
    9014: ErrorMessage(
        9014,
        "major",
        "module:dependencies-malformed",
        "dependencies.json must be a JSON array",
        '{ "deps": ["../other"] }',
        '[{ "path": "../other" }]',
        None,
        "I.N",
    ),
    # RETIRED 2026-11-19 (gh #386, Brian) — the manifest is the only authority on an
    # executable's entry: E9032 refuses an executable whose manifest names none, and
    # E9036 / E9037 / E9069 judge the class it names. Counting `start` methods to find
    # "the" entry is gone. Its battery case is parked in compiler-battery/_retired/.
    # 9015: ErrorMessage(
    #     9015, "major", "module:no-entry-point",
    #     'Executable module has no entry class',
    #     '// No class has start(String[] argv) RETURNS (int32 code)',
    #     '// Add start(String[] argv) RETURNS (int32 code) to one class',
    #     None, "I.N",
    # ),
    # RETIRED 2026-11-19 (gh #386, Brian) — a module may hold any number of `start()`
    # methods (every TaskStarter job); the manifest names the one entry. Its battery
    # case is parked in compiler-battery/_retired/.
    # 9016: ErrorMessage(
    #     9016, "major", "module:multiple-entry-points",
    #     'more than one class declares start()',
    #     '// App.ev and Main.ev both define METHOD start()',
    #     '// Remove start() from all but one class',
    #     None, "I.N",
    # ),
    9017: ErrorMessage(
        9017,
        "major",
        "module:manifest-not-found",
        "module manifest not found — expected <ModuleName>.json",
        "// my_module/ has no my_module.json",
        '// Create my_module.json: { "name": "my_module", "version": "1.0.0", "target": "executable" }',
        None,
        "I.N",
        scope="resource",
    ),
    9018: ErrorMessage(
        9018,
        "major",
        "module:transitive-dep-missing",
        "transitive dependency could not be resolved",
        "// A depends on B; B depends on C; C not found",
        "// Ensure all transitive dependencies are present and their paths are correct",
        None,
        "I.N",
        scope="resource",
    ),
    9019: ErrorMessage(
        9019,
        "major",
        "module:self-dependency",
        "Module lists itself as a dependency",
        '// my_module/dependencies.json: [{ "path": "." }]',
        "// Remove self-reference from dependencies.json",
        None,
        "I.N",
    ),
    # ── 3xxx additional ────────────────────────────────────────────────────────
    3016: ErrorMessage(
        3016,
        "major",
        "memory:thread-lambda-ref",
        "Thread lambda cannot capture a local variable by reference",
        'String msg = "hello"\nThread t = Thread({ print(msg) })',
        "// Send msg through a CHANNEL before starting the thread",
        None,
        "I.L",
    ),
    3017: ErrorMessage(
        3017,
        "major",
        "memory:thread-expression-lambda",
        "Thread argument must be a block-form lambda",
        "Thread t = Thread(LAMBDA x: x + 1)",
        "Thread t = Thread(LAMBDA() { int32 result = compute()\n  RETURN (result) })",
        None,
        "I.L",
    ),
    3018: ErrorMessage(
        3018,
        "major",
        "memory:thread-instance-method",
        "Thread lambda cannot capture instance methods",
        "Thread t = Thread({ SELF->process() })",
        "// Extract data before thread, pass via CHANNEL",
        None,
        "I.L",
    ),
    # 3019 — RETIRED 2026-05-26 (CES gate cohort C9). Covered by the
    # iterator-lock family — modifying a collection while an iterator
    # is alive fires E3011 (mutation during lock). The "stale iterator
    # use" angle this code highlighted is the same root cause from
    # the other end of the iterator's lifetime. Code is available
    # for reuse.
    3020: ErrorMessage(
        3020,
        "major",
        "memory:moved-in-return",
        "Variable returned after being consumed",
        "nodes->append(item)\nRETURN item",
        "RETURN item\nnodes->append(item)  // append after return is unreachable — rethink design",
        None,
        "I.I",
    ),
    # 3021 — RETIRED 2026-06-20 (orphan sweep, Bug #228). Superseded by E3010 (field-read-after-move is reported as use-after-move).
    3021: ErrorMessage(
        # Memory-safety is the floor the constitution never trades (I.A), so a
        # borrow that would outlive its referent is an ERROR. The NARROW trigger
        # matters: a temporary passed to an ordinary borrow param is SAFE and
        # stays legal — `insertCopy("d", CREATE DynamicString("v4"))` bridges via
        # `_ev_borrow_of`, whose `const T&` extends the temporary across the call.
        # Only a param whose borrow is RETAINED (stored into a field with `=@`)
        # can dangle, and only that shape fires. Measured before this existed:
        # the read returned 0 instead of 42, silently.
        3021,
        "critical",
        "memory:temporary-borrow-retained",
        "temporary cannot be stored as a REFERENCE",
        "Ref danger := CREATE Ref(CREATE Node(42))   // Ref stores its param with =@",
        "Node n := CREATE Node(42)\nRef safe := CREATE Ref(n)   // `n` outlives `safe`",
        None,
        "I.I",
    ),
    3022: ErrorMessage(
        3022,
        "major",
        "memory:cleanup-return",
        "RETURN inside CLEANUP skips remaining steps",
        "CLEANUP { RETURN 0 }",
        "CLEANUP { closeResource() }",
        None,
        "I.I",
    ),
    3023: ErrorMessage(
        3023,
        "major",
        "memory:multi-owner",
        "Value assigned to two variables",
        "MyClass a = CREATE MyClass()\nMyClass b = a  // two owners?",
        "MyClass a = CREATE MyClass()\nMyClass b := a  // explicit deep copy",
        None,
        "I.I",
    ),
    3024: ErrorMessage(
        3024,
        "major",
        "memory:possibly-moved",
        "variable possibly moved before this read",
        "IF cond { other := x }\nuse(x)  // x possibly moved on the IF branch",
        "IF cond { other := x } ELSE { other := x.clone() }\nuse(other)",
        None,
        "I.I",
    ),
    3025: ErrorMessage(
        3025,
        "major",
        "memory:move-from-reference-field",
        "Cannot use `:=` with a REFERENCE-field source",
        "MyClass other := .refField  // refField is REFERENCE",
        "MyClass other := .refField.clone()  // deep-copy the referent",
        None,
        "I.I",
    ),
    3026: ErrorMessage(
        3026,
        "major",
        "memory:moved-out-field-used",
        "an always-present field is used while it is moved out",
        "Widget x := .w\n.w->draw()  // .w was moved out on the line above",
        "Widget x := .w\n.w := CREATE Widget()  // write it back before any read",
        None,
        "I.I",
    ),
    3027: ErrorMessage(
        3027,
        "major",
        "memory:auto-clone-reference-field",
        "AUTO clone() cannot deep-copy a class with REFERENCE fields",
        "CLASS Node IMPLEMENTS Cloneable { REFERENCE Node next\n  AUTO METHOD clone() { } }",
        "CLASS Node IMPLEMENTS Cloneable { REFERENCE Node next\n  METHOD clone() RETURNS Node { /* rewire next */ } }",
        None,
        "I.I",
    ),
    3028: ErrorMessage(
        3028,
        "major",
        "memory:auto-clone-foreign-type-field",
        "AUTO clone() cannot copy a FOREIGN_TYPE field",
        "CLASS Wrap IMPLEMENTS Cloneable { FOREIGN_TYPE (some_cpp_t) handle\n  AUTO METHOD clone() { } }",
        "CLASS Wrap IMPLEMENTS Cloneable { FOREIGN_TYPE (some_cpp_t) handle\n  METHOD clone() RETURNS Wrap { /* copy explicitly */ } }",
        None,
        "I.I",
    ),
    3029: ErrorMessage(
        3029,
        "major",
        "memory:multi-return-reference-homogeneity",
        "RETURNS-clause class positions must agree on REFERENCE-ness",
        "METHOD pick() RETURNS (REFERENCE Foo a | Foo b) { }",
        "METHOD pick() RETURNS (REFERENCE Foo a | REFERENCE Foo b) { }",
        None,
        "I.I",
    ),
    3030: ErrorMessage(
        3030,
        "major",
        "memory:multi-assign-op-mismatch-owning",
        "a multi-assign with `=@` requires a REFERENCE-returning method",
        "Foo a, Bar b =@ owningCall()  // owningCall has no REFERENCE positions",
        "Foo a, Bar b := owningCall()",
        None,
        "I.I",
    ),
    3031: ErrorMessage(
        3031,
        "major",
        "memory:multi-assign-op-mismatch-reference",
        "a multi-assign binding a REFERENCE-returning method must use `=@`",
        "Foo a, Bar b := refCall()  // refCall returns at least one REFERENCE",
        "Foo a, Bar b =@ refCall()",
        None,
        "I.I",
    ),
    # ── 3032–3035 — ARC / escaping-reference family (V1 Part: ARC). ──────────────
    # Ownership has three dispositions (§9.1): owned (unique), borrow (provably
    # outlived, zero-cost raw pointer), and strong (atomic-refcounted `_ev_shared`,
    # used only for an escaping reference the analyzer cannot prove outlives-safe).
    # The borrow is mandatory wherever provable; a strong ref is a last resort.
    3032: ErrorMessage(
        3032,
        "major",
        "memory:strong-ref-reducible-to-borrow",
        "SHARED MUTABLE REFERENCE field binds a SELF-reachable referent",
        "SHARED MUTABLE REFERENCE Mon m  // .m =@ ._ownedMon — SELF-owned, borrow proven",
        "Mon m                            // own it directly; no separate reference needed",
        None,
        "I.I",
    ),
    3033: ErrorMessage(
        3033,
        "major",
        "memory:strong-ref-cycle",
        "Strong (refcounted) reference closes an ownership cycle",
        "CLASS A { SHARED MUTABLE REFERENCE B b }\nCLASS B { SHARED MUTABLE REFERENCE A a }  // A→B→A cycle",
        "CLASS A { SHARED MUTABLE REFERENCE B b }\nCLASS B { MUTABLE REFERENCE A a }          // one edge borrows",
        None,
        "I.I",
    ),
    3034: ErrorMessage(
        3034,
        "major",
        "memory:escaping-ref-into-value-storage",
        "an escaping reference cannot be stored in value storage",
        "REFERENCE Foo[] views  // escaping reference into a value array",
        "Own the values — `Foo[] items`",
        None,
        "I.I",
    ),
    # 3035 — RETIRED 2026-09-28 (Brian, shared-arc-design.md). "Escaping reference
    # onto a type that cannot be made shared-eligible" had no fire site (gh #328):
    # the only escaping form, a SHARED MUTABLE REFERENCE, already requires a SHARED
    # CLASS referent (E2117), and every SHARED CLASS is shared-eligible. Nothing is
    # left for it to catch. Code available for reuse.
    # 3035: ErrorMessage(
    #     3035, "major", "memory:escaping-ref-unpromotable",
    #     "escaping reference's referent cannot be made shared-eligible",
    #     'SHARED MUTABLE REFERENCE Plain p  // Plain is not a SHARED CLASS',
    #     'SHARED CLASS Plain IMPLEMENTS Shareable { ... }',
    #     None, "I.I",
    # ),
    3036: ErrorMessage(
        3036,
        "major",
        "memory:unsafe-access-outside-unsafe-block",
        "FOREIGN_TYPE field accessed outside an UNSAFE block",
        "int32 fam = res.ai_family   // res is a FOREIGN_TYPE handle, not in an UNSAFE block",
        "UNSAFE { int32 fam = res.ai_family }",
        None,
        "I.N",
    ),
    3037: ErrorMessage(
        3037,
        "major",
        "memory:unsafe-handle-escapes-confinement",
        "FOREIGN_TYPE handle may not be stored",
        "CLASS S { AddrInfo cached }   // AddrInfo is a FOREIGN_TYPE handle",
        "CLASS S { opaque cached }     // store opaque; rehydrate inside UNSAFE",
        None,
        "I.N",
    ),
    3050: ErrorMessage(
        3050,
        "major",
        "memory:opaque-foreign-outside-unsafe",
        "opaque[H] over a C handle outside UNSAFE",
        "opaque box := opaque[SQLITE3]->wrap(h)   // not in an UNSAFE block",
        "UNSAFE { opaque box := opaque[SQLITE3]->wrap(h) }",
        None,
        "I.D",
    ),
    3051: ErrorMessage(
        3051,
        "major",
        "memory:handle-from-owned-place",
        "UNSAFE handle would hold freed memory",
        "MODIFY METHOD put(Crate c) { .b = c }   // c destroys the Crate when put() ends",
        "MODIFY METHOD put(Crate c) { .b = c->clone() }   // the handle takes a fresh copy",
        None,
        "I.I",
    ),
    3052: ErrorMessage(
        3052,
        "major",
        "foreign:result-returned-unbound",
        "a C result must be bound to a local before RETURN",
        "RETURN (FOREIGN::ev_atomic_i32_load(.native))   // the C result leaves unnamed",
        "int32 current = FOREIGN::ev_atomic_i32_load(.native)\nRETURN (current)",
        None,
        "I.N",
    ),
    3038: ErrorMessage(
        3038,
        "major",
        "memory:borrow-into-owning-param",
        "borrow cannot satisfy an owning parameter",
        "items->append(arr[i])           // arr[i] is a borrowed REFERENCE T; append takes ownership",
        "items->append(arr[i]->clone())  // hand over an owned copy",
        None,
        "I.I",
    ),
    3039: ErrorMessage(
        3039,
        "major",
        "reference:mode-flip-unsupported",
        "reference mode-flip not supported in V1",
        "REFERENCE Widget h =@ .anchor\nh := CREATE Widget()   // handle → owning",
        "REFERENCE Widget h =@ .anchor\nWidget owned := CREATE Widget()   // use a fresh local",
        None,
        "I.I",
    ),
    # 3040 — the escape/outlives walk's floor-advancing diagnostic (OFA Layer 2,
    # verify phase). Fires on a field-store escape (`.field =@ local`) whose source
    # is a method-LOCAL that is NOT moved into self: the local is freed at method
    # exit, so the longer-lived field is left dangling. This is the flow fact the
    # structural prover cannot decide (it permissively accepts the bare-local
    # field-store via the splice relaxation, assuming a move into self that the
    # walk proves absent). See compiler/verify/escape_flow.py (METHOD_LOCAL).
    #
    # WIDENED 2026-09-30 (hazard 1, the reference walk): the same PROVEN dangle when
    # the reference is held by an OBJECT — any class with a REFERENCE field, an
    # iterator or a view included — that outlives the source it borrows. Fired by
    # verify/reference_flow.py. A site the walk cannot decide is E3045 / E3046, never
    # this code: E3040 asserts a proof.
    3040: ErrorMessage(
        3040,
        "major",
        "memory:escaping-local-reference",
        "a reference outlives the source it borrows",
        'String local := "x"\nPeek p := CREATE Peek(local)   // Peek holds a REFERENCE to local\n'
        "RETURN (p)                      // local dies here; p still points at it",
        "Keep the holder inside the scope of its source, move the value into the "
        "holder instead of borrowing it, or hand over a copy with DUPLICATE",
        None,
        "I.I",
    ),
    # 3041 — inline FOREIGN { } removal gate (DESIGN_QUEUE #35). An inline
    # raw-C++ block bypasses the `allows_foreign` opt-in — the one ungated
    # native passthrough. Removed everywhere (kernel included): native code is
    # reached through FOREIGN BIND against a separately-compiled shim. Fires in
    # an analyze/ pass (both backends). See compiler/analyze/foreign_block_diagnostics.py.
    3041: ErrorMessage(
        3041,
        "major",
        "foreign:inline-block-removed",
        "inline FOREIGN { } block is not permitted",
        "METHOD m() { FOREIGN { ::some_c_call(); } }   // raw C++ in .ev — removed (#35)",
        "FOREIGN BIND some_c_call(...) RETURNS ...      // reach native code through a bound shim",
        None,
        "I.N",
    ),
    # 3042 — the `allows_foreign` opt-in gate for the FOREIGN BIND family
    # (BIND / BIND CONSTANT / FOREIGN_TYPE BIND). A module may declare any of
    # these only if its manifest sets `"allows-foreign": true` (I.N(h)). Was a
    # bare uncoded ValueError; given a real code alongside #35. (The inline-block
    # form is a separate, unconditional error — E3041 — with no allows_foreign escape.)
    3042: ErrorMessage(
        3042,
        "major",
        "foreign:requires-allows-foreign",
        'FOREIGN BIND requires "allows-foreign": true in the module manifest',
        "FOREIGN BIND getpid() RETURNS int32            // manifest has no allows-foreign",
        'set "allows-foreign": true in <module>.json     // opt in to the foreign boundary',
        None,
        "I.N",
    ),
    3043: ErrorMessage(
        3043,
        "major",
        "memory:move-from-subscript",
        "a subscript is not a removal",
        "sink->append(arr[0])            // arr[0] is a slot, not a value you own",
        "IF arr->remove(0) THEN { sink->append($=) }   // remove() moves it out",
        None,
        "I.I",
    ),
    # 3044 — the STRUCTURAL half of I.J.i(d)'s view rule: the two escape clauses.
    # A view is a non-owning window that holds a pointer to its source's EvArray
    # OBJECT (EV_stringview.hpp:49, `const EvArray<char32_t>* source`). That
    # indirection is what makes a GROWN source safe (the object does not move)
    # and a TRUNCATED one panic (the live length still bounds-checks) — and it is
    # exactly what makes a DESTROYED source fatal: the pointer dangles and there
    # is nothing left to bounds-check against. Reproduced as a SIGSEGV once the
    # allocator is churned between the RETURN and the read (gh #256).
    #
    # STRUCTURAL, not flow. I.J.i(d) forbids the escape outright rather than
    # asking whether the container happens to outlive the view, so no liveness
    # proof is needed and this belongs beside E5003 — the (d.ii) mutation lock —
    # in analyze/, not in the OFA escape walk. That walk's shape (2) is
    # return-by-REFERENCE of a `=@` binding, a different construct; its own
    # design records that it would close zero live view sites today.
    #
    # Provenance is `->view(start, length)`, which I.J.i(d) names as the way a
    # view is obtained. A view built by CREATE-ing the kernel class directly is
    # the hand-written case whole-program-memory-safety-design.md assigns to the
    # sidecar-gated walk (gh #191); it is deliberately not claimed here.
    3044: ErrorMessage(
        3044,
        "major",
        "memory:escaping-view",
        "a view outlives the local it borrows",
        'String local := "HELLO"\nStringView v := local->view(0, 5)\nRETURN (v)',
        "RETURN (CREATE String(v->copy()))   // materialise the slice into owned storage",
        None,
        "I.J",
        None,
        situations={
            "returned": "a view of a local is returned from this method",
            "stored_in_field": "a view is stored into a field that outlives it",
        },
    ),
    # ── 4xxx additional ────────────────────────────────────────────────────────
    # 4015 — RETIRED 2026-05-04. Previously fired as a hard error on empty
    # IF bodies. Per §Anonymous Blocks ("an empty block `{}` is valid but
    # produces a compiler warning"), empty IF bodies are now covered by
    # W10001 (style:empty-block). Code is available for reuse.
    4016: ErrorMessage(
        4016,
        "major",
        "control:catch-too-broad",
        "RECOVER block catches base Error",
        "RECOVER (Error e) { }",
        "RECOVER (IOException e) { }",
        None,
        "I.M",
    ),
    4017: ErrorMessage(
        4017,
        "major",
        "control:try-no-catch",
        "TRY has no RECOVER and no FINALLY",
        "TRY { risky() }",
        "TRY { risky() } RECOVER (IOException e) { handle(e) }",
        None,
        "I.M",
    ),
    4018: ErrorMessage(
        4018,
        "major",
        "control:status-without-check",
        "STATUS value assigned but never checked",
        "STATUS s = operation()",
        "STATUS s = operation()\nIF s IS FAILURE { handleError(s) }",
        None,
        "I.M",
    ),
    4019: ErrorMessage(
        4019,
        "major",
        "control:when-guard-always-false",
        "WHEN guard is always false (unreachable)",
        "WHEN 5 IF false: { }",
        "// Remove the unreachable WHEN clause",
        None,
        "I.H",
    ),
    4020: ErrorMessage(
        4020,
        "major",
        "control:match-on-non-value",
        "MATCH target must produce a value",
        'MATCH print("hi") { }',
        "STATUS s = doWork()\nMATCH s { }",
        None,
        "I.H",
    ),
    # 4021 — RETIRED 2026-06-20 (orphan sweep, Bug #221). By design: a constant-condition loop is legal (event loops); no diagnostic intended.
    4022: ErrorMessage(
        4022,
        "major",
        "control:throw-non-error",
        "PANIC argument must extend Error",
        'PANIC "something went wrong"',
        'PANIC MyError("something went wrong")',
        None,
        "I.M",
    ),
    # ── 5xxx additional ────────────────────────────────────────────────────────
    # 5014 — RETIRED 2026-06-20 (orphan sweep, Bug #211). Superseded by E2114 (the Comparable constraint check on ->sort()).
    5015: ErrorMessage(
        5015,
        "major",
        "collections:append-wrong-type",
        "->append() argument type differs from the element",
        'int32[] nums = EMPTY\nnums->append("five")',
        "int32[] nums = EMPTY\nnums->append(5)",
        None,
        "I.J",
    ),
    5016: ErrorMessage(
        5016,
        "major",
        "collections:dict-remove-status",
        "Dictionary->remove() returns (K, STATUS)",
        'myDict->remove("key")  // ignored: K + STATUS are dropped',
        'STATUS s\nString k, s := myDict->remove("key")\nIF s IS SUCCESS { /* key was present */ }',
        None,
        "I.J",
    ),
    5017: ErrorMessage(
        5017,
        "major",
        "collections:set-add-type",
        "->add() argument type differs from Set element",
        '{int32} ids = EMPTY\nids->add("abc")',
        "{int32} ids = EMPTY\nids->add(42)",
        None,
        "I.J",
    ),
    5018: ErrorMessage(
        5018,
        "major",
        "collections:negative-index",
        "array index is negative",
        "int32 x = arr[-1]",
        "int32 x = arr[arr.size() - 1]",
        None,
        "I.J",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # OBSOLETE — superseded BY DESIGN. Array bounds are enforced at RUNTIME by the _ValueArray
    # check, which is the memory-safety floor; the static possibly-empty check was dropped
    # in favour of it.
    # 5019: ErrorMessage(
    #     5019, "major", "collections:empty-array-access",
    #     'indexing a possibly-empty array',
    #     'int32 first = arr[0]  // arr may be empty',
    #     'IF arr.size() > 0 { int32 first = arr[0] }',
    #     None, "I.J",
    # ),
    # DEAD-CANDIDATE 2026-08-18 — E5020 RESERVED FOR FOREACH IN V3.
    # Same treatment as E5012 above, for a different reason: E5020 has NO
    # firing site anywhere in the compiler and did not have one before the
    # FOREACH withdrawal either — it was already inert, and had been sitting on
    # the battery-coverage allowlist as "unclassified — pending case or
    # inert-confirmation". This is the confirmation: it is inert.
    #
    # Removing it from the code set drops uncovered errors 98 -> 97, a ratchet
    # IMPROVEMENT (re-baseline to bank it). Restored text below is the original
    # FOREACH wording, not the FOR-IN wording it briefly carried on 2026-08-18 —
    # if #68 relights FOREACH in V3, FOREACH is what this diagnostic is about,
    # and the FOR-IN case is E5013's arm. The number 5020 stays reserved so it
    # is never re-issued for a different meaning.
    #     5020: ErrorMessage(
    #         5020, "major", "collections:foreach-mutation",
    #         'FOREACH body modifies its iteration variable',
    #         'FOREACH x IN items { x = transform(x) }',
    #         'FOR i = 0 UNTIL items.size() { items[i] = transform(items[i]) }',
    #         None, "I.H",
    #     ),
    # ── 8xxx additional hard errors ────────────────────────────────────────────
    8011: ErrorMessage(
        8011,
        "major",
        "string:format-no-placeholders",
        "->format() args but no placeholders in string",
        '("hello world")->format(name)',
        '("hello $1")->format(name)',
        None,
        "I.D",
    ),
    8012: ErrorMessage(
        8012,
        "major",
        "convert:to-int-unchecked",
        "Convert->toInt32 STATUS must be checked",
        "int32 n := Convert->toInt32(&str)",
        "STATUS s\nint32 n, s := Convert->toInt32(&str)\nIF s IS FAILURE { handle() }",
        None,
        "I.D",
    ),
    8013: ErrorMessage(
        8013,
        "major",
        "string:equality-operator",
        "'==' compares String references — use ->equals()",
        "bool same = strA == strB",
        "bool same = strA->equals(strB)",
        None,
        "I.D",
    ),
    8014: ErrorMessage(
        8014,
        "major",
        "string:mutation",
        "String cannot be modified in place",
        "str[0] = 'H'",
        "String newStr := str->replace(str->charAt(0), 'H')",
        None,
        "I.D",
    ),
    8015: ErrorMessage(
        8015,
        "major",
        "string:char-index-out-of-bounds",
        "->charAt() index is statically out of bounds",
        'char c = "hi"->charAt(5)',
        'char c = "hi"->charAt(1)  // "hi" has indices 0 and 1',
        None,
        "I.D",
    ),
    8016: ErrorMessage(
        8016,
        "major",
        "string:char-vs-string",
        "char expected — single-char string given",
        'char c = "a"',
        "char c = 'a'",
        None,
        "I.D",
    ),
    8017: ErrorMessage(
        8017,
        "major",
        "string:format-missing-argument",
        "placeholder has no matching argument",
        '("$1 and $2")->format(only_one_arg)     // $2 has no argument',
        '("$1 and $2")->format(arg1, arg2)',
        None,
        "I.D",
    ),
    8021: ErrorMessage(
        8021,
        "major",
        "string:format-unused-argument",
        "argument never referenced by any placeholder",
        '("$1 only")->format(a, b)               // b is dropped silently',
        '("$1 and $2")->format(a, b)',
        None,
        "I.D",
    ),
    # gh #289 (Brian, 2026-10-25): a `:` directly after `$N` opens a format spec,
    # and a spec that parses to NOTHING used to swallow the colon silently —
    # `("$1: $2")` rendered `a b`, and `("https://$1:$2$3")` dropped the colon
    # between host and port. A literal colon there is written `$:`.
    8022: ErrorMessage(
        8022,
        "major",
        "string:format-empty-spec",
        "`:` after a placeholder opens a format spec, and none follows",
        '("$1: $2")->format(key, value)          // prints "key value"',
        '("$1$: $2")->format(key, value)         // `$:` is a literal colon',
        None,
        "I.D",
    ),
    8018: ErrorMessage(
        8018,
        "major",
        "string:comparison-case",
        "case-sensitive comparison — use ->equalsIgnoreCase()?",
        'bool ok = input->equals("YES")',
        'bool ok = input->equalsIgnoreCase("yes")',
        None,
        "I.D",
    ),
    8019: ErrorMessage(
        8019,
        "major",
        "lex:numeric-literal-suffix",
        "C/Rust numeric-literal suffixes are not valid",
        "uint64 x = 14757395258967641293u    // or 1ll, 0xFFu, 1.5f, 42i32, ...",
        "uint64 x = 14757395258967641293     // bare literal; LHS type sets the shape",
        None,
        "I.C",
    ),
    8020: ErrorMessage(
        8020,
        "major",
        "format:spec-type-mismatch",
        "format() spec type-letter is incompatible with the argument type",
        'float64 pi = 3.14\n("[$1:x]")->format(pi)   // E8020 — :x on float',
        'int32 n = 255\n("[$1:x]")->format(n)        // "ff"',
        None,
        "stdio-spec.md#44-format-spec",
    ),
    1116: ErrorMessage(
        1116,
        "major",
        "parse:bitwise-comparison-mix",
        "bitwise and comparison operators need parenthesized grouping",
        "IF (value BAND mask == 0) { ... }",
        "IF ((value BAND mask) == 0) { ... }    // or IF (value BAND (mask == 0)) { ... } if that's the intent",
        None,
        "I.H",
    ),
    1117: ErrorMessage(
        1117,
        "major",
        "parse:class-leader-inside-block",
        "class-level declaration inside a method body",
        "METHOD a() {\n    REPEAT (4) {\n    RETURN (0)          // missing `}` for REPEAT\n}\nMETHOD b() { ... }      // class-leader appears here",
        "// add the missing `}` between REPEAT (4) { … and RETURN (0):\nMETHOD a() {\n    REPEAT (4) {\n        // ...\n    }                       // <- the missing close\n    RETURN (0)\n}",
        None,
        "I.H",
    ),
    1118: ErrorMessage(
        1118,
        "major",
        "parse:nesting-too-deep",
        "Source nesting exceeds the parser's maximum",
        "int32 x = (((( ... thousands of levels ... ))))",
        "int32 x = (a + b) * c    // keep nesting shallow",
        None,
        "I.G",
    ),
    1119: ErrorMessage(
        1119,
        "major",
        "analyze:definite-return",
        "non-void method can fall through without RETURN",
        "METHOD pick(int32 x) RETURNS int32 { IF (x > 0) THEN { RETURN (x) } }   // ELSE missing",
        "METHOD pick(int32 x) RETURNS int32 { IF (x > 0) THEN { RETURN (x) } ELSE { RETURN (0) } }",
        None,
        "I.K",
        None,
        situations={
            "no_return": "method reaches its end with no RETURN or PANIC",
            "if_no_else": "IF without ELSE — the unguarded path falls through",
            "if_branch_fallthrough": "an IF/ELIF/ELSE branch falls through without RETURN",
            "match_no_none": "MATCH without a NONE arm — unmatched case falls through",
            "match_branch_fallthrough": "a MATCH arm falls through without RETURN",
            "when_branch_fallthrough": "a WHEN arm falls through without RETURN",
        },
    ),
    1120: ErrorMessage(
        1120,
        "major",
        "reference:init-bad-op",
        "REFERENCE field assigned with the wrong operator",
        "INIT(Widget w) { .target = w }      // `.target` is a REFERENCE field",
        "INIT(Widget w) { .target =@ w }",
        None,
        "I.I",
    ),
    1121: ErrorMessage(
        1121,
        "major",
        "reference:init-unassigned",
        "REFERENCE field not bound with =@",
        "CLASS Holder { REFERENCE Widget w  INIT() { } }   // w never bound",
        "CLASS Holder { REFERENCE Widget w  INIT(Widget src) { .w =@ src } }",
        None,
        "I.I",
    ),
    1122: ErrorMessage(
        1122,
        "major",
        "reference:rebind-non-ref",
        "=@ used on a non-REFERENCE field",
        "INIT(Widget src) { .w =@ src }      // `.w` is an owning field, not REFERENCE",
        "INIT(Widget src) { .w := src }",
        None,
        "I.I",
    ),
    1123: ErrorMessage(
        1123,
        "major",
        "parse:continuation-layout",
        "a continuation keyword after a multi-line block must start its own line",
        "IF (c) THEN {\n    a()\n} ELSE {   // cuddled `} ELSE` after a multi-line block",
        "IF (c) THEN {\n    a()\n}\nELSE {   // ELSE on its own line (a one-line block may still cuddle)",
        None,
        "I.C",
    ),
    1184: ErrorMessage(
        1184,
        "major",
        "parse:one-statement-per-line",
        "two statements may not share a line",
        "IF (c) THEN { a = 1  b = 2 }   // two statements before the `}`",
        "IF (c) THEN {\n    a = 1\n    b = 2\n}",
        None,
        "I.C",
    ),
    # ── 1xxx additional ────────────────────────────────────────────────────────
    1026: ErrorMessage(
        1026,
        "major",
        "parse:semicolon",
        "semicolons are not valid in Envzn",
        "int32 x = 5; int32 y = 6",
        "int32 x = 5\nint32 y = 6",
        None,
        "I.G",
        fixable=True,
    ),
    1027: ErrorMessage(
        1027,
        "major",
        "parse:numeric-literal",
        "numeric literal out of range for type",
        "uint8 x = 0xFF_FF  // 65535 overflows uint8",
        "uint8 x = 0xFF  // max value for uint8",
        None,
        "I.D",
    ),
    1028: ErrorMessage(
        1028,
        "major",
        "parse:numeric-underscore",
        "numeric-literal underscore must appear between digits",
        "int32 x = _1000  // leading underscore is an identifier",
        "int32 x = 1_000",
        None,
        "I.D",
    ),
    1034: ErrorMessage(
        1034,
        "major",
        "parse:octal-literal",
        "octal literal is not supported",
        "int32 legacy = 0755",
        "int32 legacy = 493        // decimal, or 0x1ED in hex",
        None,
        "I.C",
    ),
    # 1029 — RETIRED 2026-05-26 (CES gate cohort C9). Structurally
    # unreachable in the current Envzn grammar — `parse_program`
    # does not accept top-level statements / expressions, and
    # `parse_class` does not accept field initializers, so SELF can
    # never appear outside an instance method or init body via legal
    # source. The Thread-lambda SELF-capture case is covered
    # separately by E7026 (cohort C8). Code is available for reuse.
    1031: ErrorMessage(
        1031,
        "major",
        "parse:optional-suffix",
        "'?' is not valid in a declaration",
        "String? name = EMPTY",
        "String name = EMPTY",
        None,
        "I.D",
        fixable=True,
    ),
    # 1032 — the RESIDUAL grammar mismatch: a parser SyntaxError that ESCAPED to
    # the module driver having been claimed by no specific code. Until 2026-08-09
    # this reached the developer as bare prose (`print` + `sys.exit` in
    # `module_driver`), with no code, no four parts, and no `--diagnostics=json`
    # record — so an editor over the JSON stream saw NOTHING for the most common
    # mid-edit states (a dropped brace, a dropped paren, a half-typed line).
    #
    # NOT a re-use of retired 1004, deliberately. 1004 was retired for being a
    # catch-all that COMPETED with the specific codes (1001 top level, 1003 bad
    # character, 1008 class body, 1009 expression position, 1012 mid-block EOF).
    # Those five still own their cases; this code fires only where none of them
    # did, at the one site where the failure reaches the user.
    #
    # `detail` carries the parser's own text ("expected IDENT but got KEYWORD
    # ('RETURNS')"), so the generic message stays generic and the specific
    # information still reaches the developer.
    1032: ErrorMessage(
        1032,
        "major",
        "parse:grammar",
        "source does not match the grammar here",
        "METHOD run( RETURNS (int32 code) { }",
        "METHOD run() RETURNS (int32 code) { }",
        None,
        "I.E",
    ),
    # 1033 — identifiers are ASCII-only (2026-08-13).
    # Python's str.isalpha()/isalnum() are Unicode-aware, so the lexer silently
    # accepted `café`, `π`, and — the reason this tightened — `Ａ` (U+FF21), a
    # homoglyph of `A` that is a DIFFERENT identifier. Restricting the SYMBOL
    # space also makes `$` and `[]` collision-proof mangling delimiters, since
    # neither can ever appear in a user identifier. Unicode stays fully legal in
    # STRINGS and COMMENTS — only names are constrained.
    1033: ErrorMessage(
        1033,
        "major",
        "parse:non-ascii-identifier",
        "identifier must be ASCII letters, digits and underscore only",
        "int32 café = 1",
        "int32 cafe = 1   // Unicode is welcome in strings and comments, not in names",
        None,
        "I.C",
    ),
    1085: ErrorMessage(
        1085,
        "major",
        "parse:self-reserved",
        "SELF is a reserved word here",
        "CREATE LinkedList[T](SELF)   // bare SELF as expression",
        "// Access fields via `.field`, call sibling methods bare (`->iterator()`),\n// and pass receiver-anchored handles via `.field` rather than SELF",
        None,
        "I.K",
    ),
    # 1086 — fixed-size CONSTANT array initializer count mismatch.
    # The self-documenting `T[N]` form means the literal must have
    # exactly N elements; off-by-one in a lookup table is the
    # specific bug class this code catches.
    1086: ErrorMessage(
        1086,
        "major",
        "parse:constant-fixed-size-mismatch",
        "CONSTANT array initializer count mismatches its size",
        "PRIVATE CONSTANT uint8[4] masks = [ 0xFF, 0x7F, 0x3F ]   // 3 elements declared as [4]",
        "PRIVATE CONSTANT uint8[4] masks = [ 0xFF, 0x7F, 0x3F, 0x1F ]",
        None,
        "I.K",
    ),
    1030: ErrorMessage(
        1030,
        "major",
        "parse:loop-syntax",
        "Invalid DO/REPEAT loop — expected condition expression",
        "DO { } REPEAT",
        "DO { work() } REPEAT WHILE cond",
        None,
        "I.H",
    ),
    # CONSTANT field declaration errors (2026-04-30 plan).
    1080: ErrorMessage(
        1080,
        "major",
        "parse:constant-modifier",
        "CONSTANT composes only with PRIVATE, SHARED, INTERNAL",
        "VOLATILE CONSTANT int32 LIMIT = 1024",
        "PRIVATE CONSTANT int32 LIMIT = 1024",
        None,
        "I.K",
    ),
    1081: ErrorMessage(
        1081,
        "major",
        "parse:constant-no-init",
        "CONSTANT field requires an initializer (`= <literal>`)",
        "CONSTANT float64 PI",
        "CONSTANT float64 PI = 3.14159",
        None,
        "I.K",
    ),
    1082: ErrorMessage(
        1082,
        "major",
        "parse:constant-not-literal",
        "CONSTANT initializer must be a literal",
        "CONSTANT int32 N = 2 * 3",
        "CONSTANT int32 N = 6",
        None,
        "I.K",
    ),
    1083: ErrorMessage(
        1083,
        "major",
        "parse:constant-bad-type",
        "CONSTANT allowed only on primitives and String",
        "CONSTANT Person owner = ...",
        "// CONSTANT supports primitives + String only; use a regular field for class types",
        None,
        "I.K",
    ),
    1084: ErrorMessage(
        1084,
        "major",
        "parse:constant-type-mismatch",
        "CONSTANT initializer type mismatches the field",
        'CONSTANT int32 N = "hello"',
        'CONSTANT String N = "hello"   // or CONSTANT int32 N = 42',
        None,
        "I.K",
    ),
    1090: ErrorMessage(
        1090,
        "major",
        "parse:cf-bare-needs-marker",
        "simple conditional needs parentheses or THEN/DO",
        "IF x > 5 { ... }",
        "Add `THEN`/`DO`: `IF x > 5 THEN { ... }`",
        None,
        "I.H",
    ),
    1091: ErrorMessage(
        1091,
        "major",
        "parse:cf-compound-needs-clause-parens",
        "mixed-operator clauses must be parenthesized",
        "IF x > 5 AND y < 0 { ... }",
        "IF (x > 5) AND (y < 0) { ... }    // or, atomic: IF readyA AND readyB { ... }    // or, same-op chain: IF a AND b AND c { ... }",
        None,
        "I.H",
    ),
    1095: ErrorMessage(
        1095,
        "major",
        "parse:when-implements-missing-else",
        "WHEN T IMPLEMENTS X requires both branches",
        "WHEN T IMPLEMENTS Cloneable {\n    .data->insert(value->clone())\n}",
        "WHEN T IMPLEMENTS Cloneable {\n    .data->insert(value->clone())\n} ELSE {\n    .data->insert(value)\n}",
        None,
        "I.K",
    ),
    1096: ErrorMessage(
        1096,
        "major",
        "parse:when-implements-bad-T",
        "WHEN T IMPLEMENTS needs a parameterised class",
        "CLASS Probe {   // not parametric\n    METHOD m() { WHEN T IMPLEMENTS Cloneable { } ELSE { } }\n}",
        "CLASS Probe[T] {\n    METHOD m() { WHEN T IMPLEMENTS Cloneable { } ELSE { } }\n}",
        None,
        "I.K",
    ),
    1097: ErrorMessage(
        1097,
        "major",
        "parse:when-implements-unknown-interface",
        "WHEN T IMPLEMENTS X names no INTERFACE",
        "WHEN T IMPLEMENTS NotAnInterface { } ELSE { }",
        "// Use a declared INTERFACE name (Cloneable, Hashable, Equatable, etc.)",
        None,
        "I.K",
    ),
    1104: ErrorMessage(
        1104,
        "major",
        "analyzer:when-type-kind-mismatch",
        "WHEN keyword mismatches the type's kind",
        "WHEN shape IS Drawable { } ELSE { }       // Drawable is an interface",
        "WHEN shape IMPLEMENTS Drawable { } ELSE { }",
        None,
        "I.K",
    ),
    1105: ErrorMessage(
        1105,
        "major",
        "analyzer:when-is-group-unsupported-v1",
        "WHEN IS <Group> requires a local group",
        "WHEN T IS Collectors { } ELSE { }   // parametric members (Array, Dictionary, …)",
        "WHEN T IMPLEMENTS Collectable { } ELSE { }  // or test a concrete class / PRIMITIVE",
        None,
        "I.K",
    ),
    1098: ErrorMessage(
        1098,
        "major",
        "analyzer:modify-contract-violation",
        "modifying a data field from a non-MODIFY method",
        "METHOD increment(int32 by) {           // not MODIFY\n"
        "    .count->set(.count->valueClone() + by)   // mutates `.count`\n"
        "}",
        "MODIFY METHOD increment(int32 by) {     // mark MODIFY\n"
        "    .count->set(.count->valueClone() + by)\n"
        "}",
        None,
        "I.K",
        None,
        situations={
            "field_move": "a field cannot be moved out in a non-MODIFY method",
        },
    ),
    1099: ErrorMessage(
        1099,
        "major",
        "parse:singleton-not-on-class",
        "SINGLETON may only be applied to CLASS",
        "SINGLETON ENUM Color { RED, GREEN, BLUE }",
        "SINGLETON CLASS Math { CONSTANT float64 PI = 3.14159 }",
        None,
        "I.K",
    ),
    1100: ErrorMessage(
        1100,
        "major",
        "analyzer:singleton-data-field",
        "SINGLETON CLASS declares a data field",
        "SINGLETON CLASS Config {\n    CONSTANT int32 BASE = 10   // no fields on a singleton\n}",
        "NAMESPACE Config {\n    CONSTANT int32 BASE = 10\n}",
        None,
        "I.K",
    ),
    1101: ErrorMessage(
        1101,
        "major",
        "analyzer:singleton-modify-method",
        "SINGLETON CLASS methods may not be MODIFY",
        "SINGLETON CLASS System {\n    MODIFY METHOD setVerbose(boolean b) { }\n}",
        "SINGLETON CLASS System {\n    METHOD exit(int32 code) { ... }\n}",
        None,
        "I.K",
    ),
    1102: ErrorMessage(
        1102,
        "major",
        "analyzer:singleton-inheritance",
        "a SINGLETON CLASS may neither inherit nor be inherited",
        "SINGLETON CLASS System EXTENDS Service { }\n// or\nCLASS Daemon EXTENDS System { }",
        "SINGLETON CLASS System { METHOD exit(int32 code) { ... } }\nCLASS Daemon { /* compose, do not inherit */ }",
        None,
        "I.K",
    ),
    1103: ErrorMessage(
        1103,
        "major",
        "analyzer:singleton-init-declared",
        "SINGLETON CLASS may not declare INIT()",
        "SINGLETON CLASS Math {\n    INIT() {}\n    CONSTANT float64 PI = 3.14159\n}",
        "SINGLETON CLASS Math {\n    CONSTANT float64 PI = 3.14159\n}",
        None,
        "I.K",
    ),
    1132: ErrorMessage(
        1132,
        "major",
        "analyzer:value-class-inheritance",
        "a VALUE CLASS may neither inherit nor be inherited",
        "VALUE CLASS Point EXTENDS Shape { }\n// or\nCLASS Pixel EXTENDS Point { }",
        "VALUE CLASS Point IMPLEMENTS Equatable { }\nCLASS Pixel { /* compose, do not inherit */ }",
        None,
        "I.K",
        None,
        situations={
            "declares_extends": "a VALUE CLASS may not declare EXTENDS",
            "is_extended": "a VALUE CLASS may not be inherited",
        },
    ),
    1133: ErrorMessage(
        1133,
        "major",
        "analyzer:value-class-interface-box",
        "VALUE CLASS cannot sit behind an interface",
        "Cloneable c := CREATE Point()   // Point is a VALUE CLASS",
        "Point c := CREATE Point()       // hold the concrete value type",
        None,
        "I.K",
    ),
    1159: ErrorMessage(
        1159,
        "major",
        "analyzer:value-class-array-no-default",
        "a VALUE CLASS array element needs an INIT()",
        "VALUE CLASS Money { INIT(decimal128 a, CurrencyCode c) { … } }\nMoney[] wallet := CREATE()",
        "VALUE CLASS Money { INIT() { … }  INIT(decimal128 a, CurrencyCode c) { … } }",
        None,
        "I.J",
    ),
    # RETIRED 2026-11-30 — a comma return carrying a STATUS, `RETURNS (int32 pos,
    # STATUS s)`, is legal (Brian's ruling: the Constitution is right, I.M.i (b)). The
    # parser fire site in decl_toplevel._parse_returns is a DEAD-CANDIDATE, and so is
    # its analyzer twin in pipe_return_diagnostics._check_signature, which fired under
    # E6079. The battery case moved to compiler-battery/_retired/.
    # 1140: ErrorMessage(
    #     # The COMMA form means "every slot is ALWAYS populated" — that is what lets
    #     # multi-assign bind them unconditionally. A STATUS member says the opposite,
    #     # so the two shapes are not interchangeable: a value+status return is ALWAYS
    #     # pipe-XOR. The parser already REJECTED this shape with a good message; this
    #     # entry gives that check a CODE so it is battery-testable and carries the
    #     # four-part protocol. Sibling of E6078, which catches the CALL side.
    #     1140, "major", "parse:status-in-comma-return",
    #     'STATUS cannot be a comma member',
    #     'METHOD find(int32 key) RETURNS (int32 value, STATUS status)',
    #     'METHOD find(int32 key) RETURNS (int32 value | STATUS status)',
    #     None, "I.M",
    # ),
    1141: ErrorMessage(
        # Same migration as E1140 above: the parser already rejected every one of
        # these with a good message, but as a bare `raise` — so the developer got
        # prose with no code, no structured location, no remedy and no spec ref,
        # and none of it was battery-testable. TEN sites across decl_class,
        # decl_toplevel and stmt_simple share ONE diagnosis and ONE remedy, which
        # is what makes this a single code with `situations` rather than ten codes.
        # INTERNAL is module-scoped visibility (I.E): it belongs on a concrete
        # class/enum/struct or a field of one. It is not an access modifier you
        # can stack (PRIVATE/SHARED already say where a name is visible), it has
        # no meaning on a type that has no module-private form (INTERFACE, GROUP),
        # and none at all on a local, which is already scoped to its block.
        1141,
        "major",
        "parse:internal-modifier",
        "INTERNAL applies only to a concrete type or its field",
        "INTERNAL INTERFACE Drawable { }",
        "INTERNAL CLASS Shape { }   // concrete class, enum, or struct",
        None,
        "I.E",
        None,
        situations={
            "with_abstract": "INTERNAL does not combine with ABSTRACT",
            "with_private": "INTERNAL and PRIVATE both set visibility — pick one",
            "with_shared": "INTERNAL and SHARED both set visibility — pick one",
            "on_interface": "an INTERFACE has no module-private form",
            "on_group": "a GROUP has no module-private form",
            "on_lifecycle": "INIT and CLEANUP are lifecycle, not module surface",
            "on_local": "a local is already scoped to its block",
            "wrong_position": "INTERNAL must precede CLASS, NAMESPACE, ENUM, or STRUCT",
        },
    ),
    # ── REFERENCE declaration shape (#57 family 2) ─────────────────────────────
    # Eleven parser sites rejected a malformed REFERENCE declaration with a bare
    # `raise`. They are THREE codes, not one, because a code carries ONE remedy
    # and these genuinely differ: add REFERENCE / pick one / drop it. (E1141
    # could be a single code for ten sites precisely because its remedy WAS one.)
    # The existing reference:* codes (E1120-E1122) all police the BINDING
    # OPERATOR; none covers declaration shape, so none could be reused.
    1142: ErrorMessage(
        1142,
        "major",
        "reference:mutable-not-standalone",
        "MUTABLE qualifies REFERENCE — it is not standalone",
        "MUTABLE int32 count",
        "MUTABLE REFERENCE int32 count",
        None,
        "I.I",
    ),
    1143: ErrorMessage(
        1143,
        "major",
        "reference:not-applicable-here",
        "REFERENCE does not apply to this declaration",
        # Neutral on purpose: this code covers a FOREIGN param, a VOID return
        # and a STRUCT field, and ONE `corrected` has to read true for all three.
        # The `situations` line says which case it is; the remedy is the same.
        "REFERENCE int32 slot   // on a FOREIGN param / VOID return / STRUCT field",
        "int32 slot             // drop the REFERENCE prefix",
        None,
        "I.I",
        None,
        situations={
            "on_foreign": "a FOREIGN boundary is C-level; REFERENCE is compile-time",
            "on_void_return": "VOID returns nothing, so there is nothing to reference",
            "on_struct_field": "a STRUCT is a value type with no identity",
        },
    ),
    1144: ErrorMessage(
        1144,
        "major",
        "reference:shape-conflict",
        "REFERENCE combined with an incompatible qualifier",
        "REFERENCE MUTABLE REFERENCE Node peer",
        "MUTABLE REFERENCE Node peer   // pick one reference shape",
        None,
        "I.I",
        None,
        situations={
            "with_mutable_reference": "REFERENCE and MUTABLE REFERENCE are two shapes — pick one",
            "with_foreign_type": "FOREIGN_TYPE is an opaque C handle, not a typed reference",
        },
    ),
    # ── TEMPLATE qualifier grammar (#57 family 3) ─────────────────────────────
    # Nineteen parser sites rejected a malformed TEMPLATE qualifier with a bare
    # `raise`. Four codes by the remedy test. NOTE the one that is NOT here:
    # "an ABSTRACT CLASS may not carry a TEMPLATE qualifier" reuses the existing
    # E6075 (oop:abstract-generic) — that code was already correct and already
    # fired from the analyzer, but the parser's uncoded raise SHADOWED it, so
    # the developer never saw it. Reuse, not allocate.
    1145: ErrorMessage(
        1145,
        "major",
        "template:malformed-qualifier",
        "malformed TEMPLATE qualifier",
        "TEMPLATE: GIVEN FOO T IS Cloneable:",
        "TEMPLATE: GIVEN TYPE T IS Cloneable:",
        None,
        "I.K",
        None,
        situations={
            "after_given": "expected TYPE or TYPES after GIVEN",
            "param_name": "expected a type-parameter name here",
            "and_group_sep": "expected AND or `)` inside the parenthesized group",
            "constraint_atom": "expected a type name, PRIMITIVE, CLASS, BLITTABLE or FOREIGN_TYPE",
            "except_member": "expected a member name in the EXCEPT list",
        },
    ),
    1146: ErrorMessage(
        1146,
        "major",
        "template:constraint-mismatch",
        "each declared type parameter needs exactly one constraint",
        "TEMPLATE: GIVEN TYPES K, V IS Cloneable:   // V unconstrained",
        "TEMPLATE: GIVEN TYPES K, V IS K Cloneable, V Cloneable:",
        None,
        "I.K",
        None,
        situations={
            "unknown_param": "constraint names a parameter not in the GIVEN list",
            "duplicate": "this type parameter already has a constraint",
            "missing": "this type parameter has no constraint",
        },
    ),
    1147: ErrorMessage(
        1147,
        "major",
        "template:singular-form",
        "plural form used for a single item",
        "TEMPLATE: GIVEN TYPES T IS Cloneable:",
        "TEMPLATE: GIVEN TYPE T IS Cloneable:",
        None,
        "I.K",
        None,
        situations={
            "given_types_one": "GIVEN TYPES needs two or more — use GIVEN TYPE",
            "and_group_one": "a parenthesized AND-group needs two or more atoms",
        },
    ),
    1148: ErrorMessage(
        1148,
        "major",
        "template:qualifier-placement",
        "TEMPLATE qualifier must sit on a generic declaration",
        "TEMPLATE: GIVEN TYPE T IS Cloneable:\nint32 count = 0",
        "TEMPLATE: GIVEN TYPE T IS Cloneable:\nFINAL CLASS Box[T] { }",
        None,
        "I.K",
        None,
        situations={
            "needs_class": "a TEMPLATE block must precede a CLASS or INTERFACE",
            "needs_method": "a TEMPLATE qualifier in a body must precede a METHOD",
            "no_type_params": "this METHOD declares no type parameters",
        },
    ),
    # ── loop / assert forms (#57 family 4) ────────────────────────────────────
    # Eight sites; only THREE codes are new. The C-style-FOR one-line rule reuses
    # E1022 (parse:for) and both `=>`-is-reserved sites reuse E1023 (parse:lambda,
    # whose remedy is already `LAMBDA x: …`), each carrying the specifics via
    # `detail=`. Checking reuse before allocating has now paid off in every
    # family: E1028, E6075 and these three were all already correct.
    1149: ErrorMessage(
        1149,
        "major",
        "loop:hotloop-target",
        "HOTLOOP applies to a counted FOR or a WHILE",
        "HOTLOOP FOR item IN items { }",
        "HOTLOOP FOR i = 0 UNTIL items.length { }",
        None,
        "I.H",
        None,
        situations={
            "not_a_loop": "HOTLOOP must be immediately followed by FOR or WHILE",
            "not_counted": "FOR-IN is not a counted loop",
        },
    ),
    1150: ErrorMessage(
        1150,
        "major",
        "parse:assert-form",
        "ASSERT needs a one-line condition and a message",
        "ASSERT(depth < limit)",
        'ASSERT(depth < limit) => "depth exceeded the limit"',
        None,
        "I.M",
        None,
        situations={
            "missing_message": "ASSERT requires `=> <message>` after the condition",
            "multiline_condition": "the ASSERT condition must fit on one line",
        },
    ),
    # #67 (2026-08-18): RETARGETED. LOOP now has exactly one form — the two it
    # used to also accept are withdrawn — so this code, whose example was already
    # `LOOP i = 0 TO 10`, becomes the single "that is not what LOOP is" error
    # rather than a new code duplicating it.
    1151: ErrorMessage(
        1151,
        "major",
        "loop:loop-form",
        "LOOP has one form: LOOP e IN c WITH INDEX i",
        "LOOP row IN orders { }",
        "LOOP row IN orders WITH INDEX i { }   // or, if you do not need i: FOR row IN orders { }",
        None,
        "I.H",
        situations={
            "missing_with_index": "add WITH INDEX, or use FOR ... IN instead",
            "counter": "LOOP is not a counter loop — use FOR",
            "iterator_handle": "handle form withdrawn — use a kernel iterator in WHILE",
        },
    ),
    # ── RETURNS clause grammar (#57 family 5) ─────────────────────────────────
    # Six parser sites. E6050 (pipe-return:status-must-be-final) was checked for
    # reuse and does NOT fit: it polices which SIDE of `|` the STATUS sits on and
    # its remedy is "swap them", which says nothing to someone who wrote two
    # pipes or left a slot unlabelled.
    1152: ErrorMessage(
        1152,
        "major",
        "parse:returns-label",
        "every slot in a parenthesized RETURNS needs a label",
        "METHOD divide(int32 a, int32 b) RETURNS (int32, int32)",
        "METHOD divide(int32 a, int32 b) RETURNS (int32 q, int32 r)",
        None,
        "I.K",
        None,
        situations={
            "needs_parens": "a multi-value RETURNS must be parenthesized",
            "single_unlabelled": "a parenthesized return slot needs a label",
            "slot_unlabelled": "this slot has a type but no label",
        },
    ),
    1153: ErrorMessage(
        1153,
        "major",
        "parse:returns-pipe-shape",
        "a pipe RETURNS is one success tuple, then one STATUS",
        "METHOD find(int32 k) RETURNS (int32 v | STATUS s | int32 n)",
        "METHOD find(int32 k) RETURNS (int32 v | STATUS s)",
        None,
        "I.M",
        None,
        situations={
            "multiple_pipes": "a RETURNS clause admits at most one `|`",
            "status_in_tuple": "STATUS is not a success-tuple member",
            "after_status": "nothing may follow the STATUS slot",
            "not_status": "the slot after `|` must be a STATUS",
        },
    ),
    # ── CONVERSIONS / NAMESPACE bodies (#57 family 6) ─────────────────────────
    # Eight sites, two new codes. The other two REUSE: an unsupported operator
    # METHOD reports E2061 (its remedy, "use a named method", is exactly right
    # at the declaration as well as the use site), and a malformed `operator []`
    # signature reports E1011 (parse:method-sig) with the specifics in `detail`.
    1154: ErrorMessage(
        1154,
        "major",
        "parse:conversions-body",
        "a CONVERSIONS host declares AS/INTO operators",
        "CONVERSIONS TextConverter { METHOD helper() { } }",
        "CONVERSIONS TextConverter { OPERATOR INTO (FROM String) RETURNS ByteBuffer { } }",
        None,
        "I.N",
        None,
        situations={
            "empty": "declare at least one OPERATOR AS/INTO",
            "wrong_member": "a CONVERSIONS body admits operators, PRIVATE helpers and CONSTANT fields",
            "needs_as_into": "expected AS or INTO after OPERATOR",
        },
    ),
    1155: ErrorMessage(
        1155,
        "major",
        "parse:namespace-body",
        "a NAMESPACE holds methods and CONSTANT fields only",
        "NAMESPACE HexCodec { INIT() { } }",
        "NAMESPACE HexCodec { METHOD toHex(ByteBuffer b) RETURNS String { } }",
        None,
        "I.N",
        None,
        situations={
            "empty": "declare at least one METHOD or CONSTANT field",
            "wrong_member": "a NAMESPACE admits METHOD, PRIVATE METHOD and CONSTANT",
            "has_lifecycle": "a NAMESPACE is stateless — no INIT or CLEANUP",
        },
    ),
    1134: ErrorMessage(
        # A VALUE CLASS promises copy-by-value. A field that can be NEITHER copied
        # nor cloned makes that promise unkeepable, so the type must be a reference
        # type instead. NOTE the deliberately NARROW trigger: it is NOT "the type
        # isn't blittable". Non-blittable value classes are legitimate and
        # intentional — DynamicString (`char32[128+]`), DynamicByteBuffer
        # (`char8[512+]`) and HashBucket (`CollisionNode[...][2+]`) are all SSO-
        # backed, hence neither trivially copyable NOR trivially relocatable, yet
        # each delivers real value semantics through non-trivial copy/move
        # constructors. Value semantics and memcpy-safety are DIFFERENT properties;
        # only the former is what VALUE CLASS promises. Firing on non-blittability
        # would condemn three correct kernel classes. The two-axis verdict itself
        # is computed in evir/blittability.py and consumed by the emitter.
        1134,
        "major",
        "analyzer:value-class-uncopyable-field",
        "VALUE CLASS field cannot be copied; use CLASS",
        "VALUE CLASS Guard {\n    _cxxmutex lock          // a mutex has no copy\n}",
        "CLASS Guard {\n    _cxxmutex lock          // a reference type: held, never copied\n}",
        None,
        "I.K",
    ),
    1106: ErrorMessage(
        1106,
        "major",
        "analyzer:namespace-arrow-method",
        "NAMESPACE methods use `.`, not `->`",
        "Math->sqrt(2.0)",
        "Math.sqrt(2.0)",
        None,
        "I.N",
    ),
    1107: ErrorMessage(
        1107,
        "major",
        "analyzer:namespace-variable-field",
        "NAMESPACE may declare only CONSTANT fields",
        "NAMESPACE Counter {\n    int32 n\n    METHOD bump() RETURNS int32 { RETURN (0) }\n}",
        "NAMESPACE Counter {\n    CONSTANT int32 BASE = 10\n    METHOD bump() RETURNS int32 { RETURN (BASE) }\n}",
        None,
        "I.N",
    ),
    1108: ErrorMessage(
        1108,
        "major",
        "analyzer:namespace-modify-method",
        "NAMESPACE method may not be declared MODIFY",
        "NAMESPACE Util {\n    MODIFY METHOD f() {}\n}",
        "NAMESPACE Util {\n    METHOD f() {}\n}",
        None,
        "I.N",
    ),
    1109: ErrorMessage(
        1109,
        "major",
        "analyzer:namespace-scope-resolution",
        "NAMESPACE members use `.`, not `::`",
        "Math::PI",
        "Math.PI",
        None,
        "I.N",
    ),
    # 1124 — the `.`-on-a-method rule. Its enforcement site
    # (`cross_module_diagnostics._validate_namespaces`) predates the CES
    # catalog and raised a bare ValueError, so the single most ordinary
    # mistake in the language — reaching a method with `.` — reached the
    # developer as a PYTHON TRACEBACK rather than a located diagnostic
    # (found 2026-09-14 in a kernel build). E1106 is the INVERSE rule
    # (NAMESPACE methods take `.`, never `->`) and could not be reused.
    # 6090 / 6091 — the multi-parent INTERFACE rules (2026-09-14). I.K.ii(a)
    # always allowed "one or more" parents; the parser accepted one, so both
    # codes are new surface rather than a tightening of an old one.
    6090: ErrorMessage(
        6090,
        "major",
        "oop:interface-implements",
        "an INTERFACE composes with EXTENDS — it implements nothing",
        "INTERFACE Dictionary EXTENDS Cloneable IMPLEMENTS Equatable { ... }",
        "INTERFACE Dictionary EXTENDS Cloneable, Equatable { ... }",
        # NOT `fixable`: `IMPLEMENTS` → `EXTENDS` is a design choice, not a
        # mechanical repair — the swapped form compiles clean, so a wrong guess
        # applied unattended is silent. See the fire site in decl_toplevel.py.
        None,
        "I.K",
    ),
    # 6092 — a PARAMETRIC interface named without its type arguments. The rule
    # (Brian, 2026-09-15): an interface that declares type parameters is written
    # in its parametric form EVERY time it is named — `Equatable[T]`, never a
    # bare `Equatable`. Dropping the arguments in one position and writing them
    # in another is an inconsistency the reader has to hold in their head, and a
    # bare head leaves the parameter unbound for anything that has to check it.
    # WIDENED 2026-09-24 (Brian) to any parametric TYPE, and to the WHEN
    # predicate: `WHEN K IMPLEMENTS Equatable` and `WHEN T IS OrderedArray`
    # (a class template) passed every check and emitted
    # `std::is_base_of_v<Equatable, …>`, which clang rejects. The slug is kept —
    # it is a stable key; the message says what the rule now covers.
    6092: ErrorMessage(
        6092,
        "major",
        "oop:parametric-interface-bare",
        "a parametric type must be named with its type arguments",
        "TEMPLATE: GIVEN TYPE K IS (Cloneable AND Equatable):",
        "TEMPLATE: GIVEN TYPE K IS (Cloneable AND Equatable[K]):",
        None,
        "I.K",
    ),
    6091: ErrorMessage(
        6091,
        "major",
        "oop:interface-extends-conflict",
        "two extended interfaces declare the same method incompatibly",
        "INTERFACE Both EXTENDS ReadsInt, ReadsText { ... }"
        "  // both declare read() with the same params and different returns",
        "Rename one method, or extend only the interface whose contract you mean",
        None,
        "I.K",
    ),
    6093: ErrorMessage(
        6093,
        "major",
        "oop:type-name-not-value",
        "a class name is not a value — create an instance first",
        "int32 n = Widget.size          // Widget is a type, not an instance",
        "Widget w := CREATE Widget()\nint32 n = w.size",
        None,
        "I.K",
    ),
    6094: ErrorMessage(
        6094,
        "major",
        "oop:modify-mode-mismatch",
        "MODIFY must match the interface or parent method it implements",
        "CLASS Main IMPLEMENTS TaskStarter { MODIFY METHOD start() RETURNS STATUS { ... } }",
        "CLASS Main IMPLEMENTS TaskStarter { METHOD start() RETURNS STATUS { ... } }   // start() is non-mutating",
        None,
        "I.K.vi",
    ),
    # 6097 — param-modes G3 (docs/specifications-implemented/param-modes-design.md
    # §4.4, Constitution I.I.vi(a.iii)). The parameter-mode twin of E6094: a
    # caller holding the interface sees only the slot's mode, so an
    # implementation that asks for more — ownership where the slot lends, a
    # write where it reads — receives what the caller never gave it.
    6097: ErrorMessage(
        6097,
        "major",
        "oop:param-mode-mismatch",
        "a parameter's mode must match the slot it implements",
        "INTERFACE Equatable OF T { METHOD equals(REFERENCE T other) RETURNS boolean }\nCLASS Point IMPLEMENTS Equatable OF Point {\n    METHOD equals(Point other) RETURNS boolean { ... }   // the slot reads; this owns\n}",
        "CLASS Point IMPLEMENTS Equatable OF Point {\n    METHOD equals(REFERENCE Point other) RETURNS boolean { ... }\n}",
        None,
        "I.I.vi",
    ),
    6095: ErrorMessage(
        6095,
        "major",
        "oop:protected-field",
        "a PROTECTED field is reachable only from its class and subclasses",
        "Base b := CREATE Base()\nint32 n = b.level     // level is PROTECTED in Base",
        "// read it inside Base or a subclass of Base, or expose a public METHOD",
        None,
        "I.K",
    ),
    6096: ErrorMessage(
        6096,
        "major",
        "oop:protected-method",
        "a PROTECTED method is callable only from its class and subclasses",
        "Base b := CREATE Base()\nint32 n = b->secret()   // secret is PROTECTED in Base",
        "// call it inside Base or a subclass of Base, or make it public",
        None,
        "I.K",
    ),
    # Lens lowering Phase 3, step 1: a method that fills a slot keeps the slot's
    # access. Without these, a lens reached what the class's own name refused
    # (`Speaks s := CREATE Dog(); s->speak()` with `Dog.speak` PRIVATE).
    6099: ErrorMessage(
        6099,
        "major",
        "oop:implementation-narrows-access",
        "an interface method's implementation must be public",
        "INTERFACE Speaks { METHOD speak() RETURNS int64 }\n"
        "CLASS Dog IMPLEMENTS Speaks {\n    PRIVATE METHOD speak() RETURNS int64 { RETURN (1) }\n}",
        "CLASS Dog IMPLEMENTS Speaks {\n    METHOD speak() RETURNS int64 { RETURN (1) }\n}",
        None,
        "I.K",
    ),
    6105: ErrorMessage(
        6105,
        "major",
        "oop:override-narrows-access",
        "an override cannot narrow its parent method's access",
        "CLASS Animal { METHOD sound() RETURNS int64 { RETURN (0) } }\n"
        "CLASS Dog EXTENDS Animal {\n    PRIVATE OVERRIDE METHOD sound() RETURNS int64 { RETURN (1) }\n}",
        "CLASS Dog EXTENDS Animal {\n    OVERRIDE METHOD sound() RETURNS int64 { RETURN (1) }\n}",
        None,
        "I.K",
    ),
    1124: ErrorMessage(
        1124,
        "major",
        "analyzer:method-dot-access",
        "methods are reached with `->`, never `.`",
        "widget.equals(other)      // `.` is field access",
        "widget->equals(other)     // `->` is the method call",
        None,
        "I.F.i",
    ),
    # 1110 — RETIRED 2026-05-15. Previously enforced the 1.x rule "every
    # REFERENCE must be `REFERENCE T?`" — a non-optional REFERENCE was an
    # error. Retired with the `?` optional suffix (E1031): once `?` on any
    # type became a parse error, a 1.x rule that *required* `?` on every
    # reference was unsatisfiable. References are no longer optionality-
    # gated — the reference checker proves validity at every read site.
    # Code is available for reuse.
    1111: ErrorMessage(
        1111,
        "major",
        "syntax:reference-requires-rebind-op",
        "REFERENCE assignment requires `=@`",
        "REFERENCE T value = iter->next()",
        "REFERENCE T value =@ iter->next()",
        None,
        "I.I",
    ),
    1112: ErrorMessage(
        1112,
        "major",
        "analyzer:iterator-as-field",
        "an iterator-implementing class cannot be a data field",
        "CLASS Cache { INTERNAL Iterator OF Token cached }",
        "Use the iterator as a method-local",
        None,
        "I.J",
    ),
    1113: ErrorMessage(
        1113,
        "major",
        "analyzer:iterator-class-fields",
        "an iterator-implementing class cannot have class-typed data fields",
        "CLASS MyIter IMPLEMENTS Iterator OF Token {\n    PRIVATE Token cachedItem    // forbidden — class data field\n}",
        "CLASS MyIter IMPLEMENTS Iterator OF Token {\n    PRIVATE REFERENCE Token cached    // OK — REFERENCE\n    PRIVATE int32 cursor               // OK — primitive\n}",
        None,
        "I.J",
    ),
    1114: ErrorMessage(
        1114,
        "major",
        "syntax:reference-optional-banned-2.0",
        "a REFERENCE may not be marked absent with `?`",
        "METHOD at(int32 i) RETURNS REFERENCE Token? t",
        "METHOD at(int32 i) RETURNS (REFERENCE Token t | STATUS s)",
        None,
        "I.I",
    ),
    1115: ErrorMessage(
        1115,
        "major",
        "syntax:mutable-reference-field-banned",
        "MUTABLE REFERENCE forbidden on an instance field",
        "CLASS Fleet { INTERNAL MUTABLE REFERENCE Widget active }",
        "CLASS Fleet { INTERNAL REFERENCE Widget active }",
        None,
        "I.I",
    ),
    1182: ErrorMessage(
        1182,
        "major",
        "syntax:shared-field",
        "SHARED on a field is only valid as SHARED MUTABLE REFERENCE",
        "CLASS Counter { SHARED int32 hits }",
        "CLASS Counter { PRIVATE int32 hits }   // SHARED is a CLASS modifier (I.K.ii)",
        None,
        "I.K",
    ),
    # ── 1130–1131  HIDDEN class modifier (V1 #16, language_version 2.0) ────────
    1130: ErrorMessage(
        1130,
        "major",
        "hidden:no-interface",
        "HIDDEN class must IMPLEMENTS or EXTENDS abstract",
        "HIDDEN CLASS ChainedHashDictionary[K, V, H] { ... }",
        "HIDDEN CLASS ChainedHashDictionary[K, V, H] IMPLEMENTS Dictionary[K, V, H] { ... }",
        None,
        "I.K",
    ),
    1131: ErrorMessage(
        1131,
        "major",
        "hidden:used-as-type",
        "HIDDEN class name only a CREATE target",
        "ChainedHashDictionary[K, V, H] d := CREATE ChainedHashDictionary[K, V, H](...)",
        "Dictionary[K, V, H] d := CREATE ChainedHashDictionary[K, V, H](...)",
        None,
        "I.K",
    ),
    # ── 2xxx additional ────────────────────────────────────────────────────────
    # 2026 — RETIRED 2026-05-26 (CES gate cohort C9). The
    # `UNICODE GRAPHEME` mode this diagnostic guarded is not part
    # of the current constitution — §4.3 declares the three
    # Unicode modes as UTF8 / UTF16 / UTF32, with UTF16 as the
    # default. GRAPHEME mode was never specified; the keyword is
    # not in the tokenizer. Code is available for reuse if a future
    # spec adds GRAPHEME support.
    2027: ErrorMessage(
        2027,
        "major",
        "type:v2-cursor",
        "Cursor[T] is reserved for V2",
        "INTERFACE MyCursor EXTENDS Cursor[String] { }",
        "// Use Iterator[T] for V1 iteration; Cursor arrives in V2",
        None,
        "I.J",
    ),
    2028: ErrorMessage(
        2028,
        "major",
        "type:v2-stream",
        "Stream[T] is reserved for V2",
        "Stream[Order] feed",
        "CHANNEL[Order] feed",
        None,
        "I.L",
    ),
    # RESERVED / NOT YET ENFORCED (no fire site) — see the note at code 7021.
    2029: ErrorMessage(
        2029,
        "major",
        "type:non-void-discard",
        "expression result discarded — use '$?'",
        "obj->compute(x)  // compute returns int32",
        "int32 result := obj->compute(x)\n// or discard it: $? := obj->compute(x)",
        None,
        "I.M",
    ),
    2030: ErrorMessage(
        2030,
        "major",
        "type:reserved-v2",
        "this type or interface is reserved for V2",
        "complex_float32 c = CREATE complex_float32(1.0, 2.0)",
        "// This feature is deferred to V2; use supported V1 types",
        None,
        "I.D",
    ),
    # L-3 (analyzer-pass Phase 2): bitwise/shift/rotate operators require
    # integer-primitive operands. Per Bug #17 spec — was previously left
    # to clang++ to surface; now caught at the analyzer with a clear
    # message anchored at the operator.
    2031: ErrorMessage(
        2031,
        "major",
        "type:bitwise-non-integer",
        "bitwise/shift/rotate operators require integer operands",
        'String a = "x"\nint32 r = a BAND 0xFF',
        "// Convert to integer first, or use a different operator",
        None,
        "I.F",
        None,
        situations={
            "left_operand": "left operand is not valid for this operator",
            "right_operand": "right operand is not valid for this operator",
        },
        options=(
            "Convert the operand to an integer first",
            "Use a different (non-bitwise) operator",
        ),
    ),
    # L-4 (analyzer-pass Phase 2): ++ / -- require numeric primitive
    # operands. Operand-type rejection.
    2032: ErrorMessage(
        2032,
        "major",
        "type:incdec-non-numeric",
        "`++`/`--` require a numeric primitive operand",
        'String s = "x"\ns++',
        "int32 i = 0\ni++",
        None,
        "I.F",
    ),
    # L-4 (analyzer-pass Phase 2): ++ / -- require an lvalue (variable,
    # field, indexed). Reject literals, computed expressions.
    2033: ErrorMessage(
        2033,
        "major",
        "type:incdec-non-lvalue",
        "`++`/`--` require an lvalue operand",
        "(a + b)++",
        "int32 sum = a + b\nsum++",
        None,
        "I.F",
    ),
    # L-15.2 (analyzer-pass Phase 6): set-algebra operators (`|+|`,
    # `|&|`, `|-|`) require Set-typed operands on both sides.
    2034: ErrorMessage(
        2034,
        "major",
        "type:setop-non-set",
        "set-algebra operators require Set-typed operands",
        "{int32} a = EMPTY\nint32 r = a |+| 5",
        "// Both sides must be {T}-typed; lift the scalar into a set first",
        None,
        "I.J",
    ),
    # L-15.2: set-algebra element types must agree across operands.
    2035: ErrorMessage(
        2035,
        "major",
        "type:setop-elem-mismatch",
        "set-algebra operands must share an element type",
        "{int32} a = EMPTY\n{String} b = EMPTY\n{int32} r = a |+| b",
        "// Both sides must be {T} with the same T",
        None,
        "I.J",
    ),
    # L-15.2: set-algebra on class-element sets requires the element
    # class to implement Cloneable (the V1 emit is non-Cloneable
    # class-element rejection; class-element machinery itself lands
    # with L-15.1 separately).
    2036: ErrorMessage(
        2036,
        "major",
        "type:setop-non-cloneable-elem",
        "class-element set algebra requires Cloneable elements",
        "{Token} a = EMPTY\n{Token} b = EMPTY\n{Token} r = a |+| b  // Token does not IMPLEMENTS Cloneable",
        "// Add `IMPLEMENTS Cloneable` (with AUTO METHOD clone() {}) to Token",
        None,
        "I.J",
    ),
    # L-11 (analyzer-pass Phase 7): Dictionary[K, V] with class-typed K
    # requires K to declare IMPLEMENTS Hashable AND IMPLEMENTS Equatable.
    # Primitive and String keys use the kernel's default std::hash + ==
    # specialisations and remain unrestricted. Class K without the
    # contracts would currently surface as a clang template-error;
    # the analyzer surfaces a clean diagnostic instead.
    2037: ErrorMessage(
        2037,
        "major",
        "type:dict-key-not-hashable",
        "Dictionary key class needs Hashable + Equatable",
        "Dictionary[Token, int32] map = EMPTY  // Token does not IMPLEMENTS Hashable, Equatable",
        "// Add `IMPLEMENTS Hashable, Equatable` to Token (plus hash() and isEqualTo() implementations), or use a primitive / String key",
        None,
        "I.J",
        None,
        situations={
            "missing_hashable": "Dictionary key class does not implement Hashable",
            "missing_equatable": "Dictionary key class does not implement Equatable",
            "missing_both": "Dictionary key class implements neither Hashable nor Equatable",
        },
        options=(
            "Implement `Hashable` + `Equatable` on the key type",
            "Use a primitive key",
        ),
    ),
    # L-14 revision (2026-04-30): a subclass cannot redeclare an
    # interface its parent already provides. Drop the redundant
    # IMPLEMENTS clause; the contract is inherited transitively.
    # Without this rule the C++ emit produces a diamond inheritance
    # ambiguity (e.g. `class Dog : public Animal, public Cloneable`
    # when Animal already inherits Cloneable).
    2038: ErrorMessage(
        2038,
        "major",
        "type:redundant-implements",
        "subclass redeclares an interface its parent provides",
        "CLASS Dog EXTENDS Animal IMPLEMENTS Cloneable { }  // Animal already IMPLEMENTS Cloneable",
        "CLASS Dog EXTENDS Animal { ... AUTO METHOD clone() RETURNS Dog { } }",
        None,
        "I.K",
    ),
    # L-14 revision: a subclass of a Cloneable parent must declare its
    # own clone() method (AUTO or hand-written) so its added fields
    # are copied. Inheriting the parent's clone() drops the subclass's
    # state silently. This replaces the older "subclass must redeclare
    # IMPLEMENTS Cloneable" rule (which produced the diamond above).
    2039: ErrorMessage(
        2039,
        "major",
        "type:cloneable-subclass-no-clone",
        "Cloneable subclass must declare its own clone()",
        "CLASS Dog EXTENDS Animal { String breed }  // Animal IMPLEMENTS Cloneable; Dog has no clone()",
        "// AUTO METHOD clone() RETURNS Dog { } — synthesised body copies Dog's own fields",
        None,
        "I.K",
    ),
    # ── Fixed-size in-class arrays (2026-04-30 plan, Phase 3) ────────────────
    # Surface form: `T[N]`, `T[N1][N2]...`, `T[CONST]`. Legal positions:
    # class data fields, method-local declarations. Illegal: method
    # parameters, return types. Bounds must be int literals (>= 1) or
    # class-scope CONSTANT integers; sizes > 1024 warn, > 32768 reject.
    2040: ErrorMessage(
        2040,
        "major",
        "type:fixed-array-as-param",
        "fixed-size array `T[N]` cannot be a parameter",
        "METHOD process(int32[4] coords) { }",
        "Pass an opaque vector `int32[]`",
        None,
        "I.J",
    ),
    2041: ErrorMessage(
        2041,
        "major",
        "type:fixed-array-as-return",
        "fixed-size array `T[N]` cannot be returned",
        "METHOD bounds() RETURNS (int32[4] r) { }",
        "Return an opaque vector `int32[]`",
        None,
        "I.J",
    ),
    2042: ErrorMessage(
        2042,
        "major",
        "type:fixed-array-bound-unresolved",
        "fixed-array bound: int literal or CONSTANT",
        "int32[mystery] arr   // `mystery` is not a CONSTANT in this class",
        "Use an integer literal: `int32[9] arr`",
        None,
        "I.J",
    ),
    2043: ErrorMessage(
        2043,
        "major",
        "type:fixed-array-bound-non-integer",
        "a fixed-array bound CONSTANT must be an integer type",
        'CONSTANT String LABEL = "x"\nint32[LABEL] arr   // String CONSTANT not legal as bound',
        "CONSTANT int32 LIST_MAX = 9\nint32[LIST_MAX] arr",
        None,
        "I.J",
    ),
    2044: ErrorMessage(
        2044,
        "major",
        "type:fixed-array-bound-non-positive",
        "fixed-array bound must be a positive integer",
        "int32[0] arr   // zero-size fixed array not allowed",
        "int32[4] arr   // any int literal >= 1",
        None,
        "I.J",
    ),
    2045: ErrorMessage(
        2045,
        "major",
        "type:fixed-array-size-cap",
        "Fixed-size array bound exceeds 32768",
        "Token[100000] tokens   // 100000 is too large for an in-class fixed array",
        "Token[] tokens         // opaque, heap-managed\n// or shrink the size to <= 32768 if it really must be fixed",
        "(Y) Yes I really need this size, override / (N) Stop so I can pick a smaller bound or switch to T[] / (X) Exit",
        "I.J",
    ),
    2046: ErrorMessage(
        2046,
        "major",
        "type:fixed-array-whole-assign",
        "whole-array `:=` is not allowed on a fixed-size array",
        "int32[4] copy := original",
        "// Cell-by-cell:\nFOR i = 0 UNTIL 4 { copy[i] := original[i] }\n// Or:\nREFERENCE int32[4] handle =@ original",
        None,
        "I.J",
    ),
    2047: ErrorMessage(
        2047,
        "major",
        "type:fixed-array-whole-bind-not-reference",
        "Whole-array `=@` requires a `REFERENCE T[N]` LHS",
        "int32[4] alias =@ original",
        "REFERENCE int32[4] alias =@ original",
        None,
        "I.J",
    ),
    2048: ErrorMessage(
        2048,
        "major",
        "type:fixed-array-cell-bind-owning",
        "cell-level `=@` forbidden on an owning fixed-array",
        "arr[i] =@ someToken",
        "arr[i] := someToken             // clone-into the cell\narr[i] = CREATE Token(...)      // construct a fresh instance",
        None,
        "I.J",
    ),
    # RETIRED 2026-11-19 — `arr[i] := x` MOVES x into slot i (Brian): it is not a copy,
    # so Cloneable is irrelevant. The emitter has moved an owned source since gh #467,
    # and a borrowed one is refused by E6040 before it reaches the cell. Commented out,
    # not deleted, until a clean full-suite run.
    # 2049: ErrorMessage(
    #     2049, "major", "type:fixed-array-element-not-cloneable",
    #     'cell-level `:=` on a class fixed-array requires Cloneable elements',
    #     'CLASS Token { ... }   // does not IMPLEMENTS Cloneable\nToken[4] arr\narr[i] := source     // cannot clone Token',
    #     '// Make Token IMPLEMENTS Cloneable (with AUTO METHOD clone()) or assign via CREATE',
    #     None, "I.J",
    # ),
    2054: ErrorMessage(
        2054,
        "major",
        "type:cxx-noncopyable",
        "_cxx* type cannot be copied, moved, stored",
        "_cxxmutex copy = original   // copy forbidden\nBox[_cxxmutex] b   // container of non-movable not allowed",
        "// Pass by REFERENCE or `&`; declare a single field per owner;\n// share access through method calls on the owning class",
        None,
        "I.K",
        None,
        situations={
            "field": "a non-copyable _cxx* type used as a field",
            "param": "a non-copyable _cxx* type used as a parameter",
            "return": "a non-copyable _cxx* type used as a return",
            "local": "a non-copyable _cxx* type used as a local",
            "assignment": "copying a non-copyable _cxx* value by assignment",
        },
    ),
    2055: ErrorMessage(
        2055,
        "major",
        "type:cxx-no-method",
        "_cxx* reserved type has no such method",
        "m->frobnicate()   // _cxxmutex has no method `frobnicate`",
        "// _cxxmutex methods: lock, unlock, tryLock\n// _cxxcondvar methods: wait, waitFor, notifyOne, notifyAll\n// _cxxrawthread methods: spawn, join, isJoinable, detach\n// _cxxatomic[T] methods: load, store, compareExchange\n// _cxxsetiter[T] methods: init, advance, isEnd, value\n// _cxxmapiter[K, V] methods: init, advance, isEnd, key",
        None,
        "I.K",
    ),
    2058: ErrorMessage(
        2058,
        "major",
        "type:cxx-condvar-bad-mutex-arg",
        "_cxxcondvar.wait() / .waitFor() requires a _cxxmutex argument",
        "_cxxmutex m\nint32 wrongArg = 5\ncv->wait(wrongArg)   // not a _cxxmutex",
        "// Pass the partner _cxxmutex as the first argument:\n// cv->wait(.m)\n// cv->waitFor(.m, millis)",
        None,
        "I.K",
    ),
    2059: ErrorMessage(
        2059,
        "major",
        "type:cxx-atomic-bad-T",
        "_cxxatomic[T] requires a lock-free primitive T",
        "_cxxatomic[String] bad   // String is not lock-free\n_cxxatomic[float32] bad  // float ops not guaranteed lock-free",
        "// Use a lock-free primitive: _cxxatomic[boolean], _cxxatomic[int32],\n// _cxxatomic[uint64], _cxxatomic[char], _cxxatomic[binary], etc.",
        None,
        "I.K",
    ),
    2050: ErrorMessage(
        2050,
        "major",
        "type:atomic-bad-T",
        "Atomic[T] requires a lock-free primitive T",
        "Atomic[String] bad   // String is not lock-free\nAtomic[float64] bad  // float ops not guaranteed lock-free",
        "// Use a lock-free primitive: Atomic[boolean], Atomic[int32],\n// Atomic[uint64], Atomic[char], Atomic[binary], etc.\n// For larger compound state, wrap with a Mutex instead.",
        None,
        "I.K",
    ),
    2051: ErrorMessage(
        2051,
        "major",
        "type:undefined-variable",
        "name resolves to no in-scope binding",
        "int32 x = undefinedVar123        // no such variable",
        "int32 x = 0                       // declare/spell the variable correctly",
        None,
        "I.G",
        None,
        # One analysis (the name is in no in-scope binding), two ways in. The
        # READ position keeps the bare `message` — passing no situation leaves
        # every existing render byte-identical. The ASSIGN-TARGET position is
        # new (2026-09-02): `AssignStmt.name` is a bare `str`, so the target
        # never flowed through `type_expr` and no undefined-name check ever saw
        # it. `undeclaredA = 5` reached clang as `use of undeclared identifier`.
        # Implicit declaration does not exist in Envzn — I.E.a ("Every local
        # variable, every field, and every parameter is written with its type
        # stated") and I.E.b ("initialized at the point of declaration") — so an
        # assignment to an unresolved name is a MISSING DECLARATION, and the
        # remedy is a type, not a spelling correction. That is the whole reason
        # this situation exists rather than reusing the read message.
        # BARE FIELD (2026-10-12, gh #337): a field is not an in-scope binding
        # without its `.` — `.field` on SELF, `x.field` on another object. The
        # lookup used to fall back to the class's fields, so `count` read the
        # field, and the FINAL-class inliner, which rewrites `this->field`,
        # left the bare name out of scope in the caller (clang: undeclared
        # identifier). One spelling per read is also the readable rule.
        situations={
            "assign_target": "assignment names a variable that was never declared",
            "bare_field": "a field is named without its `.`",
        },
    ),
    2052: ErrorMessage(
        2052,
        "major",
        "return:missing-value",
        "value-returning method hit a bare RETURN",
        "METHOD get() RETURNS STATUS { RETURN }",
        "METHOD get() RETURNS STATUS { RETURN (SUCCESS) }",
        None,
        "I.G",
    ),
    2053: ErrorMessage(
        2053,
        "major",
        "return:arity-mismatch",
        "RETURN value count differs from the declaration",
        "METHOD f() RETURNS STATUS { RETURN (SUCCESS, 5) }   // 2 values, 1 declared",
        "METHOD f() RETURNS (STATUS s, int32 n) { RETURN (SUCCESS, 5) }",
        None,
        "I.G",
        None,
        # NO `situations` FAMILY. There were two — `void_returns_value` and
        # `count_mismatch` — and the first moved out to E2077 on 2026-09-03:
        # returning a value from a VOID method is not an arity disagreement,
        # because there is no RETURNS clause for a count to disagree with. That
        # text was also wrong on its own terms, claiming "a void or STATUS-only
        # method" when a `RETURNS STATUS` method has ONE slot and never reached
        # the arm. With the void case gone this code says exactly one thing, and
        # the surviving situation only restated the base message, so it went
        # too: a family of one distinguishes nothing and costs the reader a
        # redundant `situation:` line.
    ),
    # ── 2077  a VOID method returns a value ───────────────────────────────────
    # Split out of E2053 (return:arity-mismatch) on 2026-09-03. It had ridden
    # there as the `void_returns_value` situation, but it is a different
    # mistake: E2053 is a COUNT disagreement against a declared RETURNS clause,
    # and a VOID method has no such clause to disagree with. The developer
    # either meant to declare a return type or meant not to return a value —
    # neither is "you gave the wrong number of values".
    2077: ErrorMessage(
        2077,
        "major",
        "return:void-returns-value",
        "a VOID method cannot return a value",
        "METHOD log() RETURNS VOID {\n    RETURN (5)          // nothing may be returned\n}",
        "METHOD log() RETURNS VOID {\n    RETURN              // bare RETURN exits a VOID method\n}",
        None,
        "I.G",
    ),
    2056: ErrorMessage(
        2056,
        "major",
        "type:index-non-indexable",
        "subscript [...] applied to a non-indexable scalar primitive",
        "int32 a = 5\nint32 b = a[0]      // int32 is not indexable",
        "int32[] a = [5, 6]\nint32 b = a[0]      // index an array",
        None,
        "I.J",
    ),
    2057: ErrorMessage(
        2057,
        "major",
        "type:create-arg-mismatch",
        "CREATE argument count matches no INIT",
        "CLASS Main { INIT(String[] argv) { } }\nMain m = CREATE Main()   // INIT needs 1 argument",
        "Main m = CREATE Main(args)   // pass the required INIT arguments",
        None,
        "I.K",
    ),
    2074: ErrorMessage(
        2074,
        "major",
        "type:create-arg-type",
        "CREATE argument type does not match the INIT parameter",
        "CLASS Widget { INIT(int32 n) { } }\n"
        'String s = "hi"\nWidget w = CREATE Widget(s)   // INIT takes an int32',
        "Widget w = CREATE Widget(7)",
        None,
        "I.K",
    ),
    2060: ErrorMessage(
        2060,
        "major",
        "type:op-no-method",
        "this operator on a class requires the matching `OPERATOR`",
        "ByteBuffer c := bb1 + bb2   // ByteBuffer has no operator +",
        "ByteBuffer c := bb1->concat(bb2)   // explicit named method",
        None,
        "I.F",
        # `text-concat` carries the material W8001 used to hold. W8001 said
        # "String '+' concatenation is non-idiomatic; prefer ->format()" — a
        # STYLE warning, which was the wrong shape: `String` declares no
        # `operator +`, so every `a + b` on text is REFUSED here, and W8001 only
        # ever appeared beside this error telling the developer to prefer an
        # alternative to something they had just been denied. Its own prompt
        # ("(Y) Noted, continue") was unreachable for the same reason. The
        # example and remedy were the good part and they are what this error
        # lacked, so they moved here where the refusal actually happens: one
        # diagnostic that both refuses `+` and shows the format call.
        # (Brian, 2026-09-20; W8001 commented out for removal.)
        situations={
            # <=10 words: the teaching (b)-line standard the catalog test
            # enforces. The concrete before/after pair W8001 carried is passed
            # as `detail` at the fire site, which is the channel for a specific
            # example beneath the location.
            "text-concat": "text has no `operator +` — use `->format()` instead",
        },
    ),
    # gh #399 (Brian, 2026-10-26: "Require REFERENCE") — an operator reads its
    # operand. On a handle class a plain (owning) operand parameter made `a < b`
    # consume `b`, and a later read of `b` faulted on null.
    2170: ErrorMessage(
        2170,
        "major",
        "type:op-param-not-reference",
        "a handle class's operator method must take its operand as REFERENCE",
        "CLASS Version {\n    OPERATOR <(Version other) RETURNS boolean { ... }   // `a < b` would consume b\n}",
        "CLASS Version {\n    OPERATOR <(REFERENCE Version other) RETURNS boolean { ... }\n}",
        None,
        "I.F",
    ),
    2174: ErrorMessage(
        2174,
        "major",
        "foreign:element-fact-outside-kernel",
        "`ELEMENT OF T` is a kernel-only FOREIGN BIND parameter",
        "FOREIGN BIND my_drop[T](MUTABLE REFERENCE EvArr a, ELEMENT OF T)   // in a consumer module",
        "// a module uses T[] and its methods; `LAYOUT OF T` (size and alignment) is legal anywhere",
        None,
        "I.N",
    ),
    2173: ErrorMessage(
        2173,
        "major",
        "type:backing-class-named",
        "a primitive's backing class cannot be named",
        "Complex w := z   // `Complex` is how `complex` is built, not a type to name",
        "complex w := z",
        None,
        "I.D",
        situations={
            "create_primitive": "a primitive is a value and cannot be CREATEd",
        },
    ),
    2172: ErrorMessage(
        2172,
        "major",
        "type:fixed-array-growth",
        "a fixed-size array cannot grow or shrink",
        "int32[4] cells\ncells->reserve(10)   // T[N] holds exactly N cells",
        "int32[] cells := CREATE(4)\ncells->reserve(10)   // a growable array, sized 4",
        None,
        "I.J",
    ),
    2181: ErrorMessage(
        2181,
        "major",
        "foreign:scalar-operator",
        "a FOREIGN_TYPE scalar has no arithmetic and no ordering",
        "FOREIGN_TYPE BIND (nfds_t) Nfds\n...\nNfds next = count + 1   // nfds_t is as wide as the platform says",
        "FOREIGN_TYPE BIND (nfds_t) Nfds\n...\nint128 next = (count INTO int128) + 1",
        None,
        "I.I.viii",
        options=(
            "Convert first: `INTO int128` reads it on every platform, `AS` narrows it; only == and != compare two values of the same FOREIGN_TYPE",
        ),
    ),
    2179: ErrorMessage(
        2179,
        "major",
        "null-safety:element-receiver-unguarded",
        "an object-array element may be EMPTY where its member is reached",
        "Widget[] ws\nws[ws.length] := CREATE Widget(1)\nint32 id = ws[0]->ident()   // a slot may be EMPTY",
        "Widget[] ws\nws[ws.length] := CREATE Widget(1)\nIF ws[0] IS VALID THEN {\n    int32 id = ws[0]->ident()\n}",
        None,
        "I.D.iv",
    ),
    2178: ErrorMessage(
        2178,
        "major",
        "template:body-exceeds-qualifier",
        "a generic body uses its type parameter beyond what the qualifier licenses",
        "TEMPLATE: GIVEN TYPE T IS Cloneable:\nCLASS Pair[T] {\n    ...\n    METHOD less(REFERENCE T a, REFERENCE T b) RETURNS boolean {\n        RETURN (a < b)   // a Cloneable class has no `<`\n    }\n}",
        "TEMPLATE: GIVEN TYPE T IS PRIMITIVE (EXCEPT opaque, boolean, complex):\nCLASS Pair[T] {\n    ...\n}",
        None,
        "I.K",
    ),
    2171: ErrorMessage(
        2171,
        "major",
        "type:fixed-array-type-arg",
        "a fixed-size array cannot be a template type argument",
        "Cell[int32[3]] c := CREATE Cell[int32[3]](fixed)   // the extent is part of the type",
        "int32[] items := fixed INTO int32[]\nCell[int32[]] c := CREATE Cell[int32[]](items)",
        None,
        "I.K",
    ),
    2061: ErrorMessage(
        2061,
        "major",
        "type:op-arith-class-unsupported",
        "this operator is not overloadable on a class",
        "Matrix m := -a   // unary -/+ and binary % not overloadable (+ - * / are)",
        "Matrix m := a->negate()   // use a named method",
        None,
        "I.F",
    ),
    2062: ErrorMessage(
        2062,
        "major",
        "type:print-builtin-arity",
        "wrong argument count to a print builtin",
        'printline("hello", 5)        // printline takes one String',
        'formatPrintline("{0} {1}", "hello", 5)   // template + args',
        None,
        "I.G",
    ),
    2063: ErrorMessage(
        2063,
        "major",
        "type:storage-noncopyable",
        "storage shorthand cannot be copied or moved",
        "INTERNAL T[] data\nINTERNAL T[] copy := .data   // forbidden — storage is non-movable",
        "// Wrap in a class and pass the wrapper, or expose the\n// elements through the wrapper API (insert / size / etc).",
        None,
        "I.J",
    ),
    2064: ErrorMessage(
        2064,
        "major",
        "type:storage-visibility",
        "storage shorthand may only be INTERNAL or PRIVATE",
        "PUBLIC T[] data   // forbidden — storage must be encapsulated\nT[] data          // also forbidden — no visibility = public",
        "// Add INTERNAL (module-private) or PRIVATE (class-private):\n// INTERNAL T[] data",
        None,
        "I.J",
    ),
    2065: ErrorMessage(
        2065,
        "major",
        "type:storage-positional-on-set",
        "positional operations invalid on a set {T}",
        "{T} data\n.data->insertAt(0, value)   // {T} has no positional ops\n.data[0]                    // {T} is unordered",
        "// {T} methods: insert, erase, clear, size, count.\n// Use Set[T] (the wrapper) for iterator-based traversal.",
        None,
        "I.J",
    ),
    2066: ErrorMessage(
        2066,
        "major",
        "type:storage-no-method",
        "Storage shorthand has no such method",
        ".data->frobnicate()   // T[] has no method `frobnicate`",
        "// T[] (value-array, blittable T): .length, .capacity, clear, [i] (HWM-write proxy), iterator. Use Array[T] for richer methods.\n// T[] (std::vector-backed, kernel-internal): also insert, insertAt, erase, eraseAt, size, count.\n// {T} methods: insert, erase, clear, size, count.\n// {K: V} methods: clear, insert, insertCopy, lookup, lookupReference, remove, contains.",
        None,
        "I.J",
    ),
    # 2067 moved to WARNING_MESSAGES at "info" severity (2026-05-14).
    # Under pipe-XOR returns the body intentionally references only the
    # populated slot — the others default. Demoted so pipe-XOR shapes
    # don't have to acknowledge every slot to compile.
    2068: ErrorMessage(
        2068,
        "major",
        "type:clone-without-cloneable",
        "class declares clone() but not IMPLEMENTS Cloneable",
        "CLASS Foo { METHOD clone() RETURNS Foo { ... } }  // missing IMPLEMENTS Cloneable",
        "CLASS Foo IMPLEMENTS Cloneable { METHOD clone() RETURNS Foo { ... } }",
        None,
        "I.K",
    ),
    2069: ErrorMessage(
        2069,
        "major",
        "type:eq-on-class",
        "`==`/`!=` on classes is unsupported (V1)",
        "IF a == b THEN { ... }       // a, b are String\nIF a != b THEN { ... }",
        "IF a->equals(b) THEN { ... }\nIF NOT a->equals(b) THEN { ... }",
        None,
        "I.F",
    ),
    2168: ErrorMessage(
        2168,
        "major",
        "type:eq-on-array",
        "`==`/`!=` on an array is not defined — compare contents with ->equals()",
        "IF a == b THEN { ... }       // a, b are char8[]\nIF a != b THEN { ... }",
        "IF a->equals(b) THEN { ... }\nIF NOT a->equals(b) THEN { ... }",
        None,
        "I.J",
    ),
    2070: ErrorMessage(
        2070,
        "major",
        "type:opaque-not-parametric",
        "`opaque` is not a parametric type",
        "opaque[Esquire] d",
        "opaque d := opaque[Esquire]->wrap(myEsquire)",
        None,
        "I.D",
    ),
    2071: ErrorMessage(
        2071,
        "major",
        "type:opaque-bare-in-expr",
        "Bare `opaque` is not a value",
        "opaque d := opaque",
        "opaque d := opaque[Esquire]->wrap(myEsquire)",
        None,
        "I.D",
    ),
    2072: ErrorMessage(
        2072,
        "major",
        "type:opaque-static-call-required",
        "opaque[T] must be followed by ->wrap or ->unwrap",
        "opaque[Esquire] x := opaque[Esquire]",
        "opaque d := opaque[Esquire]->wrap(myEsquire)",
        None,
        "I.D",
    ),
    # RETIRED 2026-08-20 (DESIGN_QUEUE #13). The MATCH-before-deref chain
    # discipline was a 1.x rule: `analyze/reference_chain_diagnostics.py`
    # opened with `if language_version == "2.0": return`, so the whole pass
    # was a no-op under 2.0 — the 2.0 reference checker proves every read
    # valid, making the discipline unnecessary. Removing the 1.x rule set
    # removed the pass, and these three codes with it. COMMENTED, not
    # deleted, so the numbers stay reserved (same treatment as E5012/E5020
    # under the FOREACH withdrawal). All three were already parked in
    # golden/battery_coverage.baseline.json as "unclassified — pending case
    # or inert-confirmation"; this is that confirmation, so they are DROPPED
    # from the allowlist rather than added to it and the uncovered count
    # FALLS. Re-bank: run_battery_coverage.sh --baseline.
    # 2073: ErrorMessage(
    #     2073, "major", "type:reference-method-chain",
    #     'Method call on a REFERENCE-typed expression',
    #     'iter->next()->equals(other)',
    #     'REFERENCE T handle =@ iter->next()\nIF handle IS VALID THEN { boolean eq = handle->equals(other) }',
    #     None, "I.I",
    # ),
    # 2074: ErrorMessage(
    #     2074, "major", "type:reference-field-chain",
    #     'Field access on a REFERENCE-typed expression',
    #     'int32 sz = iter->next().value',
    #     'REFERENCE T handle =@ iter->next()\nIF handle IS VALID THEN { int32 sz = handle.value }',
    #     None, "I.I",
    # ),
    2073: ErrorMessage(
        2073,
        "major",
        "type:destructure-count-mismatch",
        "multi-assign binds a different number of names than the call returns",
        "int32 x, int32 y, int32 z := p->two()   // two() RETURNS (int32 a, int32 b)",
        "int32 x, int32 y := p->two()",
        None,
        "I.G",
    ),
    2075: ErrorMessage(
        2075,
        "major",
        "type:rebind-non-class-source",
        "=@ source must be a valid place",
        "REFERENCE int32 r =@ count + 1",
        "// =@ binds a place: a variable, a field, an indexed access, or a REFERENCE-returning call\nREFERENCE int32 r =@ count",
        None,
        "I.I",
    ),
    2076: ErrorMessage(
        2076,
        "major",
        "memory:cleanup-self-reference-read",
        "SELF REFERENCE field in CLEANUP is EMPTY",
        "CLEANUP { IF ._refField IS VALID THEN { ... } }",
        "CLEANUP { /* do not read self-REFERENCE fields here */ }",
        None,
        "I.I",
    ),
    # 2077: ErrorMessage(
    #     2077, "major", "type:reference-field-deref",
    #     'Direct access to a REFERENCE field',
    #     'int32 sz = ._refField.length',
    #     'REFERENCE Array[Token] handle =@ ._refField\nIF handle IS VALID THEN { int32 sz = handle.length }',
    #     None, "I.I",
    # ),
    2078: ErrorMessage(
        2078,
        "major",
        "type:opaque-instance-method-call",
        "method called on an opaque value",
        "opaque d := opaque[Esquire]->wrap(myEsquire)\nString name := d->getName()",
        "opaque d := opaque[Esquire]->wrap(myEsquire)\n"
        "IF opaque[Esquire]->unwrap(d) THEN {\n"
        "    Esquire e := $=\n"
        "    String name := e->getName()\n"
        "}",
        None,
        "I.D",
        options=(
            "Unwrap the value into a local or field, then call the method on it",
            "On the opaque itself, call only loaded() or clone()",
        ),
    ),
    2079: ErrorMessage(
        2079,
        "major",
        "init:class-field-unassigned",
        "every class-typed field needs INIT assignment",
        "CLASS Stack[T] {\n    PRIVATE Array[T] data\n    INIT() { .length = 0 }    // .data unassigned\n}",
        "CLASS Stack[T] {\n    PRIVATE Array[T] data\n    INIT() {\n        .data := CREATE Array[T]()\n        .length = 0\n    }\n}\n\n// Or, for intentionally-empty initial state:\nCLASS LinkedListNode[T] {\n    T value\n    LinkedListNode[T] next\n    INIT(uint64 id) {\n        .id = id\n        .value = EMPTY     // explicit\n        .next = EMPTY      // explicit\n    }\n}",
        None,
        "I.K",
    ),
    2080: ErrorMessage(
        2080,
        "major",
        "null-safety:variable-may-be-empty",
        "class-typed variable not provably non-EMPTY",
        ".next->doSomething()",
        "IF .next IS VALID THEN { .next->doSomething() }",
        None,
        "I.D",
    ),
    2081: ErrorMessage(
        2081,
        "major",
        "null-safety:pipe-success-slot-unpopulated",
        "pipe success path may leave the value slot unpopulated",
        "METHOD next() RETURNS (REFERENCE T value | STATUS s) {\n"
        '    IF .cursor.id == 1 THEN { s = FAILURE("end"); RETURN(s) }\n'
        "    RETURN(value)         // value slot never assigned\n"
        "}",
        "METHOD next() RETURNS (REFERENCE T value | STATUS s) {\n"
        '    IF .cursor.id == 1 THEN { s = FAILURE("end"); RETURN(s) }\n'
        "    value =@ .cursor.value\n"
        "    RETURN(value)\n"
        "}",
        None,
        "I.M",
    ),
    # 2169 — gh #416 (2026-10-24). Kept beside its null-safety siblings rather
    # than in numeric order: E2080 is the same rule for a VARIABLE that may be
    # EMPTY at a `=@` or a REFERENCE argument; this is the literal-EMPTY arm,
    # which needs no flow analysis. Fired by field_validity_diagnostics
    # (`_report_empty_to_reference`). Before it, `look(EMPTY)` reached the
    # verifier and stopped with the internal E9039.
    2169: ErrorMessage(
        2169,
        "major",
        "null-safety:empty-to-reference",
        "EMPTY given where a REFERENCE is required",
        "METHOD look(REFERENCE Widget w) RETURNS int32 { RETURN (w->size()) }\n"
        "int32 r = look(EMPTY)            // a REFERENCE can never be EMPTY",
        "Widget w := CREATE Widget()\n"
        "int32 r = look(w)                // pass a value that is present",
        None,
        "I.I.iv",
    ),
    2083: ErrorMessage(
        2083,
        "major",
        "type:invalid-collection-boolean",
        "boolean cannot be a kernel-collection element/key/value",
        "Array[boolean] flags := CREATE Array[boolean]()",
        "Array[uint8] flags := CREATE Array[uint8]()",
        None,
        "I.K",
    ),
    2084: ErrorMessage(
        2084,
        "major",
        "type:power-non-numeric",
        "the power operator `^` requires numeric operands",
        'String s := "x" ^ 2   // `^` needs numeric operands',
        "int32 n := 2 ^ 10     // numeric base and exponent",
        None,
        "I.F",
    ),
    2085: ErrorMessage(
        2085,
        "major",
        "type:factorial-non-integer",
        "the factorial operator `!` requires an integer operand",
        "float64 f := 3.5!     // factorial is integer-only",
        "int64 n := 5!         // 120",
        None,
        "I.F",
    ),
    2086: ErrorMessage(
        2086,
        "major",
        "conversion:no-such-conversion",
        "no conversion operator for this source/target pair",
        "String s = count AS Widget   // no Widget conversion from the source",
        "String s = count INTO String // a declared NumberConverter conversion",
        None,
        "conversion-operators-design.md",
    ),
    2087: ErrorMessage(
        2087,
        "major",
        "conversion:lossless-required",
        "`INTO` needs a lossless conversion; use `AS`",
        "int32 i = pi INTO int32   // float->int can lose data; INTO forbids it",
        "int32 i, STATUS s := ... ; IF (pi AS int32) { i = $RETURNED }",
        None,
        "conversion-operators-design.md",
    ),
    2088: ErrorMessage(
        2088,
        "major",
        "conversion:duplicate-pair",
        "conversion operator already declared for this pair",
        "CONVERSIONS A { OPERATOR INTO (FROM Widget w) RETURNS String { ... } }\n"
        "CONVERSIONS B { OPERATOR INTO (FROM Widget w) RETURNS String { ... } } // dup",
        "Keep a single OPERATOR for each (source -> target) pair; delete or merge the duplicate.",
        None,
        "conversion-operators-design.md",
    ),
    2089: ErrorMessage(
        2089,
        "major",
        "conversion:orphan-rule",
        "CONVERSIONS operator declarable only by the owner",
        "MODULE app   // owns neither int32 nor String\n"
        "CONVERSIONS Bad { OPERATOR INTO (FROM int32 v) RETURNS String { ... } }",
        "Declare the conversion in the module that defines the source or "
        "target type, or convert via a type your module owns.",
        None,
        "conversion-operators-design.md",
    ),
    2140: ErrorMessage(
        2140,
        "major",
        "type:identity-not-user-constructible",
        "`Identity` cannot be constructed directly",
        "Identity id := CREATE Identity()   // forbidden",
        "Identity id := IDENTITY(person)     // the keyword is the only producer",
        None,
        "I.K.iii",
    ),
    2141: ErrorMessage(
        2141,
        "major",
        "type:identity-unknown-subject",
        "IDENTITY subject is not a value or type",
        "Identity id := IDENTITY(NoSuchThing)   // NoSuchThing is undefined",
        "IDENTITY(person)  // a value, a type, a type-parameter, or a data-field path; a method is reached through IDENTITY(T).methods",
        None,
        "I.K.iii",
    ),
    2105: ErrorMessage(
        2105,
        "major",
        "conversion:lossy-on-lossless",
        "this conversion is lossless — use `INTO`",
        "char32 c = b AS char32   // int32->char32 is total (widening); AS implies loss",
        "char32 c = b INTO char32 // lossless total conversion",
        None,
        "conversion-operators-design.md",
    ),
    # SCAFFOLD (number/complex V1 finalize) — wording/code/taxonomy owned by the
    # error-code-uniformity effort; this provides a located rejection so the
    # construct no longer falls to the generic E2105 "use INTO" message.
    2106: ErrorMessage(
        2106,
        "major",
        "conversion:complex-as-real-ambiguous",
        "`complex AS <real>` is an invalid conversion",
        "float64 f = c AS float64         // ambiguous: Re(c) or |c|?",
        "float64 f = c.real INTO float64  // pick the projection explicitly",
        None,
        "I.D",
    ),
    2082: ErrorMessage(
        2082,
        "major",
        "null-safety:return-slot-unpopulated",
        "method RETURNS T may leave the named slot unpopulated",
        "METHOD build() RETURNS Builder result {\n"
        "    IF .ready THEN { result := CREATE Builder() }\n"
        "    RETURN(result)        // when .ready is FALSE, result is EMPTY\n"
        "}",
        "METHOD build() RETURNS Builder result {\n"
        "    result := CREATE Builder()\n"
        "    IF .ready THEN { result->prepare() }\n"
        "    RETURN(result)\n"
        "}",
        None,
        "I.D",
    ),
    # ── 2090–2099  FOREIGN BIND (V1 Part E) ────────────────────────────────────
    2090: ErrorMessage(
        2090,
        "major",
        "foreign:non-boundary-param",
        "FOREIGN BIND parameter type cannot cross boundary",
        "FOREIGN BIND f(Array[int32] xs) RETURNS int32",
        "FOREIGN BIND f(ByteBuffer buf) RETURNS int32",
        None,
        "II.L",
    ),
    2109: ErrorMessage(
        2109,
        "major",
        "foreign:call-undeclared",
        "FOREIGN call has no BIND declaration in this file",
        "FOREIGN::write(fd, buf, n)   // no `FOREIGN BIND write(...)` in this file",
        "FOREIGN BIND write(int32 fd, binary[] buf, C.size_t n) RETURNS C.ssize_t",
        None,
        "II.L",
    ),
    2138: ErrorMessage(
        2138,
        "major",
        "foreign:call-arity-mismatch",
        "FOREIGN call argument count differs from its BIND declaration",
        "FOREIGN::write(fd, buf)      // BIND declares three parameters",
        "FOREIGN::write(fd, buf, n)",
        None,
        "II.L",
    ),
    2091: ErrorMessage(
        2091,
        "major",
        "foreign:non-boundary-return",
        "FOREIGN BIND return cannot cross the boundary",
        "FOREIGN BIND f() RETURNS Dictionary[String: int32]",
        "FOREIGN BIND f() RETURNS int32",
        None,
        "II.L",
    ),
    # ── 2154  a FOREIGN BIND array C cannot find the end of (gh #412) ──────────
    # A native array crosses as a bare element pointer, which carries no length.
    # The binding must say where the array ends: a length parameter named for it,
    # an integer element (C reads a count), a NUL-terminated char8/binary read,
    # or some other integer in the signature. With none of those, nothing — not
    # the caller, not the compiler, not C — can keep C inside the array. The rule
    # is compiler/common/foreign_bounds.py; this is its UNBOUNDED verdict.
    2154: ErrorMessage(
        2154,
        "major",
        "foreign:unbounded-array-param",
        "C cannot know where this array ends",
        "FOREIGN BIND strcpy(LOAD char8[] dst, char8[] src)",
        "FOREIGN BIND strncpy(LOAD char8[] dst, char8[] src, C.size_t length)",
        None,
        "I.N",
        options=(
            "Add an integer parameter named for its length — `C.size_t length`",
            "Bind a `String` instead, for a C string the call only reads",
        ),
    ),
    2159: ErrorMessage(
        2159,
        "major",
        "foreign:load-count-ambiguous",
        "count fills two LOAD arrays",
        "FOREIGN BIND split_fill(LOAD binary[] head, LOAD binary[] tail, C.size_t n) RETURNS (int32 count)",
        "FOREIGN BIND head_fill(LOAD binary[] head, C.size_t n) RETURNS (int32 count)",
        None,
        "I.N",
        options=(
            "Bind one LOAD array per call, so `count` names the one C fills",
            "Rename the return, and the arrays keep the length of their bounds",
        ),
    ),
    2160: ErrorMessage(
        2160,
        "major",
        "foreign:load-count-not-integer",
        "count of a LOAD array is not an integer",
        "FOREIGN BIND fill_ratio(LOAD binary[] buf, C.size_t n) RETURNS (float64 count)",
        "FOREIGN BIND fill(LOAD binary[] buf, C.size_t n) RETURNS (C.ssize_t count)",
        None,
        "I.N",
        options=(
            "Return the count as an integer type (`int32`, `C.ssize_t`)",
            "Rename the return if it is not the number of elements C wrote",
        ),
    ),
    # ── the C signature catalog (c-signature-catalog-design.md §5, I.N (h.vii)) ──
    # Each FOREIGN BIND is compared with the C it names, read from the module's
    # build/c-catalog.json. Values by ABI (width and sign), pointers by exact type.
    2161: ErrorMessage(
        2161,
        "major",
        "foreign:not-in-c-catalog",
        "the bound name is not in the module's C catalog",
        "FOREIGN BIND writ(int32 fd, binary[] data, C.size_t n) RETURNS C.ssize_t   // build/c-catalog.json predates it",
        "FOREIGN BIND write(int32 fd, binary[] data, C.size_t n) RETURNS C.ssize_t",
        None,
        "I.N",
        options=(
            "If the name is right, delete build/c-catalog.json and rebuild: the catalog predates this binding",
            "If it is a typo, use the name the detail suggests",
        ),
    ),
    2162: ErrorMessage(
        2162,
        "major",
        "foreign:c-arity",
        "the binding's parameters do not match the C function's",
        "FOREIGN BIND write(int32 fd, binary[] data) RETURNS C.ssize_t",
        "FOREIGN BIND write(int32 fd, binary[] data, C.size_t nbyte) RETURNS C.ssize_t",
        None,
        "I.N",
        options=(
            "Bind every parameter the C declaration has, in its order",
            "Remove RETURNS when the C function returns void",
        ),
    ),
    2163: ErrorMessage(
        2163,
        "major",
        "foreign:c-scalar",
        "a value's width or sign differs from the C declaration",
        "FOREIGN BIND read(int32 fd, LOAD binary[] data, int32 nbyte) RETURNS (int32 count)",
        "FOREIGN BIND read(int32 fd, LOAD binary[] data, C.size_t nbyte) RETURNS (C.ssize_t count)",
        None,
        "I.N",
        options=(
            (
                "Bind the type the C declaration names: a fixed-width primitive, or C.size_t, C.ssize_t, C.long, C.unsignedLong or C.mode_t, "
                "or, for a C typedef whose width differs by platform, declare it: FOREIGN_TYPE BIND (nfds_t) Nfds"
            ),
        ),
    ),
    2164: ErrorMessage(
        2164,
        "major",
        "foreign:c-pointer",
        "a pointer's type differs from the C declaration",
        "FOREIGN BIND pipe(LOAD int64[] fds) RETURNS int32     // C: int pipe(int *)",
        "FOREIGN BIND pipe(LOAD int32[] fds) RETURNS int32",
        None,
        "I.N",
        options=(
            "Bind an array of exactly the element type C points at",
            "Bind a FOREIGN_TYPE whose C spelling names that type",
        ),
    ),
    2165: ErrorMessage(
        2165,
        "major",
        "foreign:c-wide-void",
        "an array wider than bytes crosses as void *",
        "FOREIGN BIND memset(LOAD int32[] b, int32 c, C.size_t nbytes) RETURNS UNSAFE.HANDLE",
        "FOREIGN BIND memset(LOAD binary[] b, int32 c, C.size_t nbytes) RETURNS UNSAFE.HANDLE",
        None,
        "I.N",
        options=(
            "Bind a byte array (binary, int8, uint8, char8) where C takes void *",
            "Convert the values to bytes with ByteOrderCodec.toBytes and pass the bytes",
        ),
    ),
    2166: ErrorMessage(
        2166,
        "major",
        "foreign:c-variadic-promoted",
        "a variadic argument C would promote",
        "FOREIGN BIND open(char8[] path, int32 flags, int16 mode) RETURNS int32   // open(const char *, int, ...)",
        "FOREIGN BIND open(char8[] path, int32 flags, int32 mode) RETURNS int32",
        None,
        "I.N",
        options=(
            "Bind a variadic argument as int32, int64 or float64: C widens anything narrower",
        ),
    ),
    2167: ErrorMessage(
        2167,
        "major",
        "foreign:c-constant",
        "a bound C constant is missing or does not fit",
        "FOREIGN BIND CONSTANT int8 O_CREAT     // 512 on this target",
        "FOREIGN BIND CONSTANT int32 O_CREAT",
        None,
        "I.N",
        options=(
            "Declare a type the constant's value fits",
            "If the name is right, delete build/c-catalog.json and rebuild",
        ),
    ),
    # ── template instantiation (#76, Constitution I.K.ix (h)-(i), I.N (f)) ──
    2155: ErrorMessage(
        2155,
        "major",
        "type:expansive-template",
        "Template names itself with a constructed argument",
        "CLASS Grow[T] {\n    Grow[Array[T]] next\n}",
        "CLASS Grow[T] {\n    Grow[T] next\n}",
        None,
        "I.K",
    ),
    2156: ErrorMessage(
        2156,
        "major",
        "type:unresolved-after-substitution",
        "Name does not resolve for this instantiation",
        "TEMPLATE: GIVEN TYPE T IS A CLASS:\nCLASS Box[T] { T v\n  METHOD n() RETURNS int64 { RETURN (.v->size()) } }",
        "// Narrow the use with WHEN T IMPLEMENTS …, or tighten the qualifier so every T has it",
        None,
        "I.K",
    ),
    2157: ErrorMessage(
        2157,
        "major",
        "module:internal-type-from-other-module",
        "Another module's INTERNAL type is not visible here",
        "Lib::Frame f := CREATE Lib::Frame()      // Frame is INTERNAL CLASS in Lib",
        "// Use Lib's public surface, or make Frame public in Lib",
        None,
        "I.N",
    ),
    2092: ErrorMessage(
        2092,
        "major",
        "foreign:bytebuffer-return",
        "ByteBuffer is parameter-only across a FOREIGN BIND",
        "FOREIGN BIND read(int32 fd) RETURNS ByteBuffer",
        "FOREIGN BIND read(int32 fd, ByteBuffer buf) RETURNS int64",
        None,
        "II.L",
    ),
    2093: ErrorMessage(
        2093,
        "major",
        "foreign:owned-non-string",
        "owned-return marker applies to String, String[] and Dictionary[String, String, H] returns only",
        "FOREIGN BIND f() RETURNS int32 $*",
        "FOREIGN BIND f() RETURNS String $*",
        None,
        "II.L",
    ),
    # GENERALIZED 2026-09-22 from "not void" to the whole shape rule. The code
    # always meant "SETS_ERRNO's return shape is wrong"; it just knew one of the
    # two ways to be wrong. A pipe is SPELLED, never inferred — so a binding that
    # yields the value XOR a STATUS must say `(T value | STATUS status)`, and a
    # binding that says it without SETS_ERRNO names a STATUS nothing produces.
    # Note the CORRECTED line below used to be the WRONG one.
    2094: ErrorMessage(
        2094,
        "major",
        "foreign:sets-errno-shape",
        "SETS_ERRNO must declare its pipe: RETURNS (T value | STATUS status)",
        "FOREIGN BIND open(String p, int32 f, int32 m) RETURNS int32 SETS_ERRNO(-1)",
        "FOREIGN BIND open(String p, int32 f, int32 m) RETURNS (int32 fd | STATUS status) SETS_ERRNO(-1)",
        None,
        "II.L",
    ),
    2095: ErrorMessage(
        2095,
        "major",
        "foreign:constant-non-integer",
        "FOREIGN BIND CONSTANT binds one C integer",
        "FOREIGN BIND CONSTANT String O_RDONLY",
        "FOREIGN BIND CONSTANT int32 O_RDONLY",
        None,
        "II.L",
    ),
    2096: ErrorMessage(
        2096,
        "major",
        "foreign:struct-non-boundary-field",
        "FOREIGN BIND STRUCT needs all boundary-typed fields",
        "STRUCT R { Array[int32] xs }   // crossed by a FOREIGN BIND",
        "STRUCT R { int32 count\n  int64 checksum }",
        None,
        "II.L",
    ),
    2097: ErrorMessage(
        2097,
        "major",
        "foreign:conflicting-redeclaration",
        "FOREIGN BIND name redeclared with different signatures",
        "FOREIGN BIND open(String p) RETURNS int32   // and elsewhere:\n"
        "FOREIGN BIND open(String p, int32 f) RETURNS int32",
        "// declare open(...) with one identical signature in each file",
        None,
        "II.L",
    ),
    2098: ErrorMessage(
        2098,
        "major",
        "type:value-array-non-blittable-element",
        "value-array element type is not blittable; use Array[T]",
        "Token[] tokens                            // Token has handle fields — not blittable",
        "Array[Token] tokens                       // class-typed array — heap with handles",
        None,
        "I.J",
    ),
    2099: ErrorMessage(
        2099,
        "major",
        "type:storage-shorthand-not-array-class",
        "storage shorthand is minimal — use Array",
        "tmp->insert(x)        // T[] is minimal-surface",
        "tmp[tmp.length] = x   // value-array HWM proxy\n// or migrate the field to Array[T] for richer collection methods",
        None,
        "I.J",
    ),
    # ── 1135, 2122–2123  dense N-D array primitive (#31) ───────────────────────
    # NOTE: the "non-blittable N-D element" rule needs no error code — V1 N-D
    # arrays are PRIMITIVE-element-only and the parser gates the ND form on a
    # primitive head, so a non-primitive element (`Token[,]`) never parses as an
    # ND type at all (parse-prevented, stronger than a post-hoc diagnostic).
    # Object-element N-D is V2 / Bug #162; the element rule gets a code then.
    1135: ErrorMessage(
        1135,
        "major",
        "ndarray:malformed-spec",
        "N-D array axes must be all-empty or all-sized",
        "float64[m,]                               // one axis empty, one sized",
        "float64[m,n]                              // all axes sized (runtime shape)",
        None,
        "I.J",
    ),
    # ── 1136–1138  `$?` discard-marker placement (return-discard only) ──────────
    # `$?` discards a value flowing OUT to the caller (a return). It is legal
    # only in return position — single-return `$? := call()` or a multi-return
    # slot `a, $? := f()`. Using it as a value flowing IN (a call argument) or
    # as a parameter name is a compile error: outputs are yours to ignore,
    # inputs are the callee's to rely on. See I.M.i / I.J.i.
    1136: ErrorMessage(
        1136,
        "major",
        "discard:as-argument",
        "`$?` is a return-discard, not a call argument",
        "obj->foo($?)                              // $? passed as an argument",
        "obj->foo(x)                               // pass a real value; $? only discards a return",
        None,
        "I.M",
    ),
    1137: ErrorMessage(
        1137,
        "major",
        "discard:as-parameter",
        "`$?` is not a valid parameter name",
        "METHOD foo(LogLevel $?)                   // $? as a parameter name",
        "METHOD foo(LogLevel level)                // name it (unused is fine) or drop the param",
        None,
        "I.M",
    ),
    1138: ErrorMessage(
        1138,
        "major",
        "discard:nothing-to-discard",
        "`$?` discards a call result; RHS is not a call",
        "$? := 5                                   // nothing to discard",
        "$? := out->append(x)                      // discard a call's return",
        None,
        "I.M",
    ),
    1139: ErrorMessage(
        1139,
        "major",
        "parse:lowercase-keyword",
        "statement keywords are UPPERCASE — this parses as an undefined function call",
        'if (x > 3) { printline("big") }           // lowercase `if`',
        'IF (x > 3) THEN { printline("big") }      // keywords are uppercase',
        None,
        "I.H",
    ),
    2130: ErrorMessage(
        2130,
        "major",
        "shift:count-out-of-range",
        "shift count exceeds operand bit width",
        "int32 b = a LSHIFT 40                     // 40 >= 32, int32 is 32 bits wide",
        "int64 b = a LSHIFT 40                     // widen the operand, or shift less",
        None,
        "I.F",
    ),
    2131: ErrorMessage(
        2131,
        "major",
        "shift:bare-literal-operand",
        "bare integer literal shifts at int32 width",
        "uint64 mask = 1 LSHIFT p                  // `1` is int32 — shifts 32-bit wide",
        "uint64 one = 1  →  uint64 mask = one LSHIFT p   // give the literal its type",
        None,
        "I.F",
    ),
    2122: ErrorMessage(
        2122,
        "major",
        "ndarray:rank-mismatch",
        "N-D array subscript needs one index per axis",
        "a[i]          // a is float64[,] (rank 2) — needs two indices",
        "a[i, j]       // one coordinate per axis",
        None,
        "I.J",
    ),
    2123: ErrorMessage(
        2123,
        "major",
        "ndarray:invalid-dimension",
        "N-D array fixed extent must be positive",
        "float64[0,4] tile                         // zero extent",
        "float64[3,4] tile                         // every fixed extent >= 1",
        None,
        "I.J",
    ),
    2124: ErrorMessage(
        2124,
        "major",
        "ndarray:chained-bracket-retired",
        "chained T[N][M] is retired; use T[N,M]",
        "int32[3][4] grid                          // chained brackets — was lowered 1-D",
        "int32[3,4] grid                           // comma form: a dense column-major N-D array",
        None,
        "I.J",
    ),
    2125: ErrorMessage(
        2125,
        "major",
        "ndarray:arithmetic-shape-mismatch",
        "N-D arithmetic operands must have the same shape",
        "float64[,] r := a + b      // a is rank 2, b is rank 3 (no broadcast in V1)",
        "float64[,] r := a + b      // a and b same rank (and same dims for fixed forms)",
        None,
        "I.J",
    ),
    2132: ErrorMessage(
        2132,
        "major",
        "ndarray:object-element-arithmetic",
        "whole-array arithmetic needs a numeric element type",
        "String[,] r := a + b       // a, b are String[,] — `+` has no meaning per cell",
        "FOR (i, j) IN a { … }      // walk the cells; `+`/`-`/`*` are numeric-element only",
        None,
        "I.J",
    ),
    2128: ErrorMessage(
        2128,
        "major",
        "ndarray:fixed-to-spine-arg",
        "a fixed-shape N-D array cannot pass as a runtime-shape one",
        "Nd.sum(fixed)              // fixed is float64[2,3]; the param is float64[,]",
        "float64[,] m := fixed  Nd.sum(m)   // bind to a float64[,] first (or declare the parameter `REFERENCE float64[,]`)",
        None,
        "I.J",
    ),
    # ── 2126–2127  concrete-type recovery (slice B, DESIGN_QUEUE #12) ───────────
    # No unchecked downcast: recovering a concrete type from an interface/super
    # handle is legal ONLY when flow provenance proves it (statically-known
    # concrete type). Provably-wrong → E2126; not-statically-known → E2127.
    2126: ErrorMessage(
        2126,
        "major",
        "type:recovery-provably-wrong",
        "recovery to a provably-wrong concrete type",
        "Mutt m := a          // a was CREATE Retriever(); a Retriever is not a Mutt",
        "Retriever r := a     // recover to the concrete type flow proved",
        None,
        "I.J",
    ),
    # DEAD-CANDIDATE 2026-11-09 — checked narrowing (LENS_LOWERING_DESIGN.md
    # Q15–Q19): an unproven recovery is legal and checked at run time, so nothing
    # raises E2127 (recovery_diagnostics / verify/recovery_flow); its battery cases
    # are in compiler-battery/_retired/. Remove after a clean full-suite run.
    # 2127: ErrorMessage(
    #     2127, "major", "type:recovery-not-provable",
    #     'unprovable concrete-type recovery; use WHEN IS',
    #     'Aircraft z := c      // c\'s concrete type is not provable here',
    #     'WHEN c IS Aircraft z: { … } ELSE: { … }   // runtime narrow',
    #     None, "I.J",
    # ),
    # ── 2175–2176  where a narrowing may be written (LENS_LOWERING_DESIGN.md Q17,
    # Q23; gh #503). A narrowing is written at `:=` / `=@`, where the PANIC it can
    # raise is visible, and only along one EXTENDS line.
    2175: ErrorMessage(
        2175,
        "major",
        "type:return-narrowing",
        "a RETURN may widen its value, never narrow it",
        "METHOD pick(Dog d) RETURNS Retriever { RETURN (d) }",
        "Retriever r := d      // narrow at := (checked), then\nRETURN (r)",
        None,
        "I.K",
    ),
    # LENS_LOWERING_DESIGN.md §2.1 / §6.2: an executable dispatches on each
    # class's type hash; two classes of its world with one hash would share a
    # `case`. Fired by verify/dispatch_plan.py when the executable is built.
    2177: ErrorMessage(
        2177,
        "major",
        "type:type-hash-collision",
        "two classes share one type hash; rename one",
        "CLASS QzA9f3c...  CLASS QzB41e0...   // two names whose type hashes collide",
        "CLASS QzA9f3cRenamed ...              // any other name: the hashes differ",
        None,
        "I.K",
    ),
    2176: ErrorMessage(
        2176,
        "major",
        "type:unrelated-lens-move",
        "a move between two unrelated lenses; recover the concrete type first",
        "Fetcher f := b        // b is a Barker; Barker and Fetcher share no EXTENDS line",
        "Retriever r := b      // checked narrowing to the concrete class\nFetcher f := r        // then free widening",
        None,
        "I.K",
    ),
    2134: ErrorMessage(
        2134,
        "major",
        "arith:wrapping-operand-not-integer",
        "wrapping operators &+ &- &* require fixed-width integer operands",
        "float64 x = 2.0\nfloat64 r = x &* x     // float has no wrap (IEEE ±inf)",
        "int64 r = a &* b                       // integer operands wrap mod 2^n",
        None,
        "I.F",
    ),
    # ── 2153  `#` on an operand that is not a WordKey ──────────────────────────
    # Both forms of `#` (I.F.ii(a)) fold an operand's VALUE mod 2^64, which is a
    # fold only when the value is a bit pattern: an integer, a char, an octet.
    # A float's bits are not its value (several encodings, one number), and a
    # class has no value word at all.
    2153: ErrorMessage(
        2153,
        "major",
        "arith:hash-operand-not-wordkey",
        "`#` takes an integer, a char or `binary` operand",
        "float64 x = 2.5\nuint64 h = #x          // a float has no hash word",
        "uint64 h = #k                          // k an integer, char or binary: k mod 2^64",
        None,
        "I.F",
    ),
    # ── 2129 / 2133  explicit call-site type args on a method ──────────────────
    # `recv->m[T](args)` / `Ns.m[T](args)`. 2129 = the method declares NO type
    # params; 2133 = it declares some, but the WRONG NUMBER were supplied. The
    # arity check became reachable with 3C.0 (#84 — method-generic DECLARATIONS
    # on a CLASS / NAMESPACE).
    #   NOTE: an earlier comment here reserved "E2130" for this arity check.
    #   That was wrong — 2130 is the shift-count-out-of-range code (I.F.ii.c.iv,
    #   battery case e2130_shiftCountOutOfRange). Hence 2133.
    2133: ErrorMessage(
        2133,
        "major",
        "type:type-args-arity",
        "wrong number of type arguments for this method",
        "v := Codec.parse[Person, Order](t)   // parse declares ONE type parameter",
        "v := Codec.parse[Person](t)          // supply exactly one",
        None,
        "I.K",
        None,
        # Same fact, two positions. The method case (the bare `message`) shipped
        # with #84; the TYPE case was never checked at all until 2026-09-02 —
        # `Array[int32, int32]`, `Stack[int32, String]` and
        # `Dictionary[String, int32]` (3 params declared, 2 supplied) all reached
        # clang as "too few/many template arguments for class template", naming
        # an emitted header the developer never wrote. The universal call-site
        # checker (2026-09-01) closed calls and CREATEs; type references were
        # the remaining position.
        situations={
            "type_reference": "wrong number of type arguments for this type",
        },
    ),
    2129: ErrorMessage(
        2129,
        "major",
        "type:type-args-non-generic-method",
        "method takes no type arguments",
        "p := c->parse[Person](t)   // parse declares no type parameters",
        "p := c->parse(t)           // drop the type arguments",
        None,
        "I.K",
    ),
    # ── 2100–2102  FOREIGN BIND LOAD modifier (V1 Part E) ──────────────────────
    2100: ErrorMessage(
        2100,
        "major",
        "foreign:load-outside-bind",
        "`LOAD` is a FOREIGN BIND parameter modifier",
        "METHOD fill(LOAD DynamicByteBuffer buf) RETURNS VOID",
        "Move the declaration into a `FOREIGN BIND`",
        None,
        "II.L",
    ),
    2101: ErrorMessage(
        2101,
        "major",
        "foreign:load-ineligible-type",
        "LOAD admits only a value-array parameter",
        "FOREIGN BIND f(LOAD String s) RETURNS int32",
        "FOREIGN BIND f(LOAD char8[] buf, int32 maxBytes) RETURNS int32",
        None,
        "II.L",
    ),
    2102: ErrorMessage(
        2102,
        "major",
        "foreign:load-arg-not-named-variable",
        "LOAD argument is not a writable target",
        "FOREIGN::ev_fill(CREATE DynamicByteBuffer(8), 8)   // anonymous temporary",
        "DynamicByteBuffer scratch := CREATE DynamicByteBuffer(8)\n"
        "FOREIGN::ev_fill(scratch, 8)                       // named local",
        None,
        "II.L",
        options=(
            "Pass a named local, then use it after the call",
            "For a FOREIGN_TYPE handle, LOAD into an `opaque` field inside UNSAFE",
        ),
    ),
    2103: ErrorMessage(
        2103,
        "major",
        "type:undefined-type",
        "type name resolves to no in-scope type",
        # The worked example is the SUPERTYPE position, because that is where
        # this code is least self-explanatory and where it used to CRASH rather
        # than report (gh #260). The previous example showed `LAMBDA` in a
        # method signature — a real instance, but one whose remedy ("name a
        # declared type") reads as advice about a keyword, so a developer who
        # hit it on an `IMPLEMENTS` was handed guidance about something else.
        # Taken from the reproducer, MyClass.ev:3.
        "CLASS MyClass IMPLEMENTS GarbageClass { }    // GarbageClass is declared nowhere",
        # One line: the renderer does not indent a continuation, so a
        # multi-line `corrected` prints ragged against the `Example:` gutter.
        # The cross-module remedy is carried by the per-site `detail` instead.
        "CLASS MyClass IMPLEMENTS Cloneable { }       // name a declared interface",
        # I.E — Declarations and Bindings — is where a name is given a type.
        # This was §I.G (Statements and Assignment), which describes what an
        # assignment line means and says nothing about resolving a type name.
        None,
        "I.E",
    ),
    2104: ErrorMessage(
        2104,
        "major",
        "opaque:bad-static-op",
        "static opaque[T]-> call names neither wrap nor unwrap",
        "opaque[String]->frobnicate(box)            // unknown static op",
        "String s := opaque[String]->unwrap(box)    // wrap / unwrap only",
        None,
        "I.D",
    ),
    # ── 2107–2108  ALIAS — file-scoped dep import (#48) ───────────────────────
    2107: ErrorMessage(
        2107,
        "major",
        "alias:unresolved-target",
        "ALIAS names a fully-qualified type that does not exist",
        "ALIAS Json::JsonWritr        // no such type in dependency `Json`",
        "ALIAS Json::JsonWriter       // an existing dep type",
        None,
        "I.G",
    ),
    2108: ErrorMessage(
        2108,
        "major",
        "alias:ambiguous",
        "ALIAS short name collides with a local type or another alias",
        "ALIAS Json::Writer           // this file already declares CLASS Writer",
        "ALIAS Json::JsonWriter       // a short name not otherwise declared here",
        None,
        "I.G",
    ),
    # ── 2110–2114  Template Qualifier (V1 Part I, language_version 2.0) ────────
    2110: ErrorMessage(
        2110,
        "major",
        "template:missing-qualifier",
        "templated CLASS is missing its TEMPLATE: GIVEN qualifier",
        "CLASS Array[T] { /* no TEMPLATE preamble */ }",
        "TEMPLATE: GIVEN TYPE T IS Comparable, PRIMITIVE (EXCEPT opaque, boolean):\n"
        "CLASS Array[T] { ... }",
        None,
        "I.K",
    ),
    2111: ErrorMessage(
        2111,
        "major",
        "template:unknown-atom",
        "template qualifier names a type that does not resolve",
        "TEMPLATE: GIVEN TYPE T IS FooThatDoesNotExist:",
        "TEMPLATE: GIVEN TYPE T IS Comparable:",
        None,
        "I.K",
    ),
    2112: ErrorMessage(
        2112,
        "major",
        "template:except-on-non-group",
        "`EXCEPT (...)` follows only GROUP or PRIMITIVE",
        # `Comparable[T]`, not bare: naming a parametric interface without its
        # type argument is itself an error (E6092) as of 2026-09-15, so the bare
        # spelling would send the reader to a DIFFERENT diagnostic than the one
        # this example is illustrating.
        "TEMPLATE: GIVEN TYPE T IS Comparable[T] (EXCEPT String):",
        "Replace the bound with a GROUP that lists its members",
        None,
        "I.K",
    ),
    2113: ErrorMessage(
        2113,
        "major",
        "template:except-bad-member",
        "EXCEPT name is not a GROUP member",
        "TEMPLATE: GIVEN TYPE T IS Collectable (EXCEPT Foo):  // Foo is not a Collectable member",
        "TEMPLATE: GIVEN TYPE T IS Collectable (EXCEPT Dictionary):",
        None,
        "I.K",
    ),
    2114: ErrorMessage(
        2114,
        "major",
        "template:type-arg-violates-qualifier",
        "type argument does not satisfy the template's qualifier",
        "Array[boolean]   // Array's qualifier excludes boolean",
        "Array[int32]     // int32 is in PRIMITIVE and not excepted",
        None,
        "I.K",
    ),
    # ── SHARED CLASS / SHARED MUTABLE REFERENCE (V1 Part H, 2026-05-28) ──────────
    2115: ErrorMessage(
        2115,
        "major",
        "shared-class:not-shareable",
        "A SHARED CLASS must `IMPLEMENTS Shareable`",
        "SHARED CLASS Channel[T] { ... }",
        "SHARED CLASS Channel[T] IMPLEMENTS Shareable { ... }",
        None,
        "I.K",
    ),
    2116: ErrorMessage(
        2116,
        "major",
        "shared-class:field-not-private",
        "SHARED CLASS data fields must be PRIVATE",
        "SHARED CLASS Channel[T] { PUBLIC int32 depth ... }",
        "SHARED CLASS Channel[T] { PRIVATE int32 depth ... }",
        None,
        "I.K",
    ),
    2117: ErrorMessage(
        2117,
        "major",
        "shared-ref:referent-not-shared-class",
        "SHARED MUTABLE REFERENCE requires a SHARED CLASS",
        "SHARED MUTABLE REFERENCE Widget w   // Widget is an ordinary class",
        "SHARED MUTABLE REFERENCE Channel[T] ch   // Channel is a SHARED CLASS",
        None,
        "I.I",
    ),
    6098: ErrorMessage(
        6098,
        "major",
        "class:super-no-matching-init",
        "SUPER arguments fit no parent INIT",
        "CLASS Sub EXTENDS Base { INIT() { SUPER(TRUE) } }   // Base has INIT() and INIT(int64)",
        "CLASS Sub EXTENDS Base { INIT() { SUPER(16) } }     // matches INIT(int64)",
        None,
        "I.K",
        options=(
            "Pass arguments that exactly one of the parent's own INITs accepts",
            "Add the INIT you meant to the parent class",
        ),
    ),
    2158: ErrorMessage(
        2158,
        "major",
        "template:foreign-type-atom-outside-kernel",
        "FOREIGN_TYPE qualifier atom is kernel-only",
        "TEMPLATE: GIVEN TYPE T IS FOREIGN_TYPE:   // in a user module",
        "opaque db   // store the typed handle in an opaque; wrap it inside UNSAFE",
        None,
        "I.K",
    ),
    # ── 2118–2119  number/complex operator scaffolding ───────────────────────────
    # SCAFFOLD (number/complex V1 finalize) — wording/code/taxonomy owned by the
    # error-code-uniformity effort. These give a located rejection where the
    # construct previously fell to the generic clang catch-all (E9028). The
    # constitution already mandates both rejections (I.D.i(g), I.F.ii.c).
    2118: ErrorMessage(
        2118,
        "major",
        "type:complex-no-ordering",
        "ordering operators are not defined on `complex` or `boolean`",
        "IF (3 + 4im) < (1 + 2im) THEN { }      // ℂ has no order\n"
        '    IF ready < done THEN { }               // TRUE is not "more" than FALSE',
        "IF a.magnitude() < b.magnitude() THEN { }\n"
        "    IF ready AND NOT done THEN { }         // say which combination you mean",
        None,
        "I.D",
    ),
    2119: ErrorMessage(
        2119,
        "major",
        "type:approx-non-numeric",
        "the `≈` / `≉` operators require numeric operands",
        'boolean b = "a" ≈ "b"   // ≈ is number-only',
        "boolean b = x ≈ 3.0     // numeric operands",
        None,
        "I.F",
    ),
    2120: ErrorMessage(
        2120,
        "major",
        "type:complex-literal-unparenthesized",
        "a two-part complex literal must be parenthesized",
        "complex z = scale * 3 + 4im   // ambiguous boundary",
        "complex z = scale * (3 + 4im) // parenthesized; or bare RHS: z = 3 + 4im",
        None,
        "I.C",
        fixable=True,
    ),
    2121: ErrorMessage(
        2121,
        "major",
        "type:decimal-not-clean",
        "a `decimal128` operand needs a `decimal128` or ≤64-bit-integer counterpart",
        "decimal128 r = price + rate     // float64/number/complex/int128 — convert explicitly",
        "decimal128 rate = 0.05          // keep both decimal128 (literals are exact)\n"
        "    // or unwrap a conversion first: IF (rate INTO decimal128) THEN { ... }",
        None,
        "I.D",
    ),
    # ── 4xxx additional ────────────────────────────────────────────────────────
    # #69 (2026-08-18): RETARGETED. Labelled BREAK IS now supported, so this
    # code's old meaning ("not supported") became false. It becomes the ENCLOSURE
    # error — the one thing that makes the construct structured rather than a
    # goto: the compiler proves the named label lexically encloses the jump.
    # Repurposed rather than retired to keep the code's history and its existing
    # battery case (Brian, 2026-08-18).
    4023: ErrorMessage(
        4023,
        "major",
        "control:label-not-enclosing",
        "that label does not enclose this jump",
        "LABEL a FOR x IN xs { }   BREAK a     // `a` has already closed",
        "LABEL a FOR x IN xs { BREAK a }       // the jump must sit inside `a`",
        None,
        "I.H",
        options=(
            "Use a boolean flag to exit",
            "Extract the inner loop to a METHOD that returns early",
        ),
    ),
    4024: ErrorMessage(
        4024,
        "major",
        "control:loop-dot-field",
        "dot-prefix iterator fields need LOOP $_",
        "int32 n = .index  // not in a LOOP $_ block",
        "LOOP $_ IN items { int32 n = .index }",
        None,
        "I.H",
    ),
    4025: ErrorMessage(
        4025,
        "major",
        "control:for-step-direction",
        "FOR STEP sign must match the direction",
        "FOR i = 10 TO 0 STEP 1 { }  // infinite: step wrong direction",
        "FOR i = 10 TO 0 STEP -1 { }",
        None,
        "I.H",
    ),
    4026: ErrorMessage(
        4026,
        "major",
        "control:super-non-subclass",
        "SUPER needs a class that EXTENDS",
        "CLASS Standalone { METHOD init() { SUPER() } }",
        "// Remove SUPER() or add EXTENDS Parent to the class declaration",
        None,
        "I.K",
    ),
    4027: ErrorMessage(
        4027,
        "major",
        "control:catch-non-error",
        "RECOVER type is not an Error subclass",
        "RECOVER (Widget e) { }  // Widget does not EXTENDS Error",
        "RECOVER (IOError e) { }  // catch a class that EXTENDS Error",
        None,
        "I.M",
    ),
    4028: ErrorMessage(
        4028,
        "major",
        "type:recursive-value-type",
        "value type contains itself, giving infinite size",
        "STRUCT Node { Node child }  // stores a Node by value",
        "CLASS Node { Node child }  // a class field is a handle",
        None,
        "I.D",
    ),
    4029: ErrorMessage(
        4029,
        "major",
        "control:super-field-access",
        "SUPER.field is not valid — reach a parent field with `.field`",
        "RETURN (SUPER.length)   // SUPER is not used for data fields",
        "RETURN (.length)        // Envzn forbids field shadowing, so there is "
        "one field of each name; SUPER is only for SUPER(args) and SUPER->method()",
        None,
        "I.K",
    ),
    # ── 4090–4099: V1 Part H — retired concurrency surface migration ──────────
    # Spec: ENVZN_CONSTITUTION.md §12 + §28.6 + Appendix "Retired by V1
    # concurrency rebuild". These fire on consumer modules; the ENVZN kernel
    # module is skipped while the kernel retirement happens at the file level
    # in H.3 / H.4.
    4090: ErrorMessage(
        4090,
        "major",
        "concurrency:thread-class-retired",
        "Thread is retired — use CONCURRENT",
        "Thread t := CREATE Thread(myBody)\nt->start()\nt->join()",
        "CONCURRENT {\n    // myBody code here — runs as a Task; the block\n    // joins before exiting.\n}",
        None,
        "I.L",
    ),
    4091: ErrorMessage(
        4091,
        "major",
        "concurrency:switchboard-retired",
        "ThreadSwitchboard is retired — use MessageBroker[T]",
        'ThreadSwitchboard->registerThread("worker", channel)',
        "MessageBroker[OrderEvent] orders := CREATE MessageBroker[OrderEvent]()\nCONCURRENT {\n    Subscription[OrderEvent] sub := orders->subscribe(64, BackpressurePolicy.BLOCK)\n    FOR ev IN sub { … }\n}",
        None,
        "I.L",
    ),
    4092: ErrorMessage(
        4092,
        "major",
        "concurrency:thread-inbox-retired",
        "ThreadInbox is retired — use Channel[T] or MessageBroker[T]",
        "ThreadInbox[String] box := CREATE ThreadInbox[String](32)",
        "Channel[String] box := CREATE Channel[String](32, BackpressurePolicy.BLOCK)",
        None,
        "I.L",
    ),
    4093: ErrorMessage(
        4093,
        "major",
        "concurrency:send-message-retired",
        "->send_message is retired — use Channel.send or MessageBroker.publish",
        "channel->send_message(payload, DeliveryMode.BROADCAST)",
        "// For point-to-point: channel->send(payload)\n// For broadcast:        broker->publish(payload)",
        None,
        "I.L",
    ),
    4094: ErrorMessage(
        4094,
        "major",
        "concurrency:currentthread-retired",
        "currentThread is retired — use currentTask",
        "currentThread->sleep(100)",
        "currentTask->sleep(100)",
        None,
        "I.L",
    ),
    4095: ErrorMessage(
        4095,
        "major",
        "concurrency:delivery-mode-retired",
        "DeliveryMode is retired — type-keyed dispatch replaces it",
        "channel->send_message(payload, DeliveryMode.POINT_TO_POINT)",
        "channel->send(payload)   // Channel is point-to-point by type",
        None,
        "I.L",
    ),
    # ── 4100–4109: V1 Part H — structured-concurrency scope contract ──────────
    # The CONCURRENT scope contract: child tasks bound to the block, sibling
    # cancellation on first failure, no leaked captures, no shared mutable
    # state reads. R1 (E4106) fires from H.1. R2–R5 (E4100–E4108) populate in
    # H.2 / H.4 as the symbol-table threading and emit lowering arrive.
    4100: ErrorMessage(
        4100,
        "major",
        "concurrency:scope-capture-non-owning",
        "CONCURRENT body cannot borrow an outer variable",
        "int32 counter = 0\nCONCURRENT { counter = counter + 1 }    // captures `counter`",
        "Channel[int32] inbox := CREATE Channel[int32](1, BackpressurePolicy.BLOCK)\nCONCURRENT {\n    inbox->send(1)\n}\nIF inbox->receive() THEN { int32 counter = $= }",
        None,
        "I.L",
    ),
    4101: ErrorMessage(
        4101,
        "major",
        "concurrency:scope-implicit-self",
        "CONCURRENT body cannot call an instance method",
        "CONCURRENT { ->doWork() }   // implicit SELF",
        "// Move state into the block, or send it through a Channel.",
        None,
        "I.L",
        options=(
            "Move the state into the block",
            "Send it through a `Channel`",
        ),
    ),
    4102: ErrorMessage(
        4102,
        "major",
        "concurrency:scope-volatile-read",
        "CONCURRENT body cannot read enclosing VOLATILE fields",
        "VOLATILE int32 flag\nCONCURRENT { IF flag > 0 THEN { … } }",
        "// Publish via MessageBroker[StatusEvent] or read through a scoped Channel.",
        None,
        "I.L",
    ),
    4103: ErrorMessage(
        4103,
        "major",
        "concurrency:task-not-user-constructible",
        "`Task` cannot be constructed directly",
        'Task t := CREATE Task("worker")   // forbidden',
        "CONCURRENT {\n    print(currentTask->name())\n}",
        None,
        "I.L",
    ),
    4104: ErrorMessage(
        4104,
        "major",
        "concurrency:future-not-user-constructible",
        "`Future[T]` cannot be constructed directly",
        "Future[int32] f := CREATE Future[int32]()   // forbidden",
        "Future[int32] f := pool->submit(job, fn)\nint32 result := f->await()",
        None,
        "I.L",
    ),
    4105: ErrorMessage(
        4105,
        "major",
        "concurrency:parallel-outside-concurrent",
        "PARALLEL is legal only inside CONCURRENT",
        "PARALLEL { fetchData() }   // no CONCURRENT scope around it",
        "CONCURRENT {\n    PARALLEL { fetchData() }\n}",
        None,
        "I.L",
    ),
    4114: ErrorMessage(
        4114,
        "major",
        "concurrency:current-task-held",
        "currentTask is called, never stored or passed",
        "PARALLEL {\n    Task t := currentTask      // keeps the handle\n}",
        "PARALLEL {\n    String name := currentTask->name()\n}",
        None,
        "I.L.ii",
    ),
    4113: ErrorMessage(
        4113,
        "major",
        "control:status-literal-misplaced",
        "a STATUS literal lands only in a STATUS slot",
        "int32 n = SUCCESS          // an int32 is not a STATUS",
        "STATUS s = SUCCESS\nIF s IS FAILURE THEN { }",
        None,
        "I.M.i",
    ),
    4112: ErrorMessage(
        4112,
        "major",
        "control:build-test-negated",
        "A build test names its mode; it never negates",
        "WHEN Build IS NOT DEBUG {\n    release()\n} ELSE {\n    debug()\n}",
        "WHEN Build IS RELEASE {\n    release()\n} ELSE {\n    debug()\n}",
        None,
        "I.H.vi",
    ),
    4111: ErrorMessage(
        4111,
        "major",
        "concurrency:synchronized-subject-not-a-lock",
        "SYNCHRONIZED needs a Lock or a Mutex[T]",
        "int32 n = 3\nSYNCHRONIZED(n) { n = n + 1 }   // an int32 holds no lock",
        "Mutex[int32] n := CREATE Mutex[int32](3)\nSYNCHRONIZED(n) { n.data = n.data + 1 }",
        None,
        "I.L",
    ),
    4110: ErrorMessage(
        4110,
        "major",
        "concurrency:mutex-data-outside-synchronized",
        "Mutex[T].data is reachable only inside a SYNCHRONIZED block",
        "Mutex[int32] counter := CREATE Mutex[int32](0)\nint32 v := counter.data    // no lock held",
        "SYNCHRONIZED counter {\n    int32 v := counter.data\n}",
        None,
        "I.L",
    ),
    4109: ErrorMessage(
        4109,
        "major",
        "concurrency:v2-detached",
        "DETACHED CONCURRENT is reserved for V2",
        "DETACHED CONCURRENT { runForever() }",
        "// Use CONCURRENT { ... } and let the scope guard manage lifetime",
        None,
        "I.L",
    ),
    # E4106 (DETACHED-scope review — retained as a deferred-to-V2 entry,
    # not currently reachable since DETACHED is parser-rejected via E4109)
    # and E4108 (hot-loop-no-yield) live in WARNING_MESSAGES below — they
    # fire at warning severity, not as fatal errors. The ERROR_MESSAGES
    # catalog reserves the numbers so that future-code allocators see
    # them as taken.
    # ── 5xxx additional ────────────────────────────────────────────────────────
    5021: ErrorMessage(
        5021,
        "major",
        "collections:sortedlist-comparable",
        "SortedList element type must implement Comparable",
        "SortedList OF MyClass list = EMPTY",
        "// Have MyClass IMPLEMENTS Comparable, or use SortedList OF String",
        None,
        "I.J",
        options=(
            "Make the element type `IMPLEMENTS Comparable`",
            "Use `SortedList OF String`",
        ),
    ),
    5022: ErrorMessage(
        5022,
        "major",
        "collections:for-in-string",
        "FOR IN does not support String",
        "FOR c IN myString { }",
        "FOR c IN myString->toCharArray() { }",
        None,
        "I.H",
    ),
    5023: ErrorMessage(
        5023,
        "major",
        "collections:dict-lookup-type",
        "Dictionary->lookup() needs two LHS variables",
        'Dictionary[String: int32] map = EMPTY\nint32 val = map->lookup("key")',
        'STATUS s\nint32 val, s := map->lookup("key")',
        None,
        "I.J",
    ),
    5024: ErrorMessage(
        5024,
        "major",
        "reference:read-before-rebind",
        "REFERENCE local read before being `=@`-rebound",
        "REFERENCE int32 x\nint32 y = x          // x has no source yet — invalid read",
        "REFERENCE int32 x\nint32 source = 42\nx =@ source\nint32 y = x       // OK",
        None,
        "I.K",
    ),
    5025: ErrorMessage(
        5025,
        "major",
        "collection:object-slot-requires-move-assign",
        "object-array move must use `:=`, not `=`",
        "objs[i] = src    // = would silently clone the owning handle",
        "objs[i] := src   // := relocates (moves) — the one outward difference between object[] and int32[]",
        None,
        "I.J",
    ),
    5026: ErrorMessage(
        5026,
        "major",
        "collections:array-equals-equatable",
        "Array element type must implement Equatable to compare with equals()",
        "{MyClass} a = EMPTY  a->equals(b)  // MyClass does not IMPLEMENTS Equatable",
        "{String} a = EMPTY  a->equals(b)   // String is Equatable",
        None,
        "I.J",
    ),
    # RETIRED 2026-10-09 — HOTLOOP is a SUGGESTION (Brian; I.H.iii(f)). A HOTLOOP the
    # compiler cannot prove compiles, keeps every check, and is optimized exactly as an
    # unannotated loop; why it was not proven belongs to the future `evc --explain`,
    # not to an error. The choice between a loud failure, a silent one and a warning
    # was made for silent. Commented out, not deleted, until that is final; its
    # battery case is parked in compiler-battery/_retired/.
    # 5027: ErrorMessage(
    #     5027, "major", "hotloop:access-not-hoistable",
    #     "HOTLOOP cannot prove this array access hoistable",
    #     'HOTLOOP FOR i = 0 UNTIL n { buf->clear()  sum = sum + buf[i] }   // buf is mutated in the body',
    #     'HOTLOOP FOR i = 0 UNTIL n { sum = sum + buf[i] }                 // buf read-only, index affine in i',
    #     None, "I.H",
    # ),
    # ── 6xxx additional ────────────────────────────────────────────────────────
    6027: ErrorMessage(
        6027,
        "major",
        "oop:anonymous-class",
        "Anonymous class declaration is not permitted",
        "Shape s := CREATE(ABSTRACT CLASS { METHOD draw() { } })",
        "CLASS CustomShape EXTENDS Shape { METHOD draw() { } }\nCustomShape s := CREATE CustomShape()",
        None,
        "I.K",
    ),
    6028: ErrorMessage(
        6028,
        "major",
        "oop:inner-type",
        "type declarations may not nest in CLASS",
        "CLASS Outer { CLASS Inner { } }",
        "// Move Inner to its own file: Inner.ev",
        None,
        "I.N",
    ),
    6029: ErrorMessage(
        6029,
        "major",
        "oop:abstract-instantiate",
        "cannot instantiate an ABSTRACT CLASS",
        "Shape s := CREATE Shape()",
        "// Instantiate a concrete subclass: Circle s := CREATE Circle()",
        None,
        "I.K",
        situations={
            "error_root": "cannot instantiate Error itself; use one of its subclasses",
        },
    ),
    6030: ErrorMessage(
        6030,
        "major",
        "oop:struct-visibility",
        "STRUCT fields may not have visibility modifiers",
        "STRUCT Point { PRIVATE int32 x }",
        "STRUCT Point { int32 x }",
        # NOT `fixable`: deleting the modifier discards the author's stated
        # intent to hide the field, and the result compiles clean — so a wrong
        # guess is silent. The other reading is "this should be a CLASS".
        None,
        "I.K",
    ),
    6031: ErrorMessage(
        6031,
        "major",
        "oop:struct-init",
        "STRUCT may not declare an INIT method",
        "STRUCT Point { int32 x\n  int32 y\n  METHOD init(int32 x, int32 y) { } }",
        "STRUCT Point { int32 x\n  int32 y }  // INIT auto-generated",
        None,
        "I.K",
    ),
    6032: ErrorMessage(
        6032,
        "major",
        "oop:class-volatile-non-volatile",
        "VOLATILE mutation requires a VOLATILE field",
        "int32 count = 0  // not VOLATILE\n// in subclass: count = count + 1 (mutation)",
        "VOLATILE int32 count = 0  // declare VOLATILE to allow mutation by subclasses",
        None,
        "I.K",
    ),
    6033: ErrorMessage(
        6033,
        "major",
        "oop:super-twice",
        "SUPER() may be called only once",
        "CLASS Child EXTENDS Parent { METHOD init() { SUPER()\n  x = 5\n  SUPER() } }",
        "CLASS Child EXTENDS Parent { METHOD init() { SUPER()\n  x = 5 } }",
        None,
        "I.K",
    ),
    6034: ErrorMessage(
        6034,
        "major",
        "oop:module-private-access",
        "Type is not exported from its module",
        "// ExternalModule uses InternalHelper which is not EXPORT",
        "// Add EXPORT to the type declaration in its module: EXPORT CLASS InternalHelper",
        None,
        "I.N",
    ),
    6035: ErrorMessage(
        6035,
        "major",
        "oop:interface-extends-non-interface",
        "INTERFACE may only EXTENDS another INTERFACE",
        "INTERFACE Swimmer EXTENDS Animal { }  // Animal is a CLASS",
        "INTERFACE Swimmer EXTENDS Moveable { }  // Moveable is an INTERFACE",
        None,
        "I.K",
    ),
    6036: ErrorMessage(
        6036,
        "major",
        "oop:group-non-member-match",
        "WHEN names a non-member of the GROUP",
        "GROUP Animal { Dog, Cat }\nMATCH pet { WHEN Fish f: { } }",
        "MATCH pet { WHEN Dog d: { } WHEN Cat c: { } }",
        None,
        "I.K",
    ),
    # ── Entry-class INIT body restricted to field-assignment statements
    # only (§21). The body initialises fields for start() to consume;
    # method calls, control flow, and local variable declarations are
    # all rejected so process startup is trivial and predictable.
    # 6037 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: the entry class declares no INIT at all now (E9069), so a rule on what its INIT body may hold has nothing to check.
    # 6037: ErrorMessage(
    #     6037, "major", "module:entry-init-non-field-assign",
    #     'entry-class INIT body holds only field assignments',
    #     '// CLASS Main IMPLEMENTS TaskStarter {\n//     INIT(String[] argv) {\n//         logSetup()                      // method call — rejected\n//         .argv = argv\n//     }\n// }',
    #     '// CLASS Main IMPLEMENTS TaskStarter {\n//     INIT(String[] argv) {\n//         .argv = argv\n//         .firstArg = argv[1]\n//         .count = argv.length\n//     }\n// }',
    #     None, "I.N",
    # ),
    6038: ErrorMessage(
        6038,
        "major",
        "syntax:rebind-on-owned-lhs",
        "=@ requires a REFERENCE or MUTABLE REFERENCE LHS",
        "int32 x =@ scores[0]",
        "REFERENCE int32 x =@ scores[0]    // observe\n// or\nint32 x := scores[0]              // move (poisons source)",
        None,
        "I.G",
    ),
    # 6039 — nested ENUM/STRUCT inside a CLASS body must be PRIVATE.
    # Without PRIVATE the type belongs in the module-level enums.ev /
    # structs.ev pools; the nesting form expresses "class-scoped
    # implementation detail." Only PRIVATE is accepted as the visibility
    # marker — SHARED, PROTECTED, INTERNAL on nested types are rejected
    # by the same code.
    6039: ErrorMessage(
        6039,
        "major",
        "oop:nested-type-not-private",
        "nested ENUM/STRUCT in CLASS must be PRIVATE",
        "CLASS UTFCodec { ENUM State { BEGIN, ERROR } }",
        "CLASS UTFCodec { PRIVATE ENUM State { BEGIN, ERROR } }",
        None,
        "I.K",
    ),
    6040: ErrorMessage(
        6040,
        "major",
        "type:move-from-reference",
        ":= cannot move ownership out of a REFERENCE",
        "REFERENCE Widget r =@ source\nWidget owned := r\nWidget e := arr[i]    // arr[i] is a reference too",
        "Widget owned := DUPLICATE r        // explicit copy\nWidget e := DUPLICATE arr[i]    // or =@ to borrow, remove(i) to take, swap(i, j) to move within",
        None,
        "I.G",
        None,
        situations={
            "element_read": "arr[i] is a reference; := cannot move it out",
            "return_element": "RETURN cannot move an element out of its array",
            "return_reference": "RETURN cannot move ownership out of a REFERENCE",
        },
    ),
    # Bug #293 — completes the E6041-E6045 IS-VALID-applicability family. A
    # `String` / `ByteBuffer` is never EMPTY (I.D.vii.b), so the check can never
    # be false.
    6068: ErrorMessage(
        6068,
        "major",
        "type:is-valid-on-always-present",
        "IS VALID does not apply to a String",
        "String s\nIF s IS VALID THEN { ... }    // always true",
        "IF s->isEmpty() THEN { ... }    // test the CONTENT, not presence",
        None,
        "I.D",
    ),
    6041: ErrorMessage(
        6041,
        "major",
        "type:is-valid-on-reference",
        "IS VALID does not apply to a REFERENCE",
        "REFERENCE Holder h =@ source\nIF h IS VALID THEN { ... }",
        "// drop the check — h is always valid here\n.use(h)",
        None,
        "I.D",
    ),
    6042: ErrorMessage(
        6042,
        "major",
        "type:is-valid-on-primitive",
        "IS VALID does not apply to a primitive value",
        "int32 n = 42\nIF n IS VALID THEN { ... }",
        "// drop the check — primitives are always defined",
        None,
        "I.D",
    ),
    6043: ErrorMessage(
        6043,
        "major",
        "type:is-valid-on-status",
        "IS VALID does not apply to STATUS",
        "STATUS s = service->call()\nIF s IS VALID THEN { ... }",
        "STATUS s = service->call()\nIF s IS SUCCESS THEN { ... }",
        None,
        "I.D",
    ),
    6044: ErrorMessage(
        6044,
        "major",
        "type:is-valid-on-enum",
        "IS VALID does not apply to enums",
        "Color c = .colors[0]\nIF c IS VALID THEN { ... }",
        "MATCH c {\n    WHEN Color.RED:   ...\n    WHEN Color.BLUE:  ...\n    WHEN Color.GREEN: ...\n}",
        None,
        "I.D",
    ),
    6114: ErrorMessage(
        6114,
        "major",
        "oop:immutable-modify-method",
        "an IMMUTABLE class declares no MODIFY method",
        "IMMUTABLE CLASS Point {\n    int32 x\n    INIT(int32 v) { .x = v }\n    MODIFY METHOD move(int32 d) { .x = .x + d }\n}",
        "IMMUTABLE CLASS Point {\n    int32 x\n    INIT(int32 v) { .x = v }\n    METHOD moved(int32 d) RETURNS Point { RETURN (CREATE Point(.x + d)) }\n}",
        None,
        "I.K",
    ),
    6115: ErrorMessage(
        6115,
        "major",
        "oop:immutable-field-unset",
        "every INIT of an IMMUTABLE class sets every field, never to EMPTY",
        "IMMUTABLE CLASS Point {\n    int32 x\n    int32 y\n    INIT(int32 v) { .x = v }   // .y is never set\n}",
        "IMMUTABLE CLASS Point {\n    int32 x\n    int32 y\n    INIT(int32 v) {\n        .x = v\n        .y = 0\n    }\n}",
        None,
        "I.K",
    ),
    6116: ErrorMessage(
        6116,
        "major",
        "oop:immutable-field-mutable",
        "a field of an IMMUTABLE class is itself immutable",
        "IMMUTABLE CLASS Log {\n    DynamicString text   // DynamicString can change\n    ...\n}",
        "IMMUTABLE CLASS Log {\n    String text\n    ...\n}",
        None,
        "I.K",
    ),
    6117: ErrorMessage(
        6117,
        "major",
        "oop:immutable-field-borrows",
        "a field of an IMMUTABLE class is not a REFERENCE",
        "IMMUTABLE CLASS View {\n    REFERENCE Buffer source   // its owner may change it\n    ...\n}",
        "IMMUTABLE CLASS View {\n    ByteBuffer source\n    ...\n}",
        None,
        "I.K",
    ),
    6118: ErrorMessage(
        6118,
        "major",
        "oop:immutable-subclass",
        "a class that EXTENDS an IMMUTABLE class is IMMUTABLE",
        "IMMUTABLE CLASS Shape { ... }\nCLASS Circle EXTENDS Shape { ... }",
        "IMMUTABLE CLASS Shape { ... }\nIMMUTABLE CLASS Circle EXTENDS Shape { ... }",
        None,
        "I.K",
    ),
    6112: ErrorMessage(
        6112,
        "major",
        "type:is-valid-on-array",
        "IS VALID does not apply to a native array",
        "binary[] b := EMPTY\nIF b IS VALID THEN { ... }    // an array is never absent",
        "binary[] b := EMPTY\nIF b.length > 0 THEN { ... }  // EMPTY is a zero-length array",
        None,
        "I.J",
    ),
    6113: ErrorMessage(
        6113,
        "major",
        "type:is-status-on-non-status",
        "IS SUCCESS / IS FAILURE tests a STATUS or a pipe call",
        "int32 n = 3\nboolean b = n IS FAILURE    // an int32 is no STATUS",
        "STATUS s = check(n)\nboolean b = s IS FAILURE",
        None,
        "I.D",
    ),
    6045: ErrorMessage(
        6045,
        "major",
        "type:is-valid-on-struct",
        "IS VALID does not apply to STRUCTs",
        "Point p = Point(0, 0)\nIF p IS VALID THEN { ... }",
        "// drop the check — STRUCT values are always defined",
        None,
        "I.D",
    ),
    6053: ErrorMessage(
        6053,
        "major",
        "pipe-result:scope",
        "$= / $! valid only inside IF-pipe",
        "IF foo() THEN { ... } ELSE { ... }\nMyClass local := $=    // outside the block — rejected",
        "IF foo() THEN {\n    MyClass local := $=\n}",
        None,
        "I.M",
        None,
        # I.M.i(c) states TWO things and the pass only enforced one until
        # 2026-09-02: the token must be inside a qualifying block (the bare
        # `message`), AND it must be inside the arm that populated it — "using a
        # success or failure token outside its qualifying branch is E6053", with
        # the constitution's own example marking `printline($=)` in the failure
        # branch as this code. A pipe-XOR call populates exactly ONE side, so the
        # other side's token reads a slot that was never written: it compiled
        # clean and yielded a default — `0` from a `find` (a VALID index meaning
        # "matched at position 0") and an empty String from a class slot. A false
        # answer that looks real, which is worse than a clang reject.
        situations={
            "success_token_in_failure_arm": "success token read where the call failed",
            "failure_token_in_success_arm": "failure token read where the call succeeded",
        },
    ),
    # I.M.i(c.iii) (2026-10-27, translate REQUEST_pipe_returned_typeless.md): `$=`
    # names a slot whose type lives in ANOTHER method's signature, so the branch
    # must bind it first and act on the typed local. Brian's rulings: an existing
    # local is a binding (Q1); a REFERENCE never binds an OWNED slot (Q2), which is
    # what keeps a borrow of the branch's implicit owner from outliving the branch.
    # The per-site `detail` writes the binding with the callee's slot type.
    # The UNION arm rule and the no-arm-switching rule (opaque-union-storage-design
    # §6 items 4-5). Kernel-only: a UNION outside ENVZN is fatal E6062 first.
    8023: ErrorMessage(
        8023,
        "major",
        "string:format-too-many-arguments",
        "a format call takes at most nine arguments",
        '("$1 $2 $3 $4 $5 $6 $7 $8 $9")->format(a, b, c, d, e, f, g, h, i, j)   // j can never print',
        '("$1 $2 $3 $4 $5 $6 $7 $8 $9")->format(a, b, c, d, e, f, g, h, i)',
        None,
        "I.F",
    ),
    8024: ErrorMessage(
        8024,
        "major",
        "string:format-argument-confined",
        "a FormatArgument may not outlive its format call",
        "FormatArgument kept := ...   // it may borrow a value that is gone after the call",
        "METHOD log(REFERENCE String tmpl, FormatArgument... args) { ... }   // take it only as a format parameter",
        None,
        "I.F",
    ),
    6110: ErrorMessage(
        6110,
        "major",
        "oop:union-arm-kind",
        "this UNION arm cannot be held by a union",
        "UNION Store {\n    int64 i\n    String[] names   // an array owns a heap buffer\n}",
        "UNION Store {\n    int64 i\n    Cloneable obj    // hold the array behind a class handle\n}",
        None,
        "I.D",
    ),
    6111: ErrorMessage(
        6111,
        "major",
        "oop:union-owning-arm-overwrite",
        "an owning UNION arm may already be live here",
        "MODIFY METHOD put(Cloneable o) {\n    .store.obj := o   // .store may hold a live arm\n}",
        "METHOD wrap(Cloneable o) RETURNS Box {\n    Box p := CREATE Box()\n    p.store.obj := o   // a value this body just built\n    RETURN (p)\n}",
        None,
        "I.D",
    ),
    6109: ErrorMessage(
        6109,
        "major",
        "pipe-result:unbound",
        "`$=` is typeless: bind it before using it",
        "IF hay->find(ndl) THEN { process($=) }",
        "IF hay->find(ndl) THEN {\n    int64 at = $=\n    process(at)\n}",
        None,
        "I.M",
        None,
        situations={
            "argument": "used as an argument: bind it to a local first",
            "member": "member access on it: bind it to a local first",
            "operand": "used as an operand: bind it to a local first",
            "return": "returned directly: bind it to a local first",
            "owned_borrow": "a REFERENCE cannot bind an owned `$=`: move it first",
            "other": "only a binding may consume it: `T v := $=`",
        },
    ),
    # 6065 (was a duplicate 6054 — collided with the reference-chain
    # diagnostic below, which kept the code; this OOP method-existence
    # diagnostic moved to 6065 so it renders its own message). Bug #200.
    6065: ErrorMessage(
        6065,
        "major",
        "oop:method-not-on-type",
        "method not on the receiver's static type",
        # NOTE: `situations` is the LAST positional arg on this entry — see the
        # tail below. The receiverless arm was added 2026-09-03 when check (a)
        # of the universal call-site checker started reporting: a bare
        # `foo(x)` parses as an implicit-SELF call, so the enclosing class is
        # the receiver and the base message reads as if a receiver were written.
        "Iterator OF T it := coll->iterator()\n"
        "IF it->next() THEN { }   // next() is on ReferenceIterator, not Iterator",
        "ReferenceIterator OF T it := coll->iterator()\n"
        "IF it->next() THEN { }   // next() resolves on ReferenceIterator",
        None,
        "I.K",
        None,
        situations={
            "no_receiver": "no method of this name on the enclosing class",
        },
    ),
    6066: ErrorMessage(
        6066,
        "major",
        "oop:auto-clone-not-cloneable",
        "AUTO clone() requires IMPLEMENTS Cloneable",
        "CLASS Foo { AUTO METHOD clone() { } }",
        "CLASS Foo IMPLEMENTS Cloneable { AUTO METHOD clone() { } }",
        None,
        "I.K",
    ),
    # ── 6100–6107  serialization: explicit AUTO codecs (I.P) ─────────────────
    # Fired by analyze/auto_codec.py at the `AUTO serialize` / `AUTO reconstruct`
    # DECLARATION (serde-explicit-codecs Phase 11.4, 2026-10-22), one per field that
    # cannot travel, naming it; E6106 at the DERIVED field's declaration. Until 11.3
    # they fired at a use site (`Codec.parse[T]`), from analyze/serde_diagnostics.py.
    # ── 6089  a primitive named as a supertype ────────────────────────────────
    # `CLASS MyClass EXTENDS int32` reached CLANG before 2026-09-03. Nothing
    # rejected it: the NAME resolves (a primitive is a legal bare type name), so
    # the cross-module name check passed, and no later pass asked whether the
    # base was a CLASS. When it did produce a diagnostic it produced the WRONG
    # one — E2039 "Cloneable subclass must declare its own clone()", because the
    # inheritance machinery took `int32` for a Cloneable base.
    6089: ErrorMessage(
        6089,
        "major",
        "oop:supertype-not-a-class",
        "a primitive cannot be a base type",
        "CLASS MyClass EXTENDS int32 { }        // int32 is a primitive",
        "CLASS MyClass EXTENDS Shape { }        // EXTENDS names a CLASS",
        None,
        "I.K",
        None,
        situations={
            "extends": "EXTENDS names a primitive, not a class",
            "implements": "IMPLEMENTS names a primitive, not an interface",
        },
    ),
    6100: ErrorMessage(
        6100,
        "major",
        "serde:class-without-restore",
        "reconstructed CLASS declares no RESTORE",
        "AUTO MODIFY METHOD reconstruct(…) RETURNS STATUS { }   // Person has no RESTORE",
        "CLASS Person { MODIFY METHOD RESTORE() RETURNS STATUS { RETURN (SUCCESS) } }",
        None,
        "I.P",
    ),
    6101: ErrorMessage(
        6101,
        "major",
        "serde:field-not-serializable",
        "field type cannot be serialized",
        "CLASS Person { Socket conn }                  // Socket has no codec",
        "Mark the field DERIVED, or give it a serializable type",
        None,
        "I.P",
    ),
    6102: ErrorMessage(
        6102,
        "major",
        "serde:interface-typed-field",
        "interface-typed field is not serializable in V1",
        "CLASS Order { Drawable badge }                // open polymorphism",
        "Hold the concrete type instead of the interface",
        None,
        "I.P",
    ),
    6103: ErrorMessage(
        6103,
        "major",
        "serde:dictionary-key-not-text",
        "Dictionary key has no reversible text form",
        "Dictionary[float64, int32] scores             // a float key",
        "Dictionary[String, int32] scores",
        None,
        "I.P",
    ),
    6104: ErrorMessage(
        6104,
        "major",
        "serde:reference-field",
        "REFERENCE field is not serializable in V1",
        "CLASS Node { REFERENCE Node parent }          // back-pointer",
        "Mark the field DERIVED and rebuild it in RESTORE",
        None,
        "I.P",
    ),
    # RETIRED 2026-10-22 — dissolved by the explicit-codecs design (D7, §4.6): a type's
    # codec is emitted in its own module as public methods, so a dependency's type
    # parses like any other. No fire site remains (the use-site pass in
    # serde_diagnostics.py is commented out); its battery case is removed.
    # 6105: ErrorMessage(
    #     6105, "major", "serde:target-not-first-party",
    #     'parse target must be declared in this module',
    #     'IF Json::Codec.parse[other::Person](text) THEN { }',
    #     'Declare the target type in this module',
    #     None, "I.P",
    # ),
    6106: ErrorMessage(
        6106,
        "major",
        "serde:derived-misuse",
        "DERIVED needs a RESTORE to compute it",
        "STRUCT Point { DERIVED int32 magnitude }      // a STRUCT has no RESTORE",
        "Use a CLASS with a RESTORE, or drop DERIVED",
        None,
        "I.P",
    ),
    6107: ErrorMessage(
        6107,
        "major",
        "serde:collection-not-synthesized",
        "only Array has a synthesized codec in V1",
        "CLASS Team { Set[String] tags }               // Set has no codec yet",
        "Use Array[T], or mark the field DERIVED",
        None,
        "I.P",
    ),
    6067: ErrorMessage(
        6067,
        "major",
        "reference:loosen-mutable",
        "cannot bind MUTABLE REFERENCE from an immutable receiver",
        "MUTABLE REFERENCE int32 r =@ constHolder->slot()",
        "REFERENCE int32 r =@ constHolder->slot()",
        None,
        "I.I",
        None,
        situations={
            "argument": "cannot pass a read-only REFERENCE as MUTABLE REFERENCE",
        },
    ),
    6056: ErrorMessage(
        6056,
        "major",
        "oop:auto-clone-no-zero-arg-init",
        "AUTO METHOD clone() requires a zero-arg INIT()",
        "CLASS Foo IMPLEMENTS Cloneable { INIT(int32 n) { } AUTO METHOD clone() { } }",
        "CLASS Foo IMPLEMENTS Cloneable { INIT() { } INIT(int32 n) { } AUTO METHOD clone() { } }",
        None,
        "I.K",
    ),
    6057: ErrorMessage(
        6057,
        "major",
        "oop:auto-clone-cascade-failure",
        "AUTO clone() needs every owning field Cloneable",
        "CLASS Bar { }\nCLASS Foo IMPLEMENTS Cloneable { Bar b\n  AUTO METHOD clone() { } }",
        "CLASS Bar IMPLEMENTS Cloneable { AUTO METHOD clone() { } }\nCLASS Foo IMPLEMENTS Cloneable { Bar b\n  AUTO METHOD clone() { } }",
        None,
        "I.K",
    ),
    6058: ErrorMessage(
        6058,
        "major",
        "oop:clone-receiver-not-cloneable",
        "->clone() receiver's static type does not implement Cloneable",
        "CLASS Foo { }\nFoo a := other->clone()  // Foo does not IMPLEMENTS Cloneable",
        "CLASS Foo IMPLEMENTS Cloneable { AUTO METHOD clone() { } }\nFoo a := other->clone()",
        None,
        "I.K",
        None,
        situations={
            # gh #350: `DUPLICATE x` deep-copies through ->clone() too.
            "duplicate": "DUPLICATE copies a class that does not implement Cloneable",
        },
    ),
    # 6069 — RETIRED 2026-10-01 (param-modes Phase 2). It fired on
    # `.field := <borrowed plain class param>`, which deep-copied into the field
    # and so needed Cloneable. A plain parameter now OWNS, so that store is a
    # move; a REFERENCE parameter stored with `:=` is E6040. The shape cannot be
    # written any more. Its check (`_validate_field_store_clones`) was commented
    # out in 2a, ran zero times through two green full suites, and is deleted.
    # Code is available for reuse.
    #     6069: ErrorMessage(
    #         6069, "major", "oop:field-store-clone-not-cloneable",
    #         "`.field := <borrowed class param>` deep-copies, but the class is not Cloneable",
    #         'CLASS Vec { }   // not IMPLEMENTS Cloneable\nCLASS Holder {\n    PRIVATE Vec v\n    INIT(Vec source) { .v := source }   // stores a borrowed param -> implicit clone()\n}',
    #         '// Make Vec IMPLEMENTS Cloneable (+ AUTO METHOD clone()), or take `Vec source` plain (it owns) to transfer ownership',
    #         None, "I.K",
    #     ),
    6070: ErrorMessage(
        6070,
        "major",
        "oop:instantiate-non-instantiable",
        "cannot CREATE a SINGLETON or NAMESPACE — it has no constructible instance",
        "System s := CREATE System()   // SINGLETON has no instance to construct",
        "System->exit(0)   // call a SINGLETON method with ->  (a NAMESPACE: Math.sqrt(x) with .)",
        None,
        "I.K",
    ),
    6071: ErrorMessage(
        6071,
        "major",
        "reference:modify-through-readonly",
        "a MODIFY method cannot be called through a read-only REFERENCE",
        "REFERENCE Counter rc =@ c\nrc->bump()   // bump() is MODIFY; rc is read-only",
        "MUTABLE REFERENCE Counter mc =@ c\nmc->bump()   // or call on an owned/mutable receiver",
        None,
        "I.I",
        None,
        situations={
            "element_write": "an element cannot be written through a read-only array",
            "array_mutation": "a read-only array cannot be mutated",
            "field_write": "a field cannot be written through a read-only REFERENCE",
            "value_write": "a value cannot be written through a read-only REFERENCE",
        },
    ),
    # 6072 — RETIRED 2026-08-28. It hardcoded "String declares only INIT() and
    # INIT(char32[]), so a text-handle argument matches NEITHER" as a match
    # on the class NAME, never consulting String's INITs. Phase 1 of the
    # text/binary reconciliation gave String INIT(REFERENCE char32[]) and
    # INIT(REFERENCE String), which made the message a false statement and the
    # rejection wrong — and its own remedy, `String b := a`, was a MOVE offered
    # to someone who had asked for a copy. Argument-type matching against the
    # declared parameter list, for every call and every constructor, is the
    # universal call-site checker's job; a per-class special case is what rots.
    # Code is available for reuse.
    6073: ErrorMessage(
        6073,
        "major",
        "oop:abstract-no-abstract-method",
        "an ABSTRACT CLASS must declare at least one ABSTRACT METHOD",
        "ABSTRACT CLASS Base { INIT() { } }   // no unfilled slot",
        "ABSTRACT CLASS Base { ABSTRACT METHOD run() RETURNS int32 }   // or use a regular CLASS",
        None,
        "I.K",
    ),
    6074: ErrorMessage(
        6074,
        "major",
        "oop:abstract-method-in-concrete-class",
        "an ABSTRACT METHOD may appear only inside an ABSTRACT CLASS",
        "CLASS Dog { ABSTRACT METHOD speak() RETURNS String }   // Dog is not ABSTRACT",
        "ABSTRACT CLASS Animal { ABSTRACT METHOD speak() RETURNS String }",
        None,
        "I.K",
    ),
    6075: ErrorMessage(
        6075,
        "major",
        "oop:abstract-generic",
        "an ABSTRACT CLASS may not be a generic template",
        "ABSTRACT CLASS Box[T] { ABSTRACT METHOD get() RETURNS T }",
        "// abstract classes are non-generic in V1 — give it a concrete surface",
        None,
        "I.K",
    ),
    6076: ErrorMessage(
        6076,
        "major",
        "oop:field-not-on-type",
        "no such data field on the receiver's static type",
        'DynamicString ds := CREATE DynamicString("ab")\n'
        "int32 n = ds.length            // `length` is a method, not a data field",
        "int32 n = ds->length()          // no phantom fields (I.C.c.i) — call the method",
        None,
        "I.C",
    ),
    6077: ErrorMessage(
        6077,
        "major",
        "oop:abstract-private",
        "ABSTRACT cannot be combined with PRIVATE",
        "PRIVATE ABSTRACT METHOD area() RETURNS int32   // hidden from the subclasses that must implement it",
        "ABSTRACT METHOD area() RETURNS int32            // an abstract member is a subclass contract, so it stays visible",
        None,
        "I.K",
    ),
    6059: ErrorMessage(
        6059,
        "major",
        "oop:cxx-reserved-outside-kernel",
        "`_cxx*` types are kernel-internal",
        "_cxxmutex m  // inside a consumer module",
        "Mutex m",
        None,
        "II.L",
    ),
    6060: ErrorMessage(
        6060,
        "major",
        "oop:cxx-reserved-inheritance",
        "cannot EXTENDS / IMPLEMENTS a `_cxx*` type",
        "CLASS MyMutex EXTENDS _cxxmutex { }  // inside a consumer module",
        "CLASS MyLock { Mutex inner }",
        None,
        "II.L",
    ),
    # Phase 8.8 (2026-05-26): code 6062 retired alongside the
    # `_cxxexception` alias. Re-allocated 2026-06-22 for the UNION
    # kernel-only gate (number/complex storage substrate, Stage 0).
    6062: ErrorMessage(
        6062,
        "major",
        "oop:union-outside-kernel",
        "`UNION` is a kernel-internal storage construct",
        "UNION Pair { int64 i\n float64 f }  // inside a consumer module",
        "// declare UNION only in the ENVZN kernel; consumers use the value-class that wraps it",
        None,
        "II.L",
    ),
    # 6061 re-allocated 2026-05-28 for the pipe success-slot re-read check.
    6061: ErrorMessage(
        6061,
        "major",
        "pipe-result:reread",
        "pipe success value consumed on first read",
        "IF foo() THEN {\n    Token got := $=\n    Token alias := $RETURNED   // second read of the success slot — rejected\n}",
        "IF foo() THEN {\n    Token got := $=\n    // use `got` everywhere below; no second `$=` / `$RETURNED`\n}",
        None,
        "I.M",
    ),
    6078: ErrorMessage(
        # A pipe-XOR return yields EXACTLY ONE side: the success slots OR the
        # STATUS. Multi-assign binds every slot unconditionally, so on the FAILURE
        # path it binds slots the callee never populated — for a REFERENCE slot
        # that is a NULL, and the deref crashes before the STATUS is even read.
        # Measured: dateTimeHashableSmoke and decimal128Smoke both SIGSEGV'd on a
        # DELIBERATE miss (`absent key misses`) consumed this way. The IF form is
        # null-safe by construction: the success branch only runs when the slots
        # exist. This is the rule the crash taught us.
        6078,
        "critical",
        "pipe-result:multi-assign",
        "pipe-XOR result needs IF, not multi-assign",
        "int32 v, STATUS s := d->lookup(key)   // binds v even when the lookup MISSES",
        "IF d->lookup(key) THEN {\n    int32 v := $RETURNED\n}\nELSE { /* handle the miss */ }",
        None,
        "I.M",
    ),
    6064: ErrorMessage(
        6064,
        "major",
        "pipe-result:value-use",
        "pipe-shaped result is not a value",
        'int32 written := Stdio->printline("hi")   // pipe result used as a value',
        'IF Stdio->printline("hi") THEN {\n    int32 written := $=\n}',
        None,
        "I.M",
    ),
    6063: ErrorMessage(
        6063,
        "major",
        "oop:foreign-type-deprecated",
        "the FOREIGN_TYPE keyword is deprecated",
        "CLASS Wrap { FOREIGN_TYPE (some_cpp_t) handle }",
        "// kernel: CLASS Wrap { _cxxsomething handle }\n// module:  model as a proper Envzn class instead",
        None,
        "II.L",
    ),
    6050: ErrorMessage(
        6050,
        "major",
        "pipe-return:status-must-be-final",
        "STATUS must be the final RETURNS slot",
        "METHOD foo() RETURNS (STATUS s | MyClass c)",
        "METHOD foo() RETURNS (MyClass c | STATUS s)",
        None,
        "I.M",
    ),
    6051: ErrorMessage(
        6051,
        "major",
        "pipe-return:return-must-name-one-side",
        "pipe RETURN must populate exactly one side, fully",
        "METHOD foo() RETURNS (MyClass c, int32 n | STATUS s) {\n    RETURN (c, s)            // mixes success + STATUS — rejected\n}",
        "METHOD foo() RETURNS (MyClass c, int32 n | STATUS s) {\n    RETURN (c, n)            // full success tuple — or RETURN (s)\n}",
        None,
        "I.M",
    ),
    6052: ErrorMessage(
        6052,
        "major",
        "pipe-return:return-names-unknown-slot",
        "RETURN identifier must match a slot name",
        "METHOD foo() RETURNS (MyClass c | STATUS s) {\n    MyClass other := CREATE MyClass()\n    RETURN (other)           // not a declared slot\n}",
        "METHOD foo() RETURNS (MyClass c | STATUS s) {\n    c := CREATE MyClass()\n    RETURN (c)               // c is the declared slot\n}",
        None,
        "I.M",
    ),
    6049: ErrorMessage(
        6049,
        "major",
        "reference:elision-ambiguous",
        "lifetime elision is ambiguous with multiple references",
        "METHOD merge(REFERENCE List a, REFERENCE List b) RETURNS REFERENCE List",
        "// Split into two methods, each with a single reference input:\nMETHOD mergeFrom(REFERENCE List other) RETURNS REFERENCE List   // SELF is implicit input",
        None,
        "I.I",
    ),
    6048: ErrorMessage(
        6048,
        "major",
        "reference:mutation-through-other-path",
        "cannot mutate a borrowed source",
        "Widget[] items := CREATE Widget[]()\nREFERENCE Widget r =@ items[0]\nitems->append(other)    // structural mutation while r alive",
        "// Drop r first (narrow its scope), then mutate:\n{\n    REFERENCE Widget r =@ items[0]\n    .use(r)\n}\nitems->append(other)",
        None,
        "I.I",
        None,
        situations={
            "assignment": "reassigning a source while a reference is alive",
            "mutator_call": "mutating a source via a method while referenced",
        },
    ),
    6047: ErrorMessage(
        6047,
        "major",
        "reference:shared-xor-mutable",
        "REFERENCE and MUTABLE REFERENCE cannot coexist on one source",
        "REFERENCE Widget r =@ .target\nMUTABLE REFERENCE Widget rw =@ .target   // overlaps r",
        "// Drop r before establishing the mutable reference:\nMUTABLE REFERENCE Widget rw =@ .target\n.modifyVia(rw)",
        None,
        "I.I",
        None,
        situations={
            "mutable_while_mutable": "MUTABLE REFERENCE while another MUTABLE REFERENCE is alive",
            "mutable_while_shared": "MUTABLE REFERENCE while a REFERENCE of it is alive",
            "shared_while_mutable": "REFERENCE while a MUTABLE REFERENCE of it is alive",
        },
    ),
    6055: ErrorMessage(
        6055,
        "major",
        "reference:call-arg-aliasing",
        "one place passed to two MUTABLE REFERENCE parameters",
        "swap(box, box)   // box reaches two MUTABLE REFERENCE params",
        "swap(box, other) // distinct places",
        None,
        "I.I",
    ),
    6054: ErrorMessage(
        6054,
        "major",
        "reference:reference-chain",
        "=@ source may not be another REFERENCE",
        "REFERENCE Widget a =@ .anchor\nREFERENCE Widget b =@ a   // chains off a reference",
        "REFERENCE Widget a =@ .anchor\nREFERENCE Widget b =@ .anchor   // both root at the place",
        None,
        "I.I",
    ),
    6046: ErrorMessage(
        6046,
        "major",
        "reference:outlives-referent",
        "a reference cannot outlive its referent",
        "REFERENCE T r =@ .field\nIF cond THEN {\n    T inner := CREATE T()\n    r =@ inner            // r outlives inner\n}\n.use(r)                // dangling",
        "Narrow the reference to the inner scope",
        None,
        "I.I",
    ),
    # ── 7xxx additional ────────────────────────────────────────────────────────
    7024: ErrorMessage(
        7024,
        "major",
        "method:overload-ambiguous",
        "ambiguous method call — multiple overloads match",
        "obj->run(5)  // matches both run(int32) and run(Numeric)",
        "// Rename one overload, or add a more specific type to the call",
        None,
        "I.K",
        options=(
            "Rename one overload",
            "Add a more specific type at the call site",
        ),
    ),
    7025: ErrorMessage(
        7025,
        "major",
        "method:named-return-format",
        "named returns use RETURN (varName) syntax",
        "METHOD run() RETURNS (int32 code) { RETURN code }",
        "METHOD run() RETURNS (int32 code) { code = 0\n  RETURN (code) }",
        None,
        "I.K",
    ),
    7026: ErrorMessage(
        7026,
        "major",
        "method:lambda-thread-self",
        "Thread lambda cannot reference SELF",
        "Thread t := CREATE(LAMBDA: { SELF->process() })",
        "// Extract data before thread, send via CHANNEL",
        None,
        "I.L",
    ),
    # 7027 — RETIRED 2026-06-20 (orphan sweep, Bug #216). Superseded by the parser's ABSTRACT-method-with-body rejection (E1008).
    # 7028 — RETIRED 2026-06-20 (orphan sweep, Bug #226). Like E7001: param
    # default values are not a V1 feature — the parser rejects all param defaults
    # (computed or literal) with a parse error, so there is no accepted default
    # for this "must be a literal" check to constrain. Reinstate with the
    # param-defaults feature (tracked separately) if/when it lands.
    7032: ErrorMessage(
        7032,
        "major",
        "method:lambda-result-type",
        "the lambda produces a type the receiver cannot accept",
        "Array[int32] xs\nxs->map(LAMBDA (int32 v) { RETURN (v * 1.5) })   // yields float64",
        "xs->map(LAMBDA (int32 v) { RETURN (v * 2) })     // yields int32",
        None,
        "I.J",
    ),
    7029: ErrorMessage(
        7029,
        "major",
        "method:auto-clone-with-returns",
        "AUTO clone() must not declare RETURNS",
        "CLASS Foo IMPLEMENTS Cloneable { AUTO METHOD clone() RETURNS Foo { } }",
        "CLASS Foo IMPLEMENTS Cloneable { AUTO METHOD clone() { } }",
        None,
        "I.K",
    ),
    # ── 9xxx additional ────────────────────────────────────────────────────────
    9026: ErrorMessage(
        9026,
        "major",
        "module:undeclared-dependency",
        "used type's module is not in dependencies.json",
        "// Uses type from libCore but libCore not in dependencies.json",
        '// Add: { "path": "../libCore" } to dependencies.json',
        None,
        "I.N",
    ),
    # RETIRED 2026-08-17 — no fire site anywhere in compiler/ (verified by grep for
    # report_*/_fire with the literal code, and by reproducing the condition and observing
    # which code actually fires). Classification: docs/BATTERY_COVERAGE_NOTES.md.
    # GROUP 2 — superseded by E1001 parse:declaration ('expected a type declaration at top
    # level'), which carries the same information minus the EXPORT context.
    # 9027: ErrorMessage(
    #     9027, "major", "module:export-non-type",
    #     'EXPORT may only precede a type declaration',
    #     'EXPORT int32 MAX_SIZE = 100',
    #     'CLASS Config { int32 MAX_SIZE = 100 }  // wrap constant in an EXPORT CLASS',
    #     None, "I.N",
    # ),
    9028: ErrorMessage(
        9028,
        "major",
        "module:clang-compile-error",
        "clang++ rejected the generated C++",
        "// clang++ exited with non-zero code",
        "// Review error output above; check types, includes, and generated .cpp",
        None,
        "I.N",
    ),
    # ── 9xxx additional ────────────────────────────────────────────────────────
    9020: ErrorMessage(
        9020,
        "major",
        "module:duplicate-dependency",
        "Dependency listed more than once in dependencies.json",
        '[{ "path": "../libA" }, { "path": "../libA" }]',
        '[{ "path": "../libA" }]',
        None,
        "I.N",
    ),
    9021: ErrorMessage(
        9021,
        "major",
        "module:dependency-version",
        "dependency version below the required minimum",
        "// Requires mylib >= 2.0 but found 1.5",
        "// Update the dependency or lower the version requirement",
        None,
        "I.N",
        options=(
            "Update the dependency",
            "Lower the version requirement",
        ),
    ),
    9022: ErrorMessage(
        9022,
        "major",
        "module:empty-module",
        "module's .ev files are all empty",
        "// MyClass.ev contains no declarations",
        "// Add at least one CLASS, ENUM, STRUCT, INTERFACE, or GROUP",
        None,
        "I.N",
    ),
    9023: ErrorMessage(
        9023,
        "major",
        "module:clang-not-found",
        "clang++ not found on PATH",
        "// clang++ missing from PATH",
        "// macOS: xcode-select --install\n// Linux: apt-get install clang",
        None,
        "I.N",
        scope="resource",
    ),
    9024: ErrorMessage(
        9024,
        "major",
        "module:kernel-not-found",
        "the kernel is not built or not staged",
        "// ENVZN.headers or libENVZN.dylib missing — a module cannot be\n"
        "// checked or linked against a kernel that is not there",
        "// build and stage it from the repo root:  make install",
        None,
        "I.N",
        scope="resource",
    ),
    9025: ErrorMessage(
        9025,
        "major",
        "module:ev-file-empty",
        # "declares no type" rather than "is empty": the file may hold
        # comments, a MODULE line, or FOREIGN BIND declarations and still
        # trip this. The old wording read false in all three cases.
        "source file declares no type",
        "// MyClass.ev holds only comments, or only FOREIGN BIND lines",
        "// Add: CLASS MyClass { METHOD run() { } }",
        None,
        "I.N",
        situations={
            "empty": "file is empty",
            "no_declaration": "file has content but declares no type",
            # A FOREIGN-only file is the shape that used to escape this check
            # entirely and hit an uncoded raise in _validate_file_org (#57).
            "foreign_only": "FOREIGN declarations without a type to attach to",
        },
    ),
    # 9029 (single-mode-no-start) and 9030 (single-mode-multiple-start) were
    # RETIRED with the legacy single-file analyzer (Bug #323): single-file mode
    # is now analyzed as a degenerate module, so its entry-point checks share
    # module mode's E9015 (no entry) / E9016 (multiple entries) instead of these
    # bespoke duplicates. A no-start single file is now a legitimate
    # class-definition-only compile, not an error.
    9031: ErrorMessage(
        9031,
        "major",
        "module:enum-wrong-file",
        "ENUM belongs in enums.ev, its own file, or its class's file",
        "// Codec.ev: INTERFACE Codec { ... }  +  ENUM Color { RED GREEN BLUE }",
        "// Put ENUM Color in its own Color.ev, in enums.ev, or in the file of the one class that uses it",
        None,
        "I.N",
    ),
    # ── Entry point (§21): an executable module names its entry class (which
    # IMPLEMENTS TaskStarter and declares INIT(String[] argv)) in the manifest's
    # "entrypoint" key (`<module>::<Class>::start`, epm-upgrade-design Part E,
    # 2026-10-08), or — only when the key is absent — in a sibling
    # entrypoint.json. 9032-9035 and 9055-9059 cover the key's and the file's
    # own shape; the semantic checks against the program AST (class
    # exists, implements TaskStarter, has INIT(String[] argv)) live
    # in 9036+ and fire from the analyzer pass.
    9032: ErrorMessage(
        9032,
        "major",
        "module:executable-missing-entrypoint-json",
        "executable module requires an entry point",
        '// MyApp.json declares target: "executable" with no entrypoint.json next to it',
        'Add "entrypoint": "<module>::Main::start" to the manifest',
        None,
        "I.N",
        scope="resource",
    ),
    9033: ErrorMessage(
        9033,
        "major",
        "module:shared-library-has-entrypoint-json",
        "Shared-library modules cannot declare an entry point",
        '// MyLib/MyLib.json is a shared_library and declares "entrypoint" (or has entrypoint.json)',
        '// Remove entrypoint.json, or change the target to "executable" if this is an app',
        None,
        "I.N",
        options=(
            "Remove the entry point",
            "Change the target to `executable`",
        ),
    ),
    # 9034 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: entrypoint.json is never read (program-entry design §6), so it cannot be malformed.
    # 9034: ErrorMessage(
    #     9034, "major", "module:entrypoint-json-malformed",
    #     'entrypoint.json must be a JSON object',
    #     '// entrypoint.json: { "class": Main }     // unquoted, not valid JSON',
    #     '// entrypoint.json: {"class": "Main"}',
    #     None, "I.N",
    # ),
    # 9035 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: entrypoint.json is never read, so it cannot lack a class.
    # 9035: ErrorMessage(
    #     9035, "major", "module:entrypoint-json-missing-class",
    #     "entrypoint.json must declare a string 'class' field",
    #     '// entrypoint.json: {"version": "1.0"}     // no class field',
    #     '// entrypoint.json: {"class": "Main"}',
    #     None, "I.N",
    # ),
    # ── Entry-class semantic checks (§21). 9036-9038 fire after parse +
    # analyze when the manifest's named class is cross-referenced against
    # the program AST.
    9036: ErrorMessage(
        9036,
        "major",
        "module:entrypoint-class-not-found",
        "the entry point names a nonexistent class",
        '// entrypoint.json: {"class": "Main"}     // but no CLASS Main declared',
        "// Either declare CLASS Main IMPLEMENTS TaskStarter, or update entrypoint.json",
        None,
        "I.N",
        options=(
            "Declare `CLASS Main IMPLEMENTS TaskStarter`",
            "Point `entrypoint.json` at an existing class",
        ),
    ),
    9037: ErrorMessage(
        9037,
        "major",
        "module:entry-class-not-threadstarter",
        "Entry class must IMPLEMENTS TaskStarter",
        "// CLASS Main { ... }                       // no IMPLEMENTS clause",
        "// CLASS Main IMPLEMENTS TaskStarter { ... }",
        None,
        "I.N",
    ),
    # 9038 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: the entry class takes no INIT(argv) any more; argv reaches a program only through TaskStarterWithOptions.
    # 9038: ErrorMessage(
    #     9038, "major", "module:entry-class-missing-init-argv",
    #     "Entry class must declare INIT(String[] argv)",
    #     '// CLASS Main IMPLEMENTS TaskStarter {\n//     METHOD start() RETURNS STATUS { ... }\n// }',
    #     '// CLASS Main IMPLEMENTS TaskStarter {\n//     INIT(String[] argv) { }\n//     METHOD start() RETURNS STATUS { ... }\n// }',
    #     None, "I.N",
    # ),
    # ── The manifest "entrypoint" key (epm-upgrade-design Part E, 2026-10-08).
    # Fired by driver/manifests.py:_parse_entrypoint_key and
    # load_entrypoint_manifest, anchored on the key in the manifest. The short
    # forms are W9059 (WARNING_MESSAGES), not an error.
    9055: ErrorMessage(
        9055,
        "major",
        "module:entrypoint-key-malformed",
        'the manifest "entrypoint" must be "<module>::<Class>::start"',
        '// "entrypoint": "app::Main::start::now"',
        '// "entrypoint": "app::Main::start"',
        None,
        "I.N",
    ),
    9056: ErrorMessage(
        9056,
        "major",
        "module:entrypoint-method-not-start",
        "the entry method must be start (the TaskStarter contract)",
        '// "entrypoint": "app::Main::run"',
        '// "entrypoint": "app::Main::start"',
        None,
        "I.N",
    ),
    9057: ErrorMessage(
        9057,
        "major",
        "module:entrypoint-module-mismatch",
        "the entry point names a module other than this one",
        '// app.json: "entrypoint": "Json::Main::start"',
        '// app.json: "entrypoint": "app::Main::start"',
        None,
        "I.N",
    ),
    # 9058 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: entrypoint.json is never read, so it cannot disagree with the manifest key.
    # 9058: ErrorMessage(
    #     9058, "major", "module:entrypoint-key-disagrees-with-file",
    #     'manifest "entrypoint" and entrypoint.json name different classes',
    #     '// app.json: "entrypoint": "app::Main::start" with entrypoint.json {"class": "App"}',
    #     '// remove entrypoint.json, or make the two name the same class',
    #     None, "I.N",
    #     options=(
    #         "Remove `entrypoint.json`",
    #         "Make both name the same class",
    #     ),
    # ),
    # ── 9060  the manifest "thread-stack-size" key (M5.D) ─────────────────────
    9060: ErrorMessage(
        9060,
        "major",
        "module:thread-stack-size-invalid",
        'the manifest "thread-stack-size" must be 512K to 32M, in steps of 16K',
        '// "thread-stack-size": "64M"',
        '// "thread-stack-size": "8M"',
        None,
        "I.N",
    ),
    # Program entry (docs/specifications-drafted/program-entry-design.md §2): the
    # `entrypoint` object and its `options` block, checked from the manifest alone.
    # The words themselves live in ONE table, driver/manifests.py ENTRYPOINT_WORDS.
    9069: ErrorMessage(
        9069,
        "major",
        "module:entry-class-has-init",
        "the entry class declares no INIT; the runtime constructs it",
        "// CLASS Main IMPLEMENTS TaskStarter {\n//     INIT(String[] argv) { }",
        "// CLASS Main IMPLEMENTS TaskStarter {\n//     METHOD start() RETURNS STATUS { ... }",
        None,
        "I.N",
    ),
    9070: ErrorMessage(
        9070,
        "major",
        "module:entry-option-field-kind",
        "an options field must be blittable or String",
        "// CLASS AppOptions IMPLEMENTS TaskStarterOptions {\n//     String[] files",
        "// CLASS AppOptions IMPLEMENTS TaskStarterOptions {\n//     String file",
        None,
        "I.N",
    ),
    # LENS_LOWERING_DESIGN.md Q22: every class a lens can hold has a case in every
    # dispatcher of that lens. Internal — exempt from the battery like E9039: it
    # fires only if the compiler's own catalog is wrong (verify/dispatch_plan.py).
    9072: ErrorMessage(
        9072,
        "major",
        "emit:dispatch-incomplete",
        "a lens dispatcher has no case for a class (compiler defect)",
        "// (internal) the closed world lists an implementer no dispatcher covers",
        "// Report the case to the Envzn team with the program that triggered it",
        None,
        "II.N",
    ),
    # I.N (g.i): a STRUCT or ENUM declared beside its class, in the class's file,
    # is scoped to that file; naming it from another file of the module is refused
    # at the use (analyze/module_structure_diagnostics.check_class_file_type_scope).
    9073: ErrorMessage(
        9073,
        "major",
        "module:class-file-type-escapes",
        "a class file's own type used outside that file",
        "// Dog.ev: CLASS Dog { ... }  STRUCT Bone { int32 size }\n// Main.ev: Bone b := CREATE Bone(3)",
        "// Move STRUCT Bone to structs.ev or its own Bone.ev, so every file may name it",
        None,
        "I.N",
        situations={
            # In its own file it may type the class's PRIVATE fields only.
            "public_field": "a class file's own type in a non-PRIVATE field",
        },
    ),
    # I.N (g.i): a STRUCT or ENUM that is a method's parameter or return type lives
    # in structs.ev / enums.ev, never in its own file or a class file
    # (analyze/module_structure_diagnostics.check_signature_types_in_pool).
    9074: ErrorMessage(
        9074,
        "major",
        "module:signature-type-outside-pool",
        "signature STRUCT or ENUM outside structs.ev/enums.ev",
        "// RouteMatch.ev: STRUCT RouteMatch { int32 index }\n"
        "// Router.ev:     METHOD lookup(String path) RETURNS RouteMatch",
        "// Move STRUCT RouteMatch to structs.ev (an ENUM to enums.ev)",
        None,
        "I.N",
    ),
    9071: ErrorMessage(
        9071,
        "major",
        "module:entry-options-disagree",
        "the entrypoint options and the options class disagree",
        '// "options": { "nmae": { "type": "String" } }',
        '// "options": { "name": { "type": "String" } }',
        None,
        "I.N",
    ),
    9065: ErrorMessage(
        9065,
        "major",
        "module:entrypoint-object-malformed",
        'the "entrypoint" object needs "start", and may hold only "options" and "after-double-dash"',
        '// "entrypoint": { "options": { } }',
        '// "entrypoint": { "start": "app::Main::start", "options": { } }',
        None,
        "I.N",
    ),
    9066: ErrorMessage(
        9066,
        "major",
        "module:entrypoint-option-malformed",
        'an option entry needs a "type", and holds only the option keys',
        '// "name": { "help": "who to greet" }',
        '// "name": { "type": "String", "help": "who to greet" }',
        None,
        "I.N",
    ),
    9067: ErrorMessage(
        9067,
        "major",
        "module:entrypoint-option-alias",
        'an option "alias" is one unused letter, never "h"',
        '// "name": { "type": "String", "alias": "h" }',
        '// "name": { "type": "String", "alias": "n" }',
        None,
        "I.N",
    ),
    9068: ErrorMessage(
        9068,
        "major",
        "module:entrypoint-option-rule",
        "an option breaks a rule of the entrypoint block",
        '// "shout": { "type": "boolean", "required": true }',
        '// "shout": { "type": "boolean" }   // a flag is never required or positional',
        None,
        "I.N",
    ),
    # The type-identity invariant (2026-10-14). Every TypeId leaving the verifier
    # names its module: the declaring module, or the marker for a type no module
    # declares (`<language>`, `<template>`, FOREIGN). A blank or `?` module means
    # some mint site never asked where its type was declared — two same-named types
    # could then collide, which is the one thing TypeId exists to prevent. Fired by
    # verify/type_id_modules; like E9039 it is a compiler defect to report, and the
    # detail prints the IR node path so the mint site can be found.
    # #76 §7 (plan Phase 5): a consumer instantiates a dependency's template from
    # the declaration the dependency PUBLISHES (D-b). A dependency built before
    # publication carries only the signature, and there is nothing to instantiate.
    # #76 §9.2: an instance's FILE name is its symbol's stem plus four hex digits of
    # SHA-256(symbol). Two instances whose file names are equal under case-folding
    # would write one file on a case-insensitive filesystem — a clash is refused,
    # never overwritten. Reported at the second instance's instantiation site.
    9064: ErrorMessage(
        9064,
        "major",
        "module:c-catalog-missing",
        "the module's C catalog is missing or out of date",
        "// evc run on a module whose build/c-catalog.json was never made",
        "// Build through epm (`epm build <module>`), which makes the catalog first,\n"
        "// or run `python3 epm/tools/c_catalog.py <module> --force`",
        None,
        "I.N",
        options=(
            "Build the module with epm or make, which make the catalog before evc runs",
            "Make it by hand: python3 epm/tools/c_catalog.py <module> --force",
        ),
        # A missing FILE, not a line of source: rendered `in <path>`, never `:0:0`.
        scope="resource",
    ),
    9063: ErrorMessage(
        9063,
        "major",
        "module:instantiation-filename-clash",
        "two template instances would be written to the same file",
        "Box[Abc] a\nBox[aBC] b       // the two instance file names differ only in case",
        "// Rename one of the argument types so the two instances differ by more than case",
        None,
        "I.K.ix",
    ),
    9062: ErrorMessage(
        9062,
        "major",
        "module:template-unpublished",
        "a dependency's template was not published in its headers",
        "Lib::Box[int32] b      // Lib.headers carries Box signature-only",
        "// Rebuild Lib with this compiler (`epm build Lib`), then rebuild this module",
        None,
        "I.K.ix",
    ),
    9061: ErrorMessage(
        9061,
        "major",
        "evir:type-without-module",
        "a type left the verifier with no module",
        "// (internal) `q, $? = f()` with `q` already declared: the first slot's type was never resolved",
        "// Rewrite the statement nearby (e.g. declare the slot's type: `int32 q2, $? := f()`) and report the printed node path to the Envzn team",
        None,
        "II.N",
    ),
    # Bug #200 — the second-gen (evir) emitter's catch-all: any construct that
    # reaches IR construction with no resolved type / no lowering becomes THIS
    # located diagnostic, never a raw Python IrBuildError traceback. By the
    # phase contract a well-formed program is already known-legal here, so this
    # firing means an upstream analyzer pass should have rejected it (or the IR
    # builder is incomplete) — a compiler limitation to report, not a user error.
    9039: ErrorMessage(
        9039,
        "major",
        "emit:unlowerable-construct",
        "could not lower this construct to C++",
        "// (internal) a construct reached IR build with no resolved type",
        "// Rephrase/simplify the expression; report the case to the Envzn team",
        None,
        "II.N",
    ),
    # Bug #202 — module-vs-kernel name collisions. Previously raw `ValueError`
    # tracebacks; now located CES diagnostics (same remedy as the #182–#186
    # cluster).
    9040: ErrorMessage(
        9040,
        "major",
        "module:kernel-type-shadow",
        "module type may not shadow kernel names",
        "// in a module:  CLASS Box { ... }   // collides with kernel Box",
        "// rename it:     CLASS NetBox { ... }",
        None,
        "I.N",
    ),
    9041: ErrorMessage(
        9041,
        "major",
        "module:reserved-envzn-name",
        "module may not redeclare a reserved name",
        "// CLASS System { ... }   // System is a reserved ENVZN name",
        "// rename it:  CLASS AppSystem { ... }",
        None,
        "I.N",
    ),
    # A dependency's `.evir` sidecar is unreadable, corrupt, stale, or was written by
    # a different compiler / a different EvIR node set.
    #
    # UNCONDITIONALLY FATAL, deliberately. It would have been natural to mirror E9021
    # (the `.headers` VERSION cross-check) — but E9021 is a STRING-EQUALITY check
    # guarded by `if dep.version and mh.version`, so an empty version on either side
    # SILENTLY DISABLES it. That is exactly the failure mode a sidecar must not have:
    # the `.evir` feeds the whole-program MEMORY-SAFETY walk, so a file we cannot fully
    # trust must be rejected outright, never half-trusted. There is no opt-out and no
    # "warn and continue" path.
    # 3045 / 3046 — the CANNOT_DECIDE half of the reference walk.
    #
    # DELIBERATELY NOT E3040. That code asserts a PROVEN dangle — "the local is freed
    # at method exit while the field outlives it". These two assert the opposite: that
    # nothing could be proven. Folding them together would tell a developer their
    # program dangles when the truth is the compiler could not tell, which is the
    # difference between a diagnostic and a lie.
    #
    # They are ERRORS rather than warnings because of THE RULING: a suspicious
    # reference the walk cannot follow, or cannot finish following, is a REFUSAL.
    # "It may not allow a compile of a perfectly good program."
    3045: ErrorMessage(
        3045,
        "major",
        "memory:reference-unresolvable",
        "a reference is handed to a callee whose body cannot be read",
        "METHOD go(MUTABLE REFERENCE Taker t) { ... t->take(CREATE Peek(local)) }\n"
        "// no CREATE names the class behind `t`, and an interface has no body",
        "// create the receiver where it is used, so its class is known, or keep "
        "the reference out of the call",
        None,
        "I.A",
        options=(
            "Create the receiver in this method, so the walk reads its class",
            "Rebuild the dependency so its .evir is current",
            "Pass a copy (DUPLICATE) rather than a holder of a borrow",
        ),
    ),
    3046: ErrorMessage(
        3046,
        "major",
        "memory:reference-walk-incomplete",
        "the walk could not finish following this reference to its owner",
        "REFERENCE T x =@ deeply->chained->alias   // rooting exceeded the walk bound",
        "// bind the referent to a local first, so the owner is named directly",
        None,
        "I.A",
        options=(
            "Bind the referent to a named local and reference that",
            "Report it — a walk that cannot finish is a compiler limit, not a defect "
            "in this program",
        ),
    ),
    3047: ErrorMessage(
        3047,
        "major",
        "memory:view-after-source-move",
        "a view is read after its source was moved away",
        "StringView w := src->view(0, 5)\nint64 n = k->take(src)     // src is moved away here\nchar32 c = w[0]            // w still points into src",
        "// read the view BEFORE the move, or give the sink a copy and keep src",
        None,
        "I.J",
    ),
    # 3048 — a SHARED MUTABLE REFERENCE field is a raw pointer; it must not
    # outlive its referent (I.I.vi(c)). There is no ARC fallback: the build fails
    # and the developer redesigns. Fired by verify/shared_ref_flow.py at the
    # construction site, where the holder and its owner are both visible.
    3048: ErrorMessage(
        3048,
        "major",
        "memory:shared-ref-outlives-referent",
        "a SHARED MUTABLE REFERENCE may outlive what it points at",
        "Sub s := CREATE Sub(ch)   // ch is declared AFTER s, so it is dropped first",
        "Declare the owner before the holder, keep the holder inside the owner's "
        "scope, or give the holder its own copy with DUPLICATE",
        None,
        "I.I",
    ),
    3049: ErrorMessage(
        3049,
        "major",
        "memory:shared-layout-overaligned",
        "SHARED CLASS field needs 16-byte alignment",
        "SHARED CLASS Ledger IMPLEMENTS Shareable { PRIVATE decimal128 total }",
        "Hold the value behind a class-typed field, or keep it out of the monitor: "
        "a shared object may need at most 8-byte alignment",
        None,
        "I.K",
    ),
    9042: ErrorMessage(
        9042,
        "major",
        "module:evir-sidecar-invalid",
        "dependency .evir sidecar is corrupt, stale, or written by another compiler",
        "// <Dep>.evir — bad seal, schema/compiler mismatch, or malformed IR",
        "// rebuild the dependency (the .evir is a derived artifact, never hand-edited)",
        None,
        "I.N",
        # A RESOURCE diagnostic (Brian, 2026-10-22): it is about a FILE, the sidecar,
        # not a token, so it renders `in <that .evir>` and never a file:line. The
        # detail names the dependency and, for a format bump, both versions (gh #475).
        scope="resource",
        options=(
            "Rebuild the dependency",
            "Remove the stale .evir and rebuild",
        ),
    ),
    # 9043 — native toolchain DEPENDENCY missing. Sibling of 9023 (clang) and
    # 9024 (kernel), and location-less for the same reason as 9024: the fault is
    # a missing system library, not a place in the developer's source.
    #
    # ONE code, not one per library. The remedy shape is identical for every
    # ${X_PREFIX} — install the library, or point the variable at an existing
    # install — so a second code would carry the same `corrected` line. Which
    # library, and its per-platform install command, is per-SITE context and
    # rides on `detail=`. This also keeps the code REACHABLE by the battery:
    # OpenSSL resolves on a dev box (so an openssl-specific code could never be
    # exercised here), while the BLAS site fires today, and both run the same
    # ten lines of `_expand_buildflag_vars`.
    #
    # Fired only when a manifest's buildFlags actually reference the
    # placeholder, so a box without OpenSSL still builds every module that does
    # not need it.
    9043: ErrorMessage(
        9043,
        "major",
        "module:native-dep-not-found",
        "native dependency not found — buildFlags reference a missing ${PREFIX}",
        # Library-neutral on purpose: the entry served an OpenSSL and a BLAS
        # situation; the BLAS one is a DEAD-CANDIDATE (2026-11-29), see below.
        '// <Module>.json: "linker": ["-L${SOMELIB_PREFIX}/lib"]  // never resolved',
        "// install the library, or set the ${...}_PREFIX variable to an existing install",
        None,
        "I.N",
        situations={
            "openssl": "OpenSSL not found for ${OPENSSL_PREFIX}",
            # DEAD-CANDIDATE 2026-11-29 — its only fire site (build_flags.py, the
            # platform-blind ${BLAS_PREFIX} search) is commented out; BLAS is epm's.
            # "blas": "OpenBLAS/LAPACKE not found for ${BLAS_PREFIX}",
        },
        scope="resource",
    ),
    # 9044-9050 (#57) — the build driver's own §17 failures. Every one of these
    # reached the developer as a raw Python TRACEBACK before being wired; none
    # is a grammar error, so the parser cannot own them. 9006/9029/9030 are
    # RETIRED and were not reused.
    # 2142 (#57) — UNSAFE.<name> naming no known UNSAFE primitive. E2103 also
    # fires for the bare name, but it cannot say WHICH names are legal; the
    # valid set rides on detail= at the fire site.
    # 1156-1162 (#57) — parse-shape failures in stmt_control. Twelve sites,
    # SEVEN codes: several pairs share one remedy exactly (a missing DO is a
    # missing DO whether the arm tested VALID or a condition), and a code
    # carries one `corrected`, so those pairs collapse and vary by `situation`.
    # Guards `_capture_balanced`, whose only two callers are FOREIGN_TYPE and
    # FOREIGN_TYPE BIND capturing a PARENTHESISED C++ type name. The old raise
    # text said "unterminated FOREIGN block — expected }" — wrong construct AND
    # wrong delimiter. (FOREIGN_TYPE is itself deprecated, E6063; this names
    # what the code actually guards rather than what the message claimed.)
    # 1168-1171 (#57) — decl_toplevel. Pairs again: "only on FOREIGN BIND" is
    # one remedy whether the modifier was SETS_ERRNO or the owned-return
    # marker, and "you wrote it twice" is one remedy either way.
    # 1172-1175 (#57) — decl_class.
    # 1174, 1176-1181 (#57) — the tail: tokens, expr, typeref, decl_method, shell.
    1174: ErrorMessage(
        1174,
        "major",
        "parse:numeric-literal-malformed",
        "this numeric literal is missing or misusing its digits",
        "0x   ·   0b   ·   1e   ·   0b1201",
        "0x1F   ·   0b1011   ·   1.5e-3",
        None,
        "I.C",
        situations={
            "dangling_exponent": "the exponent has no digits",
            "empty_hex": "`0x` must be followed by hex digits",
            "empty_binary": "`0b` must be followed by binary digits",
            "binary_digit": "a binary literal accepts only 0 and 1",
        },
    ),
    1176: ErrorMessage(
        1176,
        "major",
        "parse:status-narrowing-negated",
        "STATUS narrowing takes a positive kind, never IS NOT",
        "IF s IS NOT FAILURE THEN { }",
        "IF s IS SUCCESS THEN { }        // name the kind you want",
        None,
        "I.M",
    ),
    1177: ErrorMessage(
        1177,
        "major",
        "parse:iterator-is-a-method",
        "`iterator` is a method — reach it with `->`, not `.`",
        "FOR x IN coll.iterator { }",
        "FOR x IN coll->iterator() { }",
        None,
        "I.J",
        situations={
            "on_name": "`.iterator` on a name",
            "on_expression": "`.iterator` on an expression",
        },
    ),
    1178: ErrorMessage(
        1178,
        "major",
        "parse:call-on-non-callable",
        "only a name or a field access can be called",
        "(a + b)(1)",
        "total(a + b, 1)        // call a name, or obj->method(...)",
        None,
        "I.K",
    ),
    1179: ErrorMessage(
        1179,
        "major",
        "parse:fixed-dim-form",
        "a fixed-array dim is an int literal or a CONSTANT name",
        "float64[2][N * 2] grid",
        "float64[2, N] grid        // ROWS is a CONSTANT; 2 is a literal",
        None,
        "I.J",
        situations={
            "nested_brackets": "a dim chain entry holds more than one item",
            "wrong_token": "expected an int literal or a CONSTANT name",
            "complex_typeref": "a dim may not be a qualified or generic type",
        },
    ),
    1180: ErrorMessage(
        1180,
        "major",
        "parse:auto-method-form",
        "AUTO applies only to `clone()`, `serialize` and `reconstruct`, with an empty body",
        "AUTO METHOD reset() { .count = 0 }",
        "AUTO METHOD clone() { }",
        None,
        "I.J",
        situations={
            "not_clone": "AUTO is restricted to clone(), serialize and reconstruct",
            "has_body": "an AUTO body is compiler-generated — leave it empty",
        },
    ),
    1172: ErrorMessage(
        1172,
        "major",
        "parse:modifier-class-only",
        "this modifier applies only to a CLASS",
        "HIDDEN STRUCT Point { }        // or: VALUE ENUM Colour { }",
        "HIDDEN CLASS Point { }         // or: VALUE CLASS Point { }",
        None,
        "I.J",
        situations={
            "hidden": "HIDDEN applies only to CLASS",
            "value": "VALUE applies only to CLASS",
        },
    ),
    1173: ErrorMessage(
        1173,
        "major",
        "parse:value-class-combination",
        "VALUE CLASS is a concrete leaf — it takes neither modifier",
        "VALUE ABSTRACT CLASS Point { }",
        "VALUE CLASS Point { }",
        None,
        "I.J",
        situations={
            "abstract": "VALUE may not combine with ABSTRACT",
            "singleton": "VALUE may not combine with SINGLETON",
        },
    ),
    1175: ErrorMessage(
        1175,
        "major",
        "parse:foreign-type-field-form",
        "a FOREIGN_TYPE field binds one non-pointer C++ type",
        "FOREIGN_TYPE (char*) name        // or: FOREIGN_TYPE () name",
        "FOREIGN_TYPE (std::string) name   // a value type, never a pointer",
        None,
        "I.N",
        situations={
            "empty_parens": "no C++ type name between the parens",
            "pointer_type": "a pointer type — wrap it (std::unique_ptr<T>)",
        },
    ),
    1168: ErrorMessage(
        1168,
        "major",
        "parse:toplevel-placement",
        "this declaration belongs at the top of the file",
        "CLASS Widget { }\nALIAS mda::TextColumn      // too late",
        "MODULE myLib\nALIAS mda::TextColumn\nCLASS Widget { }",
        None,
        "I.N",
        situations={
            "alias": "ALIAS must precede every type declaration",
            "foreign": "FOREIGN must precede every type declaration",
            "foreign_type_bind": "FOREIGN_TYPE BIND must precede every type declaration",
            "foreign_after_alias": "FOREIGN must precede every ALIAS",
        },
    ),
    1169: ErrorMessage(
        1169,
        "major",
        "parse:foreign-modifier-needs-bind",
        "this modifier is valid only on a FOREIGN BIND declaration",
        "FOREIGN ev_read(int32 fd) SETS_ERRNO(-1)",
        "FOREIGN BIND ev_read(int32 fd) SETS_ERRNO(-1)",
        None,
        "I.N",
        situations={
            "sets_errno": "SETS_ERRNO requires FOREIGN BIND",
            "owned_return": "the `$*` / `$(...)` marker requires FOREIGN BIND",
        },
    ),
    # WIDENED the same session it was added (#57): a duplicated CONSTANT on a
    # field is the same rule as a duplicated SETS_ERRNO on a FOREIGN BIND —
    # "you wrote it twice, remove one". `corrected` states the rule instead of
    # transcribing one construct's fix, so the entry serves every modifier.
    1170: ErrorMessage(
        1170,
        "major",
        "parse:modifier-duplicate",
        "this modifier is given twice",
        "FOREIGN BIND ev_read(int32 fd) SETS_ERRNO(-1) SETS_ERRNO(-1)",
        "// remove the repeated modifier — one occurrence is the whole meaning",
        None,
        "I.N",
        situations={
            "sets_errno": "duplicate SETS_ERRNO",
            "owned_return": "duplicate owned-return marker",
            "constant": "duplicate CONSTANT on a field",
        },
        fixable=True,
    ),
    1171: ErrorMessage(
        1171,
        "major",
        "parse:foreign-type-bind-form",
        "FOREIGN_TYPE BIND takes `opaque <Name>` or `(<c++ type>) <Name>`",
        "FOREIGN_TYPE BIND () Handle",
        "FOREIGN_TYPE BIND (std::mutex) Handle   // or: BIND opaque Handle",
        None,
        "I.N",
        situations={
            "empty_parens": "no C++ type name between the parens",
            "bad_form": "neither `opaque <Name>` nor `(<type>) <Name>`",
        },
    ),
    1163: ErrorMessage(
        1163,
        "major",
        "parse:reserved-keyword-unimplemented",
        "reserved keyword with no V1 implementation",
        "FOREACH x IN items { }             // also NO_RETURN, FREEZE, POISON, FENCE",
        "FOR x IN items { }                 // FOREACH is reserved for V3 — use FOR … IN",
        None,
        "I.C",
    ),
    1164: ErrorMessage(
        1164,
        "major",
        "parse:keyword-superseded",
        "this keyword spelling has been superseded",
        'THROW FileError("x")        // or: UNREACHABLE  // or: METHOD take(Widget w)',
        'PANIC FileError("x")        // or: UNREACHABLE!  // or: METHOD take(Widget w)',
        None,
        "I.H",
        situations={
            "throw_to_panic": "THROW was renamed to PANIC",
            "unreachable_bang": "UNREACHABLE needs its `!` — UNREACHABLE!",
            "move_param": "MOVE is retired: a plain parameter already owns",
            "none_to_empty": "NONE is retired: absence is spelled EMPTY",
            "is_none": "IS NONE is retired: write IS NOT VALID",
            "coalesce": "`??` is not Envzn: test with IS VALID",
        },
    ),
    1165: ErrorMessage(
        1165,
        "major",
        "parse:brace-single-ambiguous",
        "a lone `{x}` is ambiguous — 1-element set or block",
        "{ total }",
        "{ total, }        // a set — or add statements to make it a block",
        None,
        "I.J",
    ),
    1166: ErrorMessage(
        1166,
        "major",
        "parse:set-literal-no-destination",
        "a set literal at statement position has nowhere to go",
        "{ a, b, c }",
        "Set[int32] s := { a, b, c }   // or drop the commas for a block",
        None,
        "I.J",
    ),
    1167: ErrorMessage(
        1167,
        "major",
        "parse:discard-outside-return",
        "`$?` is valid only as a return discard",
        "$? + 1",
        "$? := call()        // or: $?, name := f()",
        None,
        "I.M",
    ),
    1156: ErrorMessage(
        1156,
        "major",
        "parse:foreign-type-unterminated",
        "FOREIGN_TYPE reached end of file with no closing paren",
        "FOREIGN_TYPE (struct sqlite3   // no `)` before end of file",
        "FOREIGN_TYPE (struct sqlite3)",
        None,
        "I.N",
    ),
    1157: ErrorMessage(
        1157,
        "major",
        "parse:match-type-subject",
        "a type-check MATCH subject must be a simple variable",
        "MATCH shapes[i] { WHEN IS Circle: { } }",
        "Shape s =@ shapes[i]\nMATCH s { WHEN IS Circle: { } }",
        None,
        "I.H",
    ),
    1158: ErrorMessage(
        1158,
        "major",
        "parse:match-type-arm-form",
        "a type-check MATCH arm names a type after IS or IMPLEMENTS",
        "MATCH s { WHEN 3: { } }",
        "MATCH s { WHEN IS Circle: { } }",
        None,
        "I.H",
        situations={
            "not_is_form": "arm does not use IS or IMPLEMENTS",
            "not_a_type": "IS is not followed by a type name",
        },
    ),
    1160: ErrorMessage(
        1160,
        "major",
        "parse:when-compiletime-header",
        "compile-time WHEN needs IS or IMPLEMENTS after the name",
        "WHEN K Equatable[K] { }        // or: IS <not-a-type>, or a leading dot",
        "WHEN K IMPLEMENTS Equatable[K] { } ELSE { }   // or IS <Type> / IS VALID",
        None,
        "I.K",
        situations={
            "after_name": "expected IS or IMPLEMENTS after the name",
            "after_is": "expected VALID, a type, or PRIMITIVE after IS",
            "leading_dot": "a leading-dot WHEN subject must test IS VALID",
        },
    ),
    1161: ErrorMessage(
        1161,
        "major",
        "parse:when-missing-do",
        "this WHEN arm needs DO before its block",
        "WHEN T IS VALID { }",
        "WHEN T IS VALID DO { } ELSE { }",
        None,
        "I.K",
        situations={
            "after_valid": "DO missing after IS VALID",
            "after_condition": "DO missing after the WHEN condition",
        },
    ),
    1162: ErrorMessage(
        1162,
        "major",
        "parse:when-missing-else",
        "WHEN ... DO requires a mandatory ELSE arm",
        "WHEN T IS VALID DO { }",
        "WHEN T IS VALID DO { } ELSE { }   // ELSE may be empty",
        None,
        "I.K",
        situations={
            "after_valid": "ELSE missing after an IS VALID arm",
            "after_condition": "ELSE missing after a condition arm",
        },
    ),
    2142: ErrorMessage(
        2142,
        "major",
        "type:unsafe-primitive-unknown",
        "UNSAFE names no known unsafe primitive type",
        "// UNSAFE.POINTER h = EMPTY",
        "// UNSAFE.HANDLE h = EMPTY      // HANDLE, MUTEX, CONDVAR, ...",
        None,
        "I.E",
    ),
    # ── 2143  the C-ABI boundary types (I.D.x) ───────────────────────────
    # `C.size_t` / `C.ssize_t` / `C.long` / `C.unsignedLong` / `C.mode_t` name a C typedef
    # at the FFI boundary and lower verbatim. They exist ONLY there: they have
    # no guaranteed width, so letting one into Envzn storage or arithmetic
    # would reintroduce the silently-wrong-size defect the floor forbids.
    #
    # ONE code, not three. A "no arithmetic" and a "not storable" code were
    # drafted and dropped as UNREACHABLE (measured 2026-08-06): a local decl is
    # a parse error, a class field is E1008, and every remaining position is a
    # declaration this code rejects first — so no C-ABI value can ever reach
    # arithmetic or storage to be diagnosed there. Shipping an un-fireable code
    # is exactly what the battery-coverage and diagnostic-protocol gates exist
    # to catch (the E2100/E2101 story).
    2143: ErrorMessage(
        2143,
        "major",
        "foreign:c-type-outside-bind",
        "C-ABI type is FOREIGN-declaration only",
        "METHOD helper(C.size_t n) RETURNS STATUS",
        "METHOD helper(uint64 n) RETURNS STATUS",
        None,
        "I.D",
    ),
    2148: ErrorMessage(
        2148,
        "major",
        "type:sbo-starting-size-range",
        "a T[N+] starting size must be between 4 and 65536",
        "char32[1+] s     // below the growth seed of 4 — worse than no hint",
        "char32[128+] s   // or CREATE(n) when the size is genuinely large",
        None,
        "I.J",
    ),
    # 6079 (#57) — the CREATE SHORTCUT (`CREATE()`, concrete type inferred from
    # the LHS) cannot work when the LHS is an interface or ABSTRACT CLASS:
    # there is nothing to infer. Distinct from 6029 "cannot instantiate an
    # ABSTRACT CLASS" — the type is fine here, only the shortcut form is not,
    # and the remedy is to NAME the implementation rather than to give up.
    6079: ErrorMessage(
        6079,
        "major",
        "oop:create-shortcut-needs-concrete",
        "CREATE shortcut cannot infer a concrete type from an interface",
        "// Shape s := CREATE()          // Shape is an INTERFACE",
        "// Shape s := CREATE Circle(5.0)   // name the implementation",
        None,
        "I.J",
    ),
    # ── GROUP membership (#14) ────────────────────────────────────────────
    # A GROUP is a set of TYPE NAMES, declared externally to its elements. The
    # three below are the ways that set can fail to mean anything; all three
    # were previously either silent or an unlocated crash.
    6080: ErrorMessage(
        6080,
        "major",
        "oop:group-member-unresolved",
        "GROUP member names no known type",
        "GROUP Shape { Circle, Trapezoid }   // Trapezoid is never declared",
        "GROUP Shape { Circle, Square }",
        None,
        "I.J",
    ),
    6081: ErrorMessage(
        6081,
        "major",
        "oop:group-member-ineligible",
        "GROUP member is not a classifiable type",
        "GROUP Places { Path, Math }   // Math is a NAMESPACE — it has no instances",
        "GROUP Places { Path, File }",
        None,
        "I.J",
    ),
    6082: ErrorMessage(
        6082,
        "major",
        "oop:group-cycle",
        "GROUP contains itself through its members",
        "GROUP Alpha { Circle, Beta }\nGROUP Beta { Square, Alpha }",
        "GROUP Alpha { Circle, Square }\nGROUP Beta { Square, Alpha }",
        None,
        "I.J",
    ),
    6083: ErrorMessage(
        6083,
        "major",
        "oop:group-not-a-storage-type",
        "GROUP classifies types but cannot hold a value",
        "GROUP Collectable { Numeric, Text }\nMETHOD take(Collectable c) { }",
        "TEMPLATE: GIVEN TYPE T IS Collectable:\nCLASS Holder OF T { }",
        None,
        "I.J",
    ),
    6084: ErrorMessage(
        6084,
        "major",
        "oop:assign-unknown-field",
        "assignment names a field the class does not have",
        "sv._length = 2000000",
        "sv = source->view(0, n)   // build a valid view instead",
        None,
        "I.K",
    ),
    6085: ErrorMessage(
        6085,
        "major",
        "oop:assign-array-surface",
        "an array has no assignable member",
        "a.length = 100000",
        "a[a.length] = value   // high-water-mark append; .length is read-only",
        None,
        "I.J",
    ),
    6086: ErrorMessage(
        6086,
        "major",
        "oop:unknown-struct-field",
        "struct has no field by that name",
        "int32 w = spec.algn",
        "int32 w = spec.align   // the declared field name",
        None,
        "I.J",
    ),
    9044: ErrorMessage(
        9044,
        "major",
        "module:multiple-manifests",
        "module folder holds more than one manifest",
        "// mymod/ contains both mymod.json and other.json",
        "// keep exactly one <ModuleName>.json; rename or remove the others",
        None,
        "I.N",
    ),
    # gh #191 — the SECOND way a borrow is created. E6048 covers a borrow made by
    # a `=@` STATEMENT, where the borrow and its source sit in one method. This
    # covers a borrow made by an ARGUMENT: a named place handed to a parameter the
    # callee stores into a field, which keeps it for the holder's whole lifetime.
    #
    # A SEPARATE CODE, not a widened E6048, because the developer's situation and
    # the fix are different. There is no `REFERENCE` in sight at the mutation —
    # only a variable and an unrelated-looking object — so E6048's remedy ("drop
    # the reference first") names nothing the reader can see. The fix here is to
    # narrow or drop the HOLDER, or to give it a copy instead of a borrow.
    6087: ErrorMessage(
        6087,
        "major",
        "reference:mutation-through-retained-borrow",
        "cannot mutate a source a live object borrows",
        "int32[] a\nHolder h := CREATE Holder(a)   // INIT stores `.source =@ src`\na->clear()                    // `h` still borrows `a`",
        "// Narrow the holder so its borrow ends first:\n{\n    Holder h := CREATE Holder(a)\n    .use(h)\n}\na->clear()",
        None,
        "I.I",
        None,
        situations={
            "mutator_call": "a structural mutator called on a retained source",
            "owner_assign": "reassigning a source a constructed object borrows",
        },
    ),
    # gh #213 — the METHOD mirror of E6009. Separate code, not a widened E6009:
    # that entry is `oop:private-field` and reads "Class field is private", which
    # names the wrong kind of member on a call, and the remedy differs — a private
    # field wants an accessor, a private method wants to stop being private or to
    # be reached through a public one.
    6088: ErrorMessage(
        6088,
        "major",
        "oop:private-method",
        "Class method is private",
        "CLASS Vault {\n    PRIVATE METHOD triple() RETURNS int64 { RETURN (.n * 3) }\n}\n// another class:\nint64 n = v->triple()      // PRIVATE — not callable here",
        "// Drop PRIVATE, or call it through a public method of Vault:\nCLASS Vault {\n    METHOD triple() RETURNS int64 { RETURN (.n * 3) }\n}",
        None,
        "I.K",
    ),
    # RETARGETED 2026-08-20 (DESIGN_QUEUE #13). Was
    # `module:language-version-invalid` — "must be 1.x or 2.0" — back when the
    # key selected a rule set. The split is gone, so the key means nothing; this
    # now reports it as obsolete. Fires for any value other than "2.0" ("1.x"
    # included, which the old wording accepted); silent for "2.0" and absence.
    # 9045 — RETIRED 2026-10-30 (program-entry design). DEAD-CANDIDATE 2026-10-30: `language_version` is
    # removed from every manifest (script C), so a value to diagnose no longer exists.
    # 9045: ErrorMessage(
    #     9045, "major", "module:language-version-obsolete",
    #     'language_version is obsolete — Envzn has a single rule set',
    #     '// mymod.json: { "language_version": "1.x" }   // the 1.x rule set is gone',
    #     '// delete the key — every module compiles under the same rules',
    #     None, "I.N",
    # ),
    # RETIRED 2026-11-19 (gh #386, Brian) — a library's methods are its own business:
    # one named `start`, with or without `String[] argv`, claims nothing. E9033 refuses
    # a library whose manifest names an entry. Its battery case is parked in
    # compiler-battery/_retired/.
    # 9046: ErrorMessage(
    #     9046, "major", "module:library-has-entry-point",
    #     'a shared_library may not define start(String[] argv)',
    #     '// lib module: METHOD start(String[] argv) RETURNS (int32 code) { }',
    #     '// drop the parameter — METHOD start() — or make the module executable',
    #     None, "I.N",
    # ),
    9047: ErrorMessage(
        9047,
        "major",
        "module:name-not-identifier",
        "module name is not a legal identifier",
        '// { "name": "my-app" }   // hyphen, or a leading digit/underscore',
        '// { "name": "myApp" }    // [A-Za-z][A-Za-z0-9_]*',
        None,
        "I.N",
    ),
    9048: ErrorMessage(
        9048,
        "major",
        "module:name-reserved",
        "module name shadows a reserved ENVZN name",
        '// { "name": "Math" }   // also File, Path, Process, Stdio, System, Convert',
        '// { "name": "AppMath" }',
        None,
        "I.N",
    ),
    9049: ErrorMessage(
        9049,
        "major",
        "module:missing-module-declaration",
        "every .ev file needs a MODULE declaration",
        "// Widget.ev starts straight at CLASS Widget",
        "// MODULE myLib      // below the header comment, before any declaration",
        None,
        "I.N",
    ),
    9050: ErrorMessage(
        9050,
        "major",
        "module:declaration-name-mismatch",
        "MODULE declaration does not match the manifest name",
        '// myLib.json says "myLib" but Widget.ev says MODULE widget',
        "// MODULE myLib      // match the manifest exactly, case included",
        None,
        "I.N",
    ),
    # #34 Layer A. A manifest's buildFlags reach `clang++ -c` verbatim — both the
    # `compiler` AND the `linker` key — so `-fplugin` is arbitrary code execution
    # at the developer's build time. The sanctioned route to native code is
    # FOREIGN BIND + a nativeSources TU, which is gated; a raw toolchain flag is
    # not. Banned for every manifest including the root: a root-only exemption is
    # a hole with a trivial key, and a corpus sweep found zero legitimate uses.
    9051: ErrorMessage(
        9051,
        "major",
        "module:banned-build-flag",
        "manifest build flag can execute code at build time",
        '// myLib.json: "buildFlags": { "linker": ["-fplugin=/tmp/x.dylib"] }',
        "// Declare native code with FOREIGN BIND + a nativeSources TU;\n"
        "// keep buildFlags to -I / -L / -l / -D",
        # I.N (modules + files) is the manifest's home, and the anchor every
        # sibling manifest diagnostic uses (E9003 / E9044 / E9050). NOT the #34
        # design doc: that reasoned correctly that no NEW Article I text is
        # required, but a code still needs a home a developer can follow, and a
        # drafted design is not one. The conformance ratchet caught the swap.
        None,
        "I.N",
    ),
    # #36a read-path containment. Paths a manifest names, and files a module's
    # source directories contain, were resolved but never BOUNDED — so a
    # manifest could steer a read anywhere on disk, into the translation unit or
    # into a diagnostic. Three surfaces: `nativeSources`, the `.ev` glob, and the
    # native `*.cpp`/`*.c`/`*.hpp` globs.
    #
    # NOT a `..` ban: `"path": "../../evTest"` is the standard module-test
    # pattern, so the rule is about the RESOLVED LOCATION, never the spelling.
    # An upward `../` landing back inside the module is fine; a plain-looking
    # name that is a symlink out of it is not.
    #
    # Zero migration cost, measured: a sweep of 1,236 module manifests found no
    # legitimate path contained out, so no module's compilation changes.
    9052: ErrorMessage(
        9052,
        "major",
        "module:read-escapes-module-root",
        "source path escapes the module folder",
        '// myLib.json: "nativeSources": ["../../../secret.cpp"]',
        "// Keep every source inside the module folder — vendor the file in\n"
        "// rather than pointing outside it",
        # I.N, for the same reason E9051 anchors there: the manifest's home, and
        # the anchor every sibling manifest diagnostic uses. §I.N (b.i) states
        # the rule this code enforces.
        None,
        "I.N",
    ),
    # #36b read-path containment, Phase 2. Phase 1 (E9052) bounds what a module
    # reads of ITSELF; this bounds where it may say its DEPENDENCIES live. A dep
    # `path` was resolved but never bounded, and everything downstream of that one
    # value is a read: the dep's manifest, its .headers, its .evir sidecar, and
    # the -I include dirs handed to clang.
    #
    # A SEPARATE code from E9052 because the remedy differs. Phase 1 says "move
    # the file inside the module folder"; here the file is a whole dependency that
    # legitimately lives elsewhere, and the fix is to install it so it resolves by
    # name — which is what the catalog contract's one-remedy-per-code rule is for.
    #
    # Three roots, not one: the module itself, the library directory, and the
    # project. Grounded in epm's resolver, whose four candidate locations all sit
    # under the project root (the package cache included — it defaults to the
    # project-local ./.epm/packages).
    # Category area is `module:`, matching E9002 (`module:dependency-not-found`)
    # and the other 47 codes in this family. Not `dependency:` — that would be
    # the only one in the catalog, and the fix-triage ledger classifies by area,
    # so it would land UNTRIAGED instead of STRUCTURAL ("no source span to edit"),
    # which is the honest class for a manifest diagnostic.
    9053: ErrorMessage(
        9053,
        "major",
        "module:dependency-path-escapes-project",
        "dependency path escapes the project",
        '// myLib.json: { "name": "Other", "path": "/etc" }',
        "// Install the dependency so it resolves by name, or move it\n"
        "// inside the project — a sibling path like ../evTest is fine",
        # I.N, with the rule stated at I.N (b.ii). Same home as every sibling
        # manifest diagnostic (E9003 / E9044 / E9050 / E9051 / E9052).
        None,
        "I.N",
    ),
    # The emit target the build was asked for does not exist. `llvm` is RESERVED
    # (strict LLVM policy, compiler stage restructure D11: a target the compiler
    # cannot honour is an error, never a silent fallback to C++); an unknown
    # EV_EMIT value lands here too. Location-less, like E9024: the fault is in
    # how the compiler was invoked, not in any `.ev` file. Fired by
    # driver/emit_target.require_available_emit_target.
    9054: ErrorMessage(
        9054,
        "major",
        "module:emit-target-unavailable",
        "the selected emit target is not available",
        "// evc --emit=llvm myModule   (the LLVM emitter does not exist yet)",
        "// Build with the C++ emitter: evc --emit=cxx myModule,\n"
        "// or leave --emit off (and EV_EMIT unset) for the default",
        None,
        "I.N",
    ),
    # ── 2135-2149  the `binary` octet's own rules (I.D.i) ──────────────────────
    # An octet is a BIT PATTERN, not a number. Assignment, `+`/`-` (an offset
    # within the octet space), the keyword bitwise operators and comparison are
    # defined on it; nothing else is. 2135-2137 shipped as WARNINGS on 2026-08-29
    # so the corpus could be measured; they became ERRORS on 2026-09-08 (Brian,
    # Phase 4c of the literal-typing design) together with the five codes that
    # follow them — the code NUMBERS did not move, so every battery case written
    # against the warnings stayed valid.
    2135: ErrorMessage(
        2135,
        "error",
        "octet:scaling",
        "an octet has no multiplication, division, remainder or power",
        "binary b = 0x0C\n    binary scaled = b * 0x02      // an octet is not a magnitude",
        "uint32 scaled = (b INTO uint32) * 2   // widen to a number, then scale",
        None,
        "I.D.i",
    ),
    2136: ErrorMessage(
        2136,
        "error",
        "octet:decimal-literal",
        "an octet is written in hex or binary, not decimal",
        "binary flag = 195                    // 195 says how MUCH",
        "binary flag = 0xC3                   // 0xC3 says WHICH BITS (a bare 0 is allowed: 0 == 0x0)",
        None,
        "I.D.i",
    ),
    2137: ErrorMessage(
        2137,
        "error",
        "octet:shift-count-width",
        "the shift count on an octet must be uint8",
        "int32 n = 4\n    binary lo = b RSHIFT n        // count is int32",
        "uint8 n = 4  →  binary lo = b RSHIFT n   // a count is a uint8 quantity",
        None,
        "I.D.i",
    ),
    # The five refusals of 2026-09-08, each a sentence a developer can act on
    # rather than the generic E10096/E2002 that used to answer for an octet:
    #   2139  an octet is not a NUMBER      — implicit widening out, arithmetic
    #                                         against a non-integer, unary minus
    #   2144  an octet is not a COUNTER     — FOR counter/start/bound/step, index
    #   2145  a number is not an OCTET      — implicit narrowing in (AS / INTO)
    #   2147  a literal that fits no octet  — outside 0x00..0xFF beside/into one
    #   2149  an octet has no TRUTH value   — IF b, NOT b, boolean x = b
    2139: ErrorMessage(
        2139,
        "error",
        "octet:not-a-number",
        "an octet is not a number — convert it with INTO",
        "binary b = 0xC3\n    int32 n = b                    // an octet silently became a number",
        "int32 n = (b INTO uint32)      // say which number the bits are read as",
        None,
        "I.D.i",
    ),
    # Phase 8, 2026-09-18 — GENERALIZED from the octet to "an octet or a code
    # point". Brian's char ruling B3: a `char` in a counter or index position is
    # the same refusal for the same reason (counting asks what a value is WORTH,
    # and neither a bit pattern nor a code point is worth anything), so one code
    # states one rule and the text names both.
    # Phase 8 family #3 (2026-09-19) — GENERALIZED a FOURTH time, to add the
    # FLOAT in an INDEX position (Brian's ruling R7a). `xs[f]` asks what sits 2.5
    # elements into an array; C++ answers by truncating toward zero in silence.
    # A float is no more an index than a boolean is, and the reason is the one
    # this code has always given: an index asks WHICH POSITION, and only a whole
    # number names one. The FOR-bound position stays E4014's (see its entry).
    2144: ErrorMessage(
        2144,
        "error",
        "octet:not-a-counter",
        "only an integer can be a counter or an index",
        "binary n = 0x10\n    FOR i = 0 UNTIL n { }           // an octet as a loop bound\n"
        "    char c = 'a'\n    FOR i = 0 UNTIL c { }           // a code point as a loop bound\n"
        "    boolean f = TRUE\n    int32 v = xs[f]                 // a boolean as a subscript\n"
        "    float64 r = 2.5\n    int32 w = xs[r]                 // 2.5 elements in?",
        "FOR b IN bytes { }             // or LOOP b IN bytes WITH INDEX i\n"
        "    int32 v = xs[0]            // say which position you mean\n"
        "    int32 w = xs[r AS int32]   // say how the float becomes a position",
        None,
        "I.D.i",
    ),
    2145: ErrorMessage(
        2145,
        "error",
        "octet:number-is-not-an-octet",
        "a number is not an octet — convert with AS or INTO",
        "uint8 n = 7\n    binary b = n                   // a number silently became an octet",
        "binary b = n INTO binary       // uint8/int8/char8 are total; wider integers take AS",
        None,
        "I.D.i",
    ),
    # ── 2146  a type ARGUMENT must carry the constraints its slot requires ────
    #
    # A parametric class that FORWARDS one of its own type parameters into
    # another parametric type must constrain it at least as tightly as the
    # receiving slot does. `Set[V,H]` stores a `ChainedHashDictionary[V, int64,
    # H]`, so Set's `V` lands in the dictionary's `K` slot — and CHD requires
    # `K IS (Cloneable AND Hashable AND Equatable[K] AND Comparable[K])`. While
    # Set asked less of `V` than that, the shortfall was invisible at Set's
    # declaration and surfaced only when a concrete instantiation reached clang,
    # inside a template, pointing at the KERNEL rather than at the mismatch.
    #
    # The rule is implication over the OR-of-ANDs: every alternative the caller
    # admits must satisfy at least one alternative the callee accepts.
    2146: ErrorMessage(
        2146,
        "major",
        "template:argument-constraint-too-weak",
        "a forwarded type parameter is constrained less tightly than its slot requires",
        # A SELF-CONTAINED PAIR. The first draft showed `Set[V]` holding a
        # `ChainedHashDictionary[V, int64, H]` — faithful to the kernel case, but
        # `H` is undeclared in the snippet, so a reader copying it meets a
        # DIFFERENT diagnostic. An example that does not compile as shown teaches
        # the wrong lesson twice.
        "TEMPLATE: GIVEN TYPE T IS Cloneable:\n"
        "CLASS Basket[T] { PRIVATE Bin[T] holder }"
        "    // Bin requires T IS (Cloneable AND Comparable[T])",
        "TEMPLATE: GIVEN TYPE T IS (Cloneable AND Comparable[T]):"
        "    // match what the slot requires",
        None,
        "I.K",
    ),
    2147: ErrorMessage(
        2147,
        "error",
        "octet:literal-does-not-fit",
        "this literal fits no octet (0x00 through 0xFF)",
        "binary b = 0x1FF               // nine bits",
        "binary b = 0xFF                // or widen the slot: uint16 w = 0x1FF",
        None,
        "I.D.i",
    ),
    2151: ErrorMessage(
        2151,
        "error",
        "char:does-not-fit",
        "this code point leaves the declared char width",
        "char8 a = 'x' + 200               // past 0xFF\n    char8 c = 'ç'                     // two UTF-8 units, not one",
        "char16 a = 'x' + 200              // or widen the slot\n    char b = '\\U0010FFFF' - 1        // or stay inside the range",
        None,
        "I.D.i",
    ),
    # ── 2152  a boolean is not a number (I.D.i(b.iii), Brian 2026-09-19) ─────
    # Phase 8 family #4. The boolean matrix admitted `boolean + <any integer or
    # float>` in all three slots, and `boolean r = i32 + i64` besides — both
    # halves of one hole: a truth value has no magnitude, so it can neither be
    # an operand of arithmetic nor the slot an arithmetic result lands in. A NEW
    # code rather than a generalization of E2139/E2150: those two send the
    # reader to `INTO`, and there is no door out of a boolean — the remedy is to
    # say what was being counted or tested, which is a different sentence.
    # `^` keeps E2084 and `&+ &- &*` keep E2134 (both already refuse a
    # non-numeric operand, and two codes for one operand would double-report).
    2152: ErrorMessage(
        2152,
        "error",
        "boolean:not-a-number",
        "a boolean is not a number",
        "boolean ok = TRUE\n    int32 n = ok + 1                // TRUE is not 1\n"
        "    boolean r = a + b               // an arithmetic result is not a truth value",
        "IF ok THEN { n = n + 1 }       // count what you meant to count\n"
        "    boolean r = (a + b) != 0       // say what you are testing",
        None,
        "I.D.i",
    ),
    2150: ErrorMessage(
        2150,
        "error",
        "char:not-a-number",
        "a code point is not a number",
        "char c = 'a'\n    char32 n = c * 2               // a code point multiplied",
        "char32 n = c + 1               // offset: still a code point\n    int32 d = c - 'a'              // distance: how far apart, in code points",
        None,
        "I.D.i",
    ),
    # Phase 8, 2026-09-18 — GENERALIZED from the octet to "an octet or a code
    # point" (Brian's char ruling B3). `IF c THEN` asks which code point counts
    # as true, which is the same unanswerable question `IF b THEN` asks.
    2149: ErrorMessage(
        2149,
        "error",
        "value:not-a-truth-value",
        "a condition must be a boolean",
        'int32 count = 0\n    IF count THEN { }              // which integer is "true"?\n'
        "    float32 f = 0.0\n    IF f THEN { }                  // and which float?\n"
        '    binary b = 0x00\n    IF b THEN { }                  // which bits would be "true"?',
        "IF count != 0 THEN { }         // say what you are testing",
        None,
        "I.D.i",
        None,
        situations={
            "plain_method": "this call returns a value, not a boolean or pipe",
            "not_operand": "only a boolean has a truth value to invert",
            "logical_operand": "AND, OR and XOR join booleans only",
        },
    ),
}


# ── Warnings (codes 8001, 10001–10099) ────────────────────────────────────────

# ── Lint-only advisory warnings (linter-design.md "build = errors only") ──────
# These style/idiom advisories are produced by CORE analyzer passes (so they
# share the build's symbol/type tables), but they are *advice*, not defects —
# emitting them on every normal build was the "embarrassing warning volume" a
# fresh clone hit. CES suppresses them in a normal build and surfaces them only
# under `envzn lint` (--lint). They still fire in the pass-unit harness (which
# routes through the ValueError path, not report_warning) and under the battery
# `invoke: lint` mode. NOTE: W10025 is included because "field set in INIT,
# never written again" describes the immutable-by-default norm — it nagged ~every
# field. (Lint-only proved insufficient once the LSP surfaced it continuously;
# it is ALSO in STRICT_ONLY_WARNINGS below, so it now needs --lint-strict.)
# The load-bearing usage warnings W10002 (unused local) / W10005 (unused
# param) and the memory advisories (W10086/W10092) deliberately stay build-time.
LINT_ONLY_WARNINGS: frozenset[int] = frozenset(
    {
        10011,  # complex-condition
        10015,  # loop-nesting
        10017,  # boolean-parameter
        10019,  # constant-in-loop
        10020,  # single-element-collection
        10025,  # field-never-written (immutable-by-default norm)
        10026,  # naming-convention
        10027,  # method-naming
        10038,  # interface-single-method
        10039,  # field-never-read
        10040,  # large-class
    }
)


# ── Strict-tier advisories (`envzn lint --lint-strict`) ───────────────────────
# A SECOND axis on top of LINT_ONLY_WARNINGS, and deliberately NOT `--strict`:
# that flag promotes warn/info → error (severity + exit code, linter-design.md
# §2 table) and says nothing about which checks run. This set is the reverse —
# it widens COVERAGE and leaves severity alone.
#
# Membership test: "is this a defect, or is this an opinion?" Everything here is
# a house-style preference a reasonable author can decline. They were quiet
# enough in terminal output to tolerate; the LSP made them permanent editor
# furniture, which is what forced the split (the 29 operator-method W10027s were
# a plain bug, fixed at the fire site — these are the residue that is not).
#
# A manifest override still wins in BOTH directions: `{"W10027": "warn"}` opts a
# module back in without --lint-strict, and `"off"` suppresses it even with.
STRICT_ONLY_WARNINGS: frozenset[int] = frozenset(
    {
        10017,  # boolean-parameter (enum-instead-of-boolean is the author's call)
        10020,  # single-element-collection — see below
        10025,  # field-never-written — see below; the straggler from the same batch
        10026,  # naming-convention
        10027,  # method-naming  (snake_case: std::string parity, Ryu ports)
        10038,  # interface-single-method
        10040,  # large-class
    }
)
# W10020 joined 2026-08-10. A one-element array literal is not a smell: wrapping
# a scalar so it can be handed to an array-taking API is ordinary, correct code —
# `CharWidthConverter` builds `char32[] cps = [cp]` precisely to call
# `UTFCodec.encodeToUTF8`, which takes a code-point ARRAY. Nothing distinguishes
# that from "should have been a scalar", so the rule cannot be made accurate; it
# can only be made quiet. It reached the editor on correct kernel code AND printed
# a correction in syntax that does not parse, which is how it sent a reader
# hunting for a bug that was never there.
#
# W10017 joined 2026-08-10. "Take an enum instead of a boolean parameter" is a
# DESIGN decision belonging to the author of the signature, not a defect the
# compiler can adjudicate: a boolean parameter is the right shape whenever the
# argument really is a two-state predicate, and the enum only pays off when the
# call site would otherwise read as a bare `TRUE`. Same LSP economics as the
# rest of this set — 35 fires across the kernel alone, permanently squiggled.
#
# W10025 joined 2026-08-10, for the reason that created this set rather than a
# new one. "Field set in INIT, never written again" is not a smell in Envzn — it
# is the immutable-by-default norm (fields are private + immutable unless
# declared otherwise), so the check fires on the RECOMMENDED state and points
# the wrong way. Being lint-only already kept it out of builds and it was
# tolerable in terminal output; the LSP then made it permanent editor furniture
# on very nearly every field, which is precisely the failure this tier exists to
# stop. Note the contrast with its sibling W10039 (field-never-READ), which
# stays at ordinary lint level: a field nobody reads is dead state, a real
# defect. Never-written is an opinion; never-read is not.


WARNING_MESSAGES: dict[int, ErrorMessage] = {
    # ── 2146  Fixed-width 64-bit LOAD out-param (warn) ────────────────────────
    # A 64-bit FIXED-WIDTH out-param is a portability trap, and the compiler
    # cannot prove it wrong: it never sees the C prototype (a FOREIGN BIND emits
    # no C++ signature — clang does the real type-check against the module's
    # headers). So this is a SMELL rule, not a mismatch check. It fires because
    # `int64`/`uint64` lower to `long long` flavours while C's `size_t`/`long`
    # are `long` flavours — same width, different type — and which one happens
    # to match FLIPS between macOS and Linux. A binding written the wrong way
    # therefore compiles on one target and fails on the other, surfacing as a
    # raw clang error rather than a located Envzn diagnostic. The 32-bit case is
    # NOT flagged: `uint32_t` is `unsigned int` on every supported target, so
    # that identity is stable. See I.D.x.
    2146: ErrorMessage(
        2146,
        "warn",
        "foreign:fixed-width-out-param",
        "64-bit fixed-width out-param is platform-dependent",
        "FOREIGN BIND f(LOAD uint64[] n)",
        "FOREIGN BIND f(LOAD C.size_t n)   // or C.long / C.ssize_t",
        None,
        "I.D",
    ),
    # ── 2067  Return-slot-unused (info; demoted from error 2026-05-14) ────────
    # Was a hard error (E2067) under 1.x's comma-multi-return discipline.
    # Pipe-XOR returns intentionally leave most slots unreferenced — the
    # populated slot is named in `RETURN (slot)` and the rest default
    # (STATUS→SUCCESS, class→EMPTY, primitives→zero). Demoted to info
    # so pipe-XOR shapes compile cleanly; the message still surfaces as
    # a style nudge for comma-multi-returns where the dev probably meant
    # to use the slot.
    2067: ErrorMessage(
        2067,
        "info",
        "type:return-slot-unused",
        "named return slot is never referenced",
        "METHOD foo() RETURNS (V value, STATUS status) {\n    V v, STATUS s := bar()\n    RETURN (v, s)\n}",
        "METHOD foo() RETURNS (V value, STATUS status) {\n    value, status := bar()\n    RETURN (value, status)\n}",
        None,
        "I.K",
    ),
    # ── 4106 / 4108  V1 Part H — structured-concurrency scope contract ────────
    # E4106 fires on every DETACHED CONCURRENT { … } use. The form is the
    # deliberate escape hatch from the structured-scope contract; the
    # analyzer surfaces every site for review rather than silently allowing.
    # E4108 fires on un-yielding tight CPU loops inside CONCURRENT bodies —
    # the task can't observe cancellation. Lands behind the full capture
    # analysis in H.4.
    4106: ErrorMessage(
        4106,
        "warning",
        "concurrency:detached-scope-review",
        "DETACHED CONCURRENT used (prefer widening the scope)",
        "DETACHED CONCURRENT { backgroundHealthCheck() }",
        "// Prefer wrapping the long-lived work in a wider CONCURRENT scope\n// that survives as long as the work needs to.",
        "(Y) Reviewed, continue / (N) Stop so I can fix it / (X) Exit",
        "I.L",
    ),
    4108: ErrorMessage(
        4108,
        "warning",
        "concurrency:hot-loop-no-yield",
        "tight CONCURRENT loop has no cancellation check",
        "CONCURRENT {\n    WHILE TRUE { compute() }      // never yields\n}",
        "CONCURRENT {\n    WHILE NOT currentTask->isCancelled() { compute() }\n}",
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.L",
    ),
    # ── 7020  Missing OVERRIDE (warning per I.K.vi(c)) ────────────────────────
    7020: ErrorMessage(
        7020,
        "warning",
        "method:missing-override",
        "method reimplements a concrete parent method but lacks OVERRIDE",
        "CLASS Dog EXTENDS Animal { METHOD speak() { } }  // Animal.speak() is concrete",
        "CLASS Dog EXTENDS Animal { OVERRIDE METHOD speak() { } }",
        "(Y) Add OVERRIDE later / (N) Stop so I can fix it / (X) Exit",
        "I.K",
    ),
    # ── 8001  String concatenation (was already here) ─────────────────────────
    8001: ErrorMessage(
        8001,
        "warning",
        "style:string-concatenation",
        "String '+' concatenation is non-idiomatic; prefer ->format()",
        'String msg = "hello" + " " + name',
        'String msg := ("hello $1")->format(name)',
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.D",
    ),
    # ── 9059  the manifest "entrypoint" key in a short form (Part E) ──────────
    9059: ErrorMessage(
        9059,
        "warning",
        "module:entrypoint-not-fully-qualified",
        "write the entry point in full: <module>::<Class>::start",
        '// "entrypoint": "Main"',
        '// "entrypoint": "app::Main::start"',
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.N",
    ),
    # ── 10001–10099  Style Warnings ────────────────────────────────────────────
    # 10001 — SUPERSEDED 2026-06-27 by the `envzn lint` empty-block family
    # (W10060–W10067, analyze/empty_block_diagnostics.py). No longer fired:
    # the 9 parser fire sites were removed so empty-block detection lives in
    # the analyzer (lint-only) per the phase-responsibility contract. Entry
    # kept reserved so the integer is not re-issued.
    10001: ErrorMessage(
        10001,
        "warning",
        "style:empty-block",
        "Empty method body",
        "METHOD run() { }",
        "METHOD run() { /* TODO: implement */ }",
        "(Y) Noted, continue / (N) Stop so I can fill it in / (X) Exit",
        "I.K",
    ),
    10002: ErrorMessage(
        10002,
        "warning",
        "style:unused-variable",
        "Local variable declared but never used",
        "int32 unused = compute()",
        "// Remove the declaration or use the value",
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "ENVZN_USER_GUIDE.md III.B",
        options=(
            "Remove the declaration",
            "Use the value",
        ),
    ),
    # 10003 — SUPERSEDED 2026-06-27 by E4001 (analyze/unreachable_diagnostics.py),
    # which fires as a build error over the full terminator set. No longer fired
    # (the parser site was removed). Entry kept reserved.
    10003: ErrorMessage(
        10003,
        "warning",
        "style:dead-code",
        "dead code after RETURN",
        'RETURN 0\nprint("done")',
        'print("done")\nRETURN 0',
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.H",
    ),
    10004: ErrorMessage(
        10004,
        "warning",
        "style:missing-default",
        "GROUP MATCH has no DEFAULT clause",
        "MATCH status { WHEN SUCCESS: { } WHEN FAILURE: { } }",
        'MATCH status { WHEN SUCCESS: { } WHEN FAILURE: { } DEFAULT: { log("unhandled") } }',
        "(Y) Noted, continue / (N) Stop so I can add DEFAULT / (X) Exit",
        "I.H",
    ),
    10005: ErrorMessage(
        10005,
        "warning",
        "style:unused-param",
        "method parameter is never used",
        'METHOD run(int32 unused) { print("hi") }',
        "// Remove the parameter or use it",
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.K",
        options=(
            "Remove the parameter",
            "Use it",
        ),
    ),
    10006: ErrorMessage(
        10006,
        "warning",
        "style:boolean-tautology",
        "boolean expression is always true or false",
        "bool ok = (5 > 0)  // always true",
        "bool ok = (x > threshold)",
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.H",
    ),
    10007: ErrorMessage(
        10007,
        "warning",
        "style:large-param-list",
        "method has more than 7 parameters",
        "METHOD run(int32 a, String b, int32 c, float64 d, bool e, int32 f, String g, int32 h)",
        "STRUCT RunConfig { int32 a\n  String b\n  ... }\nMETHOD run(RunConfig cfg)",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.K",
    ),
    10008: ErrorMessage(
        10008,
        "warning",
        "style:very-long-method",
        "method body exceeds 100 lines",
        "METHOD process() { ... 120 lines ... }",
        "// Extract logical steps into helper methods",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.K",
    ),
    10009: ErrorMessage(
        10009,
        "warning",
        "style:dict-lookup-unchecked",
        "Dictionary->lookup() STATUS must be checked",
        'String val, s := myDict->lookup("key")  // s never inspected',
        'STATUS s\nString val, s := myDict->lookup("key")\nMATCH s { WHEN SUCCESS: { ... } WHEN FAILURE(msg): { ... } }',
        "(Y) Noted, continue / (N) Stop so I can add a check / (X) Exit",
        "I.J",
    ),
    10010: ErrorMessage(
        10010,
        "warning",
        "style:deprecated-feature",
        "deprecated language feature — see replacement",
        "",
        "// See DEPRECATED note for guidance",
        "(Y) Noted, continue / (N) Stop so I can update / (X) Exit",
        "I.A",
    ),
    10011: ErrorMessage(
        10011,
        "warning",
        "style:complex-condition",
        "complex conditional has more than 3 clauses",
        "IF a AND b AND c AND d { }",
        "boolean ready = .isReady(a, b, c, d)\nIF ready THEN { }",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.H",
    ),
    10012: ErrorMessage(
        10012,
        "warning",
        "style:enum-match-non-exhaustive",
        "Enum MATCH does not cover all cases",
        "MATCH color { WHEN RED: { } WHEN GREEN: { } }  // BLUE unhandled",
        "MATCH color { WHEN RED: { } WHEN GREEN: { } WHEN BLUE: { } }",
        "(Y) Noted, continue / (N) Stop so I can add missing cases / (X) Exit",
        "I.H",
    ),
    10013: ErrorMessage(
        10013,
        "warning",
        "style:empty-catch",
        "Empty RECOVER block silently swallows errors",
        "RECOVER (FileNotFoundError e) { }",
        "RECOVER (FileNotFoundError e) { log(e.message) }",
        "(Y) Noted, continue / (N) Stop so I can handle it / (X) Exit",
        "I.M",
    ),
    # RESERVED / NOT YET ENFORCED (no fire site) — see the note at code 7021.
    10014: ErrorMessage(
        10014,
        "warning",
        "style:return-value-ignored",
        "return value silently discarded",
        "obj->parse(data)",
        "$? := obj->parse(data)  // explicit discard",
        "(Y) Noted, continue / (N) Stop so I can handle the return value / (X) Exit",
        "I.M",
    ),
    10015: ErrorMessage(
        10015,
        "warning",
        "style:loop-nesting",
        "loop nesting exceeds 3 levels",
        "FOR i = 0 TO n { FOR j = 0 TO n { FOR k = 0 TO n { FOR l = 0 TO n { } } } }",
        "// Extract inner loops into helper METHOD",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.H",
    ),
    10016: ErrorMessage(
        10016,
        "warning",
        "style:magic-number",
        "magic number in expression",
        "int32 timeout = 86400",
        "int32 SECONDS_PER_DAY = 86400\nint32 timeout = SECONDS_PER_DAY",
        "(Y) Noted, continue / (N) Stop so I can name the constant / (X) Exit",
        "ENVZN_USER_GUIDE.md III.B",
    ),
    10017: ErrorMessage(
        10017,
        "warning",
        "style:boolean-parameter",
        "boolean parameter suggests two different behaviours",
        "METHOD process(bool isStrict) { }",
        "ENUM ProcessMode { STRICT, LENIENT }\nMETHOD process(ProcessMode mode) { }",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.K",
    ),
    10018: ErrorMessage(
        10018,
        "warning",
        "style:redundant-not",
        "double negation (NOT NOT) is redundant",
        "bool ok = NOT NOT isValid",
        "bool ok = isValid",
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.H",
        fixable=True,
    ),
    10019: ErrorMessage(
        10019,
        "warning",
        "style:constant-in-loop",
        "Constant expression in loop condition",
        "WHILE TRUE DO { }",
        "REPEAT { }        // the bare infinite loop — say it, do not spell it TRUE",
        "(Y) Noted, continue / (N) Stop so I can fix it / (X) Exit",
        "I.H",
        options=(
            "Use a meaningful loop condition",
            "`BREAK` with a conditional inside",
        ),
    ),
    10020: ErrorMessage(
        10020,
        "warning",
        "style:single-element-collection",
        "Collection initialized with a single element",
        # Brackets, not braces: an array literal is `[...]` (I.J, Article III
        # `array_literal`). The old `{42}` example did not parse — E1009 — so a
        # warning on CORRECT code printed a "correction" in syntax the language
        # rejects, and sent the reader hunting for a bug in their own source.
        "int32[] values = [42]",
        "int32 value = 42  // or keep as array if more elements expected",
        "(Y) Noted, continue / (N) Stop so I can reconsider / (X) Exit",
        "I.J",
    ),
    # 10021 — RETIRED 2026-08-02 (I.H.v.a.i, MATCH closed-set rule).
    # Counted WHEN arms against a DEFAULT that no longer exists.
    10022: ErrorMessage(
        10022,
        "warning",
        "style:method-length",
        "method body exceeds 50 lines",
        "METHOD process() { ... 80 lines ... }",
        "METHOD process() { step1()\n  step2()\n  step3() }",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.K",
    ),
    10023: ErrorMessage(
        10023,
        "warning",
        "style:nested-lambda",
        "nested lambda — extract into a method",
        "items->map(LAMBDA x: items2->filter(LAMBDA y: x == y))",
        "// Extract inner lambda to METHOD isMatch(x, y)",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.F",
    ),
    10024: ErrorMessage(
        10024,
        "warning",
        "style:redundant-override",
        "OVERRIDE body is identical to the parent",
        "OVERRIDE METHOD run() { SUPER->run() }",
        "// Remove override; parent implementation is already used",
        "(Y) Noted, continue / (N) Stop so I can check / (X) Exit",
        "I.K",
    ),
    10025: ErrorMessage(
        10025,
        "warning",
        "style:field-never-written",
        "field set in INIT, never written again",
        "int32 capacity = 10  // never changed after init",
        "// This field behaves like a constant; document that it is immutable",
        "(Y) Noted, continue / (N) Stop so I can review / (X) Exit",
        "I.K",
    ),
    10026: ErrorMessage(
        10026,
        "warning",
        "style:naming-convention",
        "type names should use PascalCase",
        "CLASS my_class { }",
        "CLASS MyClass { }",
        "(Y) Noted, continue / (N) Stop so I can rename / (X) Exit",
        "I.D.ix",
    ),
    10027: ErrorMessage(
        10027,
        "warning",
        "style:method-naming",
        "method name should be a camelCase verb",
        "METHOD data_process() { }",
        "METHOD processData() { }",
        "(Y) Noted, continue / (N) Stop so I can rename / (X) Exit",
        "ENVZN_USER_GUIDE.md III.B",
    ),
    10028: ErrorMessage(
        10028,
        "info",
        "style:abbreviated-name",
        "(retired) abbreviated-name style nag",
        "int32 x, y, z = compute()",
        "int32 width, height, depth = compute()",
        None,  # info-level: no interactive prompt
        "ENVZN_USER_GUIDE.md III.B",
    ),
    10029: ErrorMessage(
        10029,
        "warning",
        "style:missing-return-type",
        "method has no RETURNS annotation",
        "METHOD getCount() { RETURN count }",
        "METHOD getCount() RETURNS (int32 n) { RETURN count }",
        "(Y) Noted, continue / (N) Stop so I can annotate / (X) Exit",
        "I.K",
    ),
    10030: ErrorMessage(
        10030,
        "warning",
        "style:method-chaining",
        "long method chain (4+ calls)",
        "result = a->b()->c()->d()->e()",
        "Intermediate mid = a->b()->c()\nresult = mid->d()->e()",
        "(Y) Noted, continue / (N) Stop so I can break it up / (X) Exit",
        "I.K",
    ),
    10031: ErrorMessage(
        10031,
        "warning",
        "style:resource-no-cleanup",
        "resource-opening class has no CLEANUP block",
        "CLASS FileWrapper { METHOD open() { handle = openFile() } }",
        "CLASS FileWrapper { METHOD open() { handle = openFile() } CLEANUP { handle->close() } }",
        "(Y) Noted, continue / (N) Stop so I can add CLEANUP / (X) Exit",
        "I.I",
    ),
    10032: ErrorMessage(
        10032,
        "warning",
        "style:redundant-type",
        "type annotation restates the right-hand side",
        "int32 x: int32 = 5",
        "int32 x = 5",
        "(Y) Noted, continue / (N) Stop so I can clean it up / (X) Exit",
        "I.E",
    ),
    # 10033 — RETIRED 2026-10-28 (translate REQUEST_remove_coalesce.md).
    # It flagged `??` beside IS VALID; with `??` gone there is one style.
    # Code is available for reuse.
    10034: ErrorMessage(
        10034,
        "warning",
        "style:file-name-convention",
        "file name does not match declared type",
        "// myClass.ev contains CLASS MyClass",
        "// Rename file to MyClass.ev",
        "(Y) Noted, continue / (N) Stop so I can rename / (X) Exit",
        "I.N",
    ),
    10035: ErrorMessage(
        10035,
        "warning",
        "style:status-unchecked",
        "STATUS assigned but never checked",
        "STATUS s = doWork()\n// s is never tested",
        "STATUS s = doWork()\nIF s IS FAILURE { handleError() }",
        "(Y) Noted, continue / (N) Stop so I can add the check / (X) Exit",
        "I.M",
    ),
    10036: ErrorMessage(
        10036,
        "warning",
        "style:cleanup-in-method",
        "Resource cleanup done manually in a method",
        "METHOD run() { File f = open()\n  // ... work ...\n  f->close() }",
        "CLASS FileUser { File f\n  CLEANUP { f->close() } }",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.I",
    ),
    10037: ErrorMessage(
        10037,
        "warning",
        "style:format-string-concat",
        "String concatenates more than 3 literals",
        'String msg = "Part " + part + " of " + total + " complete"',
        'String msg := ("Part $1 of $2 complete")->format(part, total)',
        "(Y) Noted, continue / (N) Stop so I can use format() / (X) Exit",
        "I.D",
    ),
    10038: ErrorMessage(
        10038,
        "info",
        "style:interface-single-method",
        "Interface declares only one method",
        "INTERFACE Runnable { METHOD run() }",
        "// Consider if this interface will grow; single-method interfaces are sometimes fine",
        "(Y) Noted, continue / (N) Stop so I can reconsider / (X) Exit",
        "I.K",
    ),
    10039: ErrorMessage(
        10039,
        "warning",
        "style:field-never-read",
        "field written in INIT but never read",
        "CLASS Config { int32 timeout = 30 }  // timeout never read",
        "// Remove the field or use it",
        "(Y) Noted, continue / (N) Stop so I can check / (X) Exit",
        "I.K",
        options=(
            "Remove the field",
            "Use it",
        ),
    ),
    10040: ErrorMessage(
        10040,
        "warning",
        "style:large-class",
        "Class has more than 20 methods",
        "CLASS Processor { /* 25 methods */ }",
        "// Extract sub-responsibilities: Parser, Emitter, Analyzer as separate classes",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.K",
    ),
    # W10041 — RETIRED 2026-05-25. The new enum-value rules (implicit case
    # takes previous_value + 1; explicit values may appear at any position;
    # duplicates allowed; first implicit case = 1) make "mixed raw values"
    # well-defined rather than a warning condition. The catalog entry is
    # left in place (with no firing site) to preserve the code-space.
    10041: ErrorMessage(
        10041,
        "warning",
        "style:enum-raw-values-mixed",
        "(retired) enum mixed-raw-values warning",
        "ENUM Status { OK = 200, ERR }",
        "ENUM Status { OK = 200, ERR = 500 }",
        "(Y) Noted, continue / (N) Stop / (X) Exit",
        "I.K",
    ),
    10042: ErrorMessage(
        10042,
        "warning",
        "style:catch-and-rethrow",
        "RECOVER immediately re-PANICs without modification",
        "RECOVER (FileNotFoundError e) { PANIC e }",
        "// Let the error propagate naturally; remove the TRY/RECOVER",
        "(Y) Noted, continue / (N) Stop so I can clean it up / (X) Exit",
        "I.M",
    ),
    10043: ErrorMessage(
        10043,
        "warning",
        "style:group-single-member",
        "GROUP has only one member type",
        "GROUP Result { SuccessData }",
        "// Use SuccessData directly; GROUP needs 2+ variants to be useful",
        "(Y) Noted, continue / (N) Stop so I can reconsider / (X) Exit",
        "I.K",
    ),
    10044: ErrorMessage(
        10044,
        "warning",
        "style:deep-inheritance",
        "Inheritance chain is 4+ levels deep",
        "CLASS D EXTENDS C  // C extends B, B extends A",
        "// Consider flattening via composition or interfaces",
        "(Y) Noted, continue / (N) Stop so I can reconsider / (X) Exit",
        "I.K",
        options=(
            "Flatten via composition",
            "Use interfaces",
        ),
    ),
    10045: ErrorMessage(
        10045,
        "warning",
        "style:lambda-complex-body",
        "lambda block body exceeds 10 lines",
        "items->map(LAMBDA(x) { /* 15 lines */ })",
        "items->map(LAMBDA x: transform(x))\nMETHOD transform(T x) RETURNS (T result) { /* 15 lines */ }",
        "(Y) Noted, continue / (N) Stop so I can extract it / (X) Exit",
        "I.F",
    ),
    # 10046 — RETIRED 2026-08-02 (I.H.v.a.i, MATCH closed-set rule).
    # `WHEN EMPTY:` was removed, so an empty one cannot occur.
    10047: ErrorMessage(
        10047,
        "warning",
        "type:fixed-array-size-large",
        "Fixed-size array bound exceeds 1024",
        "Token[2048] tokens",
        "Token[] tokens         // opaque, heap-managed\n// or keep T[N] if N is genuinely fixed and the per-instance size is acceptable",
        "(Y) Noted, continue / (N) Stop so I can switch to T[] / (X) Exit",
        "I.J",
    ),
    # 10050 — PRIVATE nested ENUM / STRUCT declared inside a CLASS body
    # but never referenced anywhere in that class's method bodies, fields,
    # INIT params, or other nested-type declarations. The nesting form is
    # for class-scoped implementation details; an unused one is dead
    # weight that should either be removed or promoted to enums.ev /
    # structs.ev if it is meant to be shared.
    10050: ErrorMessage(
        10050,
        "warning",
        "style:nested-type-unused",
        "PRIVATE nested ENUM / STRUCT never used",
        "CLASS UTFCodec { PRIVATE ENUM State { BEGIN, ERROR } /* never used */ }",
        "CLASS UTFCodec { PRIVATE ENUM State { BEGIN, ERROR } METHOD step() RETURNS State { ... } }",
        "(Y) Noted, continue / (N) Stop so I can remove the unused type / (X) Exit",
        "I.K",
    ),
    # ── 10060–10073  Lint-only advisory codes (linter-design.md §5 Tier A) ────
    # Fired ONLY by `envzn lint`'s advisory detectors (never a normal build).
    # `prompt=None` — lint findings are collected, never interactive.
    10060: ErrorMessage(
        10060,
        "warn",
        "lint:empty-block",
        "empty IF / ELSE-IF body — the branch does nothing",
        "IF (ready) THEN { } ELSE { doWork() }",
        "remove the empty branch, or fill in the intended work",
        None,
        "I.H",
    ),
    10061: ErrorMessage(
        10061,
        "warn",
        "lint:empty-block",
        "empty ELSE body — the else branch does nothing",
        "IF (ready) THEN { doWork() } ELSE { }",
        "drop the empty ELSE, or fill in the intended work",
        None,
        "I.H",
    ),
    10062: ErrorMessage(
        10062,
        "warn",
        "lint:empty-block",
        "empty loop body — the loop does nothing",
        "WHILE (more) DO { }",
        "fill in the loop body, or remove the loop",
        None,
        "I.H",
    ),
    10063: ErrorMessage(
        10063,
        "warn",
        "lint:empty-block",
        "empty MATCH arm — this case does nothing",
        "MATCH dir { WHEN NORTH: { } WHEN SOUTH: { handle() } }",
        "fill in the arm, or fold the empty case into another",
        None,
        "I.H",
    ),
    10064: ErrorMessage(
        10064,
        "warn",
        "lint:empty-block",
        "empty RECOVER body — the error is silently swallowed",
        "TRY { risky() } RECOVER (IOError e) { }",
        "handle the error (log / rethrow / recover), do not swallow it",
        None,
        "I.M",
    ),
    10065: ErrorMessage(
        10065,
        "warn",
        "lint:empty-block",
        "empty FINALLY body — the clause does nothing",
        "TRY { risky() } FINALLY { }",
        "remove the empty FINALLY, or add the cleanup it should run",
        None,
        "I.M",
    ),
    10066: ErrorMessage(
        10066,
        "warn",
        "lint:empty-block",
        "empty anonymous block — { } does nothing",
        "{ }",
        "remove the empty block",
        None,
        "I.H",
    ),
    10067: ErrorMessage(
        10067,
        "warn",
        "lint:empty-block",
        "empty method body — the method does nothing",
        "METHOD run() { }",
        "fill in the body, or remove the method if it is unused",
        None,
        "I.K",
    ),
    10068: ErrorMessage(
        10068,
        "warn",
        "lint:const-condition",
        "constant IF condition (always TRUE or always FALSE)",
        "IF (FALSE) THEN { neverRuns() }",
        "use a real condition, or remove the dead branch",
        None,
        "I.H",
    ),
    10069: ErrorMessage(
        10069,
        "warn",
        "lint:match-chain",
        "long IF/ELSE-IF chain; consider a condition-role MATCH",
        "IF a THEN {} ELSE IF b THEN {} ELSE IF c THEN {} ELSE IF d THEN {}",
        "MATCH { WHEN a: {} WHEN b: {} WHEN c: {} WHEN d: {} }",
        None,
        "I.H",
    ),
    10070: ErrorMessage(
        10070,
        "warn",
        "lint:param-mutation",
        "MODIFY method called on a class-typed value parameter (may not emit)",
        "METHOD f(Widget w) RETURNS STATUS { w->resize(2) }   // w is const-ref",
        "METHOD f(MUTABLE REFERENCE Widget w) RETURNS STATUS { w->resize(2) }",
        None,
        "I.I",
    ),
    # 10071 — string-concat lint RETIRED before shipping: the core W8001
    # (style:string-concatenation) already fires on every `String s := a + b`
    # advising ->format(), so a lint-only variant would only duplicate it.
    10071: ErrorMessage(
        10071,
        "warn",
        "lint:unused-dependency",
        "declared module dependency is never referenced",
        '{ "dependencies": [ { "name": "Logger", ... } ] }  // Logger unused',
        "remove the unused dependency from the manifest",
        None,
        "ENVZN_USER_GUIDE.md III.B",
    ),
    10085: ErrorMessage(
        10085,
        "warning",
        "style:nested-control-flow",
        "(retired) nested-IF-depth style nag",
        "IF a { IF b { IF c { } } }",
        "boolean ok = .allHold(a, b, c)\nIF ok THEN { }",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.H",
    ),
    10086: ErrorMessage(
        10086,
        "warning",
        "memory:reference-structural-advisory",
        "REFERENCE binding satisfies neither structural safety condition",
        "._ref =@ <non-structural source>",
        "._ref =@ ._ownedChain.field  // SELF-reachable",
        "(Y) Noted, continue / (N) Stop so I can refactor / (X) Exit",
        "I.I",
    ),
    10090: ErrorMessage(
        10090,
        "warning",
        "format:argument-not-formattable",
        "format() argument does not implement Formattable, so it may print [??]",
        'CLASS Person { String name }\n("name: $1")->format(somePerson)  // [??]',
        'CLASS Person IMPLEMENTS Formattable {\n    String name\n    METHOD toString() RETURNS String { RETURN (.name) }\n}\n("name: $1")->format(somePerson)  // "name: Alice"',
        "(Y) Noted, continue / (N) Stop so I can implement Formattable / (X) Exit",
        "I.F",
    ),
    10091: ErrorMessage(
        10091,
        "warning",
        "memory:over-retention",
        "reference or handle held past its last use",
        "SHARED MUTABLE REFERENCE Channel[int32] c\n// ...c used once early, then held for the object's whole life",
        "// bind c in the block that uses it, so it releases at block exit",
        "(Y) Noted, continue / (N) Stop so I can narrow it / (X) Exit",
        "I.I",
    ),
    # 10092 — RETIRED 2026-09-26 (Brian). It reported each SHARED MUTABLE REFERENCE
    # promoted to a refcounted `_ev_shared` owner; promotion is gone (an unprovable
    # one is E3048, verify/shared_ref_flow.py), so there is nothing left to report.
    # Its fire site in analyze/reference_field_diagnostics.py is commented out, and
    # its battery case (w10092_arcStrongReference) removed. Code available for reuse.
    # 10092: ErrorMessage(
    #     10092, "warning", "memory:arc-strong-reference",
    #     'this reference keeps its referent alive',
    #     'SHARED MUTABLE REFERENCE Channel[T] channelRef\n.channelRef =@ channel',
    #     '// fine to keep if the channel is owned elsewhere and may outlive this',
    #     "(Y) OK, keep it / (N) Stop so I can change it / (X) Exit",
    #     "I.I",
    # ),
    10093: ErrorMessage(
        10093,
        "warning",
        "analyzer:when-is-undecidable-at-compile-time",
        "`WHEN <value> IS <Type>` not compile-time decidable",
        "Shape figure := CREATE Circle()\nWHEN figure IS Circle { ... } ELSE { ... }  // always ELSE in V1",
        "GROUP Shape { Circle, Square }\nMATCH figure { WHEN Circle c: ... WHEN Square s: ... }",
        "(Y) Noted, ELSE is fine / (N) Stop so I can restructure / (X) Exit",
        "I.K",
    ),
    10094: ErrorMessage(
        10094,
        "warning",
        "ndarray:cache-hostile-loop",
        "inner loop strides the slow N-D axis",
        "FOR i ...: FOR j ...: x = a[i,j]   // j inner strides axis-1 (column-major)",
        "FOR j ...: FOR i ...: x = a[i,j]   // i inner walks the contiguous axis-0",
        "(Y) Noted, keep this order / (N) Stop so I can swap the loops / (X) Exit",
        "I.J",
    ),
    10095: ErrorMessage(
        10095,
        "warning",
        "type:implicit-char-conversion",
        "implicit cross-char-type conversion may change the code unit",
        "char16 u = c8     // c8 is a char8 (UTF-8 unit) — meaning may shift",
        "char16 u = c8 INTO char16   // explicit (use AS for a narrowing)",
        None,
        "I.D",
    ),
    10097: ErrorMessage(
        10097,
        "warning",
        "arith:provable-overflow",
        "this arithmetic overflows its declared type for the values it can hold",
        "int8 a = 100\n    int8 c = a + a      // 200 does not fit int8 — PANICs at run time",
        "int16 c = a + a    // widen the receiver, or mask/convert the operands",
        None,
        "I.F",
    ),
}
