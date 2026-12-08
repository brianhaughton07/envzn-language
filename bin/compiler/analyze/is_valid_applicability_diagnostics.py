# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/is_valid_applicability_diagnostics.py — `IS VALID` applicability checks
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.is_valid_applicability_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Part of the reference checker. Rejects `IS VALID`
#   probes on subjects whose static type cannot be EMPTY: REFERENCE / MUTABLE
#   REFERENCE handles, primitive values, STATUS / enum / STRUCT values. Each
#   inapplicable subject category gets its own E-code so the message can
#   redirect the dev to the correct replacement check.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body, descends into expression-bearing
#   statement attributes, and visits every `IsValidExpr` node. For each subject
#   it reads the resolved type from `program.expr_types` (the typing
#   side-table) and routes through `_classify_inapplicable` to pick one of
#   five rejection codes — or returns None (admit) when the type admits the
#   check (owned class handle, Optional `T?`, owned String, array/collection).
#
#   Codes fired:
#     E6041 — REFERENCE / MUTABLE REFERENCE subject (always-valid by checker)
#     E6042 — primitive value subject (no EMPTY state)
#     E6043 — STATUS subject (use IS SUCCESS / IS FAILURE / IS PARTIAL_SUCCESS)
#     E6044 — enum value subject (use case MATCH)
#     E6045 — STRUCT value subject (members always defined)
#     E6068 — String / ByteBuffer subject (always present — I.D.vii.b)
#
#   Subject types come from `program.expr_types`; nodes without a typing
#   entry are skipped (parser-only constructs without analyzer context).
#   Runs on every module; no `language_version` gate applies.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_is_valid_applicability(program)     — public entry
#   _check_is_valid(is_valid_expr, ...)           — per-subject classification
#   _classify_inapplicable(t, enum_names, ...)    — type → E-code (or None)
# ─────────────────────────────────────────────────────────────────────────────
"""`IS VALID` applicability diagnostics (E6041–E6045).

The rule is CONSTITUTION §IS VALID Applicability.

`IS VALID` is meaningful only on handle
types where `EMPTY` is a possible state: owned class handles, owned
String handles, and pipe-return slots. Applying `IS VALID` to any
other subject is a compile error:

  - REFERENCE / MUTABLE REFERENCE  → E6041 (always valid by reference checker)
  - primitive owned value          → E6042 (always has defined value)
  - STATUS                         → E6043 (use IS SUCCESS / IS FAILURE / IS PARTIAL_SUCCESS)
  - enum value                     → E6044 (use a case MATCH)
  - STRUCT value                   → E6045 (always has defined member values)

The pass walks every method / INIT / CLEANUP body, descends into all
expression-bearing statement attributes, and fires on each IsValidExpr
whose subject's resolved type lands in one of the five inapplicable
buckets. Subject types come from `program.expr_types` (populated by
`type_program`); IsValidExprs whose subject didn't get typed (no
expr_types entry) are skipped — those are typically parser-only
constructs that can't be resolved without analyzer context.

Pipe-return slot carve-out: the spec lists pipe-slot `REFERENCE T t` as
"applies = yes" — those slots may be empty (the OTHER slot was populated).
Today the parser doesn't emit a pipe-destructure shape on the LHS, so every
REFERENCE subject in current source is a regular REFERENCE → E6041 fires. When
pipe-destructure parsing lands this pass will need refinement to skip pipe-slot
subjects.

Runs on every module; no `language_version` gate applies.
"""

from __future__ import annotations

from compiler.analyze.control_flow_scope import index_for, owned
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.resolved_type import TypeKind
from compiler.common.type_reading import (
    head_name,
    is_dynamic_array,
    is_mutable_reference,
    is_reference,
)

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.common.ast_nodes import IsValidExpr

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_is_valid_applicability(program: "Program", index=None) -> None:
    """Does:    rejects `IS VALID` on a subject whose type can never be EMPTY, and vouches
             IS_VALID_ON_HANDLE for each test the language admits.
    When:    the analyzer pipeline's `is_valid_applicability` pass (pipeline_definition);
             tests/test_reference_parsing.py, tests/test_structural_proofs.py,
             tests/test_templates_r24_never_empty.py.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   skips a test whose subject was never typed; it proves nothing.
    Errors:  none of its own; the first inapplicable test's E6041 / E6042 / E6043 / E6044 /
             E6045 / E6068 / E6112 propagates from _check_is_valid.

    Every IS VALID in every executable body — METHOD, INIT, CONVERSIONS operator and CLEANUP
    — comes off the shared node index. The walk this replaced never entered
    an operator, named its statement fields (missing RECOVER arms, VALUE MATCH bodies, REPEAT
    counts, …) and read `IndexExpr.indices` (the field is `index`), so a subscript's own IS
    VALID was never checked.
    """
    expr_types = resolved_table(program, index) or {}
    source_file = getattr(program, "source_file", "")
    enum_names = {e.name for e in program.enums}
    struct_names = {s.name for s in program.structs}
    # Every IS VALID in every executable body — METHOD, INIT, CONVERSIONS operator
    # and CLEANUP — off the shared node index. The walk this
    # replaces never entered an operator, named its statement fields (missing
    # RECOVER arms, VALUE MATCH bodies, REPEAT counts, …) and read
    # `IndexExpr.indices` (the field is `index`), so a subscript's own IS VALID
    # was never checked.
    for entry, _owner, _cls in owned(index_for(program, index, source_file), "IsValidExpr"):
        if _check_is_valid(
            entry.node, expr_types, enum_names, struct_names, entry.source_file or source_file
        ):
            # The positive branch.
            from compiler.analyze.acceptance.obligations import IS_VALID_ON_HANDLE
            from compiler.analyze.acceptance.proof import vouch

            vouch(program, entry.node, IS_VALID_ON_HANDLE, "is_valid_applicability")


def _check_is_valid(
    is_valid_expr: "IsValidExpr", expr_types, enum_names, struct_names, source_file
) -> bool:
    """Does:    judges one `IS VALID` test and reports it when its subject's type does not
             admit it.
    When:    diagnose_is_valid_applicability, for each IsValidExpr.
    Expects: is_valid_expr: the IsValidExpr. expr_types: the resolved-type table. enum_names,
             struct_names: the program's enums and STRUCTs. source_file: the file to report in.
    Returns: True when the language admits the test: a proven subject type the table admits,
             or a template's test the instance answers — E6042 on a
             primitive `T`, E6068 / E6112 or E6041 on any stamped `T`. False for an untyped
             subject, or an admitted type that is not fully proven.
    Mutates: nothing.
    Fails:   returns False, reporting nothing, for an untyped subject.
    Errors:  the code _classify_inapplicable chose, fatal, so the build fails; with no CES
             engine, a ValueError naming it.

    The reference case keeps the template's runtime guard: until "a REFERENCE is
    never EMPTY" is enforced, `appendCopy(REFERENCE T value)`'s `IF value IS NOT
    VALID` is what stops an EMPTY reaching the body; E6041 still fires on authored code.
    """
    from compiler.analyze.acceptance.proof import is_proven

    subject = is_valid_expr.expr
    t = resolved_of(expr_types, subject)
    if t is None:
        # Subject didn't get typed — conservatively skip. The reference
        # checker will track these via flow-sensitive analysis.
        return False
    code = _classify_inapplicable(t, enum_names, struct_names)
    if code is None:
        return is_proven(t)  # type admits IS VALID
    # A test the TEMPLATE wrote against `T` is answered by
    # the instance — a primitive always holds a value, so the test folds rather
    # than being the author's mistake. A subject declared concretely still reports.
    stamp = is_valid_expr.template_param
    if code == 6042 and stamp is not None and primitives.is_primitive(stamp[1]):
        return True
    # The always-present half: `T := String` in `LinkedList[String].prepend`'s
    # `IF value IS NOT VALID` is the template's test, answered by the instance —
    # no E6068 (as for every consumer of Array/LinkedList[String]).
    if code in (6068, 6112) and stamp is not None:
        return True
    # The reference case: `appendCopy(REFERENCE T value)`'s `IF value IS NOT
    # VALID` is the template's test, and it stays "the runtime test the
    # template wrote" — so the instance does not report E6041 on it. Until "a
    # REFERENCE is never EMPTY" is enforced, that runtime guard
    # is what stops an EMPTY reaching the body; E6041 still fires on authored code.
    if code == 6041 and stamp is not None:
        return True
    line = getattr(subject, "line", 0) or 0
    col = getattr(subject, "col", 0) or 0
    if ces._ces:
        ces._ces.report_fatal(code, source_file, line, col)
    raise ValueError(
        f"line {line}: `IS VALID` does not apply to the subject's "
        f"type ({head_name(t)}). See E{code}."
    )


def _classify_inapplicable(t, enum_names: set[str], struct_names: set[str]) -> int | None:
    """Does:    picks the error code for an `IS VALID` subject type that cannot be EMPTY.
    When:    _check_is_valid.
    Expects: t: the subject's resolved type. enum_names, struct_names: the program's enums and
             STRUCTs.
    Returns: E6041 for a REFERENCE or MUTABLE REFERENCE; E6112 for a native array (`T[]`,
             `T[N+]`: EMPTY makes a zero-length one, I.J.i(j)); E6043 for STATUS;
             E6042 for a primitive; E6044 for an enum; E6045 for a STRUCT; E6068 for an
             always-present type such as String or ByteBuffer (I.D.vii.b). None
             for an OPTIONAL, a class, or an unknown name: the test applies.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if is_reference(t) or is_mutable_reference(t):
        return 6041
    # Optional subjects (T?) always admit IS VALID — the `?` carries the
    # EMPTY/defined distinction regardless of T's primitive-ness.
    if t.kind is TypeKind.OPTIONAL:
        return None
    name = head_name(t) or ""
    # A native array (`T[]`, `T[N+]`) is never absent: EMPTY initialises a
    # zero-length one (I.J.i(j)), so IS VALID asks nothing and reached clang as
    # `(b != nullptr)`. `Array[T]`, a class handle, may be EMPTY and is
    # judged below like any class.
    if is_dynamic_array(t):
        return 6112
    if name == "STATUS":
        return 6043
    if primitives.is_primitive(name):
        return 6042
    if name in enum_names:
        return 6044
    if name in struct_names:
        return 6045
    # `String` / `ByteBuffer` are ALWAYS PRESENT (I.D.vii.b): an empty
    # string is the present value `""`, not absence, and `String s := EMPTY` is
    # already a compile error. So `IS VALID` on one is a test that can never be
    # false — it READS like a real check and is not, which is exactly the kind of
    # false comfort the language refuses. (I.I.iii used to list String as an
    # IS VALID subject; that row contradicted I.D.vii.b and is corrected.)
    if name in primitives.always_present_type_names():
        return 6068
    # Class / unknown — IS VALID applies.
    return None


def diagnose_status_test_applicability(program: "Program", index=None) -> None:
    """Does:    rejects `IS SUCCESS` / `IS FAILURE` / `IS PARTIAL_SUCCESS` on an operand that
             produces no STATUS (E6113, I.D.iv(e)).
    When:    the analyzer pipeline's `status_test_applicability` pass (pipeline_definition).
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine. An operand not yet typed, or a call not yet
             resolved, is left to the rules that own it.
    Errors:  E6113 for an operand proven to be something else, or a resolved call that is not
             a pipe. It is reported with stop_compilation on, so the first ends the pass:
             RecoverableError below the --max-errors cap, SystemExit at it.

    An operand must be a STATUS value, or a call to a method or BIND whose result carries a
    STATUS slot (a pipe). Anything else reached clang as a `.kind` read on an `int32_t`.
    """
    from compiler.analyze.acceptance.proof import is_proven, proven_type
    from compiler.analyze.control_flow_proofs import _status_operand

    if not ces._ces:
        return
    source_file = getattr(program, "source_file", "")
    for entry, _owner, _cls in owned(index_for(program, index, source_file), "IsStatusExpr"):
        operand = entry.node.expr
        if _status_operand(program, operand):
            continue
        if type(operand).__name__ == "MethodCallExpr":
            record = (getattr(program, "call_resolutions", None) or {}).get(
                getattr(operand, "nid", None)
            )
            if record is None or getattr(record, "decl", None) is None:
                continue  # an unresolved call: another rule's
        t = proven_type(program, operand)
        if not is_proven(t) and type(operand).__name__ != "MethodCallExpr":
            continue
        ces._ces.report_error(
            6113,
            entry.source_file or source_file,
            getattr(operand, "line", 0) or 0,
            getattr(operand, "col", 0) or 0,
            at=operand,
            detail=(
                f"the operand is `{head_name(t)}`, not a STATUS or a pipe call"
                if is_proven(t)
                else "the call returns no STATUS: it is not a pipe"
            ),
        )
