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
#   Phase 2c of the language_version 2.0 reference-checker. Rejects `IS VALID`
#   probes on subjects whose static type cannot be EMPTY: REFERENCE / MUTABLE
#   REFERENCE handles, primitive values, STATUS / enum / STRUCT values. Each
#   inapplicable subject category gets its own E-code so the message can
#   redirect the dev to the correct replacement check.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body, descends into expression-bearing
#   statement attributes, and visits every `IsValidExpr` node. For each subject
#   it reads the resolved type from `program.expr_types` (Phase 1 typing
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
#   Gated to `program.language_version == "2.0"` — 1.x stays permissive.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_is_valid_applicability(program)     — public entry (gated to 2.0)
#   _walk_stmts(stmts, ...)                       — recursive statement walker
#   _walk_stmt(stmt, ...)                         — single-stmt dispatch
#   _walk_expr(expr, ...)                         — recursive expression walker
#   _check_is_valid(is_valid_expr, ...)           — per-subject classification
#   _classify_inapplicable(t, enum_names, ...)    — type → E-code (or None)
# ─────────────────────────────────────────────────────────────────────────────
"""`IS VALID` applicability diagnostics (E6041–E6045).

Phase 2c of the reference-checker REFERENCE redesign (CONSTITUTION
§IS VALID Applicability, 2026-05-13).

Under language_version 2.0, `IS VALID` is meaningful only on handle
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

Pipe-return slot carve-out: the spec lists pipe-slot `REFERENCE T t`
as "applies = yes" — those slots may be empty (the OTHER slot was
populated). Today the parser doesn't emit a pipe-destructure shape
on the LHS, so every REFERENCE subject in current source is a regular
REFERENCE → E6041 fires. When pipe-destructure parsing lands (Phase
4) this pass will need refinement to skip pipe-slot subjects.

Gated to `program.language_version == "2.0"` — 1.x stays permissive.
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
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walk(s) below: IsStatusExpr, BinaryExpr, UnaryExpr, FieldAccess, MethodCallExpr, IndexExpr, CreateExpr, ArrayLit, IfStmt, MatchStmt

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_is_valid_applicability(program: "Program", index=None) -> None:
    """Walk every method / INIT / CLEANUP body; fire E6041–E6045 on
    each IsValidExpr whose subject's resolved type doesn't admit
    `IS VALID` per the §Memory Model applicability table. No-op under
    language_version 1.x."""
    expr_types = resolved_table(program, index) or {}
    source_file = getattr(program, "source_file", "")
    enum_names = {e.name for e in program.enums}
    struct_names = {s.name for s in program.structs}
    # Every IS VALID in every executable body — METHOD, INIT, CONVERSIONS operator
    # and CLEANUP — off the shared node index (Phase 7 step 9). The walk this
    # replaces never entered an operator, named its statement fields (missing
    # RECOVER arms, VALUE MATCH bodies, REPEAT counts, …) and read
    # `IndexExpr.indices` (the field is `index`), so a subscript's own IS VALID
    # was never checked.
    for entry, _owner, _cls in owned(index_for(program, index, source_file), "IsValidExpr"):
        if _check_is_valid(
            entry.node, expr_types, enum_names, struct_names, entry.source_file or source_file
        ):
            # The positive branch (Phase 9 of 11, step 4).
            from compiler.analyze.acceptance.obligations import IS_VALID_ON_HANDLE
            from compiler.analyze.acceptance.proof import vouch

            vouch(program, entry.node, IS_VALID_ON_HANDLE, "is_valid_applicability")


def _check_is_valid(
    is_valid_expr: "IsValidExpr", expr_types, enum_names, struct_names, source_file
) -> bool:
    """Report an inapplicable IS VALID; True when the test is one the language
    admits — a proven subject type the table admits, or a template's test the
    instance answers (R24/R25). An untyped subject is skipped and proves nothing."""
    from compiler.analyze.acceptance.proof import is_proven

    subject = is_valid_expr.expr
    t = resolved_of(expr_types, subject)
    if t is None:
        # Subject didn't get typed — conservatively skip. The reference
        # checker (Phase 3) will track these via flow-sensitive analysis.
        return False
    code = _classify_inapplicable(t, enum_names, struct_names)
    if code is None:
        return is_proven(t)  # type admits IS VALID
    # R24/R25 (#76 §6.4.2): a test the TEMPLATE wrote against `T` is answered by
    # the instance — a primitive always holds a value, so the test folds rather
    # than being the author's mistake. A subject declared concretely still reports.
    stamp = is_valid_expr.template_param
    if code == 6042 and stamp is not None and primitives.is_primitive(stamp[1]):
        return True
    # R24, the always-present half: `T := String` in `LinkedList[String].prepend`'s
    # `IF value IS NOT VALID` is the template's test, answered by the instance —
    # no E6068 (the Phase 5 census: every consumer of Array/LinkedList[String]).
    if code in (6068, 6112) and stamp is not None:
        return True
    # R24, the reference case: `appendCopy(REFERENCE T value)`'s `IF value IS NOT
    # VALID` is the template's test, and R24 keeps it "the runtime test the
    # template wrote" — so the instance does not report E6041 on it. Until #416
    # makes "a REFERENCE is never EMPTY" true by enforcement, that runtime guard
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
    """Return the appropriate E-code for an inapplicable IS VALID subject,
    or None when the type admits the check. `t` is the subject's resolved type."""
    if is_reference(t) or is_mutable_reference(t):
        return 6041
    # Optional subjects (T?) always admit IS VALID — the `?` carries the
    # EMPTY/defined distinction regardless of T's primitive-ness.
    if t.kind is TypeKind.OPTIONAL:
        return None
    name = head_name(t) or ""
    # A native array (`T[]`, `T[N+]`) is never absent: EMPTY initialises a
    # zero-length one (I.J.i(j)), so IS VALID asks nothing and reached clang as
    # `(b != nullptr)` (gh #465). `Array[T]`, a class handle, may be EMPTY and is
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
    # Bug #293 — `String` / `ByteBuffer` are ALWAYS PRESENT (I.D.vii.b): an empty
    # string is the present value `""`, not absence, and `String s := EMPTY` is
    # already a compile error. So `IS VALID` on one is a test that can never be
    # false — it READS like a real check and is not, which is exactly the kind of
    # false comfort the language refuses. (I.I.iii used to list String as an
    # IS VALID subject; that row contradicted I.D.vii.b and is corrected.)
    if name in primitives.always_present_type_names():
        return 6068
    # Class / unknown — IS VALID applies.
    return None


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walk IS VALID applicability used before the
# node index (Phase 7 step 9); remove after a clean full-suite run.
# for c in program.classes:
#     all_inits = []
#     if c.init is not None:
#         all_inits.append(c.init)
#     all_inits.extend(getattr(c, "extra_inits", []) or [])
#     for ii in all_inits:
#         _walk_stmts(ii.body, expr_types, enum_names, struct_names, source_file)
#     for m in c.methods:
#         _walk_stmts(m.body, expr_types, enum_names, struct_names, source_file)
#     cleanup = getattr(c, "cleanup", None)
#     if cleanup is not None:
#         body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
#         _walk_stmts(body or [], expr_types, enum_names, struct_names, source_file)
#
# def _walk_stmts(stmts, expr_types, enum_names, struct_names, source_file) -> None:
#     """Recurse through a list of statements, visiting every IsValidExpr."""
#     if not stmts:
#         return
#     for s in stmts:
#         _walk_stmt(s, expr_types, enum_names, struct_names, source_file)
#
# def _walk_stmt(stmt, expr_types, enum_names, struct_names, source_file) -> None:
#     """Visit every expression-bearing field on `stmt` and recurse into nested
#     statement blocks."""
#     # Expression-bearing attributes — most statements carry their
#     # interesting expressions on one of these.
#     for attr in ("expr", "init", "cond", "from_expr", "to_expr", "step",
#                  "iterable", "rhs", "scrutinee", "message"):
#         e = getattr(stmt, attr, None)
#         if e is not None and not isinstance(e, list):
#             _walk_expr(e, expr_types, enum_names, struct_names, source_file)
#     for attr in ("args", "values", "exprs"):
#         items = getattr(stmt, attr, None)
#         if items:
#             for e in items:
#                 _walk_expr(e, expr_types, enum_names, struct_names, source_file)
#     # IfStmt special-case: the IfClause objects carry .cond + .body.
#     if isinstance(stmt, IfStmt):
#         ic = getattr(stmt, "if_clause", None)
#         if ic is not None:
#             _walk_expr(ic.cond, expr_types, enum_names, struct_names, source_file)
#             _walk_stmts(ic.body, expr_types, enum_names, struct_names, source_file)
#         for ec in (getattr(stmt, "elif_clauses", None) or []):
#             _walk_expr(ec.cond, expr_types, enum_names, struct_names, source_file)
#             _walk_stmts(ec.body, expr_types, enum_names, struct_names, source_file)
#         if getattr(stmt, "else_body", None):
#             _walk_stmts(stmt.else_body, expr_types, enum_names, struct_names, source_file)
#     # MatchStmt arm conditions/bodies.
#     if isinstance(stmt, MatchStmt):
#         for arm in (getattr(stmt, "when_clauses", None) or []):
#             cond = getattr(arm, "cond", None)
#             if cond is not None:
#                 _walk_expr(cond, expr_types, enum_names, struct_names, source_file)
#             body = getattr(arm, "body", None)
#             if isinstance(body, list):
#                 _walk_stmts(body, expr_types, enum_names, struct_names, source_file)
#     # Recurse into nested statement blocks for the generic attrs.
#     for attr in ("body", "then_body", "else_body", "stmts",
#                  "block", "finally_body"):
#         items = getattr(stmt, attr, None)
#         if isinstance(items, list):
#             _walk_stmts(items, expr_types, enum_names, struct_names, source_file)
#
# def _walk_expr(expr, expr_types, enum_names, struct_names, source_file) -> None:
#     """Recurse through `expr` calling `_check_is_valid` at each IsValidExpr."""
#     if expr is None:
#         return
#     if isinstance(expr, IsValidExpr):
#         _check_is_valid(expr, expr_types, enum_names, struct_names, source_file)
#         # Continue descending into the subject — there may be nested
#         # IS VALID expressions (e.g. `(x IS VALID) AND (y IS VALID)`).
#         _walk_expr(expr.expr, expr_types, enum_names, struct_names, source_file)
#         return
#     # Descend into composite expressions.
#     if isinstance(expr, BinaryExpr):
#         _walk_expr(expr.left, expr_types, enum_names, struct_names, source_file)
#         _walk_expr(expr.right, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, UnaryExpr):
#         _walk_expr(expr.expr, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, FieldAccess):
#         _walk_expr(expr.obj, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, MethodCallExpr):
#         _walk_expr(expr.obj, expr_types, enum_names, struct_names, source_file)
#         for a in (expr.args or []):
#             _walk_expr(a, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, IndexExpr):
#         _walk_expr(expr.obj, expr_types, enum_names, struct_names, source_file)
#         for ix in (getattr(expr, "indices", None) or []):
#             _walk_expr(ix, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, IsStatusExpr):
#         _walk_expr(expr.expr, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, ArrayLit):
#         for el in (expr.elements or []):
#             _walk_expr(el, expr_types, enum_names, struct_names, source_file)
#         return
#     if isinstance(expr, CreateExpr):
#         for a in (getattr(expr, "args", None) or []):
#             _walk_expr(a, expr_types, enum_names, struct_names, source_file)
#         return


def diagnose_status_test_applicability(program: "Program", index=None) -> None:
    """E6113 (gh #561): `IS SUCCESS` / `IS FAILURE` / `IS PARTIAL_SUCCESS` tests a
    STATUS, so its operand must produce one — a STATUS value, or a call to a method
    or BIND whose result carries a STATUS slot (a pipe). An operand proven to be
    anything else is the test applied to the wrong abstraction (I.D.iv(e)); it
    reached clang as a `.kind` read on an `int32_t`. An operand not yet typed, or a
    call not yet resolved, is left to the rules that own it."""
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
