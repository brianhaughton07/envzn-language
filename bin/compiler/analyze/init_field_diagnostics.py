# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/init_field_diagnostics.py — Phase 1 null-safety (E2079)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.init_field_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Phase 1 of the null-safety analyzer (2026-05-14 plan). Fire E2079
#   when a class-typed instance field on `C` is never assigned in some
#   INIT body of `C`. The first method call on an unassigned field
#   crashes at runtime; catching the missing assignment at compile
#   time eliminates the silent null-deref class.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Tracked-field universe — class-typed instance fields whose declared
#   type names a known class in the local program or any dep module.
#   Skipped: primitives (auto-zero / auto-false), REFERENCE fields
#   (EMPTY is the valid observer state), storage-shorthand `T[]` /
#   `{T}` / `{K: V}` (default-empty), CONSTANT (class-level, not
#   instance), FOREIGN_TYPE (opaque payload), String (kernel auto-
#   inits `""` before INIT per §Class Field Initialization).
#
#   `is_optional` is no longer a skip (Phase 1, 2026-05-14): under the
#   new "EMPTY allowed on class fields without ?" model, `T` and `T?`
#   carry the same set of states for class T — the dev must make the
#   intent explicit in INIT, even when "leave it EMPTY" is the
#   intention (`.field = EMPTY`). The explicit assignment feeds Phase 2
#   (E2080) flow-sensitive read-enforcement.
#
#   The check is not flow-sensitive: any `.f` assignment anywhere in
#   the INIT body counts (including inside an IF branch). A future
#   pass could tighten this to "assigned along every path"; for now
#   the "at least one assignment exists" rule catches the common
#   silent-crash case (Stack[T] / Queue[T] INIT-missing-CREATE
#   pattern). Diagnostics route through `ces._ces.report_fatal(2079)`
#   when CES is live; pass-unit tests see the ValueError. The detail
#   stderr line names class + field + type so the offending site is
#   obvious before the fatal exit.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       diagnose_init_field_assignment(program, dep_programs)
#
#   ─ Tracked-field selection
#       _fields_requiring_init(c, class_names)
#       _type_name(t)                       — display helper
#
#   ─ Assignment-collection walkers
#       _collect_assigned_fields(stmts)     — public to the entry
#       _collect_from_stmt(stmt, out)       — single-stmt dispatch
#       _collect_from_stmts(stmts, out)     — list dispatch
# ─────────────────────────────────────────────────────────────────────────────
"""INIT field-initialization diagnostic (E2079).

Catches the silent null-deref bug where a class-typed instance field is
declared but never assigned in INIT. Class-typed fields default to a
null/EMPTY state at construction time; the first method call on an
unassigned field crashes at runtime.

Rule: every instance field `f` on class `C` must have at least one
assignment in every INIT body, when `f` is class-typed and not in any
of the exempt categories:

  - Primitive type — auto-zero / auto-false at construction.
  - Optional class type — null is the valid EMPTY state.
  - REFERENCE field — EMPTY is the valid initial observer state.
  - Storage shorthand (T[], {T}, {K: V}) — default-initializes empty.
  - CONSTANT — class-level constant, not an instance member.
  - FOREIGN_TYPE — opaque payload, init is FOREIGN-side concern.

The check is **not** flow-sensitive: we accept any assignment to `.f`
anywhere in the INIT body (including inside an IF branch, after a
guard, etc.). A future analyzer pass could tighten this to "assigned
along every path"; for now the "at least one assignment exists" rule
catches the common silent-crash case (Stack[T] / Queue[T] / etc.
INIT-missing-CREATE pattern).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import index_for, owned
# DEAD-CANDIDATE 2026-10-07 — used only by the retired INIT walk below.
# from compiler.common.ast_nodes import (
#     SelfAssignStmt, IfStmt, WhileStmt, ForInStmt,
#     MatchStmt, BlockStmt, TryStmt,
# )

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_init_field_assignment(
    program: "Program", dep_programs: "dict[str, object] | None" = None, index=None
) -> None:
    """Walk every class's INITs; fire E2079 on class-typed non-REFERENCE
    non-storage instance fields that have no assignment in the INIT
    body.

    Phase 6 (null-safety, 2026-05-14): `class_names` now includes
    classes defined in dep modules in addition to local-program
    classes. Without this, fields like `String name` in non-ENVZN
    modules were silently skipped (String lives in ENVZN as a dep
    when the current program isn't ENVZN itself). Pass `dep_programs`
    from `compile_module`'s analyzer-phase wiring.
    """
    # Every nullable handle type: a non-VALUE class or an interface (gh #558).
    from compiler.analyze.field_validity_diagnostics import handle_type_names

    class_names = handle_type_names(program, dep_programs)
    value_class_names = {
        c.name
        for p in [program, *(dep_programs or {}).values()]
        for c in getattr(p, "classes", []) or []
        if getattr(c, "is_value_class", False)
    }
    program_src = getattr(program, "source_file", "")
    # Every `.field = …` in an executable body, off the shared node index
    # (Phase 7 step 5); a write inside a LAMBDA is left out, because a lambda
    # declared in an INIT does not run there. The walk this replaces read
    # `elseif_clauses` (the field is `elif_clauses`) and `BlockStmt.stmts` (it
    # is `body`), and had no arm for VALUE MATCH, REPEAT, UNTIL, DO, the C-style
    # FOR or SYNCHRONIZED — every one a field assigned in the INIT reported as
    # never assigned.
    self_assigns = owned(index_for(program, index, program_src), "SelfAssignStmt", lambdas=False)
    for c in program.classes:
        target_fields = _fields_requiring_init(c, class_names, value_class_names)
        if not target_fields:
            _vouch_initialized(program, c)  # no class-typed field to assign
            continue
        all_inits = []
        if c.init is not None:
            all_inits.append(c.init)
        all_inits.extend(getattr(c, "extra_inits", []) or [])
        if not all_inits:
            # No INITs at all but has must-init fields — that's also a
            # violation, but most kernel paths land here legitimately
            # (auto-default ctor synthesized). Skip to avoid false
            # positives on class definitions that never instantiate.
            continue
        for init in all_inits:
            assigned = {e.node.field for e, owner, _c in self_assigns if owner is init}
            for f in target_fields:
                if f.name in assigned:
                    continue
                # Prefer the field's source file (most reliable in multi-
                # file modules); fall back to the class's, then program's.
                src = getattr(f, "source_file", "") or getattr(c, "source_file", "") or program_src
                # Anchor at the field decl (where the missing init is)
                # rather than the INIT (which may be in a different
                # file in multi-file modules).
                line = getattr(f, "line", 0) or getattr(init, "line", 0) or getattr(c, "line", 0)
                # Print class+field context BEFORE the CES report so the
                # dev sees which one fired (report_fatal sys.exits, so
                # the raise text below is never reached).
                import sys as _sys

                print(
                    f"\n[E2079] class '{c.name}' INIT does not assign field "
                    f"'{f.name}' (type '{_type_name(f.type)}')",
                    file=_sys.stderr,
                )
                if ces._ces:
                    ces._ces.report_fatal(2079, src, line, 0)
                raise ValueError(
                    f"line {line}: class '{c.name}' INIT does not assign "
                    f"field '{f.name}' (type '{_type_name(f.type)}'). "
                    f"Every class-typed field must be assigned in every "
                    f"INIT. See E2079."
                )
        _vouch_initialized(program, c)  # every INIT assigned every one


def _vouch_initialized(program, cls) -> None:
    """CLASS_FIELDS_INITIALIZED: E2079 found every class-typed field assigned in
    every INIT, or the class has none (Phase 9 of 11, step 4)."""
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(cls)
        or not ledger.entry_of(cls).owes("CLASS_FIELDS_INITIALIZED")
    ):
        return
    from compiler.analyze.acceptance.obligations import CLASS_FIELDS_INITIALIZED
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, cls, CLASS_FIELDS_INITIALIZED, "init_field_assignment")


def _fields_requiring_init(
    c, class_names: set[str], value_class_names: "frozenset[str] | set[str]" = frozenset()
) -> list:
    """Return the subset of `c.fields` that must be assigned in every
    INIT — class-typed, non-REFERENCE, non-storage.

    Phase 1 of the null-safety analyzer (2026-05-14): the `is_optional`
    skip was removed. Under the new "EMPTY allowed on class fields
    without ?" model, `T` and `T?` carry the same set of states for
    class T — both can hold EMPTY at runtime. The dev must therefore
    make initial state explicit in INIT, even when the intent is
    "leave it EMPTY" — write `.field = EMPTY` rather than relying on
    the implicit default. This forces the intent into the source and
    feeds the per-INIT initial-state computation that Phase 2's
    flow-sensitive read-enforcement pass (E2080) consumes.
    """
    out = []
    for f in getattr(c, "fields", []) or []:
        if getattr(f, "is_constant", False):
            continue
        if getattr(f, "is_reference", False):
            continue
        if getattr(f, "foreign_cpp_type", None) is not None:
            continue
        t = f.type
        if t is None:
            continue
        if getattr(t, "is_array", False):
            continue
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
        # if getattr(t, "is_brace", False):
        #     continue
        # The ALWAYS-PRESENT containers (I.D.vii.b) are auto-initialized to
        # their default before INIT runs (I.E.e.i), so requiring an INIT
        # assignment would contradict the auto-init guarantee. Read the shared
        # set: this was a bare `t.name == "String"`, and the missing ByteBuffer
        # half made I.E(e.i)'s own example uncompilable (gh #209).
        if t.name in primitives.always_present_type_names():
            continue
        # Class-typed test: the type's name is in the class catalog
        # (local + dep modules via Phase 6 dep_programs extension).
        if t.name not in class_names:
            continue
        # A VALUE CLASS field auto-default-constructs (it is value-semantics, never
        # EMPTY — like a STRUCT/primitive field), so it is exempt exactly as those
        # are. Driven by the parser's `is_value_class` tag (class_kind=VALUE_CLASS).
        if t.name in value_class_names:
            continue
        out.append(f)
    return out


def _type_name(t) -> str:
    """Display-only TypeRef name extractor — `?` when absent or unnamed."""
    if t is None:
        return "?"
    return getattr(t, "name", "?")


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled INIT walk E2079 used before the node index
# (Phase 7 step 5). Replaced by `control_flow_scope.owned`; remove after a clean full-suite run.
# def _collect_assigned_fields(stmts) -> set[str]:
#     """Walk an INIT body and collect the names of all fields assigned
#     via `.f = ...` / `.f := ...` / `.f =@ ...`. Recursively descends
#     into nested blocks (IF/ELSE bodies, WHILE bodies, MATCH arms,
#     TRY/CATCH bodies, etc.) so a conditional assignment counts.
#     """
#     out: set[str] = set()
#     if not stmts:
#         return out
#     for s in stmts:
#         _collect_from_stmt(s, out)
#     return out
#
# def _collect_from_stmt(stmt, out: set[str]) -> None:
#     """Add the outer SELF-field name to `out` when `stmt` is a
#     SelfAssignStmt; otherwise recurse into nested blocks."""
#     if stmt is None:
#         return
#     if isinstance(stmt, SelfAssignStmt):
#         # `.field <op> rhs`. Even chained-LHS forms record the OUTER
#         # field as touched — `.head.next = x` initializes `.head` in
#         # the sense that the field was reached. (Chained writes after
#         # an empty .head would segfault, but that's a separate concern.)
#         out.add(stmt.field)
#         return
#     if isinstance(stmt, IfStmt):
#         # Walk if + elseifs + else for any branch-assignment.
#         if getattr(stmt, "if_clause", None) is not None:
#             _collect_from_stmts(getattr(stmt.if_clause, "body", []) or [], out)
#         for ec in (getattr(stmt, "elseif_clauses", None) or []):
#             _collect_from_stmts(getattr(ec, "body", []) or [], out)
#         _collect_from_stmts(getattr(stmt, "else_body", None) or [], out)
#         return
#     if isinstance(stmt, WhileStmt):
#         _collect_from_stmts(getattr(stmt, "body", None) or [], out)
#         return
#     if isinstance(stmt, ForInStmt):
#         _collect_from_stmts(getattr(stmt, "body", None) or [], out)
#         return
#     if isinstance(stmt, MatchStmt):
#         for arm in (getattr(stmt, "when_clauses", None) or []):
#             _collect_from_stmts(getattr(arm, "body", None) or [], out)
#         return
#     if isinstance(stmt, BlockStmt):
#         _collect_from_stmts(getattr(stmt, "stmts", None) or [], out)
#         return
#     if isinstance(stmt, TryStmt):
#         _collect_from_stmts(getattr(stmt, "body", None) or [], out)
#         for cc in (getattr(stmt, "catch_clauses", None) or []):
#             _collect_from_stmts(getattr(cc, "body", None) or [], out)
#         _collect_from_stmts(getattr(stmt, "finally_body", None) or [], out)
#         return
#     # Other statement shapes (ReturnStmt, VarDecl, AssignStmt
#     # on a local, etc.) don't touch SELF fields directly, so they don't
#     # contribute to the assigned-fields set.
#
# def _collect_from_stmts(stmts, out: set[str]) -> None:
#     """Dispatch each statement in `stmts` to `_collect_from_stmt`."""
#     if not stmts:
#         return
#     for s in stmts:
#         _collect_from_stmt(s, out)
