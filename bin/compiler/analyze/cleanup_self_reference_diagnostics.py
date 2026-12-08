# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cleanup_self_reference_diagnostics.py — CLEANUP-scope REFERENCE read
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.cleanup_self_reference_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Reject reads of SELF's REFERENCE fields inside CLEANUP blocks. By
#   the Path-1A destructor ordering (ENVZN_CONSTITUTION.md §Memory
#   Model > CLEANUP), `_ev_unique` flips its control block's `alive`
#   flag to false *before* CLEANUP runs, so any read through a
#   `_ev_weak<SELF>` inside CLEANUP always observes EMPTY — the read is
#   dead code by construction.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `diagnose_cleanup_self_reference(program)` is the single public
#   entry. For each class with a CLEANUP body, it builds the set of
#   REFERENCE-typed field names on that class and walks every expression
#   in the CLEANUP block. The first `FieldAccess(SelfRef, X)` where X is
#   in the REFERENCE-field set fires E2076 fatal.
#
#   The walk visits the common expression-bearing statement attributes
#   (`expr`, `cond`, `iterable`, `rhs`, …) and recurses through every
#   compound-statement body (`then_body`, `else_body`, MATCH arms, TRY
#   handlers, …). Sub-expression recursion covers MethodCallExpr args,
#   FieldAccess chains, IndexExpr, BinaryExpr / UnaryExpr, CreateExpr
#   args, and IsValidExpr targets — wide enough to catch the read no
#   matter how it's wrapped.
#
#   Diagnostics route through `ces._ces.report_fatal(2076, ...)` when
#   CES is live; pass-unit tests see the ValueError instead. The error
#   message names the offending field and explains the dead-code shape.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry
#       diagnose_cleanup_self_reference(program)
# ─────────────────────────────────────────────────────────────────────────────
"""CLEANUP-scope self-REFERENCE rejection (E2076).

Phase 2.8 of the Path-1A memory-model rework. The constitution
(§Memory Model > CLEANUP) specifies the destructor ordering:

  1. `_ev_unique` flips its control block's `alive` flag to false
     (with release ordering).
  2. The developer-defined `CLEANUP` block runs.
  3. Member fields are destructed in reverse declaration order.

Consequence: any read through a `_ev_weak<SELF>` inside CLEANUP always
observes EMPTY, because the alive flag has already flipped before
CLEANUP began. Reading SELF's REFERENCE fields inside CLEANUP is dead
code by construction.

The analyzer rejects this pattern at compile time. The error message
points the dev at the dead-code shape; the EMPTY arm is the only path
that ever executes, so the read serves no purpose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ces import file_of
from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common.ast_nodes import SelfRef

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_cleanup_self_reference(program: "Program", index=None) -> None:
    """Does:    rejects a read of one of SELF's `REFERENCE`-typed fields inside a CLEANUP block: the
             read always observes EMPTY, since the alive flag has flipped before CLEANUP begins.
    When:    the analyzer pipeline's `cleanup_self_reference` pass (pipeline_definition).
    Expects: program: the analyzed Program. index: the shared node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no CLEANUP body reads such a field.
    Errors:  E2076 at the first offending `.field` read, fatal, so the build fails. With no CES
             engine, a ValueError naming the class and field.

    Every `.field` read in a CLEANUP body, off the shared node index (Phase 7
    step 5). The walk this replaces named its block fields and missed IF, MATCH,
    VALUE MATCH and RECOVER arms, and most expression kinds (a lambda, a format
    argument, an INTO conversion).
    """
    source_file = getattr(program, "source_file", "")
    ref_fields_by_class: dict = {}
    for c in program.classes:
        ref_fields_by_class[c.name] = {
            f.name for f in (c.fields or []) if getattr(f, "is_reference", False)
        }
    for entry, owner, c in owned(index_for(program, index, source_file), "FieldAccess"):
        if owner is not c:
            continue  # not a CLEANUP body
        expr = entry.node
        if not (
            isinstance(expr.obj, SelfRef) and expr.field in ref_fields_by_class.get(c.name, ())
        ):
            continue
        line = getattr(expr, "line", 0) or 0
        if ces._ces:
            ces._ces.report_fatal(
                2076,
                file_of(expr) or entry.source_file or source_file,
                line,
                getattr(expr, "col", 0) or 0,
                at=expr,
            )
        raise ValueError(
            f"line {line}: CLEANUP body of `{c.name}` reads "
            f"REFERENCE field `{expr.field}` — that read always observes "
            f"EMPTY because the alive flag has already flipped. See "
            f"E2076."
        )
