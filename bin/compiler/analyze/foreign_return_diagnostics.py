# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/foreign_return_diagnostics.py — a C result is named before it is returned
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.foreign_return_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   I.N(h.ix): the result of a `FOREIGN::` call is bound to a
#   declared local before it leaves a method. A `RETURN` whose expression holds a
#   `FOREIGN::` call anywhere in it — directly, as an operand, inside `FAILURE(…)`
#   — is E3052, and so is an expression-form lambda whose body holds one, since
#   that body is the lambda's return. The local's declared type states the Envzn
#   type the C value arrives as, and gives the checks the boundary owes (narrowing,
#   the null test, the reference walk) a binding to stand on.
#
#   A FOREIGN *constant* (`FOREIGN::SQLITE_MISUSE`) is a value, not a call, and is
#   untouched; so is the `$?` discard, which returns nothing.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Public entry (called from `analyze/pipeline_definition.build_pipeline()`)
#       diagnose_foreign_results_returned(program, src="", index=None)
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.foreign_return_diagnostics — E3052, a C result returned unnamed.

Fires E3052 on a `FOREIGN::` call inside a `RETURN` expression, or inside the
body of an expression-form lambda. The remedy is to bind the call to a declared
local and return the local (I.N(h.ix)).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from compiler.analyze.acceptance.verdict_ledger import _inside_instance
from compiler.analyze.control_flow_scope import index_for
from compiler.common import ces
from compiler.common.ast_nodes import LambdaExpr, ReturnStmt, Stmt, VarRef

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

# Every statement kind: the walk up from a call stops at the first one it meets.
_STATEMENT_KINDS = tuple(get_args(Stmt))


def diagnose_foreign_results_returned(program: "Program", src: str = "", index=None) -> None:
    """Does:    reports E3052 at every `FOREIGN::` call whose value is returned unnamed
             (I.N(h.ix)).
    When:    the analyzer pipeline's `foreign_result_returned` pass (pipeline_definition).
    Expects: program: the analyzed Program. src: its source file, the fallback location.
             index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a call written inside a template instance, or one bound to a
             local first.
    Errors:  E3052 per offending call; it continues, so later calls are still checked. With
             no CES engine, a ValueError at the first one.

    A call is returned unnamed when the nearest enclosing statement is a `RETURN`, or when an
    expression-form lambda encloses it before any statement does. Reads the node index, so
    every body is reached, a CONVERSIONS operator's and a lambda's included. A template's body
    is judged once, where it is written: its instances copy the same lines, and an error has
    no once-per-place rule to fold their reports together (a warning does).
    """
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind("MethodCallExpr"):
        if _inside_instance(entry):
            continue
        call = entry.node
        if not (isinstance(call.obj, VarRef) and call.obj.name == "FOREIGN"):
            continue
        if _returned_unnamed(index, entry):
            _fire(call, entry.source_file or src)


def _returned_unnamed(index, entry) -> bool:
    """Does:    tests whether a call's value leaves through a RETURN or a lambda's expression
             body.
    When:    diagnose_foreign_results_returned, for each `FOREIGN::` call.
    Expects: index: the node index. entry: the call's indexed node.
    Returns: True when an expression-form lambda, or a ReturnStmt as the nearest statement,
             encloses the call; False when the nearest statement is any other kind, or none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for ancestor in index.ancestors(entry):
        node = ancestor.node
        # An expression-form lambda's body is its return value; a block lambda's
        # body is statements, and its RETURNs are met as statements below.
        if isinstance(node, LambdaExpr) and not node.is_block:
            return True
        if isinstance(node, _STATEMENT_KINDS):
            return isinstance(node, ReturnStmt)
    return False


def _fire(call, src: str) -> None:
    """Does:    reports E3052 at one `FOREIGN::` call.
    When:    diagnose_foreign_results_returned, for each call returned unnamed.
    Expects: call: the MethodCallExpr. src: its source file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E3052, which continues. With no CES engine, a ValueError naming E3052.
    """
    line = getattr(call, "line", 0)
    if ces._ces:
        ces._ces.report_error(
            3052, src, line, getattr(call, "col", 0), stop_compilation=False, at=call
        )
    else:
        raise ValueError(
            f"line {line}: a C result must be bound to a local before it is "
            f"returned — bind the FOREIGN:: call, then RETURN the local. See E3052."
        )
