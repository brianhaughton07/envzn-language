# compiler/analyze/return_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Returns, proven (Phase 9 of 11, step 4, returns).

The plain shape is proven here: a method or CONVERSIONS operator with one result
or none — no pipe, no extra slots — has a legal signature; a RETURN in it
carries a value exactly when the method has a result, and that value converts to
the result type when the conversion algebra admits it. Pipe and multi-slot returns, and every-path reachability, are the
walkers' and stay owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch
from compiler.analyze.support import SlotVerdict, slot_verdict

_RULE = "return_proofs"
_INCREMENTS = frozenset({"++pre", "--pre", "++post", "--post"})


def _plain(method) -> bool:
    """One result or none: no pipe, no extra slots. A REFERENCE result is still one
    result (its lifetime is REFERENCE_RETURN_OUTLIVES' question, not this one)."""
    return not method.return_is_pipe and not method.extra_returns


def _void(method) -> bool:
    return getattr(method.return_type, "name", "void") == "void"


def prove_returns(program, context) -> None:
    """Vouch for every plain signature and every RETURN that matches one."""
    from compiler.analyze.resolve_names import _scope_of
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}
    tables = getattr(program, "symbols", None)
    hierarchy = build_type_hierarchy(tables) if tables is not None else None
    # SIGNATURE_LEGAL was split per rule (Brian, option A, 2026-11-18); each rule now
    # vouches its own claim in its positive branch.
    for entry in node_index.nodes_of_kind("ReturnStmt"):
        method = entry.nearest_declaration
        # A CONVERSIONS operator returns as a method does (its fields mirror one).
        if type(method).__name__ not in ("MethodDecl", "ConversionOp") or not _plain(method):
            continue
        value = entry.node.expr
        if (value is None) == _void(method):
            vouch(program, entry.node, owed.RETURN_SHAPE_MATCHES, _RULE)
        if value is None and _void(method):
            vouch(program, entry.node, owed.RETURN_VALUE_CONVERTS, _RULE)  # nothing to convert
        if value is None or _void(method):
            continue
        returned, slot = proven_type(program, value), declared.get(method.return_type.nid)
        if (
            is_proven(returned)
            and is_proven(slot)
            and slot_verdict(returned, slot, hierarchy, _scope_of(entry), expr=value)
            is SlotVerdict.ADMITTED
        ):
            vouch(program, entry.node, owed.RETURN_VALUE_CONVERTS, _RULE)
    # A multi-value RETURN: one value per RETURNS slot (a pipe's STATUS slot is
    # filled by the RETURN of a STATUS, never listed beside the values) — E2053.
    for entry in node_index.nodes_of_kind("MultiReturnStmt"):
        method = entry.nearest_declaration
        if type(method).__name__ not in ("MethodDecl", "ConversionOp"):
            continue
        slots = [method.return_type, *[p.type for p in (method.extra_returns or [])]]
        if method.return_is_pipe:
            slots = [t for t in slots if getattr(t, "name", None) != "STATUS"]
        values = list(entry.node.exprs or [])
        if len(values) != len(slots):
            continue
        vouch(program, entry.node, owed.RETURN_SHAPE_MATCHES, _RULE)
    # A call to a callee with no pipe-XOR shape (`return_is_pipe`, set on a method
    # and on a bind alike) has no pipe result to consume.
    records = getattr(program, "call_resolutions", None) or {}
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        decl = getattr(records.get(entry.node.nid), "decl", None)
        # An interface's signature declares the shape every implementation keeps.
        if type(decl).__name__ in ("MethodDecl", "ForeignDecl", "MethodSig") and not getattr(
            decl, "return_is_pipe", False
        ):
            vouch(program, entry.node, owed.CALL_PIPE_CONSUMED, _RULE)
        elif (
            type(decl).__name__ == "Param"
            and getattr(getattr(decl, "type", None), "name", None) == "LAMBDA"
            and program.verdict_ledger.has_entry(entry.node)
            and owed.CALL_PIPE_CONSUMED.name
            in program.verdict_ledger.entry_of(entry.node).outstanding
        ):
            # A call of a LAMBDA parameter: a lambda has no declared signature, and
            # the pipe-XOR shape is only ever declared (`RETURNS (T | STATUS s)`), so
            # its call has no pipe result to consume (I.F.v(b)).
            vouch(program, entry.node, owed.CALL_PIPE_CONSUMED, _RULE)
    # An expression statement does something: a call, or an increment / decrement —
    # the only statements the grammar admits (E1032 refuses `n + 1` alone). Whether
    # a non-void call's value may be dropped is the reserved CALL_RESULT_USED's
    # question (Constitution I.M (b.ii)), not this claim's.
    for entry in node_index.nodes_of_kind("ExprStmt"):
        expr = getattr(entry.node, "expr", None)
        if type(expr).__name__ == "MethodCallExpr" or (
            type(expr).__name__ == "UnaryExpr" and getattr(expr, "op", None) in _INCREMENTS
        ):
            vouch(program, entry.node, owed.EXPRESSION_HAS_EFFECT, _RULE)
