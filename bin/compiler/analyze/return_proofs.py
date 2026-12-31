# compiler/analyze/return_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Returns, proven.

The plain shape is proven here: a method or CONVERSIONS operator with one result
or none — no pipe, no extra slots — has a legal signature; a RETURN in it
carries a value exactly when the method has a result, and that value converts to
the result type when the conversion algebra admits it. Pipe and multi-slot returns, and every-path reachability, are the
walkers' and stay owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.common.resolved_type import TypeKind
from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch
from compiler.analyze.support import SlotVerdict, slot_verdict

_RULE = "return_proofs"
_INCREMENTS = frozenset({"++pre", "--pre", "++post", "--post"})


def _in_task_body(node_index, entry) -> bool:
    """Does:    tells whether a RETURN's nearest body is a PARALLEL task's, not a LAMBDA's
             or the method's.
    When:    the RETURN claims above, before judging the RETURN against its method.
    Expects: node_index: the program's NodeIndex. entry: the RETURN's entry in it.
    Returns: True when, climbing from the RETURN, a ParallelStmt comes before any
             LambdaExpr.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for up in node_index.ancestors(entry):
        if up.kind == "LambdaExpr":
            return False
        if up.kind == "ParallelStmt":
            return True
    return False


def _plain(method) -> bool:
    """Does:    tests whether a method has one result or none: no pipe, no extra slots.
    When:    prove_returns, choosing which RETURNs it may judge.
    Expects: method: a MethodDecl or ConversionOp.
    Returns: True for a plain signature. A REFERENCE result is still one result: its lifetime
             is REFERENCE_RETURN_OUTLIVES' question, not this one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not method.return_is_pipe and not method.extra_returns


def _void(method) -> bool:
    """Does:    tests whether a method returns nothing.
    When:    prove_returns, matching a RETURN's value against the method's result.
    Expects: method: a MethodDecl or ConversionOp.
    Returns: True when the return type is named `void`, or has no name to read.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(method.return_type, "name", "void") == "void"


def prove_returns(program, context) -> None:
    """Does:    vouches for every RETURN that fits its plain signature, every multi-value RETURN
             with one value per slot, every call with no pipe result to consume, and every
             expression statement that does something.
    When:    the analyzer pipeline's return_proofs pass (pipeline_definition), after the
             verdict ledger opens; also tests/test_return_proofs.py.
    Expects: program: the analyzed Program, carrying resolved_declared_types, symbols,
             call_resolutions and its verdict_ledger. context: the pass context, carrying
             node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger, through vouch.
    Fails:   leaves a claim owed wherever it cannot prove it: a RETURN outside a plain
             MethodDecl or ConversionOp, a value whose type or slot is unproven or not
             admitted, a multi-value RETURN with the wrong count, a pipe call.
    Errors:  none of its own; an error from a callee propagates.

    Claims: RETURN_SHAPE_MATCHES (a value exactly when the method has a result; for a
    multi-value RETURN one value per RETURNS slot, a pipe's STATUS slot never listed; E2053
    refuses a wrong count),
    RETURN_VALUE_CONVERTS (the slot rule admits the value), CALL_PIPE_CONSUMED (the callee,
    or an interface signature, has no pipe-XOR shape; a LAMBDA parameter's call too, since
    the pipe shape is only ever declared, I.F.v(b)), and EXPRESSION_HAS_EFFECT (a call or an
    increment / decrement; whether a non-void call's value may be dropped is the reserved
    CALL_RESULT_USED's question, Constitution I.M (b.ii)). SIGNATURE_LEGAL is split per rule;
    each rule vouches its own claim in its positive branch.
    """
    from compiler.analyze.resolve_names import _scope_of
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    node_index = context.node_index
    declared = getattr(program, "resolved_declared_types", None) or {}
    tables = getattr(program, "symbols", None)
    hierarchy = build_type_hierarchy(tables) if tables is not None else None
    # SIGNATURE_LEGAL is split per rule; each rule vouches its own claim in its
    # positive branch.
    for entry in node_index.nodes_of_kind("ReturnStmt"):
        method = entry.nearest_declaration
        # A CONVERSIONS operator returns as a method does (its fields mirror one).
        if type(method).__name__ not in ("MethodDecl", "ConversionOp") or not _plain(method):
            continue
        value = entry.node.expr
        if _in_task_body(node_index, entry):
            # I.L.ii(d): a task body is a VOID body, whatever the method returns. A bare
            # RETURN ends the task and converts nothing; a value there is E2077 (the
            # `task` situation), so it is never vouched.
            if value is None:
                vouch(program, entry.node, owed.RETURN_SHAPE_MATCHES, _RULE)
                vouch(program, entry.node, owed.RETURN_VALUE_CONVERTS, _RULE)
            continue
        if (value is None) == _void(method):
            vouch(program, entry.node, owed.RETURN_SHAPE_MATCHES, _RULE)
        if value is None and _void(method):
            vouch(program, entry.node, owed.RETURN_VALUE_CONVERTS, _RULE)  # nothing to convert
        if value is None or _void(method):
            continue
        returned, slot = proven_type(program, value), declared.get(method.return_type.nid)
        if type(value).__name__ in ("EmptyLit", "NoneLit") and getattr(slot, "kind", None) in (
            TypeKind.CLASS,
            TypeKind.INTERFACE,
        ):
            continue  # RETURN (EMPTY) into a class slot is never admitted (E2182)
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
