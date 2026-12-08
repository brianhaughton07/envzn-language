# compiler/analyze/expression_type_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The typed facts, proven (Phase 9 of 11, step 4, types-expressions batch T1).

Every `*_TYPED` obligation claims one thing: the analyzer gave this expression a
type, and no part of it is the unknown type. No diagnostic rule checks that claim
— an untyped expression was, until the verdict model, simply a thing build_ir met
later — so its owner is the analyzer's typing itself. By the time the checks run
the types have settled (`resolve_expression_types`, then the octet adoption that
re-types a literal written for a `binary` slot), and this check reads each one
through `proven_type`, the one helper that refuses the unknown type.

What it leaves outstanding is the measurement Phase 9 drives to zero: an
expression the typer could not type. Each is a missing fact to compute or a real
defect to file, never a proof to relax.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch

_RULE = "expression_type_proofs"

# The kinds whose own type is the claim, and the claim each one owes.
_OWN_TYPE = {
    "IntLit": owed.LITERAL_TYPED,
    "FloatLit": owed.LITERAL_TYPED,
    "StringLit": owed.LITERAL_TYPED,
    "CharLit": owed.LITERAL_TYPED,
    "BoolLit": owed.LITERAL_TYPED,
    "BinaryLit": owed.LITERAL_TYPED,
    "ComplexLit": owed.LITERAL_TYPED,
    "StatusLit": owed.LITERAL_TYPED,
    "VarRef": owed.NAME_TYPED,
    "FieldAccess": owed.FIELD_TYPED,
    "SelfRef": owed.SELF_TYPED,
    "BinaryExpr": owed.RESULT_TYPED,
    "UnaryExpr": owed.RESULT_TYPED,
    "ConvertExpr": owed.RESULT_TYPED,
    "DuplicateExpr": owed.RESULT_TYPED,
    "IdentityExpr": owed.RESULT_TYPED,
    "ArrayLit": owed.RESULT_TYPED,
    "PipeResultExpr": owed.RESULT_TYPED,
    "IndexExpr": owed.SUBSCRIPT_TYPED,
    "MultiIndexExpr": owed.SUBSCRIPT_TYPED,
    "CreateExpr": owed.CREATE_TYPED,
    # A void call is typed `void`: it produces no value, and says so.
    "MethodCallExpr": owed.CALL_RESULT_TYPED,
}


def prove_expression_types(program, context) -> None:
    """Does:    vouches every typed claim the analyzer's types prove: an expression's own `*_TYPED`
             claim, an operator's operands, a call's arguments and pipe result, a declaration's and
             an assignment's target and value, name resolution, and a lambda's parameters and
             result.
    When:    the analyzer pipeline's expression_type_proofs pass (pipeline_definition), once the
             types have settled and the verdict ledger is open; tests/test_expression_type_proofs.py
             and the conversion, resolution and structural proof tests.
    Expects: program: the analyzed Program, carrying the ledger, expression types, call_resolutions,
             resolved_declared_types and symbols. context: the analysis context, whose node_index
             lists the nodes.
    Returns: nothing.
    Mutates: the program's verdict ledger: each claim proven is discharged.
    Fails:   does nothing for a node whose type is unknown or absent: its claim stays outstanding,
             the measurement Phase 9 drives to zero. With no ledger, every vouch does nothing.
    Errors:  none of its own; _prove_names_and_targets' AttributeError on a missing ledger
             propagates.
    """
    node_index = context.node_index
    for kind, obligation in _OWN_TYPE.items():
        for entry in node_index.nodes_of_kind(kind):
            if proven_type(program, entry.node) is not None:
                vouch(program, entry.node, obligation, _RULE)
    # An operator's operands, and a call's arguments: every one of them typed.
    for entry in node_index.nodes_of_kind("BinaryExpr"):
        operator = entry.node
        if (
            proven_type(program, operator.left) is not None
            and proven_type(program, operator.right) is not None
        ):
            vouch(program, operator, owed.OPERANDS_TYPED, _RULE)
    records = getattr(program, "call_resolutions", None) or {}
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        call = entry.node
        if all(proven_type(program, argument) is not None for argument in call.args or ()):
            vouch(program, call, owed.CALL_ARGUMENTS_TYPED, _RULE)
        if proven_type(program, call) is None and _pipe_slots_resolve(
            program, records.get(call.nid)
        ):
            # A pipe call read as a condition is typed by its callee's slots, which
            # the typer leaves to the pipe rules rather than giving the call a type.
            vouch(program, call, owed.CALL_RESULT_TYPED, _RULE)
    # A declaration: the place it declares has its written type, resolved; the
    # value, when it has one, is typed.
    declared = getattr(program, "resolved_declared_types", None) or {}
    for entry in node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        written = getattr(declaration, "type", None)
        if written is not None and is_proven(declared.get(written.nid)):
            vouch(program, declaration, owed.ASSIGNMENT_TARGET_TYPED, _RULE)
        if declaration.init is not None and (
            proven_type(program, declaration.init) is not None
            # EMPTY has no type of its own: it takes the slot's, under
            # either operator (`Widget w := EMPTY`).
            or (
                type(declaration.init).__name__ == "NoneLit"
                and written is not None
                and is_proven(declared.get(written.nid))
            )
        ):
            vouch(program, declaration, owed.ASSIGNMENT_VALUE_TYPED, _RULE)
    for entry in node_index.nodes_of_kind("AssignStmt"):
        assignment = entry.node
        if proven_type(program, assignment.expr) is not None:
            vouch(program, assignment, owed.ASSIGNMENT_VALUE_TYPED, _RULE)
    _prove_names_and_targets(program, node_index, declared)
    # A lambda literal's parameters are names only — the grammar gives them no
    # mode — so LAMBDA_PARAMS_PLAIN holds by construction. Its result is proven
    # where the typer judged and admitted every result (`lambda_results_accepted`).
    accepted = getattr(getattr(program, "symbols", None), "lambda_results_accepted", None) or set()
    for entry in node_index.nodes_of_kind("LambdaExpr"):
        vouch(program, entry.node, owed.LAMBDA_PARAMS_PLAIN, _RULE)
        if entry.node.nid in accepted:
            vouch(program, entry.node, owed.LAMBDA_RESULT_ACCEPTED, _RULE)


def _binds_or_names_super(node_index, entry) -> bool:
    """Does:    tests whether a VarRef is the parser's `__super__` (SUPER) or the `msg` a `WHEN
             FAILURE(msg):` pattern binds, neither of which reads a name that could fail to resolve.
    When:    _prove_names_and_targets, for every VarRef.
    Expects: node_index: the program's node index. entry: the VarRef's node-index entry.
    Returns: True for `__super__`, or for a StatusLit's `msg` that is the `pattern` of a
             WhenValueClause; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if entry.node.name == "__super__":
        return True
    if type(entry.parent).__name__ != "StatusLit" or entry.field_name != "msg":
        return False
    holder = node_index.entry_of(entry.parent)
    return (
        holder is not None
        and holder.field_name == "pattern"
        and type(holder.parent).__name__ == "WhenValueClause"
    )


def _prove_names_and_targets(program, node_index, declared: dict) -> None:
    """Does:    vouches the resolution the typer decided before the ledger opened (types-expressions
             T2): a name read's NAME_RESOLVED, a declaration's and a bound assignment's
             ASSIGNMENT_TARGET_RESOLVED, and a bound assignment's ASSIGNMENT_TARGET_TYPED.
    When:    prove_expression_types, after the typed claims.
    Expects: program: the analyzed Program, whose `verdict_ledger` is open. node_index: its node
             index. declared: resolved_declared_types, keyed by TypeRef nid.
    Returns: nothing.
    Mutates: the program's verdict ledger, as above; a `__super__` or bound `msg` VarRef also has
             every one of NAME_RESOLVED, NAME_TYPED, NAME_IS_VALUE and REFERENCE_BOUND_BEFORE_READ
             it still owes discharged, and a receiver that names a type gets NAME_TYPED too.
    Fails:   leaves owed a name with no type that names no type, an assignment the typer's scope
             lookup did not bind, and a bound target whose type is unproven.
    Errors:  AttributeError when a `__super__` or bound `msg` VarRef is met with no ledger open (it
             reads the ledger directly): the pipeline always opens one first.

    A name read is resolved when the typer gave it a type: it types a name only by
    binding it (a local, parameter, field or constant) or by finding the type it
    names. A declaration binds the very target it declares. An assignment's target
    is resolved when the typer's scope lookup bound it (`bound_assign_targets`, the
    positive branch of `_resolve_assign_target`), and typed when that binding's
    written type resolved; a chained target's is the last field's, the typer's fold of
    the chain (`chained_target_types`).
    """
    ledger = program.verdict_ledger
    for entry in node_index.nodes_of_kind("VarRef"):
        if _binds_or_names_super(node_index, entry):
            # `msg` in `WHEN FAILURE(msg):` declares the status's message, and the
            # parser's `__super__` is SUPER, the instance's own parent part: neither
            # reads a name that could fail to resolve. The pattern binds `msg`, so
            # it is bound where it stands, never read before.
            for claim in (
                owed.NAME_RESOLVED,
                owed.NAME_TYPED,
                owed.NAME_IS_VALUE,
                owed.REFERENCE_BOUND_BEFORE_READ,
            ):
                if (
                    ledger.has_entry(entry.node)
                    and claim.name in ledger.entry_of(entry.node).outstanding
                ):
                    vouch(program, entry.node, claim, _RULE)
            continue
        if proven_type(program, entry.node) is not None:
            vouch(program, entry.node, owed.NAME_RESOLVED, _RULE)
        elif _names_a_type(program, entry):
            # A receiver that names a type (`Mode.FAST`, a static call): its
            # resolution is that type, resolved strictly in the receiver's scope.
            vouch(program, entry.node, owed.NAME_RESOLVED, _RULE)
            vouch(program, entry.node, owed.NAME_TYPED, _RULE)
    for entry in node_index.nodes_of_kind("VarDecl"):
        vouch(program, entry.node, owed.ASSIGNMENT_TARGET_RESOLVED, _RULE)
    tables = getattr(program, "symbols", None)
    bound_targets = getattr(tables, "bound_assign_targets", None) or {}
    for entry in node_index.nodes_of_kind("AssignStmt"):
        assignment = entry.node
        binding = bound_targets.get(assignment.nid)
        if binding is None:
            continue
        vouch(program, assignment, owed.ASSIGNMENT_TARGET_RESOLVED, _RULE)
        if assignment.chain:
            from compiler.analyze.conversion_proofs import _chained_place

            target_type = _chained_place(program, tables, assignment, entry)
        else:
            target_type = declared.get(getattr(binding, "nid", None))
        if is_proven(target_type):
            vouch(program, assignment, owed.ASSIGNMENT_TARGET_TYPED, _RULE)


def _names_a_type(program, entry) -> bool:
    """Does:    tests whether a name in receiver position names a type (`Mode.FAST`, a static call).
    When:    _prove_names_and_targets, for a VarRef the typer gave no type.
    Expects: program: the analyzed Program. entry: the VarRef's node-index entry.
    Returns: True when acceptance/proof.names_a_type resolves it strictly in its own scope.
    Mutates: nothing.
    Fails:   answers False for a name not in receiver position or one that names no type.
    Errors:  none of its own; names_a_type's propagate.
    """
    from compiler.analyze.acceptance.proof import names_a_type

    return names_a_type(program, entry) is not None


def _pipe_slots_resolve(program, record) -> bool:
    """Does:    tests whether a call's resolved callee returns a pipe-XOR, `(T value | STATUS s)`,
             every slot of which resolves to a proven type.
    When:    prove_expression_types, for a call the typer gave no type (a pipe call read as a
             condition).
    Expects: program: the analyzed Program. record: the call's call-resolution record, or None.
    Returns: True when the callee is a MethodDecl, ForeignDecl or MethodSig with a return type, one
             of its slots is STATUS, and every slot resolves; False otherwise.
    Mutates: nothing.
    Fails:   answers False for no record, no callee, a callee of another kind, no STATUS slot, or a
             slot whose resolution raises CompilerInvariantError.
    Errors:  never; resolve_operand's CompilerInvariantError is caught.
    """
    decl = record.decl if record is not None else None
    if decl is None or type(decl).__name__ not in ("MethodDecl", "ForeignDecl", "MethodSig"):
        return False
    slots = [decl.return_type, *[p.type for p in (decl.extra_returns or [])]]
    if decl.return_type is None or not any(getattr(t, "name", None) == "STATUS" for t in slots):
        return False
    from compiler.analyze.resolve_names import resolve_operand
    from compiler.common.ces import CompilerInvariantError

    try:
        return all(is_proven(resolve_operand(program, t)) for t in slots)
    except CompilerInvariantError:
        return False
