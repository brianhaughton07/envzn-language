# compiler/analyze/acceptance/proof.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""How a rule vouches for a node (Phase 9 of 11, step 4).

A rule discharges an obligation only from its positive branch:

    if <proven good>:
        vouch(program, node, OBLIGATION, "rule_name")
        return
    <report the specific diagnostic>

The ledger travels on the program (`program.verdict_ledger`, opened by the
`verdict_ledger` prepare), as the analyzer's other facts do. With no ledger open
— the resolution prefix, a pass run alone in a unit test — `vouch` does nothing,
so a rule needs no second code path for those callers.

No proof may accept the unknown type (design D6): a predicate reads a type
through `proven_type`, the one place that refuses it, never by checking that an
entry exists. E10 found the prototype that did the latter "proving" `?`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeGuard

from compiler.analyze.resolve_names import resolved_type_of
from compiler.common.resolved_type import ResolvedType, TypeKind

if TYPE_CHECKING:
    from compiler.analyze.acceptance.obligations import Obligation


def proven_type(program, node) -> ResolvedType | None:
    """Does:    reads the resolved type of the expression `node`, refusing the unknown type anywhere
             inside it (`int32[?]` proves no more than `?`).
    When:    every rule that proves a property of an expression's type: the `*_proofs.py` passes
             (array, access, conversion, operator, ownership, foreign, …) and many
             `*_diagnostics.py` passes.
    Expects: program: the analyzed Program. node: an expression node.
    Returns: the ResolvedType; None when the analyzer did not type the node or the type holds
             UNKNOWN.
    Mutates: nothing.
    Fails:   returns None for an untyped or partly unknown expression, so no proof accepts it
             (design D6).
    Errors:  never.
    """
    resolved = resolved_type_of(program, node)
    if resolved is None or _holds_unknown(resolved):
        return None
    return resolved


def is_proven(resolved: ResolvedType | None) -> TypeGuard[ResolvedType]:
    """Does:    tells whether a type a rule already has in hand holds no unknown part.
    When:    written_type and names_a_type; rules that resolved a type themselves rather than
             reading one off an expression (oop, ownership, array, access, control-flow proofs,
             resolve_names, …).
    Expects: resolved: a ResolvedType, or None.
    Returns: True for a type with no UNKNOWN anywhere in it; False for None. A TypeGuard, so the
             type checker narrows `resolved` on True.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return resolved is not None and not _holds_unknown(resolved)


def _holds_unknown(resolved: ResolvedType) -> bool:
    """Does:    tells whether the type, or any of its type arguments at any depth, is UNKNOWN.
    When:    proven_type and is_proven; itself, recursively.
    Expects: resolved: a ResolvedType.
    Returns: True when an UNKNOWN is found.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved.kind is TypeKind.UNKNOWN:
        return True
    return any(_holds_unknown(argument) for argument in resolved.args)


def vouch(program, node, obligation: "Obligation", rule: str) -> None:
    """Does:    records that `rule` proved `obligation` for `node` in the program's ledger.
    When:    every rule's positive branch: the `*_proofs.py` passes and the `*_diagnostics.py`
             passes that vouch.
    Expects: program: the Program. node: a node the ledger opened. obligation: an Obligation it
             owes. rule: the rule's name.
    Returns: nothing.
    Mutates: the program's verdict ledger, through VerdictLedger.discharge.
    Fails:   does nothing when no ledger is open: the resolution prefix, or a pass run alone in a
             unit test.
    Errors:  none of its own; discharge's CompilerInvariantError propagates on a misuse (a compiler
             bug).
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    ledger.discharge(node, obligation, rule)


def written_type(program, entry) -> "ResolvedType | None":
    """Does:    resolves a written TypeRef: the declared-type table's resolution, or a strict
             resolution in the TypeRef's own scope for one the table does not hold.
    When:    proof passes that judge written types (access, array, foreign, generic proofs;
             method_sig_diagnostics).
    Expects: program: the analyzed Program, carrying `resolved_declared_types`. entry: the TypeRef's
             node index entry.
    Returns: the ResolvedType; None when it does not resolve whole.
    Mutates: nothing.
    Fails:   returns None for a type holding UNKNOWN, or when the strict resolution refuses
             (TypeResolutionRefused, ValueError, KeyError).
    Errors:  never.

    The table misses a TypeRef inside an expression: `x INTO int64`, `SIZE OF T`, a CREATE's type
    argument.
    """
    declared = getattr(program, "resolved_declared_types", None) or {}
    resolved = declared.get(getattr(entry.node, "nid", None))
    if resolved is not None:
        return resolved if is_proven(resolved) else None
    from compiler.analyze.resolve_names import _scope_of, run_universe
    from compiler.common.type_resolution import TypeResolutionRefused, resolve_typeref

    try:
        resolved = resolve_typeref(
            entry.node, run_universe(program), type_params=_scope_of(entry), strict=True
        )
    except (TypeResolutionRefused, ValueError, KeyError):
        return None
    return resolved if is_proven(resolved) else None


def names_a_type(program, entry) -> "ResolvedType | None":
    """Does:    resolves the type a name in receiver position names: the object of a field read or a
             method call, resolved strictly in its own scope.
    When:    access, expression_type, foreign and ownership proofs, judging a receiver that may be a
             type.
    Expects: program: the analyzed Program. entry: a node index entry.
    Returns: the ResolvedType; None when the entry is not a VarRef in the `obj` field of a
             FieldAccess or MethodCallExpr, or the name does not resolve to a proven type.
    Mutates: nothing.
    Fails:   returns None for anything but a receiver name that names a type.
    Errors:  none of its own; an exception other than TypeResolutionRefused from resolve_typeref
             propagates.
    """
    if entry.field_name != "obj" or type(entry.parent).__name__ not in (
        "FieldAccess",
        "MethodCallExpr",
    ):
        return None
    from compiler.analyze.resolve_names import _scope_of, run_universe
    from compiler.common.ast_nodes import TypeRef
    from compiler.common.type_resolution import TypeResolutionRefused, resolve_typeref

    name = entry.node
    if type(name).__name__ != "VarRef":
        return None
    try:
        resolved = resolve_typeref(
            TypeRef(name.name, namespace=name.qualifier),
            run_universe(program),
            type_params=_scope_of(entry),
            strict=True,
        )
    except TypeResolutionRefused:
        return None
    return resolved if is_proven(resolved) else None


def hold_module_rule(program, claim_name: str) -> None:
    """Does:    records that a module-level rule which runs before the verdict ledger opens judged
             `program` and found `claim_name` held.
    When:    rules that run before the ledger exists: analyze/driver.py, group_diagnostics,
             driver/module_build.py.
    Expects: program: the Program. claim_name: the name of a module-level obligation.
    Returns: nothing.
    Mutates: program.module_rules_held: adds the name, creating the set if absent.
    Fails:   never.
    Errors:  never.

    `module_proofs` vouches it once the ledger exists (Phase 9 of 11, step 4).
    """
    held = getattr(program, "module_rules_held", None) or set()
    held.add(claim_name)
    program.module_rules_held = held


def vouch_module_rule(program, claim_name: str, rule: str) -> None:
    """Does:    vouches a module-level claim on the Program, where it is owed, for a rule that runs
             after the ledger opens.
    When:    module_checks; the pipeline's late module rules (pipeline_definition);
             prove_held_module_rules.
    Expects: program: the Program. claim_name: the name of an obligation in obligations.py. rule:
             the proving rule's name.
    Returns: nothing.
    Mutates: the verdict ledger: discharges the claim on the Program's entry.
    Fails:   does nothing when no ledger is open, the Program has no entry, or the Program does not
             owe the claim.
    Errors:  none of its own; an AttributeError propagates when claim_name names no obligation (a
             compiler bug).
    """
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(program)
        or not ledger.entry_of(program).owes(claim_name)
    ):
        return
    from compiler.analyze.acceptance import obligations

    vouch(program, program, getattr(obligations, claim_name), rule)


def is_discard_slot_type(entry) -> bool:
    """Does:    tells whether a TypeRef is the placeholder (`?`) of a multi-assignment slot that
             writes no type.
    When:    access_proofs and resolve_names, which skip it.
    Expects: entry: a node index entry.
    Returns: True for a `?` TypeRef in the `first_type` or `extra_types` field of a MultiAssignStmt.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A `$?` discard binds nothing, and an existing name (`q, $? = .divmod(9, 2)`) was typed where it
    was declared — either way there is no type here to resolve or to hide.
    """
    node, stmt = entry.node, getattr(entry, "parent", None)
    return (
        getattr(node, "name", None) == "?"
        and type(stmt).__name__ == "MultiAssignStmt"
        and entry.field_name in ("first_type", "extra_types")
    )
