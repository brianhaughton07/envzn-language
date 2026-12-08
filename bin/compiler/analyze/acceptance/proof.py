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
    """The resolved type of the expression `node`, or None when the analyzer did
    not type it or the unknown type is anywhere inside it (`int32[?]` proves no
    more than `?`)."""
    resolved = resolved_type_of(program, node)
    if resolved is None or _holds_unknown(resolved):
        return None
    return resolved


def is_proven(resolved: ResolvedType | None) -> TypeGuard[ResolvedType]:
    """True for a resolved type with no unknown part — for a type a rule has in
    hand rather than one read off an expression."""
    return resolved is not None and not _holds_unknown(resolved)


def _holds_unknown(resolved: ResolvedType) -> bool:
    if resolved.kind is TypeKind.UNKNOWN:
        return True
    return any(_holds_unknown(argument) for argument in resolved.args)


def vouch(program, node, obligation: "Obligation", rule: str) -> None:
    """Record that `rule` proved `obligation` for `node` in the program's ledger.
    Only from a positive branch; nothing happens when no ledger is open."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    ledger.discharge(node, obligation, rule)


def written_type(program, entry) -> "ResolvedType | None":
    """A written TypeRef's resolution: the declared-type table's, or — for a TypeRef
    the table does not hold (one inside an expression: `x INTO int64`, `SIZE OF T`, a
    CREATE's type argument) — a strict resolution in the TypeRef's own scope. None
    when it does not resolve whole."""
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
    """The type a name in receiver position (a field read's or a call's object)
    names, resolved strictly in its own scope; None when it is not one."""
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
    """Record that a module-level rule which runs before the verdict ledger opens
    judged `program` and found `claim_name` held; `module_proofs` vouches it once
    the ledger exists (Phase 9 of 11, step 4)."""
    held = getattr(program, "module_rules_held", None) or set()
    held.add(claim_name)
    program.module_rules_held = held


def vouch_module_rule(program, claim_name: str, rule: str) -> None:
    """Vouch a module-level claim on the Program, where it is owed — for a rule that
    runs after the ledger opens."""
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
    """The placeholder TypeRef (`?`) of a multi-assignment slot that writes no type:
    a `$?` discard binds nothing, and an existing name (`q, $? = .divmod(9, 2)`)
    was typed where it was declared — either way there is no type here to resolve
    or to hide."""
    node, stmt = entry.node, getattr(entry, "parent", None)
    return (
        getattr(node, "name", None) == "?"
        and type(stmt).__name__ == "MultiAssignStmt"
        and entry.field_name in ("first_type", "extra_types")
    )
