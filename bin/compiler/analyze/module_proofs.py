# compiler/analyze/module_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Module-level names, proven current (Phase 9 of 11, step 4, module).

The retired-name rule fires exactly when a name is in its tables (Thread,
ThreadSwitchboard, `send_message`, `currentThread` …), so a name outside them is
proven current by the same tables. A type named outside the kernel is proven not
kernel-internal when it is neither a `_cxx*` type nor a primitive's backing class.
The program-wide claims (manifest name, entry point, dependencies, aliases) read
the manifest and stay owed here.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import vouch
from compiler.analyze.concurrency_migration_diagnostics import (
    _RETIRED_CLASSES,
    _RETIRED_IDENTS,
    _RETIRED_METHODS,
)
from compiler.common import primitives

_RULE = "module_proofs"


def prove_module_names(program, context) -> None:
    """Vouch for every name, type and method that the retired tables do not list."""
    node_index = context.node_index
    backing = {p.backing_class for p in primitives.PRIMITIVES if p.backing_class}
    for entry in node_index.nodes_of_kind("VarRef"):
        if entry.node.name not in _RETIRED_IDENTS and entry.node.name not in _RETIRED_CLASSES:
            vouch(program, entry.node, owed.NOT_RETIRED_NAME, _RULE)
    for entry in node_index.nodes_of_kind("TypeRef"):
        name = entry.node.name or ""
        if name not in _RETIRED_CLASSES:
            vouch(program, entry.node, owed.TYPE_NOT_RETIRED, _RULE)
        if not name.startswith("_cxx") and name not in backing:
            vouch(program, entry.node, owed.TYPE_NOT_KERNEL_INTERNAL, _RULE)
    for entry in node_index.nodes_of_kind("MethodCallExpr"):
        if entry.node.method not in _RETIRED_METHODS:
            vouch(program, entry.node, owed.NOT_RETIRED_METHOD, _RULE)
    prove_held_module_rules(program)


def prove_held_module_rules(program) -> None:
    """The module-level claims rules judged before the ledger opened, read from the
    record each left on the Program (`hold_module_rule`)."""
    from compiler.analyze.acceptance.proof import vouch_module_rule

    for claim_name in sorted(getattr(program, "module_rules_held", None) or ()):
        vouch_module_rule(program, claim_name, "module_structure")
