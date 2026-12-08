# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/constant_tables.py — which arrays are C's own array of cells.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.cxx_emit.emitter.constant_tables
# ─────────────────────────────────────────────────────────────────────────────
"""Which EvIR expressions name a CONSTANT array table — the C++ emitter's question
for the gated cells lowering (common/native_gate.py; native-array-primitive-design §19)."""

from __future__ import annotations

from compiler.evir import nodes as ir


def is_c_cells(e, const_locals, owner) -> bool:
    """`e` is an array that is C's own array of its cells behind the switch gate: a
    CONSTANT table, or a fixed `T[N]` (native-array-primitive-design §6, §19.2) —
    through a REFERENCE too, which the caller has already dereferenced."""
    t = getattr(e, "type", None)
    if t is not None and t.kind.name == "REFERENCE" and t.args:
        t = t.args[0]
    if t is not None and t.kind.name == "FIXED_ARRAY":
        return True
    return is_constant_table(e, const_locals, owner)


def is_constant_table(e, const_locals, owner) -> bool:
    """`e` names a CONSTANT array: a class or namespace CONSTANT (`Class::NAME`, or
    `.NAME` read on the enclosing `owner`) or a method-body `CONSTANT T[] NAME`
    (`const_locals`, the names the current body's constant lets declared)."""
    t = getattr(e, "type", None)
    if t is None or t.kind.name not in ("ARRAY", "FIXED_ARRAY", "SSO_ARRAY"):
        return False
    if isinstance(e, ir.IrVarRef):
        if e.binding is ir.Binding.CONSTANT:
            return e.owner is not None  # owner None = a FOREIGN BIND CONSTANT
        return e.binding is ir.Binding.LOCAL and e.name in const_locals
    if isinstance(e, ir.IrFieldRead) and isinstance(e.obj, ir.IrSelf):
        return any(f.name == e.field and f.is_constant for f in getattr(owner, "fields", ()))
    return False
