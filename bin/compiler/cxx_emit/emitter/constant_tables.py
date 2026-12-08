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
for the gated cells lowering (common/native_gate.py)."""

from __future__ import annotations

from compiler.evir import nodes as ir


def is_c_cells(e, const_locals, owner) -> bool:
    """Does:    tests whether `e` is an array that is C's own array of its cells behind the
             switch gate: a fixed `T[N]`, or a CONSTANT table.
    When:    the C++ emitter's array sites: call_core (`_e_IrCall`, `_is_cells`),
             expr_index_create (`_storage_cell`, `_e_IrIndex`, `_e_IrProvenReadAt`) and
             expr_ref (`_e_IrFieldRead`).
    Expects: e: an EvIR expression, possibly reached through a REFERENCE the caller has
             already dereferenced. const_locals: the names the current body's constant lets
             declared. owner: the IrClass or IrNamespace whose body is being emitted.
    Returns: True for a FIXED_ARRAY, also when it is the referent of a REFERENCE type;
             otherwise is_constant_table's answer.
    Mutates: nothing.
    Fails:   False for an expression with no type, or any other array.
    Errors:  never.
    """
    t = getattr(e, "type", None)
    if t is not None and t.kind.name == "REFERENCE" and t.args:
        t = t.args[0]
    if t is not None and t.kind.name == "FIXED_ARRAY":
        return True
    return is_constant_table(e, const_locals, owner)


def is_constant_table(e, const_locals, owner) -> bool:
    """Does:    tests whether `e` names a CONSTANT array table.
    When:    is_c_cells, and call_args._constant_table_view.
    Expects: e: an EvIR expression. const_locals: the names the current body's constant lets
             declared (a method-body `CONSTANT T[] NAME`). owner: the IrClass or IrNamespace
             whose fields an implicit-self read names.
    Returns: True when `e` has an array type (ARRAY, FIXED_ARRAY or SSO_ARRAY) and is a class
             or namespace CONSTANT (`Class::NAME`), a `.NAME` read on `owner` of a field
             marked constant, or a local listed in `const_locals`.
    Mutates: nothing.
    Fails:   False for a FOREIGN BIND CONSTANT (a CONSTANT reference with no owner), for an
             expression with no type or a non-array type, and for any other node kind.
    Errors:  never.
    """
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
