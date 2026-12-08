# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/shape_peel.py — see through the representation-shape transitions.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# build_ir inserts pure C++-shape bridge nodes at the `=@` / borrow / reference-return
# edges (normalize_shapes.py: IrGetPointee/IrAddressOf; normalize_receivers.py and
# normalize_reference_sources.py: IrDeref, IrRefOf/IrPipeSlotRef/IrMutRefCast/
# IrElementRef). They change the C++
# REPRESENTATION (handle→pointer, value→address, cell→element-ref), never the
# SEMANTIC referent — so they are INVISIBLE to the memory-safety analyses: a field
# store or borrow bound THROUGH one still escapes / loans its wrapped source.
#
# The OFA passes (escape_flow E3040, loan_flow E6048, recovery_flow) were written
# against the pre-transition IR, so they must peel these wrappers before matching a
# source's shape — otherwise a genuine dangle/aliasing hides behind a transition node.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.evir import nodes as ir

# Single-child representation-shape wrappers (all carry `.inner`).
_SHAPE_WRAPPERS = (
    ir.IrGetPointee,
    ir.IrAddressOf,
    ir.IrDeref,
    ir.IrMutRefCast,
    ir.IrRefOf,
    ir.IrPipeSlotRef,
    ir.IrShared,
)  # a strong handle to the SAME object


def peel(src):
    """Does:    unwraps any reference-source / shape transition to the semantic source it
             bridges.
    When:    verify's escape_flow (E3040), loan_flow (E6048), recovery_flow, retention_flow and
             residence, and build_ir's site_marks, before they match a source's shape.
    Expects: src: an IR expression, or None.
    Returns: the peeled expression: through the single-child shape wrappers (IrGetPointee,
             IrAddressOf, IrDeref, IrMutRefCast, IrRefOf, IrPipeSlotRef, IrShared), an IrArrayView's
             cells and an IrCoerce's value; an IrElementRef becomes the equivalent IrIndex; the
             result passes through `ir.as_index`, so a guarded or proven subscript reads as the
             subscript it checks.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The single-child `.inner` wrappers are referent-preserving, so they peel away
    entirely. `IrElementRef(recv, index)`, however, is a CELL SELECTOR — the shape
    lowering of `recv[index]` — NOT a referent-preserving wrapper: its semantic
    source is the cell, not the array. Peeling it to `recv` would drop the index and
    collapse a cell borrow (`var:items[#<n>]`) to the owner (`var:items`), so a
    consumer keying at cell granularity (loan_flow's E6048) could no longer match a
    cell mutation. It therefore peels to the equivalent `IrIndex(obj=recv,
    index=index)` — exactly the untransitioned shape — which each consumer already handles
    at its own correct granularity (escape_flow roots to `.obj`; loan_flow keys the
    cell `base[#i]`; recovery_flow treats an index read as opaque).
    """
    while True:
        if isinstance(src, _SHAPE_WRAPPERS):
            src = src.inner
        elif isinstance(src, ir.IrElementRef):
            return ir.as_index(ir.IrIndex(obj=src.recv, index=src.index, span=src.span))
        elif isinstance(src, ir.IrArrayView):
            # a view of a fixed array's cells IS those cells: referent-preserving
            src = src.cells
        elif isinstance(src, ir.IrCoerce):
            # NOT added to `_SHAPE_WRAPPERS` above: those wrap a pure C++
            # REPRESENTATION bridge and are referent-preserving by construction
            # (a pointer to the SAME object, an address of the SAME cell).
            # `IrCoerce` is a VALUE change — a scalar widen/narrow/
            # reinterpret/octet-cast — like `IrConvert`, which this walk does
            # not peel. IrCoerce is peeled anyway, in its OWN arm here (not
            # merely "fall to `else: return src`"), so a structural-
            # mutator call whose primitive RESULT lands in a typed local
            # (`.value` under a `binary`/int coercion) is still visible to
            # `loan_flow._retained_mutation_key` as the call it wraps, rather
            # than opaque behind the wrapper (the retained-borrow shape).
            src = src.value
        else:
            # a guarded or proven subscript is the place of the subscript it checks
            return ir.as_index(src)
