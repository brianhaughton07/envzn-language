# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/ndarray_diagnostics.py — dense N-D array primitive (#31)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.ndarray_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Structural rules for the dense N-D array primitive `float64[,]` / `float64[m,n]`
#   / `float64[3,4]` (#31). This pass enforces:
#
#     E2122  an `a[i, j, …]` subscript must carry one index per axis (the coord
#            count must equal the receiver's declared rank).
#     E2123  a compile-time fixed extent `float64[3,4]` must be positive.
#
#   Sibling rules that live elsewhere:
#     * OBJECT ELEMENTS ARE NOW LEGAL (2026-07-14, the object-element N-D design).
#       This comment previously claimed a non-blittable element was "parse-prevented"
#       — the parser gated the ND form on a primitive head, so `String[m,n]` could
#       never parse. That gate is GONE: the ND form now admits String / class /
#       interface / struct elements, backed by `_NdObjectArray` (the non-blittable
#       column of the array 2x2), selected in C++ via `EvNdArray` /
#       `ev_is_blittable_v<T>`. There is therefore NO non-blittable-element
#       rejection to make here, by design.
#     * what an object element DOES still forbid is whole-array arithmetic —
#       `a + b` is element-wise (Hadamard) and meaningless for a String cell. That
#       is E2132, checked in expr_diagnostics._check_ndarray_arith (it needs the
#       expression types, which this structural pass does not carry).
#     * object-cell relocation (`a[i,j] = a[k,l]` must be `:=`) is E5025, in
#       expr_diagnostics._check_object_array_slot_relocation — the same rule the
#       1-D object array has carried since 2026-06-08, now widened to MultiIndexExpr.
#     * malformed spec (E1135 — axes all-empty or all-sized) is enforced at parse
#       time, where the `[,]` vs `[m,n]` shape is decided.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.ndarray_diagnostics — N-D array element / rank / dimension rules."""

from __future__ import annotations

# Per-class cached `fields` / `is_dataclass` (same answers; these walkers ask per node).
from compiler.common.dataclass_fields import fields_of as _fields_of, is_dataclass as _is_dataclass
from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ces import file_of
from compiler.analyze.control_flow_scope import executable_bodies, index_for, owner_params
from compiler.common.ast_nodes import (
    UnaryExpr,
    IntLit,
    MultiIndexExpr,
    IndexExpr,
    VarRef,
    VarDecl,
    NdForEachStmt,
)
# DEAD-CANDIDATE 2026-10-07 — TypeRef: used only by the retired whole-program walk below.

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _walk(node):
    """Yield every dataclass AST node reachable from `node` (depth-first)."""
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for x in node:
            yield from _walk(x)
        return
    if _is_dataclass(node) and not isinstance(node, type):
        yield node
        for f in _fields_of(node):
            yield from _walk(getattr(node, f.name, None))


def _range_depends_on(inner, outer) -> bool:
    """True when the inner FOR's start, end or step names the outer loop's
    variable or a local the outer body declares — the inner range then changes
    with each outer iteration, and the two loops cannot trade places."""
    outer_names = {getattr(outer, "var", None)}
    outer_names |= {n.name for n in _walk(getattr(outer, "body", None)) if isinstance(n, VarDecl)}
    bounds = [
        getattr(inner, "from_expr", None),
        getattr(inner, "to_expr", None),
        getattr(inner, "step", None),
    ]
    return any(isinstance(n, VarRef) and n.name in outer_names for n in _walk(bounds))


def _line(node) -> int:
    return getattr(node, "line", 0) or 0


def _judge_axes(program, index, src: str) -> None:
    """E2122 by the receiver's RESOLVED rank (gh #552): every subscript and every
    coordinate iterator whose receiver types as an N-D array — a field, a chain, a
    call result, not only a name the walk below tracks. A match vouches
    AXIS_COUNT_MATCHES / ND_ITERABLE_IS_NDARRAY."""
    from compiler.analyze.resolve_names import ensure_expression_types_resolved, resolved_of
    from compiler.common.resolved_type import TypeKind

    resolved_types = ensure_expression_types_resolved(program, index)
    ledger = getattr(program, "verdict_ledger", None)
    for entry in index.nodes_of_kind(("MultiIndexExpr", "IndexExpr", "NdForEachStmt")):
        node = entry.node
        if isinstance(node, NdForEachStmt):
            receiver, given, claim = node.iterable, len(node.coords), "ND_ITERABLE_IS_NDARRAY"
        else:
            receiver = node.obj
            given = len(node.indices) if isinstance(node, MultiIndexExpr) else 1
            claim = "AXIS_COUNT_MATCHES"
        t = resolved_of(resolved_types, receiver)
        if t is not None and t.kind is TypeKind.REFERENCE and t.args:
            t = t.args[0]
        if t is None or t.kind not in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY) or not t.dims:
            continue
        if given != len(t.dims):
            if ces._ces is not None:
                ces._ces.report_fatal(
                    2122,
                    file_of(node) or entry.source_file or src,
                    _line(node),
                    getattr(node, "col", 0) or 0,
                    at=node,
                )
            raise ValueError(
                f"line {_line(node)}: {given} subscripts on an array of rank "
                f"{len(t.dims)}. See E2122."
            )
        if ledger is not None and ledger.has_entry(node) and ledger.entry_of(node).owes(claim):
            from compiler.analyze.acceptance import obligations as owed
            from compiler.analyze.acceptance.proof import vouch

            vouch(program, node, getattr(owed, claim), "ndarray")


def diagnose_ndarray(program: "Program", src: str = "", index=None) -> None:
    if ces._ces is None:
        return

    # ── per-TypeRef: E2123 positive fixed extent (ND) + E2124 chained brackets ──
    # Every TypeRef once, off the shared node index (Phase 7 step 7), each
    # reported in ITS file with the caret on the type: `_walk(program)` reached a
    # shared TypeRef once per path to it (a CREATE's type arguments alias the
    # declaration's), and named the module's first file at column 0 whichever file
    # held the type.
    index = index_for(program, index, src)
    # Every TypeRef below is judged and every refusal is fatal, so a build that gets
    # past this pass has legal N-D shapes; fixed_array_diagnostics (which the pipeline
    # orders after it, `nd_shapes_judged`) vouches TYPE_SHAPE_LEGAL on that basis.
    for entry in index.nodes_of_kind("TypeRef"):
        node = entry.node
        node_src = entry.source_file or src
        if getattr(node, "is_ndarray", False):
            for d in getattr(node, "nd_dims", None) or []:
                if getattr(d, "value", None) is not None and d.value <= 0:
                    ces._ces.report_fatal(
                        2123, node_src, _line(node), getattr(node, "col", 0) or 0, at=node
                    )
            # A NEGATIVE LITERAL extent (`float64[-1,4]`) parses as an expression, so it
            # took the runtime-extent form and was never checked (Brian, 2026-10-30: a
            # negative literal extent is a compile error). A runtime zero stays legal.
            for x in getattr(node, "nd_dim_exprs", None) or []:
                if (
                    isinstance(x, UnaryExpr)
                    and x.op == "-"
                    and isinstance(x.expr, IntLit)
                    and x.expr.value > 0
                ):
                    ces._ces.report_fatal(
                        2123, node_src, _line(node), getattr(node, "col", 0) or 0, at=node
                    )
        # E2124: chained fixed-dim brackets `T[N][M]` (>1 fixed dim, not SSO) are
        # retired — they used to fold to a flat 1-D array (wrong). The dense N-D
        # array is the comma form `T[N,M]`. (Parametric `Foo[K,V][]` is params +
        # array shorthand, not fixed_dims, so it never trips this.)
        elif len(getattr(node, "fixed_dims", None) or []) > 1 and not getattr(
            node, "is_sso", False
        ):
            ces._ces.report_fatal(
                2124, node_src, _line(node), getattr(node, "col", 0) or 0, at=node
            )

    _judge_axes(program, index, src)

    # ── E2122 rank mismatch (per method: track ND var ranks, check subscripts) ──
    # Every executable body — METHOD, INIT, CONVERSIONS operator and CLEANUP
    # (Phase 7 step 7); the list this replaces stopped at METHOD + INIT.
    for m, _cls, body in executable_bodies(index):
        ranks: dict[str, int] = {}  # ND var name → declared rank, this body
        for p in owner_params(m):
            t = getattr(p, "type", None)
            if t is not None and getattr(t, "is_ndarray", False):
                ranks[p.name] = t.nd_rank
        for node in _walk(body):
            if isinstance(node, VarDecl):
                t = getattr(node, "type", None)
                if t is not None and getattr(t, "is_ndarray", False):
                    ranks[node.name] = t.nd_rank
        for node in _walk(body):
            # `a[i, j, …]` (MultiIndexExpr, ≥2 coords) and a 1-coord `a[i]`
            # (IndexExpr) are both subscripts; on an ND receiver the coord
            # count must equal the declared rank (ND rank is always ≥ 2, so
            # a single `a[i]` on an ND var is a mismatch).
            if isinstance(node, MultiIndexExpr):
                obj, coords = node.obj, len(node.indices)
            elif isinstance(node, IndexExpr):
                obj, coords = node.obj, 1
            else:
                continue
            if isinstance(obj, VarRef) and obj.name in ranks and coords != ranks[obj.name]:
                ces._ces.report_fatal(
                    2122, file_of(node) or src, _line(node), getattr(node, "col", 0) or 0, at=node
                )

        # ── E2122 arity check on the coordinate iterator `FOR (i,j) IN g` ──
        for node in _walk(body):
            if not isinstance(node, NdForEachStmt):
                continue
            it = node.iterable
            if isinstance(it, VarRef) and it.name in ranks and len(node.coords) != ranks[it.name]:
                ces._ces.report_fatal(
                    2122, file_of(node) or src, _line(node), getattr(node, "col", 0) or 0, at=node
                )

        # ── W10094 cache-hostile loop nest (teaching diagnostic) ──
        # Column-major: axis-0 is contiguous (stride 1), higher axes stride
        # the slow way. A `FOR outer: FOR inner: … a[outer, … inner …]` nest
        # — where the contiguous axis-0 coordinate is the OUTER loop var and
        # the innermost loop var indexes a slower axis — walks memory in the
        # cache-hostile order. Suggest swapping the loop order.
        for outer in _walk(body):
            if type(outer).__name__ != "ForStmt":
                continue
            ov = getattr(outer, "var", None)
            for inner in _walk(getattr(outer, "body", None)):
                if inner is outer or type(inner).__name__ != "ForStmt":
                    continue
                iv = getattr(inner, "var", None)
                if iv is None or iv == ov:
                    continue
                # The advice is to SWAP the two loops, which is only
                # possible when the inner loop's range does not depend on
                # the outer iteration: `FOR k …: FOR d = 0 UNTIL len[k]`
                # cannot be swapped, so saying it should be is wrong.
                if _range_depends_on(inner, outer):
                    continue
                for mi in _walk(getattr(inner, "body", None)):
                    if not isinstance(mi, MultiIndexExpr):
                        continue
                    if not (isinstance(mi.obj, VarRef) and mi.obj.name in ranks):
                        continue
                    cs = mi.indices
                    if not cs:
                        continue
                    c0_is_outer = isinstance(cs[0], VarRef) and cs[0].name == ov
                    inner_in_slow = any(isinstance(c, VarRef) and c.name == iv for c in cs[1:])
                    if c0_is_outer and inner_in_slow:
                        ces._ces.report_warning(
                            10094, file_of(inner) or src, _line(inner) or _line(mi), 0
                        )


# ── DEAD-CANDIDATE 2026-10-07 — the whole-program TypeRef walk and the METHOD + INIT body list
# `diagnose_ndarray` used before the node index (Phase 7 step 7); remove after a clean
# full-suite run.
# for node in _walk(program):
#     if not isinstance(node, TypeRef):
#         continue
#     if getattr(node, "is_ndarray", False):
#         for d in getattr(node, "nd_dims", None) or []:
#             if getattr(d, "value", None) is not None and d.value <= 0:
#                 ces._ces.report_fatal(2123, src, _line(node), 0)
#
# for cls in getattr(program, "classes", []) or []:
#     inits = [cls.init] + list(getattr(cls, "extra_inits", []) or [])
#     for m in list(getattr(cls, "methods", []) or []) + [i for i in inits if i is not None]:
#         ranks: dict[str, int] = {}      # ND var name → declared rank, this method
#         for p in getattr(m, "params", []) or []:
