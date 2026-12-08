# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/ndarray_call_arg_diagnostics.py — fixed→spine call-arg check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.ndarray_call_arg_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire E2128 when a #31 COMPILE-TIME FIXED-shape N-D array (`float64[3,4]`,
#   lowered `EvNdArray<…, _FIXED, d0, …>`) is passed as a CALL ARGUMENT where a runtime-spine
#   `float64[,]` parameter (lowered `EvNdArray<…, _GROWABLE>`) is expected.
#
#   NOTE (2026-07-14, Phase A): the two forms are now ONE template family, and the
#   kernel carries a converting ctor between them — so this is NO LONGER a C++-type
#   impossibility. E2128 STAYS anyway, and deliberately: it is a LANGUAGE POLICY, not
#   a lowering artifact. The widen HEAP-ALLOCATES, and at a call argument that
#   allocation would be invisible (see below). Retiring E2128 because "the types now
#   convert" would silently reintroduce exactly the hidden per-call allocation the
#   readable trait forbids.
#
#   This is DELIBERATELY only the call-arg site. A fixed→spine conversion at a
#   *binding* (`float64[,] s := aFixed`, or a `RETURN`) already widens implicitly
#   via the EvIR `IrNdWiden` node — the freshly-allocated runtime array is the
#   named result there, so the heap materialization is visible. At a call argument
#   an implicit widen would be an invisible per-call allocation, against the
#   *readable* trait ("no hidden allocation", I.A) — so the developer binds it to
#   a `float64[,]` first, or writes `aFixed INTO float64[,]`. (Confirmed decision.)
#
#   NARROWED (2026-11-05, the view switch; §14.2a / E8 of native-array-primitive-
#   design, Brian): a `REFERENCE T[,]` parameter now takes the fixed array's VIEW, which
#   owns nothing and allocates nothing, so the hidden-allocation reason above no longer
#   applies there and E2128 lifts. It stays for an owning parameter (a copy) and a
#   `MUTABLE REFERENCE` one (which could re-extent).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_ndarray_call_arg(program)        — pass entry
#   _arg_is_fixed_nd(arg, expr_types)         — fixed-shape ND arg predicate
#   _param_is_spine_nd(param)                 — runtime-spine ND param predicate
#   _same_ndarray_shape(a, b)                 — same element + rank
#   _callee_candidates(call, current, tables, expr_types) — resolve overload set
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.ndarray_call_arg_diagnostics — E2128 fixed→spine call-arg."""

from __future__ import annotations

from compiler.analyze.control_flow_scope import index_for, owned
from compiler.analyze.resolve_names import ensure_expression_types_resolved, resolved_of, table_key
from typing import TYPE_CHECKING
from compiler.common.ast_nodes import type_by_nid

from compiler.common import ces
from compiler.common.ces import file_of
from compiler.common.ast_nodes import CreateExpr, SelfRef, TypeRef
from compiler.common.resolved_type import TypeKind

# DEAD-CANDIDATE 2026-10-07 — MethodCallExpr: used only by the retired walk below.
if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_ndarray_call_arg(program: "Program", index=None) -> None:
    """Walk every method / INIT body; for each call, fire E2128 on any argument
    that is a fixed-shape N-D array bound to a runtime-spine `float64[,]`
    parameter."""
    tables = getattr(program, "symbols", None)
    expr_types = getattr(program, "expr_types", None)
    if tables is None or expr_types is None:
        return
    source_file = getattr(program, "source_file", "")
    # Every call and CREATE in every executable body, off the shared node index
    # (Phase 7 step 7). The list this replaces read extra INITs from
    # `additional_inits` (the field is `extra_inits`), so a second INIT was never
    # checked, and it stopped at METHOD + INIT.
    index = index_for(program, index, source_file)
    # Each receiver's resolved type (Phase 8 of 11, step 10).
    resolved_types = ensure_expression_types_resolved(program, index)
    for entry, _owner, c in owned(index, ("MethodCallExpr", "CreateExpr")):
        _check_call(
            entry.node, c.name, tables, expr_types, resolved_types, entry.source_file or source_file
        )


def _check_call(call, current_class, tables, expr_types, resolved_types, source_file) -> None:
    """E2128 on each fixed-shape N-D argument bound to a runtime-spine parameter
    in every candidate overload. `resolved_types` resolves the receiver; the
    argument's WRITTEN shape is compared with each parameter's written TypeRef."""
    # DEAD-CANDIDATE 2026-11-05 — the view switch lifted E2128 for a REFERENCE parameter,
    # and NativeNdArray's `equals` takes one, so its candidates can never fire. Remove
    # after a clean full run (with `_nd_receiver_candidates` and `_SpineParam` below):
    # candidates = (_nd_receiver_candidates(call, resolved_types)
    #               or _callee_candidates(call, current_class, tables, resolved_types))
    candidates = _callee_candidates(call, current_class, tables, resolved_types)
    if not candidates:
        return
    args = getattr(call, "args", None) or []
    for i, arg in enumerate(args):
        arg_t = _arg_is_fixed_nd(arg, expr_types)
        if arg_t is None:
            continue
        # Overload-safe: fire ONLY when the parameter at this position is a
        # runtime spine of the SAME element+rank in EVERY same-name/arity
        # candidate — so whichever overload resolves, this arg would need a
        # (disallowed) call-arg widen. A parameter that is itself fixed, or a
        # non-ND overload at this slot, suppresses the diagnostic (no false fire).
        spine_in_all = True
        for params in candidates:
            param = params[i] if i < len(params) else None
            # A `REFERENCE T[,]` parameter takes the fixed array's VIEW, which owns
            # nothing and allocates nothing (§14.2a, E8; Brian, 2026-11-05): E2128 stays
            # for an owning parameter, which would need a copy, and a MUTABLE REFERENCE
            # one, which could re-extent.
            if getattr(param, "is_reference", False):
                spine_in_all = False
                break
            pt = _param_is_spine_nd(param)
            if pt is None or not _same_ndarray_shape(arg_t, pt):
                spine_in_all = False
                break
        if not spine_in_all:
            continue
        line = getattr(arg, "line", 0) or getattr(call, "line", 0) or 0
        # The ACTUAL types, rank included (`int32[,,]`, not a hard-coded
        # `float64[,]` — the headline used to name that type whatever was passed).
        spine = _spine_spelling(arg_t)
        # The remedy names the two spellings that work: a binding widens, and a
        # REFERENCE parameter takes the view. `<arg> INTO T[,]` was offered here and is
        # no conversion at all (E2086).
        detail = (
            f"this argument is a fixed `{_fixed_spelling(arg_t)}`; the "
            f"parameter is `{spine}` — bind it to a `{spine}` first, or "
            f"declare the parameter `REFERENCE {spine}`"
        )
        if ces._ces:
            ces._ces.report_fatal(
                2128,
                file_of(arg) or source_file,
                line,
                getattr(arg, "col", 0) or 0,
                detail=detail,
                at=arg,
            )
        # CES-unset (pass-unit-test) path — surface the code as a ValueError so
        # the harness sees it (report_fatal raises first when CES is live).
        raise ValueError(f"[E2128] line {line}: {detail}")


def _rank_of(t) -> int:
    return (
        getattr(t, "nd_rank", 0)
        or len(getattr(t, "nd_dims", None) or [])
        or len(getattr(t, "fixed_dims", None) or [])
        or 2
    )


def _spine_spelling(t) -> str:
    """`int32[,]` / `float64[,,]` — the runtime-shape form of `t`'s element + rank."""
    return f"{t.name}[{',' * (_rank_of(t) - 1)}]"


def _fixed_spelling(t) -> str:
    """`int32[2,3]` when the extents are known literals, else the rank form."""
    dims = getattr(t, "nd_dims", None) or getattr(t, "fixed_dims", None) or []
    vals = [getattr(d, "value", d) for d in dims]
    if vals and all(isinstance(v, int) for v in vals):
        return f"{t.name}[{','.join(str(v) for v in vals)}]"
    return f"{t.name}[fixed {_rank_of(t)}-D]"


def _arg_is_fixed_nd(arg, expr_types):
    """The arg's TypeRef when it is a compile-time FIXED-shape N-D array
    (`is_ndarray` with non-empty `nd_dims`), else None. The runtime form
    `T[m,n]` carries its extents in `nd_dim_exprs`, not `nd_dims`, so it is NOT
    fixed and is excluded (it already lowers to the spine `_NdArray`)."""
    t = type_by_nid(expr_types, arg)
    if t is not None and getattr(t, "is_ndarray", False) and getattr(t, "nd_dims", None):
        return t
    return None


def _param_is_spine_nd(param):
    """The param's TypeRef when it is a runtime-spine N-D array (`is_ndarray`
    with EMPTY `nd_dims` — the `T[,]` form), else None."""
    if param is None:
        return None
    # A REFERENCE spine parameter is included. A borrow cannot widen at all — it
    # would have to point at a runtime-shape array that does not exist — so
    # `.sum(aFixed)` into `REFERENCE float64[,] m` reached clang as a pointer
    # between two different `EvNdArray` instantiations, and was refused there.
    pt = getattr(param, "type", None)
    if pt is not None and getattr(pt, "is_ndarray", False) and not getattr(pt, "nd_dims", None):
        return pt
    return None


def _same_ndarray_shape(a, b) -> bool:
    """Same element type name + rank — the widen-eligible pair (so this is the
    fixed→spine case, not an unrelated element/rank mismatch)."""
    return getattr(a, "name", None) == getattr(b, "name", None) and getattr(
        a, "nd_rank", 0
    ) == getattr(b, "nd_rank", 0)


# A runtime `T[,]` is NativeNdArray[T] (§19.2), whose methods that take an array
# take the receiver's own type — `equals(REFERENCE NativeNdArray[T] other)`. The
# receiver has no class to look the method up in, so its spine stands for the
# parameter: a fixed argument there is the same refused call-arg widen.
_ND_ARRAY_PARAM_METHODS = frozenset({"equals"})


class _SpineParam:
    """A parameter of the receiver's own runtime-spine type, in the written form
    `_param_is_spine_nd` and `_same_ndarray_shape` compare."""

    def __init__(self, elem: str, rank: int):
        self.type = TypeRef(elem, is_ndarray=True, nd_rank=rank)


def _nd_receiver_candidates(call, resolved_types):
    """The one candidate of a NativeNdArray method that takes an array, called on a
    runtime-spine `T[,]` receiver (its resolved type); [] for anything else."""
    if isinstance(call, CreateExpr) or getattr(call, "method", None) not in _ND_ARRAY_PARAM_METHODS:
        return []
    rt = resolved_of(resolved_types, getattr(call, "obj", None))
    if rt is not None and rt.kind is TypeKind.REFERENCE and rt.inner is not None:
        rt = rt.inner
    if rt is None or rt.kind is not TypeKind.NDARRAY or rt.inner is None:
        return []
    if rt.inner.decl is None:
        return []
    elem = rt.inner.decl.name
    return [[_SpineParam(elem, len(rt.dims))] * len(getattr(call, "args", None) or [])]


def _callee_candidates(call, current_class, tables, resolved_types):
    """Every same-name method whose arity matches the call's argument count —
    the overload set. `CreateExpr` resolves to the class's INIT(s). Returns a
    list of parameter-lists, or [] when the callee can't be resolved (FOREIGN
    calls, built-in receivers, unresolved receiver types — all left to their
    existing paths)."""
    args = getattr(call, "args", None) or []
    n = len(args)
    if isinstance(call, CreateExpr):
        # The target in the module its qualifier names (Phase 8 of 11, step 6b).
        decl = tables.lookup_class(
            (call.class_name, call.class_namespace) if call.class_namespace else call.class_name
        )
        if decl is None:
            return []
        inits = []
        if getattr(decl, "init", None) is not None:
            inits.append(decl.init)
        # Every INIT overload. This read `additional_inits` (the field is
        # `extra_inits`), so a class's second INIT was never a candidate: a fixed
        # N-D argument bound for it was judged against the first INIT alone, and
        # E2128 fired on a call another overload accepts (Phase 7 step 7).
        inits.extend(getattr(decl, "extra_inits", None) or [])
        return [
            p
            for p in (getattr(ii, "params", None) for ii in inits)
            if p is not None and len(p) == n
        ]
    # MethodCallExpr — resolve the receiver's class / namespace.
    obj = getattr(call, "obj", None)
    if isinstance(obj, SelfRef):
        cls_name = current_class
    else:
        # The receiver's class by its resolved head, keyed by module when a
        # same-named local declaration shadows it (Phase 8 of 11, step 10).
        cls_name = table_key(resolved_of(resolved_types, obj), tables)
    if not cls_name:
        return []
    decl = tables.lookup_class(cls_name) or tables.lookup_interface(cls_name)
    if decl is None:
        return []
    out = []
    for m in getattr(decl, "methods", None) or []:
        if getattr(m, "name", None) == getattr(call, "method", None):
            params = getattr(m, "params", None) or []
            if len(params) == n:
                out.append(params)
    return out


# ── DEAD-CANDIDATE 2026-10-07 — the body list and walk E2128 used before the node index
# (Phase 7 step 7); remove after a clean full-suite run.
# source_file = getattr(program, "source_file", "")
# for c in program.classes:
#     bodies: list = []
#     _init = getattr(c, "init", None)
#     if _init is not None:
#         bodies.append(_init.body)
#     for ii in (getattr(c, "additional_inits", None) or []):
#         bodies.append(ii.body)
#     for m in c.methods:
#         bodies.append(getattr(m, "body", None) or [])
#     for body in bodies:
#         _walk(body, c.name, tables, expr_types, source_file)
#
# def _walk(node, current_class, tables, expr_types, source_file) -> None:
#     """Generic recursive AST walk — checks each call expression and recurses into
#     all child fields (so nested-call args are checked too)."""
#     if node is None or isinstance(node, (str, int, float, bool)):
#         return
#     if isinstance(node, (list, tuple)):
#         for x in node:
#             _walk(x, current_class, tables, expr_types, source_file)
#         return
#     if isinstance(node, (MethodCallExpr, CreateExpr)):
#         _check_call(node, current_class, tables, expr_types, source_file)
#     if hasattr(node, "__dict__"):
#         for v in vars(node).values():
#             _walk(v, current_class, tables, expr_types, source_file)
