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
#   Fire E2128 when a COMPILE-TIME FIXED-shape N-D array (`float64[3,4]`,
#   lowered `EvNdArray<…, _FIXED, d0, …>`) is passed as a CALL ARGUMENT where a runtime-spine
#   `float64[,]` parameter (lowered `EvNdArray<…, _GROWABLE>`) is expected.
#
#   NOTE (Phase A): the two forms are now ONE template family, and the
#   kernel carries a converting ctor between them — so this is NO LONGER a C++-type
#   impossibility. E2128 STAYS anyway, and deliberately: it is a LANGUAGE POLICY, not
#   a lowering artifact. The widen HEAP-ALLOCATES, and at a call argument that
#   allocation would be invisible (see below). Retiring E2128 because "the types now
#   convert" would silently reintroduce exactly the hidden per-call allocation the
#   readable trait forbids.
#
#   This is DELIBERATELY only the call-arg site. A fixed→spine conversion at a
#   *binding* (`float64[,] s := aFixed`, or a `RETURN`) already widens implicitly:
#   build_ir lowers it to the view's `clone()`, and the freshly-allocated array is the
#   named result there, so the heap materialization is visible. At a call argument
#   an implicit widen would be an invisible per-call allocation, against the
#   *readable* trait ("no hidden allocation", I.A) — so the developer binds it to
#   a `float64[,]` first, or writes `aFixed INTO float64[,]`. (Confirmed decision.)
#
#   NARROWED: a `REFERENCE T[,]` parameter takes the fixed array's VIEW, which
#   owns nothing and allocates nothing, so the hidden-allocation reason above no longer
#   applies there and E2128 lifts. It stays for an owning parameter (a copy) and a
#   `MUTABLE REFERENCE` one (which could re-extent).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_ndarray_call_arg(program)        — pass entry
#   _check_call(call, current_class, ...)     — one call off the node index
#   _rank_of / _spine_spelling / _fixed_spelling — rank + message spellings
#   _arg_is_fixed_nd(arg, expr_types)         — fixed-shape ND arg predicate
#   _param_is_spine_nd(param)                 — runtime-spine ND param predicate
#   _same_ndarray_shape(a, b)                 — same element + rank
#   _callee_candidates(call, current, tables, resolved_types) — resolve overload set
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.ndarray_call_arg_diagnostics — E2128 fixed→spine call-arg."""

from __future__ import annotations

from compiler.analyze.control_flow_scope import index_for, owned
from compiler.analyze.resolve_names import ensure_expression_types_resolved, resolved_of, table_key
from typing import TYPE_CHECKING
from compiler.common.ast_nodes import type_by_nid

from compiler.common import ces
from compiler.common.ces import file_of
from compiler.common.ast_nodes import CreateExpr, SelfRef

# DEAD-CANDIDATE 2026-12-03 — TypeRef and TypeKind imported only by _SpineParam and
# _nd_receiver_candidates, retired below:
# from compiler.common.ast_nodes import CreateExpr, SelfRef, TypeRef
# from compiler.common.resolved_type import TypeKind

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_ndarray_call_arg(program: "Program", index=None) -> None:
    """Does:    rejects a compile-time FIXED-shape N-D array passed as a call argument where an
             owning or MUTABLE REFERENCE runtime-spine parameter (`float64[,]`) is expected.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index.
    Expects: program: the analyzed Program, with `symbols` and `expr_types`. index: the node index,
             or None to build one through index_for.
    Returns: nothing.
    Mutates: the program's resolved expression types, when ensure_expression_types_resolved has to
             build them.
    Fails:   does nothing without symbol tables or expression types.
    Errors:  E2128 through _check_call, for the first offending argument; fatal, so the build fails.

    Every call and CREATE in every executable body comes off the shared node index.
    The list this replaced read extra INITs from `additional_inits` (the field is `extra_inits`), so
    a second INIT was never checked, and it stopped at METHOD + INIT.
    """
    tables = getattr(program, "symbols", None)
    expr_types = getattr(program, "expr_types", None)
    if tables is None or expr_types is None:
        return
    source_file = getattr(program, "source_file", "")
    # Every call and CREATE in every executable body, off the shared node index.
    # The list this replaces read extra INITs from `additional_inits` (the field
    # is `extra_inits`), so a second INIT was never checked, and it stopped at
    # METHOD + INIT.
    index = index_for(program, index, source_file)
    # Each receiver's resolved type.
    resolved_types = ensure_expression_types_resolved(program, index)
    for entry, _owner, c in owned(index, ("MethodCallExpr", "CreateExpr")):
        _check_call(
            entry.node, c.name, tables, expr_types, resolved_types, entry.source_file or source_file
        )


def _check_call(call, current_class, tables, expr_types, resolved_types, source_file) -> None:
    """Does:    rejects each fixed-shape N-D argument bound to a runtime-spine parameter of the same
             element and rank in every candidate overload.
    When:    diagnose_ndarray_call_arg, once per call and CREATE.
    Expects: call: a MethodCallExpr or CreateExpr. current_class: the enclosing class's name, for a
             SELF receiver. tables: the symbol tables. expr_types: the expression-type table, read
             for each argument's WRITTEN shape. resolved_types: the resolved types, read for the
             receiver. source_file: the fallback file.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the callee has no candidates. An argument is let through when any
             candidate takes a REFERENCE at that position (it takes the fixed array's VIEW)
             or a parameter that is not a same-shape spine.
    Errors:  E2128 for the first such argument, naming both spellings; fatal, so the build fails.
             With no CES engine, a ValueError.
    """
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
            # nothing and allocates nothing: E2128 stays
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
    """Does:    reads an N-D array type's rank.
    When:    _spine_spelling and _fixed_spelling.
    Expects: t: an N-D array TypeRef.
    Returns: `nd_rank`, else the number of `nd_dims`, else of `fixed_dims`, else 2.
    Mutates: nothing.
    Fails:   returns 2 when no rank can be read.
    Errors:  never.
    """
    return (
        getattr(t, "nd_rank", 0)
        or len(getattr(t, "nd_dims", None) or [])
        or len(getattr(t, "fixed_dims", None) or [])
        or 2
    )


def _spine_spelling(t) -> str:
    """Does:    spells the runtime-shape form of a type's element and rank: `int32[,]`,
             `float64[,,]`.
    When:    _check_call, for the E2128 detail.
    Expects: t: an N-D array TypeRef with a `name`.
    Returns: the spelling.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"{t.name}[{',' * (_rank_of(t) - 1)}]"


def _fixed_spelling(t) -> str:
    """Does:    spells a fixed N-D array type: `int32[2,3]` when every extent is a known literal,
             else `int32[fixed 2-D]`.
    When:    _check_call, for the E2128 detail.
    Expects: t: a fixed N-D array TypeRef with a `name`.
    Returns: the spelling.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    dims = getattr(t, "nd_dims", None) or getattr(t, "fixed_dims", None) or []
    vals = [getattr(d, "value", d) for d in dims]
    if vals and all(isinstance(v, int) for v in vals):
        return f"{t.name}[{','.join(str(v) for v in vals)}]"
    return f"{t.name}[fixed {_rank_of(t)}-D]"


def _arg_is_fixed_nd(arg, expr_types):
    """Does:    tests whether an argument is a compile-time FIXED-shape N-D array (`is_ndarray` with
             non-empty `nd_dims`).
    When:    _check_call, for each argument.
    Expects: arg: an argument expression. expr_types: the expression-type table.
    Returns: the argument's TypeRef when it is fixed; None otherwise. The runtime form `T[m,n]`
             carries its extents in `nd_dim_exprs`, not `nd_dims`, so it is NOT fixed and is
             excluded (it already lowers to the spine `_NdArray`).
    Mutates: nothing.
    Fails:   returns None for an argument with no recorded type.
    Errors:  never.
    """
    t = type_by_nid(expr_types, arg)
    if t is not None and getattr(t, "is_ndarray", False) and getattr(t, "nd_dims", None):
        return t
    return None


def _param_is_spine_nd(param):
    """Does:    tests whether a parameter is a runtime-spine N-D array (`is_ndarray` with EMPTY
             `nd_dims`, the `T[,]` form).
    When:    _check_call, for each candidate's parameter at the argument's position.
    Expects: param: a parameter, or None.
    Returns: the parameter's TypeRef when it is a spine; None otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    tests whether two N-D array types share element name and rank: the widen-eligible
             pair, so this is the fixed->spine case, not an unrelated element/rank mismatch.
    When:    _check_call.
    Expects: a, b: N-D array TypeRefs.
    Returns: True when `name` and `nd_rank` both match.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(a, "name", None) == getattr(b, "name", None) and getattr(
        a, "nd_rank", 0
    ) == getattr(b, "nd_rank", 0)


# DEAD-CANDIDATE 2026-12-03 — _nd_receiver_candidates has no caller: _check_call stopped asking
# for it when the view switch lifted E2128 for a REFERENCE parameter (NativeNdArray's equals
# takes one); _SpineParam and _ND_ARRAY_PARAM_METHODS served only it.
# Remove after a clean full run:
# # A runtime `T[,]` is NativeNdArray[T], whose methods that take an array
# # take the receiver's own type — `equals(REFERENCE NativeNdArray[T] other)`. The
# # receiver has no class to look the method up in, so its spine stands for the
# # parameter: a fixed argument there is the same refused call-arg widen.
# _ND_ARRAY_PARAM_METHODS = frozenset({"equals"})
#
#
# class _SpineParam:
#     """A parameter of the receiver's own runtime-spine type, in the written form
#     `_param_is_spine_nd` and `_same_ndarray_shape` compare."""
#
#     def __init__(self, elem: str, rank: int):
#         """Does:    builds a stand-in parameter whose type is a runtime-spine N-D array.
#         When:    _nd_receiver_candidates.
#         Expects: elem: the element type's name. rank: the array's rank.
#         Returns: nothing.
#         Mutates: self.type, set to a TypeRef with `is_ndarray` and `nd_rank`.
#         Fails:   never.
#         Errors:  never.
#         """
#         self.type = TypeRef(elem, is_ndarray=True, nd_rank=rank)
#
#
# def _nd_receiver_candidates(call, resolved_types):
#     """Does:    builds the one candidate of a NativeNdArray method that takes an array (`equals`),
#              called on a runtime-spine `T[,]` receiver: every parameter is the receiver's own
#              spine.
#     When:    no caller: the view switch lifted E2128 for a REFERENCE parameter, and
#              NativeNdArray's `equals` takes one, so _check_call no longer asks for it.
#     Expects: call: a MethodCallExpr or CreateExpr. resolved_types: the resolved types.
#     Returns: a one-element list holding the parameter list; [] for a CREATE, another method, a
#              receiver that is not an N-D array, or one whose element has no declaration.
#     Mutates: nothing.
#     Fails:   returns [] as above.
#     Errors:  never.
#     """
#     if isinstance(call, CreateExpr) or getattr(call, "method", None) not in _ND_ARRAY_PARAM_METHODS:
#         return []
#     rt = resolved_of(resolved_types, getattr(call, "obj", None))
#     if rt is not None and rt.kind is TypeKind.REFERENCE and rt.inner is not None:
#         rt = rt.inner
#     if rt is None or rt.kind is not TypeKind.NDARRAY or rt.inner is None:
#         return []
#     if rt.inner.decl is None:
#         return []
#     elem = rt.inner.decl.name
#     return [[_SpineParam(elem, len(rt.dims))] * len(getattr(call, "args", None) or [])]


def _callee_candidates(call, current_class, tables, resolved_types):
    """Does:    lists the overload set of a call: every same-name method, or every INIT of a
             CREATE's class, whose arity matches the argument count.
    When:    _check_call.
    Expects: call: a MethodCallExpr or CreateExpr. current_class: the enclosing class's name, for a
             SELF receiver. tables: the symbol tables. resolved_types: the resolved types.
    Returns: a list of parameter lists; [] when the callee cannot be resolved (FOREIGN calls,
             built-in receivers, unresolved receiver types — all left to their existing paths).
    Mutates: nothing.
    Fails:   returns [] as above.
    Errors:  never.

    Every INIT overload counts. This read `additional_inits` (the field is `extra_inits`), so a
    class's second INIT was never a candidate: a fixed N-D argument bound for it was judged against
    the first INIT alone, and E2128 fired on a call another overload accepts.
    """
    args = getattr(call, "args", None) or []
    n = len(args)
    if isinstance(call, CreateExpr):
        # The target in the module its qualifier names.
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
        # E2128 fired on a call another overload accepts.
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
        # same-named local declaration shadows it.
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
