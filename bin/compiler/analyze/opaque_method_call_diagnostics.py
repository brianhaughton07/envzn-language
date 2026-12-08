# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/opaque_method_call_diagnostics.py — opaque-receiver method-call gate
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.opaque_method_call_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   `opaque` is a type-erased opaque payload. Only two methods
#   are defined on a value of type `opaque`: `loaded()` and `clone()` (with the
#   statics `wrap` / `unwrap`, four in all, I.D.v (b)). Every other method call
#   on an opaque receiver — a local, parameter, field, `opaque[]` element or
#   call result — is rejected (E2078): the dev must `opaque[T]->unwrap(d)` the
#   value into a local or field of the concrete T before calling further methods.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body, threading a `dyn_locals` set
#   of names known to hold an opaque value. The set is seeded from any
#   method/INIT params declared `opaque`, augmented as `VarDecl` statements
#   bind further opaque locals, and consulted at every MethodCallExpr.
#
#   When a method call's receiver is a `VarRef` whose name is in
#   `dyn_locals`, or any receiver whose analyzed type is `opaque`, and the
#   called method isn't in the allow-list (`_ALLOWED_METHODS = {"loaded",
#   "clone"}`), the pass fires E2078 and aborts. Static template-call-site forms
#   (`opaque[T]->wrap` / `opaque[T]->unwrap`) are handled separately by
#   E2070 / E2071 / E2072 and do not appear as opaque-receiver calls here.
#
#   Per-branch local sets are copied at IF / WHILE / FOR / MATCH /
#   WHEN-IMPLEMENTS boundaries so bindings don't leak across siblings.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_opaque_method_calls(program)        — public entry
#   _seed_opaque_params(method)                  — collect opaque-typed params
#   _is_opaque_type(typeref)                     — bare `opaque` predicate
#   _check_call(...)                             — one method call off the index
#   _receiver_is_opaque(expr, dyn_locals)        — opaque-VarRef predicate
#   _expr_line(expr)                             — line lookup with fallback
# ─────────────────────────────────────────────────────────────────────────────
"""Dynamic-receiver method-call diagnostic (E2078).

`opaque` is a type-erased opaque payload. The only
operations defined on a `opaque` value are:

  - `->loaded()`   → boolean
  - `->clone()` → opaque  (a deep copy through the cloner captured at wrap)

Plus the static template-call-site form `opaque[T]->wrap(value)` /
`opaque[T]->unwrap(d)` (handled separately by E2070/E2071/E2072).

Any other method call on a value typed `opaque` is rejected with
E2078 — the dev must `unwrap` to the concrete T first, then call
methods on the recovered T.

The pass walks every method / INIT / CLEANUP body, tracking locals
declared `opaque` (or aliased to opaque via `:=` / `=`), and fires
on `<var>-><method>(...)` where method is not in the allow-list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.resolve_names import (
    ensure_expression_types_resolved,
    head_name,
    is_array_like,
)
from compiler.analyze.control_flow_scope import body_owner, index_for, owned, owner_params
from compiler.common.ast_node_index import group_by_node
from compiler.common.ast_nodes import VarRef, OpaqueReceiver

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


_ALLOWED_METHODS = frozenset({"loaded", "clone"})
# The only static operations on `opaque[T]` (receiver is the
# synthetic OpaqueReceiver node). Any other static op is rejected
# with E2104 here, before it reaches the emitter's defensive raise.
_STATIC_OPAQUE_OPS = frozenset({"wrap", "unwrap"})


def diagnose_opaque_method_calls(program: "Program", index=None) -> None:
    """Does:    rejects a method call on an `opaque` receiver unless the method is one of the two
             allowed (`loaded`, `clone`), and a static `opaque[T]->m()` other than `wrap` /
             `unwrap`.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index.
    Expects: program: the analyzed Program. index: the node index, or None to build one through
             index_for.
    Returns: nothing.
    Mutates: the program's resolved expression types, when ensure_expression_types_resolved has to
             build them.
    Fails:   does nothing when no call is on an opaque receiver.
    Errors:  E2078 and E2104 through _check_call, at the first offending call; fatal, so the build
             fails.

    The existing prose said "the three allowed forms"; the allow-list holds two methods (the statics
    make four operations in all, I.D.v (b)). Every call in the program comes off the shared node
    index. The walk this replaced read seven fields no node has (`IfStmt.then_body`
    / `condition`, `AssignStmt.value` / `target`, `ReturnStmt.values`, `MatchStmt.subject`,
    `WhenImplementsStmt.then_body`) and `BlockStmt.stmts` (it is `body`), so it saw local
    initialisers and expression statements and little else; INIT parameters were never seeded; every
    report named the program's first file.
    """
    src = getattr(program, "source_file", "") or ""
    index = index_for(program, index, src)
    # Each receiver's resolved type.
    resolved_types = ensure_expression_types_resolved(program, index)
    # Grouped by owner IDENTITY: an AST node is an unhashable dataclass.
    opaque_locals = group_by_node(
        [
            (owner, entry.node.name)
            for entry, owner, _c in owned(index, "VarDecl")
            if _is_opaque_type(getattr(entry.node, "type", None))
        ],
        key=lambda row: row[0],
    )
    for entry in index.nodes_of_kind("MethodCallExpr"):
        owner = body_owner(index, entry)
        names = set(_seed_opaque_params(owner)) if owner is not None else set()
        for key, rows in opaque_locals:
            if key is owner:
                names |= {name for _o, name in rows}
        _check_call(entry.node, entry.source_file or src, names, resolved_types)


def _seed_opaque_params(method) -> set[str]:
    """Does:    names a METHOD's or INIT's parameters typed `opaque`, which count as opaque locals.
    When:    diagnose_opaque_method_calls, for each call's body owner.
    Expects: method: the body owner, or None.
    Returns: the set of parameter names; empty for None or no opaque parameter.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set[str] = set()
    params = owner_params(method) if method is not None else []
    for p in params:
        ptype = getattr(p, "type", None)
        if ptype is not None and _is_opaque_type(ptype):
            out.add(p.name)
    return out


def _is_opaque_type(typeref) -> bool:
    """Does:    tests whether a TypeRef is the bare `opaque` primitive, not an array of it.
    When:    diagnose_opaque_method_calls, for each local; _seed_opaque_params.
    Expects: typeref: a TypeRef, or None.
    Returns: True for `opaque`; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if typeref is None:
        return False
    name = getattr(typeref, "name", None)
    is_array = getattr(typeref, "is_array", False)
    return name == "opaque" and not is_array


def _check_call(
    expr, source_file: str, dyn_locals: set[str], resolved_types: "dict | None" = None
) -> None:
    """Does:    judges one method call: a static `opaque[T]->m()` must be `wrap` or `unwrap`, and a
             call through any `opaque` receiver (a local or parameter, a field, an `opaque[]`
             element, a call's result) must be `loaded` or `clone`.
    When:    diagnose_opaque_method_calls, for each MethodCallExpr.
    Expects: expr: a MethodCallExpr. source_file: the file to report against. dyn_locals: the names
             of the body's opaque locals and parameters. resolved_types: the program's
             `expr_resolved_types`, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an allowed call or a receiver that is not opaque.
    Errors:  E2104 for a static operation other than wrap / unwrap; E2078 for any other
             method on an opaque value. Each is fatal, so the build fails; with no CES engine, a
             ValueError.
    """
    if isinstance(expr.obj, OpaqueReceiver):
        method = getattr(expr, "method", "")
        if method not in _STATIC_OPAQUE_OPS:
            line = getattr(expr, "line", 0) or _expr_line(expr.obj)
            T = getattr(expr.obj, "type_arg", None)
            tname = getattr(T, "name", "T") if T is not None else "T"
            if ces._ces:
                ces._ces.report_fatal(2104, source_file, line, 0)
            raise ValueError(
                f"line {line}: static `opaque[{tname}]->{method}` is not "
                f"a valid operation — only `wrap` / `unwrap` are static "
                f"operations on opaque[T]. See E2104."
            )
        return
    if _receiver_is_opaque(expr.obj, dyn_locals, resolved_types):
        method = getattr(expr, "method", "")
        if method not in _ALLOWED_METHODS:
            line = getattr(expr, "line", 0) or _expr_line(expr.obj)
            if ces._ces:
                ces._ces.report_fatal(
                    2078,
                    source_file,
                    line,
                    getattr(expr, "col", 0) or 0,
                    at=expr,
                    detail=f"`{method}()` is not an opaque method; the value inside "
                    f"must be taken out first",
                )
            raise ValueError(
                f"line {line}: method `{method}()` called on a "
                f"`opaque` value — payload is opaque. Unwrap with "
                f"`opaque[T]->unwrap(d)` first. See E2078."
            )


def _receiver_is_opaque(expr, dyn_locals: set[str], resolved_types=None) -> bool:
    """Does:    tests whether a receiver is an `opaque` value: a known opaque local or parameter by
             name, or any receiver whose analyzed type is `opaque` — a field (`.held->m()`), an
             `opaque[]` element (`shelf[0]->m()`), a call's result.
    When:    _check_call.
    Expects: expr: the receiver. dyn_locals: the opaque names in scope. resolved_types: the
             program's `expr_resolved_types`, or None.
    Returns: True when either test holds; False otherwise, including an opaque array.
    Mutates: nothing.
    Fails:   with no resolved types only the name test runs.
    Errors:  never.

    The name check alone saw only the first, and the rest reached clang.
    """
    if isinstance(expr, VarRef) and expr.name in dyn_locals:
        return True
    if not resolved_types:
        return False
    resolved = resolved_types.get(getattr(expr, "nid", None))
    return head_name(resolved) == "opaque" and not is_array_like(resolved)


def _expr_line(expr) -> int:
    """Does:    finds a line for a receiver by walking its `obj` chain, up to 8 hops.
    When:    _check_call, when the call itself carries no line.
    Expects: expr: a receiver expression, or None.
    Returns: the first non-zero `line` found; 0 when none is within 8 hops.
    Mutates: nothing.
    Fails:   returns 0 as above.
    Errors:  never.
    """
    seen = 0
    cur = expr
    while cur is not None and seen < 8:
        ln = getattr(cur, "line", 0)
        if ln:
            return ln
        cur = getattr(cur, "obj", None)
        seen += 1
    return 0
