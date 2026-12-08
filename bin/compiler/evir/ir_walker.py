# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/ir_walker.py — a generic, reflective, immutable IR rewriter.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The EvIR node set is ~29 frozen IrExpr leaves + ~40 IrStmt/decl/container nodes,
# each with different child fields. `map_exprs` walks an arbitrary IR subtree
# BOTTOM-UP and applies `fn` to every IrExpr, rebuilding only the nodes on a
# changed path (an unchanged node is returned by identity, so a no-op walk
# allocates nothing). It reflects over each class's fields, so it needs no
# per-node code and stays correct as nodes are added; it reads only the fields
# whose annotations can hold a node (`child_field_names` below),
# never the type layer hanging off every expression.
#
# Used by the synth-node stamp (`value_shape.stamp_synth_shapes`) and by the
# build_ir passes that rewrite expressions — the transition-node insertion
# (normalize_shapes and the other normalize_* passes), coerce_pass, param_slots
# and drop_insertion's expression edits. Contrast
# `drop_insertion.py`, which hand-rewrites STATEMENT bodies only — this reaches
# every expression.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses
import re
from typing import Callable

from compiler.common.dataclass_fields import fields_of, is_dataclass
from compiler.evir import nodes as ir

# ── which fields of a node can hold another node ────────────────
# A walker looking for EvIR nodes used to visit EVERY field of every node: the
# strings, the flags, and the `ResolvedType` trees hanging off nearly every
# expression, none of which can hold a node. Three quarters of those visits found
# nothing (experiment F1: 74% of field visits over 16 corpus builds).
#
# `child_field_names(cls)` is a node class's fields MINUS the ones whose type
# annotation names only types that cannot be, or contain, an EvIR node. The rule is
# conservative by construction: a field is skipped only when EVERY name in its
# annotation is on `_CANNOT_HOLD_A_NODE`. An unannotated field, a bare `tuple`, a
# name the list does not know: each stays a child. A new field typed with a new
# node class is walked without an edit here, and the only way to skip a field that
# holds a node is to annotate it falsely (which mypy checks). F1 found 0
# node-holding slots outside this table across 16 builds. For a class that is not a
# node (`IrModule`, a fact) every field is a child: only node classes are trimmed.
# Lives here, beside the walkers, so verify/ and cxx_emit/ read it through the
# published contract.

# Names an annotation may use for a field that can never hold an EvIR node: Python
# scalars and typing words, the type layer (`ResolvedType` and what hangs off it),
# and the IR's own enums (added below from `nodes`, every non-dataclass class it
# defines). NOT container words: a field annotated `tuple` alone may hold anything.
_CANNOT_HOLD_A_NODE: frozenset[str] = frozenset(
    {
        "None",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "Optional",
        "Union",
        "Literal",
        "ClassVar",
        "ResolvedType",
        "TypeId",
        "ValueShape",
        "RefShape",
        "CoerceKind",
        "MethodId",
        "FixIt",
    }
) | frozenset(
    name
    for name, value in vars(ir).items()
    if isinstance(value, type) and value.__module__ == ir.__name__ and not is_dataclass(value)
)

# Containers are transparent: `tuple[str, ...]` is as node-free as `str`. A bare
# container (no element type named) is not, and stays a child.
_CONTAINERS: frozenset[str] = frozenset({"tuple", "list", "dict", "set", "frozenset"})
_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

_CHILDREN_BY_CLASS: "dict[type, tuple[str, ...]]" = {}
_IS_NODE_BY_CLASS: "dict[type, bool]" = {}


def is_ir_node(value) -> bool:
    """Does:    tests whether a value is an EvIR node instance: a dataclass defined in `evir.nodes`
             (IrExpr, IrStmt, IrClause, Span, ...).
    When:    the walkers here (through _is_ir_node), and build_ir's site_marks.
    Expects: value: any value.
    Returns: True for an instance of a dataclass defined in `evir.nodes`; False otherwise, including
             for a class object.
    Mutates: _IS_NODE_BY_CLASS, on the first query for a class: the answer is computed once per
             class.
    Fails:   never.
    Errors:  never.
    """
    cls = type(value)
    try:
        return _IS_NODE_BY_CLASS[cls]
    except KeyError:
        # A class object's own class (`type`) is never a node class, so no instance check is needed.
        answer = is_dataclass(cls) and cls.__module__ == ir.__name__
        _IS_NODE_BY_CLASS[cls] = answer
        return answer


def _may_hold_a_node(annotation) -> bool:
    """Does:    decides whether a field's type annotation may hold an EvIR node.
    When:    child_field_names, for each field of a node class.
    Expects: annotation: the field's annotation, a string under `from __future__ import
             annotations`.
    Returns: False only when every name in the annotation, container words aside, is on
             `_CANNOT_HOLD_A_NODE`; True for anything else, including a non-string or empty
             annotation and a bare container that names no element type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(annotation, str) or not annotation.strip():
        return True
    words = set(_WORD.findall(annotation))
    element_words = words - _CONTAINERS
    # A bare container names no element type; it may hold anything.
    if not element_words:
        return True
    return not element_words <= _CANNOT_HOLD_A_NODE


def child_field_names(cls: type) -> "tuple[str, ...]":
    """Does:    lists the fields of `cls` a walker for EvIR nodes must visit, in declaration order.
    When:    iter_nodes and map_exprs here, and the reflective walkers in build_ir (drop_insertion,
             site_marks, param_slots, stamp_symbols), verify (loan_flow, retention_flow) and
             cxx_emit/names.py.
    Expects: cls: a dataclass class.
    Returns: for a node class (defined in `evir.nodes`), the fields that may hold a node; for any
             other dataclass, all of its fields.
    Mutates: _CHILDREN_BY_CLASS, on the first query for a class.
    Fails:   never.
    Errors:  TypeError from `fields_of` when `cls` is not a dataclass.
    """
    try:
        return _CHILDREN_BY_CLASS[cls]
    except KeyError:
        all_fields = fields_of(cls)
        if cls.__module__ == ir.__name__:
            names = tuple(f.name for f in all_fields if _may_hold_a_node(f.type))
        else:
            names = tuple(f.name for f in all_fields)
        _CHILDREN_BY_CLASS[cls] = names
        return names


def _is_ir_node(v) -> bool:
    """Does:    tests whether a value is an EvIR node dataclass (IrExpr / IrStmt / IrClause /
             IrRecover / ...): a module-private name for is_ir_node.
    When:    _map_field and iter_nodes, before they recurse into a value.
    Expects: v: any value.
    Returns: is_ir_node's answer. ResolvedType / TypeId / MethodId live in other modules and carry
             no IrExpr, so they answer False and the walk never recurses into the type layer.
    Mutates: what is_ir_node mutates: its per-class cache.
    Fails:   never.
    Errors:  never.
    """
    return is_ir_node(v)


def _map_field(v, fn: "Callable[[ir.IrExpr], ir.IrExpr]"):
    """Does:    applies map_exprs to one field value: a node, a tuple of them, or a leaf.
    When:    map_exprs, for each child field, and recursively on itself for nested tuples.
    Expects: v: a field value. fn: the rewrite applied to each IrExpr.
    Returns: the rewritten node or tuple; `v` itself by identity when nothing in it changed, and for
             a value that is neither a tuple nor a node.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an exception from `fn` propagates.
    """
    if isinstance(v, tuple):
        parts = tuple(_map_field(x, fn) for x in v)
        return parts if any(a is not b for a, b in zip(parts, v)) else v
    if _is_ir_node(v):
        return map_exprs(v, fn)
    return v


def iter_nodes(node):
    """Does:    yields every EvIR node in `node`'s subtree, pre-order, `node` first.
    When:    most read-only IR walks: flatten.flat_plan and instance_reach here, verify's flow
             checks (holder_flow, lifetime, shape_flow, callgraph, ...) and many build_ir passes.
    Expects: node: an EvIR node (or any dataclass).
    Returns: a generator of nodes. Only the fields child_field_names names are visited, and inside
             them only direct nodes and nodes inside tuples.
    Mutates: nothing.
    Fails:   never.
    Errors:  TypeError from child_field_names when `node` is not a dataclass.
    """
    yield node
    # Only the fields that can hold a node (`child_field_names`).
    for name in child_field_names(type(node)):
        v = getattr(node, name)
        seq = v if isinstance(v, tuple) else (v,)
        for x in seq:
            if _is_ir_node(x):
                yield from iter_nodes(x)


def map_exprs(node, fn: "Callable[[ir.IrExpr], ir.IrExpr]"):
    """Does:    returns `node` with `fn` applied BOTTOM-UP to every IrExpr in its subtree.
    When:    value_shape.stamp_synth_shapes and the build_ir normalize passes (normalize_shapes,
             normalize_arg_ops, normalize_receivers, normalize_foreign_ops,
             normalize_constant_reads, normalize_storage_cells, param_slots, ...).
    Expects: node: an EvIR node (or any dataclass). fn: a rewrite from IrExpr to IrExpr.
    Returns: the rewritten node. A node whose children are all unchanged and which `fn` returns
             unchanged is returned by IDENTITY (no reallocation): a no-op stamp leaves the tree
             `is`-equal, so golden stays byte-identical where nothing needed stamping.
    Mutates: nothing; changed nodes are rebuilt with dataclasses.replace.
    Fails:   never.
    Errors:  none of its own; an exception from `fn` propagates. TypeError from child_field_names
             when `node` is not a dataclass.
    """
    changes = {}
    # Only the fields that can hold a node (`child_field_names`).
    for name in child_field_names(type(node)):
        v = getattr(node, name)
        nv = _map_field(v, fn)
        if nv is not v:
            changes[name] = nv
    if changes:
        node = dataclasses.replace(node, **changes)
    if isinstance(node, ir.IrExpr):
        node = fn(node)
    return node


# DEAD-CANDIDATE 2026-12-03 — fill_empty_spans (and _fill_field, its only helper) had one caller,
# build_ir/codec_synthesis, which is retired. Remove after a clean full run:
# def fill_empty_spans(node, span: "ir.Span"):
#     """Does:    returns `node` with every EMPTY span in its subtree replaced by `span`.
#     When:    build_ir's codec_synthesis (`_synthesize`), on the serde methods and sinks it
#              synthesizes. No live caller today: nothing calls `synthesize_codecs`.
#     Expects: node: the root of a SYNTHESIZED subtree, a dataclass. span: the position of the
#              declaration that requested it.
#   Returns: the rewritten node; `node` itself by identity when nothing changed, and when `span` has
#              no file or no start line. A node that already carries a position keeps it.
#     Mutates: nothing; changed nodes are rebuilt with dataclasses.replace.
#     Fails:   does nothing when `span` is itself empty.
#     Errors:  TypeError from dataclasses.fields when `node` is not a dataclass.
#
#     For a SYNTHESIZED subtree only: nodes the compiler wrote with no source text
#     of their own (serde's derived methods and sinks) take the position of the
#     declaration that requested them, so a diagnostic or a miss inside one names a
#     line a reader can open. Unlike
#     map_exprs, it visits every field, not only child_field_names.
#     """
#     if not span.file or not span.start_line:
#         return node
#     changes = {}
#     for f in dataclasses.fields(node):
#         v = getattr(node, f.name)
#         if f.name == "span":
#             if isinstance(v, ir.Span) and not v.file and not v.start_line:
#                 changes["span"] = span
#             continue
#         nv = _fill_field(v, span)
#         if nv is not v:
#             changes[f.name] = nv
#     return dataclasses.replace(node, **changes) if changes else node
#
#
# def _fill_field(v, span):
#     """Does:    applies fill_empty_spans to one field value: a node, a tuple of them, or a leaf.
#   When:    fill_empty_spans, for each non-span field, and recursively on itself for nested tuples.
#     Expects: v: a field value. span: the replacement position.
#   Returns: the rewritten node or tuple; `v` itself by identity when nothing in it changed, and for
#              a value that is neither a tuple nor a node.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     if isinstance(v, tuple):
#         parts = tuple(_fill_field(x, span) for x in v)
#         return parts if any(a is not b for a, b in zip(parts, v)) else v
#     if _is_ir_node(v):
#         return fill_empty_spans(v, span)
#     return v
