# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/recursive_value_type_diagnostics.py — recursive-value-type
# (infinite-size) detection.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A value type that contains ITSELF by value — directly or through a chain of
#   by-value members / bases — has no finite size (each instance would embed a
#   full copy of itself, forever). C++ diagnoses this as "field has incomplete
#   type", but only at the emit boundary (clang), and only sometimes; this pass
#   makes it a first-class, located Envzn diagnostic in the analyzer:
#
#       E4028  type:recursive-value-type
#
#   This is the value-type analogue of E3033 (ARC strong-reference cycle) — same
#   graph-and-cycle machinery, different edge. Every other language with value
#   semantics rejects it identically: Rust "recursive type has infinite size"
#   (E0072, break with `Box`), Go (break with a pointer), Swift. The fix in
#   Envzn is the same shape: make one member a CLASS field (an owning handle,
#   `_ev_unique<T>`) or a REFERENCE — both add the indirection that breaks the
#   size recursion.
#
#   By-value edge model. A → B (B must be laid out inside A) when:
#     • A EXTENDS B — the base subobject is embedded by value; OR
#     • A has a field whose type is a STRUCT or VALUE CLASS B, stored inline —
#       a scalar `B b` or a fixed/SSO array `B[N] bs` (both embed elements
#       directly). A DYNAMIC array `B[] bs` is a heap buffer (indirect) and is
#       NOT an edge — so `STRUCT Tree { Tree[] children }` is legal. A field of a
#       regular (heap) CLASS type lowers to an owning `_ev_unique<T>` handle and
#       is likewise NOT an edge (that is the linked-list / tree escape hatch).
#     • REFERENCE / MUTABLE REFERENCE / FOREIGN / CONSTANT fields are never
#       by-value storage → never edges.
#
#   A cycle in this graph (including a direct self-loop) is a compile error. The
#   pass keeps the same edge definition the emitter's structural class sort uses,
#   so ordering and diagnosis never diverge. No-op when the program declares no
#   value types (the common case) → golden-neutral.
# ─────────────────────────────────────────────────────────────────────────────
"""Recursive-value-type (infinite-size) detection — E4028."""

from __future__ import annotations

from collections import defaultdict
from compiler.common import template_names
from typing import TYPE_CHECKING, Optional

from compiler.common import ces
from compiler.common.supertype_edges import class_parent_ref, qualified_edge_name

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _base_name(name: str) -> str:
    """Strip a namespace qualifier and any generic/array tail:
    `a::Box[T]` → `Box`, `Foo<X>` → `Foo`."""
    if template_names.is_instance_name(name):
        return name  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    if not name:
        return ""
    if "::" in name:
        name = name.rsplit("::", 1)[1]
    for sep in ("[", "<"):
        if sep in name:
            name = name.split(sep, 1)[0]
    return name.strip()


def _fire(code: int, src: str, line: int, msg: str, at=None) -> None:
    if ces._ces:
        ces._ces.report_fatal(code, src, line, at=at)
    raise ValueError(f"line {line}: {msg} (E{code})")


def diagnose_recursive_value_type(program: "Program", dep_programs: Optional[dict] = None) -> None:
    """Reject a value type that contains itself by value (E4028). No-op when no
    STRUCT / VALUE CLASS exists — nothing can be embedded by value."""
    # Universe of by-value-embeddable types: STRUCTs + VALUE CLASSes, this
    # program's plus dependencies' (a field may name an imported value type).
    struct_names = {s.name for s in getattr(program, "structs", None) or ()}
    value_names = {c.name for c in program.classes if getattr(c, "is_value_class", False)}
    if dep_programs:
        for dep in dep_programs.values():
            struct_names |= {s.name for s in getattr(dep, "structs", None) or ()}
            value_names |= {
                c.name
                for c in getattr(dep, "classes", None) or ()
                if getattr(c, "is_value_class", False)
            }
    byvalue = struct_names | value_names
    if not byvalue:
        return

    # Node set = STRUCTs + all classes (a regular class can be an edge SOURCE via
    # a struct field, and an EXTENDS TARGET). `all_types` bounds EXTENDS edges.
    all_types = struct_names | {c.name for c in program.classes}
    base_src = getattr(program, "source_file", "") or ""

    def _node(name, fields, extends, src, line):
        return (name, fields or (), extends, src or base_src, line or 0)

    nodes = [
        _node(s.name, s.fields, None, getattr(s, "source_file", ""), getattr(s, "line", 0))
        for s in getattr(program, "structs", None) or ()
    ]
    # A class's EXTENDS target by its name as written (qualifier kept, no arguments).
    nodes += [
        _node(
            c.name,
            c.fields,
            qualified_edge_name(parent) if (parent := class_parent_ref(c)) is not None else None,
            getattr(c, "source_file", ""),
            getattr(c, "line", 0),
        )
        for c in program.classes
    ]

    edges: dict = defaultdict(set)  # A -> {B it embeds by value}
    site: dict = {}  # (A, B) -> (src, line) of the edge

    for name, fields, extends, src, line in nodes:
        if extends:
            b = _base_name(extends)
            if b in all_types and b != name:
                edges[name].add(b)
                site.setdefault((name, b), (src, line))
        for f in fields:
            if (
                getattr(f, "foreign_cpp_type", None)
                or getattr(f, "is_reference", False)
                or getattr(f, "is_mutable_reference", False)
                or getattr(f, "is_constant", False)
            ):
                continue
            t = getattr(f, "type", None)
            if t is None or getattr(t, "is_array", False):
                continue  # dynamic array = indirect, not by value
            b = _base_name(getattr(t, "name", "") or "")
            if b in byvalue:  # scalar / fixed / SSO of a value type
                edges[name].add(b)
                site.setdefault(
                    (name, b), (getattr(f, "source_file", "") or src, getattr(f, "line", 0) or line)
                )

    # DFS with a recursion stack; the first back-edge closes a cycle → fire at
    # the edge that closes it (mirrors acyclicity's fire-on-first-cycle).
    WHITE, GREY, BLACK = 0, 1, 2
    color: dict = defaultdict(int)
    stack: list = []

    def _dfs(u: str) -> None:
        color[u] = GREY
        stack.append(u)
        for v in sorted(edges.get(u, ())):
            if color[v] == GREY:  # back-edge → cycle u → … → v → u
                cyc = stack[stack.index(v) :] + [v]
                s, ln = site.get((u, v), (base_src, 0))
                _fire(
                    4028,
                    s,
                    ln,
                    f"value type '{u}' embeds '{v}' by value, closing an "
                    f"infinite-size cycle ({' -> '.join(cyc)}) — break it by "
                    f"making one member a CLASS field or a REFERENCE",
                )
            elif color[v] == WHITE:
                _dfs(v)
        stack.pop()
        color[u] = BLACK

    for name, *_ in nodes:
        if color[name] == WHITE:
            _dfs(name)
