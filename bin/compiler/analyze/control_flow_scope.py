# compiler/analyze/control_flow_scope.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The executable bodies a statement rule applies to, read off the node index.

Every control-flow pass used to enumerate its own bodies — usually a class's INIT,
extra INITs and METHODs — and then walk them through a hand-listed set of block
fields. Both halves had holes: the field lists named fields no AST node has and
missed `if_clause`, `elif_clauses`, `when_clauses` and `catch_clauses`, and the
body lists left out the 1,600-odd statements in CONVERSIONS operator bodies and
the CLEANUP blocks (measured over the kernel and the largest modules, Phase 7 of
11, step 3). The node index reaches every statement; this module says which of
them are in an executable body, once, for every pass.

An executable body is the body of a METHOD, INIT, extra INIT or CONVERSIONS
operator declared in a class, or a class's CLEANUP block. A lambda is transparent
(its statements belong to the body that holds it); any other declaration is not
an executable body.
"""

from __future__ import annotations

# Per-class cached `fields` / `is_dataclass` (same answers; these walkers ask per node).
from compiler.common.dataclass_fields import fields_of as _fields_of, is_dataclass as _is_dataclass
from typing import Any

from compiler.common.ast_node_index import (
    DECLARATION_KINDS,
    EXCLUDED_FIELDS,
    IndexedNode,
    NodeIndex,
    build_node_index,
    group_by_node,
)

# The declarations whose `body` is an executable body, when declared in a class.
OWNER_KINDS = ("MethodDecl", "InitDecl", "ConversionOp")
# The fields of a ClassDecl through which those owners hang.
OWNER_FIELDS = ("init", "methods", "extra_inits", "operators")


def index_for(program, index: NodeIndex | None, source_file: str = "") -> NodeIndex:
    """The pipeline's shared index when there is one (`ctx.node_index`); a pass
    called on its own — the pass-unit harness — builds one for its program."""
    return index if index is not None else build_node_index(program, source_file)


def is_owner(entry: IndexedNode | None) -> bool:
    """True for a METHOD / INIT / extra INIT / CONVERSIONS operator declared in a class."""
    return (
        entry is not None
        and entry.kind in OWNER_KINDS
        and type(entry.nearest_declaration).__name__ == "ClassDecl"
        and entry.declaration_field in OWNER_FIELDS
    )


def body_owner(index: NodeIndex, entry: IndexedNode) -> Any:
    """The executable body `entry` belongs to: its METHOD / INIT / operator node,
    or the ClassDecl itself for a statement in the class's CLEANUP block. None
    when `entry` is in no executable body."""
    child = entry
    for ancestor in index.ancestors(entry):
        if is_owner(ancestor):
            return ancestor.node
        if ancestor.kind == "ClassDecl" and child.field_name == "cleanup":
            return ancestor.node
        if ancestor.kind in DECLARATION_KINDS and ancestor.kind != "LambdaExpr":
            return None
        child = ancestor
    return None


def owner_class(index: NodeIndex, owner) -> Any:
    """The class an executable body belongs to (the owner itself for CLEANUP)."""
    if type(owner).__name__ == "ClassDecl":
        return owner
    entry = index.entry_of(owner)
    return entry.nearest_declaration if entry is not None else None


def body_label(cls, owner) -> str:
    """How a diagnostic names an executable body: `Class.method`, `Class.INIT`,
    `Class.CLEANUP` or `Class.OPERATOR INTO` (the form the old walkers spelled)."""
    cname = getattr(cls, "name", "?")
    kind = type(owner).__name__
    if owner is cls:
        return f"{cname}.CLEANUP"
    if kind == "InitDecl":
        return f"{cname}.INIT"
    if kind == "ConversionOp":
        return f"{cname}.OPERATOR {getattr(owner, 'kind', '')}".rstrip()
    return f"{cname}.{getattr(owner, 'name', '?')}"


def executable_bodies(index: NodeIndex) -> list[tuple[Any, Any, list]]:
    """Every executable body, class by class in source order: `(owner, class,
    statements)`, where `owner` is the METHOD / INIT / operator node, or the
    ClassDecl itself for its CLEANUP block (listed after the class's members)."""
    members_by_class = group_by_node(
        [e for e in index.nodes_of_kind(OWNER_KINDS) if is_owner(e)],
        key=lambda e: e.nearest_declaration,
    )
    out: list[tuple[Any, Any, list]] = []
    for class_entry in index.nodes_of_kind("ClassDecl"):
        cls = class_entry.node
        mine = next((entries for owner_cls, entries in members_by_class if owner_cls is cls), ())
        for entry in mine:
            out.append((entry.node, cls, getattr(entry.node, "body", None) or []))
        cleanup = getattr(cls, "cleanup", None)
        body = cleanup if isinstance(cleanup, list) else getattr(cleanup, "body", None)
        if body:
            out.append((cls, cls, body))
    return out


def owned(index: NodeIndex, kinds, *, lambdas: bool = True) -> list[tuple[IndexedNode, Any, Any]]:
    """Every node of `kinds` inside an executable body, in source order, as
    `(entry, owner, class)`. With `lambdas=False` a node inside a LAMBDA body is
    left out — for rules about what a body itself does when it runs (a lambda
    declared in an INIT does not run there)."""
    out: list[tuple[IndexedNode, Any, Any]] = []
    for entry in index.nodes_of_kind(kinds):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        if not lambdas and _inside_lambda(index, entry, owner):
            continue
        out.append((entry, owner, owner_class(index, owner)))
    return out


def _inside_lambda(index: NodeIndex, entry: IndexedNode, owner) -> bool:
    for ancestor in index.ancestors(entry):
        if ancestor.node is owner:
            return False
        if ancestor.kind == "LambdaExpr":
            return True
    return False


def enclosing_statement(index: NodeIndex, entry: IndexedNode) -> IndexedNode | None:
    """The nearest statement at or above `entry` — the node whose `line` a
    diagnostic on an expression reports, since most expressions carry none."""
    current: IndexedNode | None = entry
    while current is not None:
        if _is_statement(current.node):
            return current
        current = index.entry_of(current.parent) if current.parent is not None else None
    return None


def owner_params(owner) -> list:
    """The parameters an executable body opens with: a METHOD's or INIT's
    `params`, an operator's single FROM parameter; none for CLEANUP."""
    if type(owner).__name__ == "ClassDecl":
        return []
    params = list(getattr(owner, "params", None) or [])
    from_param = getattr(owner, "from_param", None)
    if from_param is not None:
        params.append(from_param)
    return params


def member_name(cls, owner) -> str:
    """`body_label` without the class: `m`, `INIT`, `CLEANUP` or `OPERATOR INTO`."""
    return body_label(cls, owner).split(".", 1)[1]


def visible_locals(index: NodeIndex, entry: IndexedNode, owner) -> dict:
    """`{name: TypeRef}` for the names in scope at `entry`: the owner's
    parameters, then every local declared before it in each enclosing statement
    list, outermost first (an inner declaration wins). A declaration in a block
    that does not enclose `entry` is not visible, as in the source."""
    levels: list[dict] = []
    current: IndexedNode | None = entry
    while current is not None and current.node is not owner:
        if isinstance(current.container, list) and current.position is not None:
            levels.append(
                {
                    s.name: getattr(s, "type", None)
                    for s in current.container[: current.position]
                    if type(s).__name__ == "VarDecl"
                }
            )
        current = index.entry_of(current.parent) if current.parent is not None else None
    names: dict = {p.name: getattr(p, "type", None) for p in owner_params(owner)}
    for level in reversed(levels):
        names.update(level)
    return names


# The node kinds that spell a type in a declaration position (a TypeRef held
# in an expression — a CREATE's type arguments, an INTO target — is not one).
DECLARATION_SLOTS = (
    "VarDecl",
    "FieldDecl",
    "Param",
    "MultiAssignStmt",
    "MethodDecl",
    "MethodSig",
    "ConversionOp",
)


def declared_type_slots(index: NodeIndex) -> list[tuple[IndexedNode, object, int]]:
    """Every TypeRef written in a declaration position, as `(entry, type, line)`:
    locals, fields, parameters (return slots included), METHOD / interface
    signature / operator return types, multi-assign slots. FOREIGN declarations
    and FOREIGN_TYPE field lists are left out: their types are C-side, owned by
    the BIND checks."""
    out: list[tuple[IndexedNode, object, int]] = []
    for entry in index.nodes_of_kind(DECLARATION_SLOTS, not_within=("ForeignDecl",)):
        if type(entry.parent).__name__ == "ForeignTypeBindDecl":
            continue
        node = entry.node
        decl_line = getattr(entry.nearest_declaration, "line", 0) or 0
        line = getattr(node, "line", 0) or decl_line
        if entry.kind in ("VarDecl", "FieldDecl", "Param"):
            out.append((entry, node.type, line))
        elif entry.kind == "MultiAssignStmt":
            for t in [node.first_type, *(getattr(node, "extra_types", None) or [])]:
                out.append((entry, t, line))
        else:  # a signature's return slot: MethodDecl, MethodSig, ConversionOp
            out.append((entry, getattr(node, "return_type", None), line))
    return out


# The declarations whose `type_params` bind names for everything inside them.
_TYPE_PARAM_HOSTS = frozenset(
    {"ClassDecl", "InterfaceDecl", "StructDecl", "MethodDecl", "ForeignDecl"}
)  # a generic FOREIGN BIND (§16)


def type_params_in_scope(entry: IndexedNode) -> frozenset[str]:
    """The type-parameter names bound at `entry`: those of every enclosing CLASS,
    INTERFACE, STRUCT and generic METHOD, and the node's own when it is one of
    those (a generic METHOD's return type is inside its own scope). A name in
    this set is a type VARIABLE, not a concrete type. A run-2 instance has had
    its parameters substituted, so its body binds none and reads as concrete."""
    hosts = list(entry.declaration_chain)
    if entry.kind in _TYPE_PARAM_HOSTS:
        hosts.append(entry.node)
    names: set[str] = set()
    for host in hosts:
        if type(host).__name__ not in _TYPE_PARAM_HOSTS:
            continue
        for parameter in getattr(host, "type_params", None) or ():
            names.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    names.discard("")
    return frozenset(names)


def _is_statement(node) -> bool:
    name = type(node).__name__
    return _is_dataclass(node) and (name.endswith("Stmt") or name == "VarDecl")


# ── Field-derived descent ─────────────────────────────────────────────────────
# Written for `expr_diagnostics` in Phase 7 step 9 and moved here in step 12 so
# every ordered walk can derive what it descends through from the node's own
# dataclass fields instead of naming them — the names went stale as the AST grew.
# They skip the back-references the node index skips (`EXCLUDED_FIELDS`: the
# hoist plans alias nodes already in the tree). A TypeRef is a type, not a value.

LEAF_FIELDS = frozenset(
    {"nid", "line", "col", "end_line", "end_col", "source_file", "was_parenthesized"}
)


def is_statement_node(v) -> bool:
    return (
        _is_dataclass(v)
        and not isinstance(v, type)
        and (type(v).__name__.endswith("Stmt") or type(v).__name__ == "VarDecl")
    )


def is_clause_node(v) -> bool:
    return _is_dataclass(v) and not isinstance(v, type) and type(v).__name__.endswith("Clause")


def is_expression_node(v) -> bool:
    return (
        _is_dataclass(v)
        and not isinstance(v, type)
        and not is_statement_node(v)
        and not is_clause_node(v)
        and type(v).__name__ not in ("TypeRef", "Token")
    )


def child_values(node) -> list:
    """The node's field values, in field order, minus leaves and back-references."""
    kind = type(node).__name__
    return [
        getattr(node, f.name, None)
        for f in _fields_of(node)
        if f.name not in LEAF_FIELDS and (kind, f.name) not in EXCLUDED_FIELDS
    ]


def expression_children(stmt) -> list:
    """Every expression a statement holds directly — single or in a list."""
    out: list = []
    for v in child_values(stmt):
        if is_expression_node(v):
            out.append(v)
        elif isinstance(v, list):
            out.extend(e for e in v if is_expression_node(e))
    return out


def statement_expressions(stmt) -> list:
    """Every expression a statement evaluates itself: the ones it holds directly
    (`expression_children`) and the ones its CLAUSES hold — an IF / ELIF
    condition, a WHEN or MATCH arm's value. A clause's BODY is a block
    (`statement_blocks`); its condition is not, and a walk that took only the
    statement's direct children plus its blocks never saw one: E3036 / E3050 in
    an `IF … THEN` condition, a lock-guarded read in a SYNCHRONIZED condition, a
    capture in a PARALLEL condition (2026-10-29)."""
    out = expression_children(stmt)
    for v in child_values(stmt):
        clauses = v if isinstance(v, list) else [v]
        for c in clauses:
            if is_clause_node(c):
                out.extend(expression_children(c))
    return out


def iter_statements(body):
    """Every statement in `body` and in every block nested inside it, in source
    order: a statement, then the statements of its own blocks (`statement_blocks`),
    then the next statement. For the walks that read a body in order but keep no
    per-block scope; a walk that needs block structure uses `statement_blocks`."""
    for stmt in body or ():
        yield stmt
        for block in statement_blocks(stmt):
            yield from iter_statements(block)


def statement_blocks(stmt) -> list[list]:
    """The statement lists one level below `stmt`, in field order: its own bodies
    (`body`, `else_body`, `finally_body`, …) and the bodies of the clauses it holds
    (`if_clause`, `elif_clauses`, `when_clauses`, `catch_clauses`). Derived from
    the node's fields rather than listed, so a statement kind added to the
    language is descended into the day it exists — for the sequential walks that
    must keep their own order (a move/lock dataflow), not for queries the node
    index answers directly."""
    blocks: list[list] = []
    if not _is_dataclass(stmt):
        return blocks

    # Only a CLAUSE is descended into — never an expression. This took any
    # non-statement dataclass, so a LAMBDA held directly in a field
    # (`int32 f = LAMBDA (x) { … }`) had its body returned as a block of the
    # declaration, and every sequential walk ran it INLINE, where it was written —
    # a move inside it counted as made at the declaration. A lambda's body runs
    # when it is called; a walk that wants it reaches it as an expression
    # (Phase 7 of 11, step 16).
    def take(value) -> None:
        if isinstance(value, list):
            if value and all(_is_statement(item) for item in value):
                blocks.append(value)
                return
            for item in value:
                if is_clause_node(item):
                    take_clause(item)
        elif is_clause_node(value):
            take_clause(value)

    # DEAD-CANDIDATE 2026-10-10 — the version that took any non-statement dataclass:
    #             if dataclasses.is_dataclass(item) and not _is_statement(item):
    #                 take_clause(item)
    #     elif dataclasses.is_dataclass(value) and not _is_statement(value):
    #         take_clause(value)

    def take_clause(clause) -> None:
        for f in _fields_of(clause):
            value = getattr(clause, f.name, None)
            if isinstance(value, list) and value and all(_is_statement(i) for i in value):
                blocks.append(value)

    for f in _fields_of(stmt):
        take(getattr(stmt, f.name, None))
    return blocks
