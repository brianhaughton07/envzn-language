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
the CLEANUP blocks (measured over the kernel and the largest modules). The node
index reaches every statement; this module says which of them are in an executable
body, once, for every pass.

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
    """Does:    hands back the node index a pass should read: the pipeline's shared one
             when there is one, otherwise a fresh one built for the program.
    When:    at the top of nearly every analyzer pass (call_resolutions, module_checks,
             facts, expr_diagnostics and some ninety other call sites); a pass called on
             its own, as the pass-unit harness calls it, gets None and builds one here.
    Expects: program: the root AST node. index: the pipeline's `ctx.node_index`, or None.
             source_file: the file a node reports when nothing on its path names one;
             "" by default.
    Returns: `index` itself when it is not None, otherwise a new NodeIndex for `program`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; build_node_index's TypeError propagates when `program` is not
             a dataclass instance.
    """
    return index if index is not None else build_node_index(program, source_file)


def is_owner(entry: IndexedNode | None) -> bool:
    """Does:    tests whether an index entry is a member that owns an executable body: a
             METHOD, INIT, extra INIT or CONVERSIONS operator declared in a class.
    When:    body_owner, climbing from a node; executable_bodies, collecting a class's
             members; definite_return_diagnostics.
    Expects: entry: an IndexedNode, or None.
    Returns: True when the entry's kind is in OWNER_KINDS, its nearest declaration is a
             ClassDecl and it hangs off one of OWNER_FIELDS (`init`, `methods`,
             `extra_inits`, `operators`); False for None and for anything else, such as
             an operator in a free CONVERSIONS block.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        entry is not None
        and entry.kind in OWNER_KINDS
        and type(entry.nearest_declaration).__name__ == "ClassDecl"
        and entry.declaration_field in OWNER_FIELDS
    )


def body_owner(index: NodeIndex, entry: IndexedNode) -> Any:
    """Does:    finds the executable body a node sits in.
    When:    owned, for every node it returns; analyzer passes that start from a node
             (const_condition, cross_module, label, loop_index, match_chain, octet,
             recovery, unreachable and other diagnostics; ownership_proofs).
    Expects: index: the NodeIndex. entry: the node's IndexedNode.
    Returns: the METHOD / INIT / extra INIT / operator node of the nearest enclosing owner,
             or the ClassDecl itself when the path leaves the class through its `cleanup`
             field (a statement in its CLEANUP block).
    Mutates: nothing.
    Fails:   returns None when `entry` is in no executable body: the climb meets any other
             declaration first, a LAMBDA excepted (a lambda is transparent), or runs out of
             ancestors. An owner's own entry is in no body, so it answers None too.
    Errors:  never.
    """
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
    """Does:    finds the class an executable body belongs to.
    When:    owned, for each node it keeps; const_condition, cross_module, label,
             match_chain and recovery diagnostics, after body_owner.
    Expects: index: the NodeIndex. owner: an owner from body_owner or executable_bodies.
    Returns: the owner itself when it is a ClassDecl (its CLEANUP block); otherwise the
             owner's nearest enclosing declaration, its class.
    Mutates: nothing.
    Fails:   returns None when `owner` is not in the index.
    Errors:  never.
    """
    if type(owner).__name__ == "ClassDecl":
        return owner
    entry = index.entry_of(owner)
    return entry.nearest_declaration if entry is not None else None


def body_label(cls, owner) -> str:
    """Does:    names an executable body the way a diagnostic spells it: `Class.method`,
             `Class.INIT`, `Class.CLEANUP` or `Class.OPERATOR INTO` (the form the old
             walkers spelled).
    When:    member_name; cross_module_diagnostics and module_checks, building messages.
    Expects: cls: the owner's class. owner: the METHOD / INIT / operator node, or `cls`
             itself for its CLEANUP block.
    Returns: the label. An extra INIT reads `Class.INIT` too; an operator with no `kind`
             reads `Class.OPERATOR`; a missing class or member name reads `?`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    lists every executable body in the program, class by class in source order.
    When:    the passes that walk each body once: arg_ownership, clone, move_analysis,
             receiver, hotloop and other diagnostics; facts, module_checks, loop_elision,
             reference_checker.
    Expects: index: the NodeIndex.
    Returns: `(owner, class, statements)` triples: each member (METHOD / INIT / extra INIT /
             operator) in source order with its `body` ([] when it has none), then the
             ClassDecl itself with its CLEANUP block, listed after the class's members.
             A class with no members and no CLEANUP adds nothing; an empty CLEANUP is
             left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    lists every node of the given kinds that sits inside an executable body.
    When:    the passes that judge one node kind wherever a body holds it: expr_typing,
             receiver, fixed_array, shift, arg_ownership, method_sig, reference_checker
             and many other diagnostics.
    Expects: index: the NodeIndex. kinds: a node kind name or a collection of them, as
             nodes_of_kind takes. lambdas: False to leave out a node inside a LAMBDA body,
             for rules about what a body itself does when it runs (a lambda declared in an
             INIT does not run there); True by default.
    Returns: `(entry, owner, class)` triples in source order; a node in no executable body
             is left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    tests whether a LAMBDA lies between a node and its executable body's owner.
    When:    owned, when called with `lambdas=False`.
    Expects: index: the NodeIndex. entry: the node's IndexedNode. owner: the node from
             body_owner.
    Returns: True when the climb meets a LambdaExpr before it meets `owner`; False when it
             meets `owner` first or runs out of ancestors.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for ancestor in index.ancestors(entry):
        if ancestor.node is owner:
            return False
        if ancestor.kind == "LambdaExpr":
            return True
    return False


def enclosing_statement(index: NodeIndex, entry: IndexedNode) -> IndexedNode | None:
    """Does:    finds the nearest statement at or above a node: the node whose `line` a
             diagnostic on an expression reports, since most expressions carry none.
    When:    foreign_scalar, octet and shift diagnostics, placing a report.
    Expects: index: the NodeIndex. entry: the node's IndexedNode.
    Returns: the IndexedNode of the first node, starting with `entry` itself, that is a
             statement: a dataclass whose class name ends in `Stmt`, or a VarDecl.
    Mutates: nothing.
    Fails:   returns None when no statement encloses the node, or when the climb reaches a
             parent the index does not hold.
    Errors:  never.
    """
    current: IndexedNode | None = entry
    while current is not None:
        if _is_statement(current.node):
            return current
        current = index.entry_of(current.parent) if current.parent is not None else None
    return None


def owner_params(owner) -> list:
    """Does:    lists the parameters an executable body opens with.
    When:    visible_locals; the passes that seed a body's names from its parameters
             (move_analysis, receiver, reference_checker, unsafe_access, concurrent_scope,
             facts and other diagnostics).
    Expects: owner: a METHOD / INIT / operator node, or a ClassDecl for its CLEANUP block.
    Returns: a new list: the owner's `params`, then an operator's single FROM parameter
             (`from_param`) when it has one; [] for CLEANUP.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type(owner).__name__ == "ClassDecl":
        return []
    params = list(getattr(owner, "params", None) or [])
    from_param = getattr(owner, "from_param", None)
    if from_param is not None:
        params.append(from_param)
    return params


def member_name(cls, owner) -> str:
    """Does:    names an executable body without its class: `m`, `INIT`, `CLEANUP` or
             `OPERATOR INTO`.
    When:    clone, multi_return, receiver, reference_field and reference_op diagnostics;
             facts and move_analysis.
    Expects: cls: the owner's class. owner: the owner, as body_label takes it.
    Returns: body_label's text after its first `.`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return body_label(cls, owner).split(".", 1)[1]


def visible_locals(index: NodeIndex, entry: IndexedNode, owner) -> dict:
    """Does:    maps each name in scope at a node to its written type: the owner's
             parameters, then every local declared before the node in each enclosing
             statement list, outermost first, so an inner declaration wins.
    When:    fixed_array_diagnostics and receiver_diagnostics, typing a bare name.
    Expects: index: the NodeIndex. entry: the node's IndexedNode. owner: its executable
             body's owner, from body_owner.
    Returns: `{name: TypeRef}`. Only a VarDecl statement declares a local here; a
             declaration in a block that does not enclose `entry` is not visible, as in
             the source. A name with no written type maps to None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    lists every TypeRef written in a declaration position: locals, fields,
             parameters (return slots included), METHOD / interface signature / operator
             return types, multi-assign slots.
    When:    resolve_names; array_bool, hidden_class, internal_type_visibility,
             template_qualifier and undefined_type diagnostics.
    Expects: index: the NodeIndex.
    Returns: `(entry, type, line)` triples in source order. `line` is the node's own, else
             its nearest declaration's, else 0; `type` may be None (a signature with no
             return type). A TypeRef held in an expression (a CREATE's type arguments, an
             INTO target) is not one of these.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    FOREIGN declarations and FOREIGN_TYPE field lists are left out: their types are C-side,
    owned by the BIND checks.
    """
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
)  # a generic FOREIGN BIND (I.N.h)


def type_params_in_scope(entry: IndexedNode) -> frozenset[str]:
    """Does:    collects the type-parameter names bound at a node: those of every enclosing
             CLASS, INTERFACE, STRUCT, generic METHOD and generic FOREIGN BIND (I.N.h), and
             the node's own when it is one of those (a generic METHOD's return type is
             inside its own scope).
    When:    resolve_names (its `_scope_of`), template_qualifier_diagnostics and
             undefined_type_diagnostics, before reading a written type.
    Expects: entry: an IndexedNode.
    Returns: a frozenset of names; a parameter written as a plain string or as a node with
             a `name` both count, and an empty name is dropped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A name in this set is a type VARIABLE, not a concrete type. A run-2 instance has had
    its parameters substituted, so its body binds none and reads as concrete.
    """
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
    """Does:    tests whether a node is a statement.
    When:    enclosing_statement; statement_blocks and its helpers, deciding whether a list
             is a block.
    Expects: node: anything.
    Returns: True for a dataclass whose class name ends in `Stmt`, or a VarDecl.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = type(node).__name__
    return _is_dataclass(node) and (name.endswith("Stmt") or name == "VarDecl")


# ── Field-derived descent ─────────────────────────────────────────────────────
# Shared here so every ordered walk can derive what it descends through from the node's own
# dataclass fields instead of naming them — the names went stale as the AST grew.
# They skip the back-references the node index skips (`EXCLUDED_FIELDS`: the
# hoist plans alias nodes already in the tree). A TypeRef is a type, not a value.

LEAF_FIELDS = frozenset(
    {"nid", "line", "col", "end_line", "end_col", "source_file", "was_parenthesized"}
)


def is_statement_node(v) -> bool:
    """Does:    tests whether a value is a statement node.
    When:    is_expression_node, ruling statements out.
    Expects: v: anything.
    Returns: True for a dataclass instance (not a class) whose class name ends in `Stmt`,
             or a VarDecl.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        _is_dataclass(v)
        and not isinstance(v, type)
        and (type(v).__name__.endswith("Stmt") or type(v).__name__ == "VarDecl")
    )


def is_clause_node(v) -> bool:
    """Does:    tests whether a value is a clause node (an IF / ELIF / WHEN / CATCH arm).
    When:    is_expression_node; statement_expressions and statement_blocks, finding the
             clauses a statement holds; pipe_caller_diagnostics.
    Expects: v: anything.
    Returns: True for a dataclass instance (not a class) whose class name ends in `Clause`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _is_dataclass(v) and not isinstance(v, type) and type(v).__name__.endswith("Clause")


def is_expression_node(v) -> bool:
    """Does:    tests whether a value is an expression node.
    When:    expression_children; pipe_caller_diagnostics.
    Expects: v: anything.
    Returns: True for any dataclass instance that is not a statement, a clause, a TypeRef
             (a type, not a value) or a Token.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        _is_dataclass(v)
        and not isinstance(v, type)
        and not is_statement_node(v)
        and not is_clause_node(v)
        and type(v).__name__ not in ("TypeRef", "Token")
    )


def child_values(node) -> list:
    """Does:    reads a node's field values, minus leaves and back-references.
    When:    expression_children and statement_expressions; pipe_caller_diagnostics.
    Expects: node: a dataclass instance.
    Returns: the values in field order, skipping LEAF_FIELDS (position, `nid`, source
             file, parenthesization) and the back-references the node index skips
             (EXCLUDED_FIELDS: the hoist plans alias nodes already in the tree).
    Mutates: nothing.
    Fails:   never.
    Errors:  the stdlib's TypeError when `node` is not a dataclass.
    """
    kind = type(node).__name__
    return [
        getattr(node, f.name, None)
        for f in _fields_of(node)
        if f.name not in LEAF_FIELDS and (kind, f.name) not in EXCLUDED_FIELDS
    ]


def expression_children(stmt) -> list:
    """Does:    lists every expression a statement holds directly, single or in a list.
    When:    statement_expressions; concurrent_scope, cxx_wrapper, mutex_data_access,
             pipe_caller, unsafe_access and usage_scan diagnostics; move_analysis.
    Expects: stmt: a statement or clause node (a dataclass).
    Returns: the expressions, in field order; an expression nested inside another is not
             listed, nor one held by a clause or a block.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; child_values' TypeError propagates for a non-dataclass.
    """
    out: list = []
    for v in child_values(stmt):
        if is_expression_node(v):
            out.append(v)
        elif isinstance(v, list):
            out.extend(e for e in v if is_expression_node(e))
    return out


def statement_expressions(stmt) -> list:
    """Does:    lists every expression a statement evaluates itself: the ones it holds
             directly (`expression_children`) and the ones its CLAUSES hold, such as an
             IF / ELIF condition or a WHEN or MATCH arm's value.
    When:    concurrent_scope, mutex_data_access and unsafe_access diagnostics.
    Expects: stmt: a statement node (a dataclass).
    Returns: the statement's own expressions, then each clause's, held singly or in a list.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; child_values' TypeError propagates for a non-dataclass.

    A clause's BODY is a block (`statement_blocks`); its condition is not, and a walk that
    took only the statement's direct children plus its blocks never saw one: E3036 / E3050
    in an `IF … THEN` condition, a lock-guarded read in a SYNCHRONIZED condition, a capture
    in a PARALLEL condition.
    """
    out = expression_children(stmt)
    for v in child_values(stmt):
        clauses = v if isinstance(v, list) else [v]
        for c in clauses:
            if is_clause_node(c):
                out.extend(expression_children(c))
    return out


def iter_statements(body):
    """Does:    walks every statement in a body and in every block nested inside it, in
             source order: a statement, then the statements of its own blocks
             (`statement_blocks`), then the next statement.
    When:    the walks that read a body in order but keep no per-block scope (support.py,
             temporary_borrow_diagnostics); a walk that needs block structure uses
             `statement_blocks`.
    Expects: body: a statement list, or None.
    Returns: a generator of statements; nothing for None or [].
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for stmt in body or ():
        yield stmt
        for block in statement_blocks(stmt):
            yield from iter_statements(block)


def statement_blocks(stmt) -> list[list]:
    """Does:    lists the statement lists one level below a statement, in field order: its
             own bodies (`body`, `else_body`, `finally_body`, …) and the bodies of the
             clauses it holds (`if_clause`, `elif_clauses`, `when_clauses`,
             `catch_clauses`).
    When:    iter_statements; the sequential walks that must keep their own order (a
             move/lock dataflow): reference_checker, lifetime_analysis, analyzer,
             concurrent_scope, field_validity and other diagnostics; family-reach tests.
    Expects: stmt: a statement node, or anything else.
    Returns: the blocks; a block is a non-empty list whose every item is a statement. []
             when `stmt` is not a dataclass. An expression is never descended into, so a
             LAMBDA's body is not a block of the statement that holds it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Derived from the node's fields rather than listed, so a statement kind added to the
    language is descended into the day it exists — for the sequential walks that must
    keep their own order, not for queries the node index answers directly.
    """
    blocks: list[list] = []
    if not _is_dataclass(stmt):
        return blocks

    # Only a CLAUSE is descended into — never an expression. This took any
    # non-statement dataclass, so a LAMBDA held directly in a field
    # (`int32 f = LAMBDA (x) { … }`) had its body returned as a block of the
    # declaration, and every sequential walk ran it INLINE, where it was written —
    # a move inside it counted as made at the declaration. A lambda's body runs
    # when it is called; a walk that wants it reaches it as an expression.
    def take(value) -> None:
        """Does:    collects the blocks one field value holds: the value itself when it is a
                 block, otherwise the blocks of each clause it is or holds.
        When:    statement_blocks, once per field of the statement.
        Expects: value: a field value of any kind.
        Returns: nothing.
        Mutates: statement_blocks' `blocks` list, appending each block found.
        Fails:   does nothing for a value that is neither a list nor a clause, and skips a
                 list item that is not a clause.
        Errors:  never.
        """
        if isinstance(value, list):
            if value and all(_is_statement(item) for item in value):
                blocks.append(value)
                return
            for item in value:
                if is_clause_node(item):
                    take_clause(item)
        elif is_clause_node(value):
            take_clause(value)

    def take_clause(clause) -> None:
        """Does:    collects a clause's own blocks: each field holding a non-empty list of
                 statements.
        When:    statement_blocks.take, for each clause it meets.
        Expects: clause: a clause node (a dataclass).
        Returns: nothing.
        Mutates: statement_blocks' `blocks` list, appending each block found.
        Fails:   never; a clause nested inside the clause is not descended into.
        Errors:  never.
        """
        for f in _fields_of(clause):
            value = getattr(clause, f.name, None)
            if isinstance(value, list) and value and all(_is_statement(i) for i in value):
                blocks.append(value)

    for f in _fields_of(stmt):
        take(getattr(stmt, f.name, None))
    return blocks
