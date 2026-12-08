# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/ast_node_index.py — one reflective walk over a program, queried by every pass
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The node index: ONE reflective walk over a program, queried by every pass.

A pass that walks the AST itself decides for itself which bodies to descend into,
and that is where omissions come from. The index walks
once and records, for every reachable node: its kind, its parent, the parent's
field that holds it, its position in that field's list, its enclosing declaration
chain, and its source file. A pass asks for the nodes of a kind and DECLARES where
its rule applies (`within=`, `not_within=`, `via=`) instead of re-deriving it.

The index is a snapshot. Every pass that reshapes the tree is a PREPARE and runs
before the `node_index` pass that builds it, so it holds for every check; the
`node_index_verify` instrument (EV_INDEX_VERIFY=1) proves that by rebuilding it at
the end of the pipeline and refusing a difference.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable

# (ClassName, field) pairs whose values are COPIES or side tables, not children.
# Walking them would visit nodes twice or wander into analyzer state.
EXCLUDED_FIELDS = frozenset(
    {
        ("WhileStmt", "hoist_plan"),
        ("WhileStmt", "hoist_start"),
        ("WhileStmt", "hoist_bound"),
        ("WhileStmt", "nd_hoist_plan"),
        ("ForStmt", "hoist_plan"),
        ("ForStmt", "hoist_start"),
        ("ForStmt", "hoist_bound"),
        ("ForStmt", "nd_hoist_plan"),
        ("ForStmt", "fill_plan"),
        ("CStyleForStmt", "fill_plan"),
        ("IndexedAssignStmt", "fill_index"),
        ("Program", "expr_types"),
        ("Program", "symbols"),
        ("Program", "resolved_declared_types"),
        ("Program", "declared_type_refusals"),
        ("Program", "expr_resolved_types"),
        ("Program", "expression_type_refusals"),
        ("Program", "call_resolutions"),
        ("Program", "operator_plans"),
        ("Program", "verdict_ledger"),
        ("Program", "reference_arguments_admitted"),
        ("Program", "template_arguments_admitted"),
        ("Program", "module_rules_held"),
        ("VarDecl", "name_ref"),  # a lexer Token (a dataclass leaf), not an AST child
        # The chosen INIT's own parameter TypeRefs, stamped on the call by a check: they
        # belong to the callee's declaration, not the caller's.
        ("CreateExpr", "resolved_init_params"),
        ("SuperInitStmt", "resolved_init_params"),
        ("PanicStmt", "resolved_init_params"),
    }
)
_EXCLUDED_BY_CLASS: dict[str, set[str]] = {}
for _class_name, _field_name in EXCLUDED_FIELDS:
    _EXCLUDED_BY_CLASS.setdefault(_class_name, set()).add(_field_name)

# The node kinds that open a declaration scope. A node's declaration chain is the
# list of these on its path from the root, outermost first.
DECLARATION_KINDS = frozenset(
    {
        "Program",
        "ClassDecl",
        "InterfaceDecl",
        "StructDecl",
        "UnionDecl",
        "GroupDecl",
        "EnumDecl",
        "PrimitiveDecl",
        "ConversionsDecl",
        "ConversionOp",
        "ForeignDecl",
        "MethodDecl",
        "InitDecl",
        "LambdaExpr",
    }
)


@dataclasses.dataclass
class IndexedNode:
    """Everything the index knows about one node."""

    node: Any  # any AST node — the index holds every kind
    kind: str  # type(node).__name__
    parent: object | None
    field_name: str | None  # the parent's field holding this node
    position: int | None  # index in the list that holds it; None for a single-node field
    container: list | tuple | None  # that list (or tuple) itself; None for a single-node field
    declaration_chain: tuple[
        object, ...
    ]  # enclosing declarations, outermost first (excludes the node itself)
    declaration_field: str | None  # the field by which the path left the nearest declaration
    source_file: str  # nearest non-empty `source_file` on the path
    # The index that holds this entry, set when the index is built: a rule's
    # applicability check reads a node's ancestry through it (`has_ancestor_of_kind`).
    owner: "NodeIndex | None" = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def nearest_declaration(self) -> object | None:
        """Does:    names the innermost declaration that encloses this node.
        When:    NodeIndex.nodes_of_kind, for `within=`; analyzer passes asking which method
                 or class holds a node (oop_diagnostics, multi_return_diagnostics,
                 ownership_proofs).
        Expects: nothing.
        Returns: the last item of `declaration_chain`, or None when the chain is empty (the
                 root's own entry).
        Mutates: nothing.
        Fails:   returns None for the root.
        Errors:  never.
        """
        return self.declaration_chain[-1] if self.declaration_chain else None

    def has_ancestor_of_kind(self, kinds: frozenset[str]) -> bool | None:
        """Does:    tests whether any node enclosing this one is one of `kinds`.
        When:    concurrency_proofs, foreign_proofs and acceptance/obligations, asking whether
                 a node sits inside a body of a given kind.
        Expects: kinds: node class names.
        Returns: True when an enclosing entry's kind is in `kinds` (every ancestor counts, not
                 only declarations); False when none is; None when the entry was made outside
                 an index and its ancestry cannot be read.
        Mutates: nothing.
        Fails:   returns None, not False, for an entry with no owning index.
        Errors:  never.
        """
        if self.owner is None:
            return None
        return any(entry.kind in kinds for entry in self.owner.ancestors(self))

    def following_siblings(self) -> list:
        """Does:    lists the nodes after this one in the list that holds it — the statements
                 that follow a statement, for the rules that read a body in order.
        When:    tests (test_ast_node_index); no caller in the compiler.
        Expects: nothing.
        Returns: a new list of the later items of `container`; [] when the node is held by a
                 single-node field rather than a list.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if self.container is None or self.position is None:
            return []
        return list(self.container[self.position + 1 :])


_CHILD_FIELDS_BY_TYPE: dict[type, tuple[str, ...]] = {}


def _child_field_names(node_type: type) -> tuple[str, ...]:
    """Does:    lists the walkable field names of a node class, computed once per class.
    When:    build_node_index, for every node it visits.
    Expects: node_type: a dataclass node class.
    Returns: the class's dataclass field names in declaration order, minus its
             EXCLUDED_FIELDS entries.
    Mutates: _CHILD_FIELDS_BY_TYPE, the per-class cache, on a class's first call.
    Fails:   never.
    Errors:  TypeError when node_type is not a dataclass.
    """
    names = _CHILD_FIELDS_BY_TYPE.get(node_type)
    if names is None:
        skipped = _EXCLUDED_BY_CLASS.get(node_type.__name__, ())
        names = tuple(f.name for f in dataclasses.fields(node_type) if f.name not in skipped)
        _CHILD_FIELDS_BY_TYPE[node_type] = names
    return names


def _is_ast_node(value) -> bool:
    """Does:    tests whether a value is an AST node: an instance whose CLASS is a dataclass.
    When:    _children_of, deciding what to index and what to look inside.
    Expects: value: anything.
    Returns: True for a dataclass instance (a lexer Token included); False for a dataclass
             type itself, which is not a node, and for every other value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # An instance whose CLASS is a dataclass (a dataclass type itself is not a node).
    return hasattr(type(value), "__dataclass_fields__") and not isinstance(value, type)


def _kind_names(kinds) -> frozenset[str]:
    """Does:    turns a kind filter into a set of class names.
    When:    NodeIndex.nodes_of_kind, for `kinds`, `within` and `not_within`.
    Expects: kinds: None; one node class or class-name string; or a tuple, list, set or
             frozenset of them.
    Returns: the frozenset of names; empty for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  AttributeError when an item is neither a string nor a class.
    """
    if kinds is None:
        return frozenset()
    if not isinstance(kinds, (tuple, list, set, frozenset)):
        kinds = (kinds,)
    return frozenset(k if isinstance(k, str) else k.__name__ for k in kinds)


class NodeIndex:
    """The result of one walk: every node, in source (pre-)order, bucketed by kind."""

    def __init__(self, entries: list[IndexedNode]):
        """Does:    builds the index over a finished walk: the entries, their per-kind
                 buckets, and the lookups by node.
        When:    build_node_index, once per walk.
        Expects: entries: every IndexedNode, in source pre-order.
        Returns: nothing.
        Mutates: sets each entry's `owner` to this index; fills self.entries (the list itself,
                 not a copy), _by_kind, _position (each entry's source-order position, for
                 merging several kind buckets) and _entry_by_node_id (the entry of each node,
                 so a handler can climb the parent chain).
        Fails:   never.
        Errors:  never.
        """
        self.entries = entries
        for entry in entries:
            entry.owner = self
        self._by_kind: dict[str, list[IndexedNode]] = {}
        # Source-order position of every entry, for merging several kind buckets.
        self._position = {id(entry): position for position, entry in enumerate(entries)}
        for entry in entries:
            self._by_kind.setdefault(entry.kind, []).append(entry)
        # node -> entry, so a handler can climb the parent chain (ordered and
        # lexical rules need the enclosing statements, not just declarations).
        self._entry_by_node_id = {id(entry.node): entry for entry in entries}

    def __len__(self) -> int:
        """Does:    counts the indexed nodes.
        When:    same_shape, comparing two indexes; `len()` of an index anywhere.
        Expects: nothing.
        Returns: the number of entries.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self.entries)

    def entry_of(self, node) -> IndexedNode | None:
        """Does:    finds the entry recorded for a node, by identity.
        When:    ancestors, climbing the parent chain; analyzer passes that start from a node
                 (method_sig_diagnostics).
        Expects: node: any object.
        Returns: its IndexedNode, or None.
        Mutates: nothing.
        Fails:   returns None for a node the walk did not reach.
        Errors:  never.
        """
        return self._entry_by_node_id.get(id(node))

    def ancestors(self, entry: IndexedNode) -> list[IndexedNode]:
        """Does:    lists every entry enclosing `entry`, innermost first (parent, grandparent, …).
        When:    IndexedNode.has_ancestor_of_kind; analyzer passes that climb from a node
                 (call_resolutions, control_flow_scope, param_mutation_diagnostics).
        Expects: entry: an entry of this index.
        Returns: a new list ending at the root's entry; [] for the root.
        Mutates: nothing.
        Fails:   the climb stops early at a parent the index does not hold.
        Errors:  never.
        """
        out: list[IndexedNode] = []
        current = self.entry_of(entry.parent) if entry.parent is not None else None
        while current is not None:
            out.append(current)
            current = self.entry_of(current.parent) if current.parent is not None else None
        return out

    def nodes_of_kind(self, kinds, within=None, not_within=None, via=None) -> list[IndexedNode]:
        """Does:    selects the entries of one or more node kinds, in source order, filtered by
                 where each node sits.
        When:    every check that reads the index, in place of walking the tree itself.
        Expects: kinds: one node class or class name, or several. within: keep only nodes whose
                 NEAREST enclosing declaration is one of these kinds (e.g. a MethodDecl
                 directly in a ClassDecl). not_within: drop nodes with ANY enclosing
                 declaration of these kinds. via: keep only nodes whose path left the nearest
                 declaration through one of these fields (a ClassDecl's "init" / "methods" /
                 "extra_inits", not its "operators"); one string or several. A filter that is
                 None or empty is off.
        Returns: a new list of IndexedNode; empty when none match.
        Mutates: nothing.
        Fails:   a kind no node has matches nothing.
        Errors:  none of its own; _kind_names' AttributeError propagates for a bad kind.
        """
        via_names = frozenset((via,) if isinstance(via, str) else (via or ()))
        wanted = _kind_names(kinds)
        within_names = _kind_names(within)
        excluded_names = _kind_names(not_within)
        if len(wanted) == 1:
            candidates: Iterable[IndexedNode] = self._by_kind.get(next(iter(wanted)), ())
        else:
            # Several kinds: merge the buckets back into source order.
            merged = [e for k in wanted for e in self._by_kind.get(k, ())]
            merged.sort(key=lambda e: self._position[id(e)])
            candidates = merged
        result = []
        for entry in candidates:
            if within_names and type(entry.nearest_declaration).__name__ not in within_names:
                continue
            if via_names and entry.declaration_field not in via_names:
                continue
            if excluded_names and any(
                type(d).__name__ in excluded_names for d in entry.declaration_chain
            ):
                continue
            result.append(entry)
        return result


def _children_of(value):
    """Does:    yields every AST node inside a field's value, with the list that directly
             holds it and its position there, in source order.
    When:    build_node_index, for each walkable field of the node it visits; itself,
             recursively, for nested containers.
    Expects: value: a field's value: a node, a list or tuple, a dict, or anything else.
    Returns: a generator of `(node, holder, position)`; holder and position are None for a
             node the field holds directly. It reaches through containers of ANY depth — a
             list of `(pattern, [statements])` pairs reaches the statements — and a dict
             contributes its values (a name -> node map).
    Mutates: nothing.
    Fails:   yields nothing for a value that is neither a node nor a container (a string,
             a number, None).
    Errors:  never.
    """
    if _is_ast_node(value):
        yield value, None, None
        return
    if isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            if _is_ast_node(item):
                yield item, value, position
            elif isinstance(item, (list, tuple, dict)):
                yield from _children_of(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _children_of(item)


def build_node_index(program, root_source_file: str = "") -> NodeIndex:
    """Does:    walks a program ONCE, pre-order and by reflection, and records every
             reachable node in a NodeIndex.
    When:    the `node_index` pass (analyze/pipeline_definition), once per analysis; the
             `node_index_verify` instrument (EV_INDEX_VERIFY=1), which rebuilds it to
             compare; control_flow_scope when no index was handed to it; tests.
    Expects: program: the root AST node, a dataclass instance. root_source_file: the file
             a node reports when no node on its path names one; "" by default.
    Returns: the NodeIndex, its entries in source pre-order. Each records the node's kind,
             parent, field, position, enclosing declaration chain, the field by which its
             path left the nearest declaration, and the nearest non-empty `source_file`.
    Mutates: nothing in the tree; fills the _child_field_names cache.
    Fails:   never.
    Errors:  TypeError when `program` is not a dataclass instance.

    Every node object is indexed ONCE — a second path to the same object
    (Program.conversions re-listing a hosting ClassDecl, CreateExpr.type_args aliasing a
    TypeRef) is deduplicated by identity, and the first path, in source order, is the one
    recorded. Fields in EXCLUDED_FIELDS are not walked.
    """
    seen_ids: set[int] = set()
    entries: list[IndexedNode] = []
    # stack item: (node, parent, field, position, container, chain, declaration_field, inherited_source)
    stack: list[tuple] = [(program, None, None, None, None, (), None, root_source_file)]
    while stack:
        node, parent, field_name, position, container, chain, decl_field, inherited_source = (
            stack.pop()
        )
        if id(node) in seen_ids:
            continue
        seen_ids.add(id(node))
        kind = type(node).__name__
        own_source = getattr(node, "source_file", "") or ""
        source_here = own_source if isinstance(own_source, str) and own_source else inherited_source
        entries.append(
            IndexedNode(
                node, kind, parent, field_name, position, container, chain, decl_field, source_here
            )
        )

        # The chain this node's children inherit: extended when THIS node opens a scope.
        opens_scope = kind in DECLARATION_KINDS
        child_chain = chain + (node,) if opens_scope else chain
        children: list[tuple] = []
        for child_field in _child_field_names(type(node)):
            # The field by which a child leaves its nearest declaration: this field
            # if this node is that declaration, else the one inherited from above.
            child_decl_field = child_field if opens_scope else decl_field
            for child, holder, index in _children_of(getattr(node, child_field, None)):
                children.append(
                    (
                        child,
                        node,
                        child_field,
                        index,
                        holder,
                        child_chain,
                        child_decl_field,
                        source_here,
                    )
                )
        # Reverse so the first child is popped first: source order.
        stack.extend(reversed(children))
    return NodeIndex(entries)


class NodeSet:
    """An identity set of AST nodes. AST nodes are dataclasses — `==` compares by
    value and most are unhashable — so membership is by identity, and the id()
    lives HERE rather than in every pass."""

    def __init__(self, nodes: Iterable[object] = ()):
        """Does:    builds an identity set holding `nodes`.
        When:    cxx_restriction_diagnostics and template_expansion_diagnostics; tests.
        Expects: nodes: any iterable of objects; empty by default.
        Returns: nothing.
        Mutates: self._ids and self._keep.
        Fails:   a node given twice is held once.
        Errors:  never.
        """
        self._ids: set[int] = set()
        self._keep: list[object] = []  # keeps members alive, so an id is never reused
        for node in nodes:
            self.add(node)

    def add(self, node: object) -> None:
        """Does:    adds a node to the set, by identity.
        When:    __init__, for each starting node; template_expansion_diagnostics, as it flags
                 nodes.
        Expects: node: any object.
        Returns: nothing.
        Mutates: self._ids, and self._keep, which keeps the node alive so its id is never
                 reused.
        Fails:   does nothing for a node already held.
        Errors:  never.
        """
        if id(node) not in self._ids:
            self._ids.add(id(node))
            self._keep.append(node)

    def __contains__(self, node: object) -> bool:
        """Does:    tests whether this very node object is in the set.
        When:    `node in nodes`, in the passes that hold a NodeSet.
        Expects: node: any object.
        Returns: True when that object was added; an equal but distinct node is not a member.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return id(node) in self._ids

    def __len__(self) -> int:
        """Does:    counts the nodes in the set.
        When:    `len()` of a NodeSet, in its callers and tests.
        Expects: nothing.
        Returns: the number of distinct node objects held.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return len(self._ids)

    def __iter__(self):
        """Does:    iterates over the nodes in the set.
        When:    a `for` over a NodeSet.
        Expects: nothing.
        Returns: an iterator over the members, in the order they were first added.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return iter(self._keep)


def group_by_node(items, key) -> list[tuple[Any, list]]:
    """Does:    groups items by the NODE `key(item)` returns, by identity, in first-seen
             order.
    When:    analyzer passes that bucket rows by their owning class or method
             (param_mutation_diagnostics, method_sig_diagnostics, control_flow_scope,
             pipe_return_diagnostics).
    Expects: items: any iterable. key: a function from an item to its node.
    Returns: `[(node, [items...]), ...]`, items in their original order within each group.
             A node is `Any`, as `IndexedNode.node` is: the index holds every kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an exception from `key` propagates.
    """
    order: list[tuple[Any, list]] = []
    slot: dict[int, list] = {}
    for item in items:
        node = key(item)
        bucket = slot.get(id(node))
        if bucket is None:
            bucket = []
            slot[id(node)] = bucket
            order.append((node, bucket))
        bucket.append(item)
    return order


def same_shape(first: NodeIndex, second: NodeIndex) -> str | None:
    """Does:    compares two indexes over the same program: the same nodes, in the same
             order, under the same parents and fields.
    When:    the `node_index_verify` instrument (analyze/pipeline_definition), which raises
             CompilerInvariantError on a difference; tests.
    Expects: first: the index the `node_index` pass built. second: one rebuilt now.
    Returns: None when they match; else a sentence naming the first difference: the two
             node counts, or the kind and `file:line` of the first node that is no longer
             where the index recorded it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if len(first) != len(second):
        return f"{len(first)} nodes when the index was built, {len(second)} now"
    for old, new in zip(first.entries, second.entries):
        if (
            old.node is not new.node
            or old.parent is not new.parent
            or old.field_name != new.field_name
        ):
            return (
                f"{old.kind} at {old.source_file}:{getattr(old.node, 'line', 0)} "
                f"is no longer where the index recorded it"
            )
    return None
