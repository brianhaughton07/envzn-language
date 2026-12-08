# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/resolve_names.py — names resolved first (Phase 8 of 11, step 7)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.resolve_names
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Every type name written in a declaration position — a local, a field, a
#   parameter, a return slot, a multi-assign slot — and every supertype edge is
#   resolved ONCE, strictly, before any check runs. A name is a type parameter only
#   when its declaration chain binds it; a name that resolves to nothing is
#   REFUSED, never guessed. The answers are published on the program:
#
#     program.resolved_declared_types   TypeRef nid -> ResolvedType
#     program.declared_type_refusals    TypeRef nid -> TypeResolutionRefused
#
#   E2103 ("type not found") decides from the refusals, so the check and the
#   resolver cannot disagree about what a name means. The universe the resolver
#   reads is built once here and kept on the context (`context.type_universe`).
#
#   Step 8 dual-writes the expression types the same way: every TypeRef in
#   `program.expr_types` is resolved, in the scope of its expression's own
#   declaration chain, into `program.expr_resolved_types` (same node ids). The
#   family migrations of steps 9–16 read it through `resolved_type_of`.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.resolve_names — the resolve-names prepare."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from compiler.analyze.control_flow_scope import declared_type_slots, type_params_in_scope
from compiler.common import template_names
from compiler.common import primitives
from compiler.common.ces import CompilerInvariantError
from compiler.common.ast_nodes import TypeRef
from compiler.common.type_resolution import (
    TypeResolutionRefused,
    _build_type_universe,
    resolve_typeref,
)

if TYPE_CHECKING:
    from compiler.common.ast_node_index import IndexedNode
    from compiler.common.ast_nodes import Program
    from compiler.common.resolved_type import ResolvedType, TypeId
    from compiler.common.type_universe import TypeUniverse


def build_run_type_universe(program: "Program", context) -> None:
    """Build the type universe this analyzer run resolves against, first thing in
    the run (both the template prefix and the full analysis), and publish it on the
    context and the program (`program.type_universe`) — the conversion algebra
    reads resolved types, and its first caller is the typer."""
    universe = _build_type_universe(program, context.dep_programs)
    context.type_universe = universe
    _publish_universe(program, universe)


def _publish_universe(program: Any, universe: "TypeUniverse") -> None:
    """Hang the run's universe on the program and its symbol tables, where the
    readers that hold only one of the two find it."""
    program.type_universe = universe
    tables = getattr(program, "symbols", None)
    if tables is not None:
        try:
            tables.type_universe = universe
        except AttributeError:
            pass  # a frozen stand-in table in a unit test


def run_universe(program: Any) -> "TypeUniverse":
    """The universe of `program`'s analyzer run, built on first use for a caller
    that drives a check directly (a pass-unit test); the pipeline builds it first."""
    universe = getattr(program, "type_universe", None)
    if universe is None:
        universe = _build_type_universe(program, {})
        _publish_universe(program, universe)
    return universe


def resolve_operand(program: Any, type_ref, scope=()) -> "ResolvedType | None":
    """THE operand resolver of the conversion algebra (Phase 8 of 11, steps 11–16):
    the resolved type of a TypeRef one side of a conversion question names.

    A declaration-position TypeRef of this program was resolved by `resolve_names`
    and is read from there; any other — a dependency's parameter, a substituted
    slot, a TypeRef the typer built — is resolved strictly here, in the CALLER'S
    type-parameter `scope` (the callee's `_tparams` at an argument, the declaring
    chain's elsewhere). A name nothing declares is refused: a refusal is a compiler
    defect at this point and fails, it is never read as "cannot judge". A
    language-level name a program built without the kernel cannot declare
    (`String`) resolves leniently, as `resolve_declared_types` leaves it unrefused."""
    if type_ref is None:
        return None
    if not isinstance(type_ref, TypeRef):
        return type_ref  # already resolved
    declared = getattr(program, "resolved_declared_types", None) or {}
    nid = getattr(type_ref, "nid", None)
    if nid is not None and nid in declared:
        return declared[nid]
    universe = run_universe(program)
    try:
        return resolve_typeref(type_ref, universe, type_params=tuple(scope or ()), strict=True)
    except TypeResolutionRefused as refusal:
        if primitives.is_builtin_type_name(refusal.name):
            return resolve_typeref(type_ref, universe, type_params=tuple(scope or ()))
        raise CompilerInvariantError(
            f"conversion operand `{getattr(type_ref, 'name', type_ref)}` resolves to "
            f"nothing ({refusal.cause}) in scope {sorted(scope or ())}"
        ) from refusal


def resolve_declared_types(program: "Program", context) -> None:
    """Resolve every declaration-position TypeRef and every supertype ref of
    `program`, strictly, and publish the results on the program.

    Each TypeRef node is judged on its own, innermost first: a type argument is
    resolved before the type that carries it, and a node's verdict is about its
    OWN name — `Map[Foo, Bar]` with both arguments unknown records two refusals,
    one per argument, and `Map` itself resolves. That is the granularity E2103
    reports at. A node whose whole type resolves also gets its full ResolvedType
    (arguments included) in `program.resolved_declared_types`."""
    universe = getattr(context, "type_universe", None)
    if universe is None:
        # A caller driving this prepare directly; the pipeline built it first.
        universe = _build_type_universe(program, context.dep_programs)
        context.type_universe = universe
    _publish_universe(program, universe)
    resolved: dict = {}
    refusals: dict = {}
    program.resolved_declared_types = resolved
    program.declared_type_refusals = refusals
    node_index = context.node_index
    by_definition: set = set()
    for entry, type_ref, _line in declared_type_slots(node_index):
        _resolve_tree(
            entry, type_ref, _scope_of(entry), universe, resolved, refusals, by_definition
        )
    # Supertype edges: a class's EXTENDS / IMPLEMENTS, an interface's EXTENDS, in
    # the scope of the declaration that names them.
    for entry in node_index.nodes_of_kind(("ClassDecl", "InterfaceDecl")):
        declaration = entry.node
        references = (
            [getattr(declaration, "extends_ref", None)]
            + list(getattr(declaration, "implements_refs", None) or ())
            + list(getattr(declaration, "extends_refs", None) or ())
        )
        scope = tuple(sorted(_parameter_names(declaration)))
        for reference in references:
            if reference is not None and getattr(reference, "name", None):
                _resolve_tree(entry, reference, scope, universe, resolved, refusals, by_definition)
    _prove_written_types(program, node_index, universe, resolved, refusals, by_definition)


def _prove_written_types(
    program, node_index, universe, resolved: dict, refusals: dict, by_definition: set
) -> None:
    """The positive branch (Phase 9 of 11, step 4): a written type that resolved
    whole, or a language-level name known by definition, names exactly one type.

    The declaration positions above are judged and reported. A TypeRef written
    inside an expression (`SIZE OF T`, a CREATE's or a call's type arguments) has
    no resolution step of its own, so it is resolved here the same strict way, in
    its own scope, for the proof alone: a success proves it, a refusal leaves it
    owed and reports nothing, and the results are kept apart from
    `resolved_declared_types`, which build_ir reads."""
    # Imported here: `acceptance/proof` reads its types through this module.
    from compiler.analyze.acceptance.obligations import LAYOUT_SUBJECT_RESOLVED, TYPE_RESOLVED
    from compiler.analyze.acceptance.proof import is_discard_slot_type, is_proven, vouch

    in_expressions: dict = {}
    for entry in node_index.nodes_of_kind("TypeRef"):
        nid = entry.node.nid
        if nid in resolved or nid in refusals or nid in by_definition or nid in in_expressions:
            continue
        _resolve_tree(
            entry, entry.node, _scope_of(entry), universe, in_expressions, {}, by_definition
        )
    for entry in node_index.nodes_of_kind("TypeRef"):
        nid = entry.node.nid
        if (
            is_proven(resolved.get(nid))
            or is_proven(in_expressions.get(nid))
            or nid in by_definition
            or is_discard_slot_type(entry)
        ):
            vouch(program, entry.node, TYPE_RESOLVED, "resolve_names")
    for entry in node_index.nodes_of_kind("LayoutOfExpr"):
        subject = getattr(entry.node, "of_type", None)
        nid = getattr(subject, "nid", None)
        if is_proven(in_expressions.get(nid) or resolved.get(nid)) or nid in by_definition:
            vouch(program, entry.node, LAYOUT_SUBJECT_RESOLVED, "resolve_names")


def ensure_names_resolved(program: "Program", node_index) -> None:
    """Run the prepare for a caller that drives a check directly — a pass-unit test,
    or a check run outside the pipeline — when the program has not been resolved
    yet; the pipeline itself always runs it first. The same shape as `index_for`,
    which builds the node index for such a caller. Dependencies are read through
    the program's own symbol tables."""
    if getattr(program, "resolved_declared_types", None) is not None:
        return
    context = SimpleNamespace(dep_programs={}, node_index=node_index, type_universe=None)
    resolve_declared_types(program, context)


def ensure_expression_types_resolved(program: Any, node_index) -> dict:
    """The program's resolved expression types, running the two prepares first for
    a caller that drives a check directly (a pass-unit test) when the pipeline has
    not; the pipeline always has. Returns `program.expr_resolved_types`."""
    if getattr(program, "expr_resolved_types", None) is None:
        from compiler.analyze.control_flow_scope import index_for

        node_index = index_for(program, node_index, getattr(program, "source_file", "") or "")
        context = SimpleNamespace(
            dep_programs={},
            node_index=node_index,
            type_universe=getattr(program, "type_universe", None),
        )
        if getattr(program, "resolved_declared_types", None) is None:
            resolve_declared_types(program, context)
        resolve_expression_types(program, context)
    return program.expr_resolved_types or {}


def resolved_table(program: Any, node_index=None) -> "dict | None":
    """The program's resolved expression types for a check's entry point, or None
    when typing never ran (`program.expr_types` absent) — the guard every check
    kept on the TypeRef table, answered for the resolved one."""
    if getattr(program, "expr_types", None) is None:
        return None
    return ensure_expression_types_resolved(program, node_index)


class BetweenRunsTypes:
    """Run 1's expression types, resolved one node at a time on demand — for the
    rewrites between the two analyzer runs (`rewrite_format_calls`). Between runs
    the TypeRef table can still name nodes an earlier rewrite replaced, so the
    whole-table prepare (which refuses a node the tree does not hold) does not
    apply; run 2 types the rewritten tree afresh. Resolved leniently in run 1's
    universe: these rewrites ask for a receiver's or an argument's head."""

    def __init__(self, program: Any):
        self._written = getattr(program, "expr_types", None) or {}
        self._universe = run_universe(program)
        self._memo: dict = {}

    def get(self, node_id, default=None):
        if node_id in self._memo:
            return self._memo[node_id]
        type_ref = self._written.get(node_id)
        resolved = resolve_typeref(type_ref, self._universe) if type_ref is not None else default
        self._memo[node_id] = resolved
        return resolved

    def __bool__(self) -> bool:
        return bool(self._written)


def _scope_of(entry: "IndexedNode") -> tuple:
    """The type-parameter names bound where `entry` sits — its declaration chain's
    and its own, when it is a generic declaration (`type_params_in_scope`)."""
    return tuple(sorted(type_params_in_scope(entry)))


def _constant_owner(entry: "IndexedNode", universe: "TypeUniverse") -> "TypeId | None":
    """The class a type is written in — it declares any CONSTANT that names a
    fixed-array size there (`int32[CAP]`), so the size's `Dim` names it as its
    owner: the nearest enclosing CLASS (a NAMESPACE is one), none inside a
    CONVERSIONS host. The class build_ir names (`_const_owner`)."""
    from compiler.common.ast_nodes import ClassDecl

    for declaration in reversed(entry.declaration_chain):
        if isinstance(declaration, ClassDecl):
            return universe.type_id(declaration.name)
    return None


def _parameter_names(declaration) -> set:
    """The type-parameter names a CLASS / INTERFACE declares."""
    names = set()
    for parameter in getattr(declaration, "type_params", None) or ():
        names.add(parameter if isinstance(parameter, str) else getattr(parameter, "name", ""))
    names.discard("")
    return names


def _resolve_tree(
    entry,
    type_ref,
    scope: tuple,
    universe: "TypeUniverse",
    resolved: dict,
    refusals: dict,
    by_definition: set | None = None,
) -> None:
    """Resolve `type_ref` and every type argument inside it, innermost first.

    A node's own verdict comes from resolving its NAME alone (a copy without its
    arguments), so an unknown argument is charged to the argument and never to
    the type that carries it. When the name resolves, the whole node is resolved
    with its arguments and recorded; an argument already refused leaves the
    carrier unrecorded, since it has no complete type."""
    if type_ref is None or not isinstance(type_ref, TypeRef):
        return
    for argument in type_ref.params or ():
        _resolve_tree(entry, argument, scope, universe, resolved, refusals, by_definition)
    if not type_ref.name:
        return
    head = TypeRef(type_ref.name, namespace=type_ref.namespace)
    try:
        resolve_typeref(head, universe, type_params=scope, strict=True)
    except TypeResolutionRefused as refusal:
        # A language-level name needs no declaration (`primitives.is_builtin_type_name`:
        # the primitives, STATUS, LAMBDA, the baked GROUPs, the `_cxx*` and UNSAFE
        # handles): it is known by definition, even to a program built without the
        # kernel that declares the text types — never a refusal.
        if not type_ref.namespace and primitives.is_builtin_type_name(type_ref.name):
            if by_definition is not None:
                by_definition.add(type_ref.nid)
            return
        refusals[type_ref.nid] = refusal
        return
    try:
        resolved[type_ref.nid] = resolve_typeref(type_ref, universe, type_params=scope, strict=True)
    except TypeResolutionRefused:
        # An argument was refused above and is reported on its own node.
        pass


def resolve_expression_types(program: "Program", context) -> None:
    """Resolve every expression type the analyzer inferred (`program.expr_types`,
    node id -> TypeRef) into `program.expr_resolved_types` (node id ->
    ResolvedType), strictly, each in the type-parameter scope of the expression's
    own declaration chain.

    The placeholder `?` resolves to the UNKNOWN kind: recorded, never refused. A
    language-level name the universe does not declare (a program built without the
    kernel naming `String`) is left unrecorded, as `resolve_declared_types` leaves
    it unrefused. Any other refusal means the analyzer typed an expression with a
    name that resolves to nothing. In an ILLEGAL program that is expected — the
    expression names the very type its error is about (`CREATE Thread()`) — so the
    expression is recorded as UNKNOWN (never proof) and the refusal is listed in
    `program.expression_type_refusals`; `check_expression_type_refusals` raises at
    the end of the analysis when no error was reported, because on a LEGAL program
    it is a compiler defect (W4-3 measured none over the corpus). An expression
    type whose node the index does not hold is a defect at once."""
    universe = context.type_universe
    if universe is None:
        universe = _build_type_universe(program, context.dep_programs)
        context.type_universe = universe
    entries_by_node_id = {
        entry.node.nid: entry
        for entry in context.node_index.entries
        if getattr(entry.node, "nid", None) is not None
    }
    unknown = resolve_typeref(TypeRef("?"), universe, strict=True)
    resolved: dict = {}
    refusals: dict = {}
    for node_id, type_ref in (getattr(program, "expr_types", None) or {}).items():
        if type_ref is None:
            continue
        entry = entries_by_node_id.get(node_id)
        if entry is None:
            raise CompilerInvariantError(
                f"expression type `{getattr(type_ref, 'name', type_ref)}` is recorded for node "
                f"{node_id}, which the node index does not hold — a typed expression that "
                f"is not in the tree"
            )
        scope = _scope_of(entry)
        const_owner = _constant_owner(entry, universe)
        try:
            resolved[node_id] = resolve_typeref(
                type_ref, universe, type_params=scope, const_owner=const_owner, strict=True
            )
        except TypeResolutionRefused as refusal:
            if primitives.is_builtin_type_name(refusal.name):
                # Known by definition to a program built without the kernel that
                # declares it: resolved leniently, as `resolve_operand` does.
                resolved[node_id] = resolve_typeref(
                    type_ref, universe, type_params=scope, const_owner=const_owner
                )
                continue
            line = getattr(entry.node, "line", 0) or 0
            resolved[node_id] = unknown
            refusals[node_id] = (f"{entry.source_file}:{line}", refusal)
    program.expr_resolved_types = resolved
    program.expression_type_refusals = refusals


def check_expression_type_refusals(program: "Program", errors_reported: int) -> None:
    """At the end of the analysis: an expression typed with a name that resolves to
    nothing is a compiler defect unless the build reported an error — the illegal
    program it belongs to. Raises CompilerInvariantError naming the first one,
    located, so it fails rather than passing an unknown type downstream."""
    refusals = getattr(program, "expression_type_refusals", None) or {}
    if not refusals or errors_reported:
        return
    location, refusal = next(iter(refusals.values()))
    raise CompilerInvariantError(
        f"{location}: the analyzer typed an expression with `{refusal.name}`, which "
        f"resolves to nothing ({refusal.cause}), and no error was reported"
        + (f" — {len(refusals) - 1} more" if len(refusals) > 1 else "")
    )


def resolved_type_of(program: "Program", node) -> "ResolvedType | None":
    """The resolved type of an expression `node` (`resolve_expression_types`), or
    None when the analyzer did not type it. The one reader the family migrations of
    steps 9–16 use in place of the TypeRef in `program.expr_types`."""
    table = getattr(program, "expr_resolved_types", None) or {}
    return table.get(getattr(node, "nid", None))


def implements_by_name(
    resolved: "ResolvedType", interface_name: str, universe: "TypeUniverse"
) -> bool:
    """Does the type `resolved` names implement an interface called
    `interface_name` — directly, through its EXTENDS chain, or through an
    interface's own EXTENDS?

    WHY "by name" reads through the template head: after monomorphization an
    IMPLEMENTS edge names an INSTANCE declaration (`ENVZN:Equatable[ENVZN:int32]`),
    never the generic `Equatable`. A check that asks "does X implement Equatable"
    must therefore map each instance back to its template head
    (`templates/names.origin`), or it answers no for every monomorphized type and
    fires E2037 on correct code (experiment A, Phase 8 wave 4)."""
    seen: set = set()
    pending: list = []
    if resolved is not None and resolved.decl is not None:
        pending.append(resolved.decl)
    while pending:
        type_id = pending.pop()
        if type_id in seen:
            continue
        seen.add(type_id)
        if type_id in universe.interfaces and _answers_to(type_id, interface_name):
            return True
        class_info = universe.classes.get(type_id)
        if class_info is not None:
            pending.extend(class_info.implements)
            if class_info.extends is not None:
                pending.append(class_info.extends)
        interface_info = universe.interfaces.get(type_id)
        if interface_info is not None:
            pending.extend(interface_info.extends)
    return False


def _answers_to(type_id: "TypeId", interface_name: str) -> bool:
    """Is the interface `type_id` the one called `interface_name` — by its own name,
    or, for an instance, by its template head's?"""
    if type_id.name == interface_name:
        return True
    return (
        template_names.is_instance_name(type_id.name)
        and template_names.origin(type_id.name)[1] == interface_name
    )


# ── the reading vocabulary (Phase 8 of 11, steps 9–16) ─────────────────────────
# Moved to common/type_reading.py at steps 11–16 (the overload matcher in common/
# reads it too); re-exported here so a reader imports from either.
from compiler.common.type_reading import (  # noqa: E402,F401
    _ARRAY_KINDS,
    _CONTAINER_KINDS,
    _unreferenced,
    element_of,
    head_args,
    head_module,
    head_name,
    head_namespace,
    head_of,
    is_array_like,
    is_dynamic_array,
    is_mutable_reference,
    is_reference,
    array_dims,
    is_fixed_array,
    is_ndarray,
    is_primitive,
    is_sso_array,
)


def resolved_of(resolved_types: "dict | None", node) -> "ResolvedType | None":
    """The resolved type of expression `node` in a program's `expr_resolved_types`
    table, or None (no node, or not typed) — `type_by_nid`'s resolved twin."""
    if not resolved_types or node is None:
        return None
    return resolved_types.get(getattr(node, "nid", None))


def is_read_only_borrow(resolved_types: "dict | None", node) -> bool:
    """True when `node` is read through a read-only borrow: its own type is a
    `REFERENCE T` (never a `MUTABLE REFERENCE`), or it is an element of a native
    array — `frozen[0]`, `grid[i, j]`, at any depth — that is itself reached
    through a read-only `REFERENCE`. An element is a place inside its array, so
    it carries the array's borrow (I.I.ix (c)): the array's typing hands back the
    bare element type, and the borrow has to be read off the array."""
    t = resolved_of(resolved_types, node)
    if is_reference(t):
        return True
    if is_mutable_reference(t):
        return False
    while type(node).__name__ in ("IndexExpr", "MultiIndexExpr"):
        node = getattr(node, "obj", None)
        t = resolved_of(resolved_types, node)
        if is_reference(t) or is_mutable_reference(t):
            return is_reference(t) and is_array_like(t)
    return False


def shadowing_module(name: str, module: "str | None", tables) -> "str | None":
    """`module` when the bare `name` would reach a DIFFERENT declaration in the
    symbol tables — a same-named local one shadows it (Bug #301) — else None: the
    bare lookup is already right. Only a different RECORDED module shadows; a name
    the tables record no module for (a template instance), a primitive or a type
    parameter (modules `<language>` / `<template>`) reads bare."""
    declared_in = getattr(tables, "declared_in", None) or {}
    local_first = declared_in.get(name)
    if module is None or module.startswith("<") or local_first in (None, module):
        return None
    return module


def table_key(resolved: "ResolvedType | None", tables):
    """The symbol-table lookup for a resolved type's head: its `(name, module)` key
    when a shadowing local name would mislead a bare lookup, else the bare name
    (what `SymbolTables.lookup_class` / `lookup_interface` take). None without a
    head."""
    name = head_name(resolved)
    if not name:
        return None
    module = shadowing_module(name, head_module(resolved), tables)
    return (name, module) if module else name
