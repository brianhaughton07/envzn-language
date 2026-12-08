# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/resolve_names.py — names resolved first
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
#   The expression types are dual-written the same way: every TypeRef in
#   `program.expr_types` is resolved, in the scope of its expression's own
#   declaration chain, into `program.expr_resolved_types` (same node ids). Its
#   readers go through `resolved_type_of`.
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
    """Does:    builds the type universe this analyzer run resolves against and publishes it on
             the context, the program and its symbol tables.
    When:    the analyzer pipeline's type_universe pass (pipeline_definition), first thing in
             the run, both the resolution prefix and the full analysis: the conversion
             algebra reads resolved types, and its first caller is the typer.
    Expects: program: the Program. context: the pass context, carrying dep_programs.
    Returns: nothing.
    Mutates: context.type_universe, program.type_universe, program.symbols.type_universe.
    Fails:   never.
    Errors:  none of its own; an error from _build_type_universe propagates.
    """
    universe = _build_type_universe(program, context.dep_programs)
    context.type_universe = universe
    _publish_universe(program, universe)


def _publish_universe(program: Any, universe: "TypeUniverse") -> None:
    """Does:    hangs the run's universe on the program and its symbol tables, where the readers
             that hold only one of the two find it.
    When:    build_run_type_universe, run_universe and resolve_declared_types.
    Expects: program: the Program. universe: the TypeUniverse.
    Returns: nothing.
    Mutates: program.type_universe, and the tables' type_universe when there are tables.
    Fails:   leaves the tables alone when they refuse the attribute (a frozen stand-in table
             in a unit test).
    Errors:  never.
    """
    program.type_universe = universe
    tables = getattr(program, "symbols", None)
    if tables is not None:
        try:
            tables.type_universe = universe
        except AttributeError:
            pass  # a frozen stand-in table in a unit test


def run_universe(program: Any) -> "TypeUniverse":
    """Does:    gives the universe of `program`'s analyzer run, building it on first use for a
             caller that drives a check directly (a pass-unit test); the pipeline builds it
             first.
    When:    resolve_operand, BetweenRunsTypes, acceptance/proof, call_resolutions,
             operator_plans, concurrent_scope_diagnostics and other readers of resolved
             types.
    Expects: program: the Program.
    Returns: the TypeUniverse.
    Mutates: publishes a newly built universe on the program and its tables (with no
             dependencies).
    Fails:   never.
    Errors:  none of its own; an error from _build_type_universe propagates.
    """
    universe = getattr(program, "type_universe", None)
    if universe is None:
        universe = _build_type_universe(program, {})
        _publish_universe(program, universe)
    return universe


def resolve_operand(program: Any, type_ref, scope=()) -> "ResolvedType | None":
    """Does:    THE operand resolver of the conversion algebra:
             resolves a TypeRef one side of a conversion question names.
    When:    support's slot rules, array_allocation, conversion_proofs, access_proofs,
             pipe_caller_diagnostics, multi_return_diagnostics, immutable_class_diagnostics
             and other checks that judge a conversion.
    Expects: program: the Program. type_ref: a TypeRef, an already resolved type, or None.
             scope: the CALLER'S type-parameter names (the callee's `_tparams` at an
             argument, the declaring chain's elsewhere).
    Returns: the ResolvedType: the one resolve_names recorded for a declaration-position
             TypeRef of this program, else a strict resolution here; a value that is no
             TypeRef unchanged; None for None. A language-level name a program built
             without the kernel cannot declare (`String`) resolves leniently, as
             resolve_declared_types leaves it unrefused.
    Mutates: may build and publish the run's universe (run_universe).
    Fails:   never quietly: a refusal is never read as "cannot judge".
    Errors:  CompilerInvariantError for a name nothing declares: a refusal is a compiler
             defect at this point.

    Any TypeRef other than a declaration-position one of this program (a dependency's
    parameter, a substituted slot, a TypeRef the typer built) is resolved strictly here.
    """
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
    """Does:    resolves every declaration-position TypeRef and every supertype ref of
             `program` (a class's EXTENDS / IMPLEMENTS, an interface's EXTENDS, in the scope
             of the declaration that names them), strictly, and publishes the results.
    When:    the analyzer pipeline's resolve_names pass (pipeline_definition);
             ensure_names_resolved and ensure_expression_types_resolved for a direct caller;
             tests/test_resolve_names.py and others.
    Expects: program: the Program. context: the pass context, carrying node_index,
             dep_programs and type_universe (built here when None).
    Returns: nothing.
    Mutates: program.resolved_declared_types (TypeRef nid -> ResolvedType) and
             program.declared_type_refusals (nid -> TypeResolutionRefused), replaced
             wholesale; the universe on the context, program and tables; the verdict ledger
             through _prove_written_types.
    Fails:   records a refusal, never a guess, for a name that resolves to nothing.
    Errors:  none of its own; E2103 decides from the refusals elsewhere.

    Each TypeRef node is judged on its own, innermost first: a type argument is resolved
    before the type that carries it, and a node's verdict is about its OWN name: `Map[Foo,
    Bar]` with both arguments unknown records two refusals, one per argument, and `Map`
    itself resolves. That is the granularity E2103 reports at. A node whose whole type
    resolves also gets its full ResolvedType (arguments included) in
    `program.resolved_declared_types`.
    """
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
    """Does:    the positive branch: vouches TYPE_RESOLVED for every
             written type that resolved whole, is known by definition or is a discard slot,
             and LAYOUT_SUBJECT_RESOLVED for every layout query whose subject did.
    When:    resolve_declared_types, last.
    Expects: program: the Program. node_index: the node index. universe: the TypeUniverse.
             resolved, refusals: the tables just filled. by_definition: the nids known by
             definition.
    Returns: nothing.
    Mutates: the verdict ledger, through vouch; `by_definition` gains the expression-position
             names known by definition.
    Fails:   leaves a TypeRef owed when it was refused; that refusal reports nothing.
    Errors:  never.

    A TypeRef written inside an expression (`SIZE OF T`, a CREATE's or a call's type
    arguments) has no resolution step of its own, so it is resolved here the same strict
    way, in its own scope, for the proof alone; the results are kept apart from
    `resolved_declared_types`, which build_ir reads.
    """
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
    """Does:    runs the resolve-names prepare for a caller that drives a check directly (a
             pass-unit test, or a check run outside the pipeline) when the program has not
             been resolved yet; the same shape as `index_for`, which builds the node index for
             such a caller.
    When:    undefined_type_diagnostics, and checks run outside the pipeline.
    Expects: program: the Program. node_index: the node index.
    Returns: nothing.
    Mutates: what resolve_declared_types mutates, when it runs.
    Fails:   does nothing when resolved_declared_types is already set.
    Errors:  none of its own; an error from resolve_declared_types propagates.

    Dependencies are read through the program's own symbol tables.
    """
    if getattr(program, "resolved_declared_types", None) is not None:
        return
    context = SimpleNamespace(dep_programs={}, node_index=node_index, type_universe=None)
    resolve_declared_types(program, context)


def ensure_expression_types_resolved(program: Any, node_index) -> dict:
    """Does:    gives the program's resolved expression types, running the two prepares first
             for a caller that drives a check directly (a pass-unit test) when the pipeline
             has not; the pipeline always has.
    When:    resolved_table; expr_diagnostics, fixed_array_diagnostics, ndarray_diagnostics,
             octet_diagnostics and other checks.
    Expects: program: the Program. node_index: the node index, or None (built then).
    Returns: program.expr_resolved_types, or an empty dict when it is falsy.
    Mutates: what resolve_declared_types and resolve_expression_types mutate, when they run.
    Fails:   never.
    Errors:  none of its own; CompilerInvariantError from resolve_expression_types propagates.
    """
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
    """Does:    gives the program's resolved expression types for a check's entry point: the
             guard every check kept on the TypeRef table, answered for the resolved one.
    When:    the entry points of most checks (call_resolutions, move_rhs_diagnostics,
             arg_ownership_diagnostics, serde_diagnostics, format_calls, ...).
    Expects: program: the Program. node_index: the node index, or None.
    Returns: the table; None when typing never ran (`program.expr_types` absent).
    Mutates: what ensure_expression_types_resolved mutates.
    Fails:   returns None when there are no expression types.
    Errors:  none of its own; an error from ensure_expression_types_resolved propagates.
    """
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
        """Does:    sets up run 1's expression types for resolution one node at a time.
        When:    format_calls.rewrite_format_calls, between the two analyzer runs.
        Expects: program: the Program after run 1.
        Returns: nothing.
        Mutates: self's table of written types, universe and memo; may build and publish the
                 run's universe (run_universe).
        Fails:   never.
        Errors:  none of its own; an error from run_universe propagates.
        """
        self._written = getattr(program, "expr_types", None) or {}
        self._universe = run_universe(program)
        self._memo: dict = {}

    def get(self, node_id, default=None):
        """Does:    resolves one node's run-1 type on demand, leniently, memoized: the dict `get`
                 a resolved-types reader such as resolved_of calls.
        When:    resolved_of, inside the format-call rewrite.
        Expects: node_id: an expression's nid. default: the answer for an untyped node.
        Returns: the ResolvedType; `default` when run 1 typed nothing for the node.
        Mutates: self's memo.
        Fails:   returns `default` for an untyped node.
        Errors:  none of its own; an error from resolve_typeref propagates.
        """
        if node_id in self._memo:
            return self._memo[node_id]
        type_ref = self._written.get(node_id)
        resolved = resolve_typeref(type_ref, self._universe) if type_ref is not None else default
        self._memo[node_id] = resolved
        return resolved

    def __bool__(self) -> bool:
        """Does:    tells whether run 1 typed anything, so `not table` guards act as on a dict.
        When:    resolved_of's emptiness test.
        Expects: nothing.
        Returns: True when the written table has an entry.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return bool(self._written)


def _scope_of(entry: "IndexedNode") -> tuple:
    """Does:    lists the type-parameter names bound where `entry` sits: its declaration chain's
             and its own, when it is a generic declaration (`type_params_in_scope`).
    When:    the resolve passes here; the proof rules (acceptance/proof, conversion_proofs,
             return_proofs, qualifier_licence, access_proofs, ...).
    Expects: entry: an IndexedNode.
    Returns: the names as a sorted tuple.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tuple(sorted(type_params_in_scope(entry)))


def _constant_owner(entry: "IndexedNode", universe: "TypeUniverse") -> "TypeId | None":
    """Does:    finds the class a type is written in: it declares any CONSTANT that names a
             fixed-array size there (`int32[CAP]`), so the size's `Dim` names it as its owner.
    When:    resolve_expression_types, per typed expression.
    Expects: entry: the expression's index entry. universe: the TypeUniverse.
    Returns: the nearest enclosing CLASS's TypeId (a NAMESPACE is one), the class build_ir
             names (`_const_owner`); None inside a CONVERSIONS host or outside any class.
    Mutates: nothing.
    Fails:   returns None when no class encloses the entry.
    Errors:  none of its own; an error from universe.type_id propagates.
    """
    from compiler.common.ast_nodes import ClassDecl

    for declaration in reversed(entry.declaration_chain):
        if isinstance(declaration, ClassDecl):
            return universe.type_id(declaration.name)
    return None


def _parameter_names(declaration) -> set:
    """Does:    collects the type-parameter names a CLASS / INTERFACE declares.
    When:    resolve_declared_types, for a supertype ref's scope.
    Expects: declaration: a ClassDecl or InterfaceDecl.
    Returns: the names as a set, whether written as strings or nodes with a name; "" dropped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    resolves `type_ref` and every type argument inside it, innermost first.
    When:    resolve_declared_types and _prove_written_types.
    Expects: entry: the owning index entry. type_ref: a TypeRef, or anything else (ignored).
             scope: the type-parameter names in scope. universe: the TypeUniverse. resolved,
             refusals: the tables to fill. by_definition: the set of nids known by
             definition, or None.
    Returns: nothing.
    Mutates: `resolved`, `refusals` and `by_definition`.
    Fails:   leaves a carrier unrecorded when an argument was refused, since it has no
             complete type; ignores None, a non-TypeRef and a TypeRef with no name.
    Errors:  never; a refusal is recorded, not raised.

    A node's own verdict comes from resolving its NAME alone (a copy without its arguments),
    so an unknown argument is charged to the argument and never to the type that carries it.
    A language-level name needs no declaration (`primitives.is_builtin_type_name`: the
    primitives, STATUS, LAMBDA, the baked GROUPs, the `_cxx*` and UNSAFE handles): it is
    known by definition, even to a program built without the kernel that declares the text
    types, never a refusal.
    """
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
    """Does:    resolves every expression type the analyzer inferred (`program.expr_types`, node
             id -> TypeRef) into `program.expr_resolved_types` (node id -> ResolvedType),
             strictly, each in the type-parameter scope of the expression's own declaration
             chain.
    When:    the analyzer pipeline's resolve_expression_types pass (pipeline_definition);
             ensure_expression_types_resolved for a direct caller;
             tests/test_resolved_expression_types.py.
    Expects: program: the Program, carrying expr_types. context: the pass context, carrying
             node_index, dep_programs and type_universe (built here when None).
    Returns: nothing.
    Mutates: program.expr_resolved_types and program.expression_type_refusals, replaced
             wholesale; context.type_universe when it was None.
    Fails:   records an expression whose name resolves to nothing as UNKNOWN (never proof)
             and lists the refusal; the placeholder `?` resolves to UNKNOWN, recorded, never
             refused; a language-level name the universe does not declare resolves leniently.
    Errors:  CompilerInvariantError for an expression type whose node the index does not
             hold: a typed expression that is not in the tree.

    In an ILLEGAL program a refusal is expected: the expression names the very type its error
    is about (`CREATE Thread()`). On a LEGAL program it is a compiler defect (W4-3 measured
    none over the corpus), which check_expression_type_refusals raises at the end of the
    analysis.
    """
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
    """Does:    fails the analysis when an expression was typed with a name that resolves to
             nothing and the build reported no error: a compiler defect, unless the illegal
             program it belongs to was refused.
    When:    the analyzer pipeline's expression_type_refusals pass (pipeline_definition),
             once every check has had its chance to report; tests.
    Expects: program: the Program, carrying expression_type_refusals. errors_reported: the
             error count so far.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no refusals or any error reported.
    Errors:  CompilerInvariantError naming the first refusal, located, and how many more, so
             it fails rather than passing an unknown type downstream.
    """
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
    """Does:    reads the resolved type of an expression `node` (resolve_expression_types): the
             one reader the family migrations of steps 9-16 use in place of the TypeRef in
             `program.expr_types`.
    When:    build_ir (lower_expr, lower_stmt, builder) and analyzer checks.
    Expects: program: the Program. node: an expression node.
    Returns: the ResolvedType; None when the analyzer did not type it.
    Mutates: nothing.
    Fails:   returns None for an untyped node or no table.
    Errors:  never.
    """
    table = getattr(program, "expr_resolved_types", None) or {}
    return table.get(getattr(node, "nid", None))


def implements_by_name(
    resolved: "ResolvedType", interface_name: str, universe: "TypeUniverse"
) -> bool:
    """Does:    tests whether the type `resolved` names implements an interface called
             `interface_name`: directly, through its EXTENDS chain, or through an interface's
             own EXTENDS.
    When:    tests (test_resolved_expression_types.py, test_no_fused_supertype_readers.py);
             no caller in the compiler.
    Expects: resolved: a ResolvedType, or None. interface_name: the interface's bare name.
             universe: the TypeUniverse.
    Returns: True when some interface reached answers to the name; False otherwise, None
             included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    WHY "by name" reads through the template head: after monomorphization an IMPLEMENTS edge
    names an INSTANCE declaration (`ENVZN:Equatable[ENVZN:int32]`), never the generic
    `Equatable`. A check that asks "does X implement Equatable" must therefore map each
    instance back to its template head (`common/template_names.origin`), or it answers no for
    every monomorphized type and fires E2037 on correct code.
    """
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
    """Does:    tests whether the interface `type_id` is the one called `interface_name`, by its
             own name or, for an instance, by its template head's.
    When:    implements_by_name.
    Expects: type_id: an interface's TypeId. interface_name: the bare name asked for.
    Returns: True on a match; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if type_id.name == interface_name:
        return True
    return (
        template_names.is_instance_name(type_id.name)
        and template_names.origin(type_id.name)[1] == interface_name
    )


# ── the reading vocabulary ─────────────────────────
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
    """Does:    reads the resolved type of expression `node` in a program's
             `expr_resolved_types` table: `type_by_nid`'s resolved twin.
    When:    most checks that read a resolved table (arg_ownership_diagnostics,
             move_rhs_diagnostics, serde_diagnostics, format_calls, int_range, ...).
    Expects: resolved_types: the table (or a BetweenRunsTypes), or None. node: an expression
             node, or None.
    Returns: the ResolvedType; None for no table, no node, or an untyped node.
    Mutates: nothing here; a BetweenRunsTypes table memoizes.
    Fails:   returns None in those cases.
    Errors:  never.
    """
    if not resolved_types or node is None:
        return None
    return resolved_types.get(getattr(node, "nid", None))


def is_read_only_borrow(resolved_types: "dict | None", node) -> bool:
    """Does:    tests whether `node` is read through a read-only borrow: its own type is a
             `REFERENCE T` (never a `MUTABLE REFERENCE`), or it is an element of a native
             array (`frozen[0]`, `grid[i, j]`, at any depth) that is itself reached through a
             read-only `REFERENCE`.
    When:    arg_ownership_diagnostics and reference_field_diagnostics.
    Expects: resolved_types: the resolved expression table, or None. node: an expression.
    Returns: True in those cases; False otherwise.
    Mutates: nothing.
    Fails:   returns False for an untyped node.
    Errors:  never.

    An element is a place inside its array, so it carries the array's borrow (I.I.ix (c)):
    the array's typing hands back the bare element type, and the borrow has to be read off the
    array.
    """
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
    """Does:    gives `module` when the bare `name` would reach a DIFFERENT declaration in the
             symbol tables, a same-named local one shadowing it.
    When:    table_key; receiver_diagnostics; common/type_reading.
    Expects: name: a bare type name. module: its recorded module, or None. tables: the
             SymbolTables.
    Returns: `module`, or None when the bare lookup is already right.
    Mutates: nothing.
    Fails:   returns None when there is no module, a `<language>` / `<template>` module (a
             primitive or a type parameter), or a name the tables record no module for (a
             template instance) or record under the same one.
    Errors:  never.
    """
    declared_in = getattr(tables, "declared_in", None) or {}
    local_first = declared_in.get(name)
    if module is None or module.startswith("<") or local_first in (None, module):
        return None
    return module


def table_key(resolved: "ResolvedType | None", tables):
    """Does:    builds the symbol-table lookup key for a resolved type's head: its `(name,
             module)` key when a shadowing local name would mislead a bare lookup, else the
             bare name (what `SymbolTables.lookup_class` / `lookup_interface` take).
    When:    receiver_diagnostics, value_class_diagnostics, ndarray_call_arg_diagnostics.
    Expects: resolved: a ResolvedType, or None. tables: the SymbolTables.
    Returns: the key; None without a head.
    Mutates: nothing.
    Fails:   returns None for a type with no head name.
    Errors:  never.
    """
    name = head_name(resolved)
    if not name:
        return None
    module = shadowing_module(name, head_module(resolved), tables)
    return (name, module) if module else name
