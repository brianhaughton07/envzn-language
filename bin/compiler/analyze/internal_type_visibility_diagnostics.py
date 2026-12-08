# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/internal_type_visibility_diagnostics.py — E2157.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.internal_type_visibility_diagnostics
#
# Constitution I.N (f): naming another module's INTERNAL type is a compile error,
# wherever the name appears. Code instantiated from a template is judged as
# belonging to the TEMPLATE's home module: a kernel template's
# body may use the kernel's INTERNAL types even when its instance is analyzed in
# a consumer.
#
# Unreachable while `.headers` omits an INTERNAL class: a consumer's name then
# resolves to nothing, and E2103 answers first. The rule is in
# place so that publishing INTERNAL classes with their marker never widens what
# a consumer may name.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ast_nodes import ClassDecl, InterfaceDecl
from compiler.common import template_names
from compiler.analyze.control_flow_scope import declared_type_slots, index_for
from compiler.analyze.templates import uses as template_uses

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _home(entry, current: str) -> str:
    """Does:    names the module a node's code belongs to (D-a): an instance's code is its
             template's home module's.
    When:    diagnose_internal_type_visibility, before judging a use of an INTERNAL class.
    Expects: entry: a node-index entry. current: the module being compiled.
    Returns: the home module from the first enclosing ClassDecl or InterfaceDecl that carries a
             `template_id` (`home:Name`); `current` when none does.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for decl in entry.declaration_chain:
        if isinstance(decl, (ClassDecl, InterfaceDecl)) and decl.template_id:
            return decl.template_id.split(":", 1)[0]
    return current


def _arguments(entry) -> set:
    """Does:    collects every type name the enclosing instance was given as a template argument,
             nested arguments included.
    When:    diagnose_internal_type_visibility, so a name the consumer supplied (`Array[JsonFrame]`
             in Json) is judged at the consumer's own use, not inside the instance body.
    Expects: entry: a node-index entry.
    Returns: the set of argument names of the first enclosing ClassDecl or InterfaceDecl that
             carries a `template_id`; empty when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for decl in entry.declaration_chain:
        if isinstance(decl, (ClassDecl, InterfaceDecl)) and decl.template_id:
            out: set = set()
            stack = list(getattr(decl, "template_args", None) or ())
            while stack:
                t = stack.pop()
                name = getattr(t, "name", None)
                if name:
                    out.add(name)
                stack.extend(getattr(t, "params", None) or ())
            return out
    return set()


def diagnose_internal_type_visibility(program: "Program", index=None) -> None:
    """Does:    rejects each declaration-position type and each CREATE that names another module's
             INTERNAL class (I.N (f)).
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index; tests/test_internal_type_visibility.py.
    Expects: program: the analyzed Program; its `symbols` must be a SymbolTables. index: the node
             index, or None to build one through index_for.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when `program.symbols` is not a SymbolTables. A name is let through when
             its class is unknown or not INTERNAL, when it belongs to the code's own home module, or
             when the enclosing instance was given it as a template argument.
    Errors:  E2157 for each such name; it reports and continues (stop_compilation=False). With no
             CES engine, one ValueError naming the first.

    Unreachable until D-b (Phase 5): today `.headers` omits an INTERNAL class, so E2103 answers
    first (see the file header).
    """
    from compiler.analyze.symbols import SymbolTables

    symbols = program.symbols
    if not isinstance(symbols, SymbolTables):
        return
    src = getattr(program, "source_file", "") or ""
    current = symbols.current_module or program.module_name or ""
    index = index_for(program, index, src)
    uses = [(entry, t, line) for entry, t, line in declared_type_slots(index)]
    uses += [
        (entry, entry.node, getattr(entry.node, "line", 0) or 0)
        for entry in index.nodes_of_kind("CreateExpr", not_within=("ForeignDecl",))
    ]
    first = None
    for entry, node, line in uses:
        for name, namespace, at in _names(node):
            # The class in the module its qualifier names, or the local-first one
            # (Phase 8 of 11, step 6b) — a qualified CREATE target used to look up
            # a joined key whose `declared_in` entry did not exist, so it was never
            # checked.
            cls = symbols.declaration("classes", name, namespace)
            # An instance is recorded as declared in the module that instantiated it;
            # its code and its visibility are its TEMPLATE's home module's (D-a).
            owner = template_uses.home_module(cls, namespace or symbols.declared_in.get(name) or "")
            if cls is None or not cls.is_internal or not owner:
                continue
            if owner == _home(entry, current) or name in _arguments(entry):
                continue
            detail = f"`{template_names.shown(name)}` is INTERNAL to module `{owner}`"
            if ces._ces:
                ces._ces.report_error(
                    2157,
                    entry.source_file or src,
                    line,
                    0,
                    at=at,
                    detail=detail,
                    stop_compilation=False,
                )
            first = first or detail
    if first and not ces._ces:
        raise ValueError(f"[E2157] {first}")


def _names(node):
    """Does:    yields each type name a TypeRef or a CREATE names, with its module qualifier.
    When:    diagnose_internal_type_visibility, for every declared-type slot and CREATE.
    Expects: node: a TypeRef, a CreateExpr, or None.
    Returns: a generator of (name, namespace, node) triples: the CREATE's class or the TypeRef's own
             name first, then every type argument's, recursively. The namespace is the module
             qualifier, stored apart (None when unqualified).
    Mutates: nothing.
    Fails:   yields nothing for None or a node with no `name`.
    Errors:  never.
    """
    from compiler.common.ast_nodes import CreateExpr

    if isinstance(node, CreateExpr):
        yield node.class_name, node.class_namespace, node
        for a in node.type_args or ():
            yield from _names(a)
        return
    if node is None or not hasattr(node, "name"):
        return
    yield node.name, getattr(node, "namespace", None), node
    for p in getattr(node, "params", None) or ():
        yield from _names(p)
