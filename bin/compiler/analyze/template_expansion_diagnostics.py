# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/template_expansion_diagnostics.py — E2155, the expansive template.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.template_expansion_diagnostics
#
# Constitution I.K.ix (h): a template may name itself, directly or through other
# templates, only with arguments that are a bare type parameter or a ground type.
# The rule is structural and declaration-time, so it runs in every build, on the
# templates the module declares; the check itself is the monomorphizer's
# (`templates/diagnostics.check_expansive`), which the shadow record has carried
# as a finding since Phase 2.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.templates.diagnostics import build_reference_graph, check_expansive
from compiler.analyze.templates.substitute import templates_of

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_expansive_templates(program: "Program", index=None) -> None:
    """Does:    reports E2155 at each self-instantiating reference whose argument is
             constructed from a type parameter (I.K.ix (h)).
    When:    the analyzer pipeline's `template_expansion` pass (pipeline_definition);
             tests/test_expansive_template.py.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_not_expansive.
    Fails:   does nothing when the module declares no template.
    Errors:  E2155 per offending reference; each continues, and the errors fail the build
             when analysis ends. With no CES engine, a ValueError carrying the first finding.
    """
    templates = templates_of(program)
    if not templates:
        return
    decls = list(templates.values())
    graph = build_reference_graph(decls, set(templates))
    first = None
    from compiler.common.ast_node_index import NodeSet

    flagged = NodeSet()
    for decl in decls:
        tparams = {
            p if isinstance(p, str) else getattr(p, "name", str(p))
            for p in (decl.type_params or ())
        }
        for finding in check_expansive(decl, set(templates), tparams, graph):
            node = finding.node
            flagged.add(node)
            if ces._ces:
                # Every offending reference is reported; the errors fail the build
                # when analysis ends, as any other non-stopping error does.
                ces._ces.report_error(
                    2155,
                    getattr(node, "source_file", "") or decl.source_file or "",
                    getattr(node, "line", 0) or decl.line,
                    0,
                    at=node,
                    detail=finding.message,
                    stop_compilation=False,
                )
            first = first or finding.message
    if first and not ces._ces:
        raise ValueError(f"[E2155] {first}")
    _vouch_not_expansive(program, index, decls, flagged)


def _vouch_not_expansive(program, index, decls, flagged) -> None:
    """Does:    vouches TEMPLATE_NOT_EXPANSIVE for every type the rule examined and did not flag.
    When:    diagnose_expansive_templates, after its findings are reported (Phase 9 of 11,
             step 4: the positive branch).
    Expects: program: the analyzed Program. index: the node index, or None. decls: the
             template declarations judged. flagged: a NodeSet of the references reported.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing when no ledger is open or index is None; skips a TypeRef outside a
             judged template, a flagged one, and one that does not owe the obligation.
    Errors:  never.

    Each vouched type names its template, if at all, with a bare type parameter or a ground
    type.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or index is None:
        return
    from compiler.analyze.acceptance.obligations import TEMPLATE_NOT_EXPANSIVE
    from compiler.analyze.acceptance.proof import vouch
    from compiler.common.ast_node_index import NodeSet

    judged = NodeSet(decls)
    for entry in index.nodes_of_kind("TypeRef"):
        if entry.node in flagged or not any(d in judged for d in entry.declaration_chain):
            continue
        if ledger.has_entry(entry.node) and ledger.entry_of(entry.node).owes(
            TEMPLATE_NOT_EXPANSIVE.name
        ):
            vouch(program, entry.node, TEMPLATE_NOT_EXPANSIVE, "expansive_templates")
