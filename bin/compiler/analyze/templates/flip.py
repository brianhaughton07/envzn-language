# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/flip.py — monomorphization for real, the only path.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.flip
#
# Shadow (shadow.py) builds the instances on a copy, analyzes them and drops
# them. This file keeps them: run 1 is the RESOLUTION PREFIX only (the
# passes COLLECT needs, `pass_registry.resolution_prefix`; prefix parity proved it
# finds the same instances), then COLLECT → SUBSTITUTE → AUGMENT → RETARGET build
# the program the rest of the build sees, and run 2 — the full pipeline, reporting
# through the build's own engine — is THE analysis. The augmented program
# replaces the original for lowering and emit.
#
# On for every build: there is no switch to turn it off.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

from typing import TYPE_CHECKING

from compiler.common.ast_nodes import ClassKind

from . import crossmodule
from .methods import instantiate_methods
from .retarget import retarget
from .shadow import augment_program_copy, collect_template_uses, substitute_templates

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


@dataclasses.dataclass
class FlipOutcome:
    """What `instantiate` hands the build: the program to analyze (run 2) and
    lower, and the instances and templates run 2 retargets against."""

    program: "Program"
    items: tuple = ()
    templates: dict = dataclasses.field(default_factory=dict)
    # For the stand-in check: the run-1 program, this module's own
    # templates, and the substitution result the real instances came from.
    source: "Program | None" = None
    own_templates: dict = dataclasses.field(default_factory=dict)
    result: object = None


def instantiate(program, analysis_context, *, module_name: str) -> FlipOutcome:
    """Does:    builds the program the rest of the build sees: the module's declarations plus every
             instance its closure needs, every ground use retargeted to its instance, with tables of
             its own.
    When:    analyze/driver.analyze_program and analyze_single_file, after run 1 (the resolution
             prefix) and before run 2.
    Expects: program: the Program run 1 analyzed. analysis_context: the build's context, carrying
             `dep_programs` and `foreign_resolver`, or None. module_name: the module being built.
    Returns: a FlipOutcome. When there is no class instance and no generic-method instance hosted
             outside this module, its program is `program` itself and its items are empty; otherwise
             it carries the augmented copy, the instances and the templates.
    Mutates: program: its generic-method instances are placed in their owners and every call
             retargeted to them (instantiate_methods); the augmented copy is retargeted in place.
    Fails:   never.
    Errors:  E9062 (a dependency template that was not published) and E9063 (two instances whose
             file names clash), through the build's engine; collection and substitution may report
             their own.

    Generic METHODS are instantiated first: an instance's body may use a class instance
    (`row[int64]` returns `Column[int64]`) that the class path must then collect. A dependency's
    generic methods are instantiated here when their owner is a NAMESPACE or a PRIMITIVE,
    and a dependency TEMPLATE class's generic method is placed in the class instance
    this module makes (`NativeArray[int64].convertFrom[int32]`). A build whose only instances are
    hosted methods still augments: skipping it made the call into the host E2051.
    """
    record: dict = {"module": module_name}
    # Generic METHODS first: an instance's body may use a class instance
    # (`row[int64]` returns `Column[int64]`) that the class path must then collect.
    dep_programs = analysis_context.dep_programs if analysis_context is not None else None
    # A dependency's generic METHODS are instantiated here when their owner is a
    # NAMESPACE or a PRIMITIVE: `opaque[T]->wrap` is
    # `Opaque.wrap[T]`, the kernel PRIMITIVE's generic, used in every module.
    dep_owners = {
        name: d
        for name, d in crossmodule.dependency_templates(dep_programs).items()
        if (
            getattr(d, "class_kind", None) is ClassKind.NAMESPACE
            or getattr(d, "is_primitive", False)
        )
        and any(getattr(m, "type_params", None) for m in (d.methods or ()))
    }
    # A dependency's TEMPLATE classes too: a generic method of one is placed in the
    # class instance this module makes (`NativeArray[int64].convertFrom[int32]`).
    class_templates = {
        name: d
        for name, d in crossmodule.dependency_templates(dep_programs).items()
        if getattr(d, "type_params", None)
    }
    method_instances = instantiate_methods(
        program, dep_owners=dep_owners, class_templates=class_templates
    )
    announce_methods(method_instances)
    collected_uses, own_templates = collect_template_uses(program, record)
    templates = {**crossmodule.dependency_templates(dep_programs), **own_templates}
    crossmodule.report_unavailable(
        crossmodule.unavailable(collected_uses, templates, getattr(program, "symbols", None))
    )
    result = substitute_templates(
        program, collected_uses, templates, record, module_name=module_name, own=own_templates
    )
    crossmodule.report_file_name_clashes(result.items)
    announce(result.items)
    # A dependency NAMESPACE's generic-method instance lives in a host this module
    # declares (methods.host), and run 2 needs tables that know the host. A build
    # whose only instances are such methods has no class item, and skipping the
    # augment for it would leave the call into the host an E2051.
    hosted = any(
        mi.home != getattr(getattr(program, "symbols", None), "current_module", None)
        for mi in method_instances
    )
    if not result.items and not hosted:
        return FlipOutcome(program, source=program, own_templates=own_templates, result=result)
    foreigns, _missing = crossmodule.dependency_foreigns(
        program,
        result.items,
        analysis_context.foreign_resolver if analysis_context is not None else None,
    )
    augmented = augment_program_copy(
        program,
        result,
        analysis_context=analysis_context,
        module_name=module_name,
        extra_foreigns=foreigns,
    )
    retarget(augmented, result.items, templates)
    return FlipOutcome(
        augmented,
        tuple(result.items),
        templates,
        source=program,
        own_templates=own_templates,
        result=result,
    )


def check_with_stand_ins(
    outcome: FlipOutcome, analysis_context, *, module_name: str, build_pipeline, run_pipeline
) -> None:
    """Does:    instantiates every template this module declares over STAND-IN types (archetypes: a
             minimal class satisfying each qualifier, and a primitive where one is admitted),
             analyzes them in full, and reports what that finds (the early warning).
    When:    analyze/driver.analyze_program and analyze_single_file, after run 2.
    Expects: outcome: instantiate's FlipOutcome. analysis_context: the build's context. module_name:
             the module being built. build_pipeline, run_pipeline: the pipeline builder and runner,
             passed in so this module imports neither.
    Returns: nothing.
    Mutates: nothing in the build's program: the stand-in instances live in a scratch copy that is
             never lowered, emitted or published.
    Fails:   does nothing when the module declares no template, instantiate kept no source or
             result, no CES engine is active, `evc --strict-templates` is off, or the build already
             has errors.
    Errors:  each finding's own E#### or W####, re-reported through the build's engine at the
             template's line, once per place, saying it was found with a stand-in; an error is
             reported with stop_compilation=False, so the build continues and fails at its end.

    Opt-in because it re-analyzes the module. The scratch run reports into a sink of its own.
    """
    from compiler.common import ces

    if not outcome.own_templates or outcome.source is None or outcome.result is None:
        return
    engine = ces._ces
    if engine is None or not getattr(engine, "strict_templates", False):
        return  # opt-in: `evc --strict-templates`
    if getattr(engine, "error_count", 0):
        return
    from .shadow import _archetype_run

    _plan, _items, found, _scratch, _skipped = _archetype_run(
        outcome.source,
        outcome.own_templates,
        outcome.result,
        analysis_context=analysis_context,
        build_pipeline=build_pipeline,
        run_pipeline=run_pipeline,
        module_name=module_name,
    )
    for finding, why in found:
        code_text, _, place = finding.partition(" ")
        file, line, col = _place(place)
        at = _Point(file, line, col)
        detail = f"found by a stand-in type for this template's parameter — {why}".rstrip(" —")
        code = int(code_text[1:])
        if code_text.startswith("W"):
            engine.report_warning(code, file, line, col, detail=detail, at=at)
        else:
            engine.report_error(code, file, line, col, stop_compilation=False, detail=detail, at=at)


@dataclasses.dataclass(frozen=True)
class _Point:
    """Where a stand-in finding is, as `ces.span_of` / `ces.file_of` read a node.
    The finding arrives as text (`Bag.ev:12:5`) from the scratch run's own sink, so
    its node is gone; this is the one point it names — the template's line, where
    the defect is — carried to the build's report like any other node's span."""

    source_file: str
    line: int
    col: int

    @property
    def end_line(self) -> int:
        """Does:    gives the point's end line, the same as its line.
        When:    ces.span_of, reading the point as a node.
        Expects: nothing.
        Returns: self.line.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.line

    @property
    def end_col(self) -> int:
        """Does:    gives the point's end column, the same as its column.
        When:    ces.span_of, reading the point as a node.
        Expects: nothing.
        Returns: self.col.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.col


def _place(text: str) -> tuple:
    """Does:    splits a finding's place, `Bag.ev:12:5`, into file, line and column; the file may
             itself hold a colon.
    When:    check_with_stand_ins, for each finding.
    Expects: text: a `file:line:col` string.
    Returns: ("Bag.ev", 12, 5); (text, 0, 0) when the line or column is missing or not a number.
    Mutates: nothing.
    Fails:   returns (text, 0, 0) on a malformed place.
    Errors:  never.
    """
    parts = text.rsplit(":", 2)
    try:
        return parts[0], int(parts[1]), int(parts[2])
    except (IndexError, ValueError):
        return text, 0, 0


# The announcement is held for `evc --explain`, which is not built yet.
# Until that flag exists nothing prints: a developer's build stays quiet. The
# call sites and `shown` naming stay live, so --explain only has to turn the
# print back on behind its flag.
def announce(items) -> None:
    """Does:    nothing yet: it will print `template: Array[String]`, one line per instance that
             completed substitution, as the developer spelled it.
    When:    instantiate, after substitution.
    Expects: items: the substituted instances.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Silent until `evc --explain` (coming soon); the print is kept commented in the body.
    """
    # from compiler.common.template_names import shown
    # for item in items:
    #     print(f"template: {shown(item.name)}", flush=True)   # evc --explain — coming soon


def announce_methods(instances) -> None:
    """Does:    nothing yet: it will print `template: Picker.echo[int32]`, one line per
             generic-method instance.
    When:    instantiate, after the method round.
    Expects: instances: the generic-method instances.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Silent until `evc --explain` (coming soon); the print is kept commented in the body.
    """
    # from compiler.common.template_names import shown
    # for i in instances:
    #     print(f"template: {i.owner}.{shown(i.name)}", flush=True)   # evc --explain — coming soon


def lowering_dependencies(outcome: FlipOutcome, analysis_context) -> dict | None:
    """Does:    builds the dependency programs lowering reads, their signatures re-pointed at this
             module's instances (`retarget.retarget_dependency`).
    When:    analyze/driver.analyze_program and analyze_single_file, AFTER run 2.
    Expects: outcome: instantiate's FlipOutcome. analysis_context: the build's context, carrying
             `dep_programs`, or None.
    Returns: dependency name -> its retargeted program; None when there are no dependencies or no
             instances.
    Mutates: nothing here; retarget_dependency builds the re-pointed programs.
    Fails:   returns None when there is nothing to retarget.
    Errors:  never.

    Taken after run 2 because run 2 is where `param_modes` stamps the dependencies' parameters
    (`owns`), on the shared declarations — a copy taken earlier lowered `Logger.info`'s owning
    parameters as borrows (fileSinkSmoke, flag-on).
    """
    dep_programs = analysis_context.dep_programs if analysis_context is not None else None
    if not dep_programs or not outcome.items:
        return None
    from .retarget import retarget_dependency

    declared_in = dict(getattr(outcome.program.symbols, "declared_in", {}) or {})
    return {
        name: retarget_dependency(dp, outcome.items, outcome.templates, declared_in)
        for name, dp in dep_programs.items()
    }


def run_two_context(analysis_context, outcome: "FlipOutcome | None" = None):
    """Does:    builds run 2's context: the instantiation round, with a fresh node index, no verdict
             ledger, no type universe, and the instances its expression types are re-pointed at.
    When:    analyze/driver.analyze_program and analyze_single_file, handing run 2 its context.
    Expects: analysis_context: run 1's context (a dataclass). outcome: instantiate's FlipOutcome, or
             None.
    Returns: a copy of the context with instantiation_round=True, node_index, verdict_ledger and
             type_universe cleared, and, with an outcome, `instance_items` and `instance_templates`
             set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The full run opens its own ledger (the prefix opens none), and `resolve_names` builds the type
    universe over run 2's program.
    """
    extra = (
        {}
        if outcome is None
        else {"instance_items": outcome.items, "instance_templates": outcome.templates}
    )
    return dataclasses.replace(
        analysis_context,
        instantiation_round=True,
        node_index=None,
        verdict_ledger=None,
        type_universe=None,
        **extra,
    )
