# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/flip.py — monomorphization for real, behind
# `EV_MONO_EMIT` (#76 §6, §7; plan Phase 6).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.flip
#
# Shadow (shadow.py) builds the instances on a copy, analyzes them and drops
# them. The flag keeps them: run 1 is the RESOLUTION PREFIX only (§6.0.8 — the
# passes COLLECT needs, `pass_registry.resolution_prefix`; prefix parity proved it
# finds the same instances), then COLLECT → SUBSTITUTE → AUGMENT → RETARGET build
# the program the rest of the build sees, and run 2 — the full pipeline, reporting
# through the build's own engine — is THE analysis. The augmented program
# replaces the original for lowering and emit.
#
# Off by default until Phase 8 flips it.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

# import os  # DEAD-CANDIDATE 2026-10-15: only the commented-out switch read it
from typing import TYPE_CHECKING

from compiler.common.ast_nodes import ClassKind

from . import crossmodule
from .methods import instantiate_methods
from .retarget import retarget
from .shadow import augment_program_copy, collect_template_uses, substitute_templates

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# DEAD-CANDIDATE 2026-10-15 — #76 Phase 8: monomorphization is the only path
# (Brian, 2026-10-15). The switch is kept, commented, in case the default has to
# be adjusted; analyze/driver.py and driver/build_targets.py no longer read it.
# def enabled() -> bool:
#     """`EV_MONO_EMIT` set to anything but empty / `0`."""
#     return os.environ.get("EV_MONO_EMIT", "") not in ("", "0")


@dataclasses.dataclass
class FlipOutcome:
    """What `instantiate` hands the build: the program to analyze (run 2) and
    lower, and the instances and templates run 2 retargets against."""

    program: "Program"
    items: tuple = ()
    templates: dict = dataclasses.field(default_factory=dict)
    # For the stand-in check (§6.7): the run-1 program, this module's own
    # templates, and the substitution result the real instances came from.
    source: "Program | None" = None
    own_templates: dict = dataclasses.field(default_factory=dict)
    result: object = None


def instantiate(program, analysis_context, *, module_name: str) -> FlipOutcome:
    """The program the rest of the build sees: the module's declarations plus every
    instance its closure needs, every ground use retargeted to its instance, with
    tables of its own. `program` itself when nothing is instantiated.

    Reports E9062 (a dependency template that was not published) through the
    build's engine. Run 1 — the resolution prefix — must already have run."""
    record: dict = {"module": module_name}
    # Generic METHODS first (§11): an instance's body may use a class instance
    # (`row[int64]` returns `Column[int64]`) that the class path must then collect.
    dep_programs = analysis_context.dep_programs if analysis_context is not None else None
    # A dependency's generic METHODS are instantiated here when their owner is a
    # NAMESPACE or a PRIMITIVE (Brian, 2026-10-29): `opaque[T]->wrap` is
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
    # whose only instances are such methods has no class item, so it used to skip
    # the augment, and the call into the host was E2051 (#468; mda/tests hid it by
    # also instantiating `Column[int64]`).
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
    """§6.7 / R14 — the early warning. Every template this module declares is also
    instantiated over STAND-IN types (archetypes: a minimal class satisfying each
    qualifier, and a primitive where one is admitted) and analyzed in full, so a
    template defect surfaces in its own build, before any real argument reaches it.
    Opt-in (`evc --strict-templates`): it re-analyzes the module.

    Analysis only: the stand-in instances live in a scratch copy of the program that
    is never lowered, emitted or published. Their run reports into a sink of its
    own; what it finds is then reported through the build's engine — at the
    template's line, once per place, saying it was found with a stand-in. Runs only
    over a clean build: a module that already failed has its own report to read."""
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
        detail = f"found by a stand-in type for this template's parameter (§6.7) — {why}".rstrip(
            " —"
        )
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
        return self.line

    @property
    def end_col(self) -> int:
        return self.col


def _place(text: str) -> tuple:
    """`Bag.ev:12:5` → ("Bag.ev", 12, 5); the file may itself hold a colon."""
    parts = text.rsplit(":", 2)
    try:
        return parts[0], int(parts[1]), int(parts[2])
    except (IndexError, ValueError):
        return text, 0, 0


# The announcement is held for `evc --explain` — COMING SOON (Brian, 2026-10-16).
# Until that flag exists nothing prints: a developer's build stays quiet. The
# call sites and `shown` naming stay live, so --explain only has to turn the
# print back on behind its flag.
def announce(items) -> None:
    """`template: Array[String]` — one line per instance that completed
    substitution, as the developer spelled it (Brian, 2026-10-15). Silent until
    `evc --explain` (coming soon)."""
    # from compiler.common.template_names import shown
    # for item in items:
    #     print(f"template: {shown(item.name)}", flush=True)   # evc --explain — coming soon


def announce_methods(instances) -> None:
    """`template: Picker.echo[int32]` — one line per generic-method instance.
    Silent until `evc --explain` (coming soon)."""
    # from compiler.common.template_names import shown
    # for i in instances:
    #     print(f"template: {i.owner}.{shown(i.name)}", flush=True)   # evc --explain — coming soon


def lowering_dependencies(outcome: FlipOutcome, analysis_context) -> dict | None:
    """The dependency programs lowering reads, their signatures re-pointed at this
    module's instances (`retarget.retarget_dependency`). Taken AFTER run 2: run 2
    is where `param_modes` stamps the dependencies' parameters (`owns`), on the
    shared declarations — a copy taken earlier lowered `Logger.info`'s owning
    parameters as borrows (fileSinkSmoke, flag-on)."""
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
    """Run 2's context: the instantiation round, with a fresh node index, no verdict
    ledger (the full run opens its own; the prefix opens none), no type universe
    (`resolve_names` builds the one over run 2's program), and the instances its
    expression types are re-pointed at."""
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
