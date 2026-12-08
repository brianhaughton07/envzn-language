# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/shadow.py — AUGMENT + run 2, in SHADOW.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.shadow
#
# WHAT SHADOW MEANS HERE, PRECISELY. v1 is "assert + record; emit
# unchanged; run_golden.sh stays byte-identical. Flip emit in v2." The pipeline
# has AUGMENT adding instantiated ClassDecls to `program.classes`, which in v2
# carries them through run 2 into `build_ir` and out to emit. In v1 that must NOT
# happen, so this augments a COPY: the substituted classes get analyzed, the
# findings get recorded, and the copy is dropped. The real `program` continues
# untouched, so golden is byte-identical BY CONSTRUCTION rather than by care.
#
# The EV_MONO_SHADOW measurement that once ran here (run_shadow and its record) is
# commented out below. What stays is what `templates/flip` reaches:
# `collect_template_uses`, `substitute_templates`, `augment_program_copy` and
# `_archetype_run`, with the helpers they call and run 2 (`run_second_analysis`).
#
# WHAT IT IS ACTUALLY TESTING, and why it is worth running at all: whether
# SUBSTITUTED CODE SURVIVES THE ANALYZER. That is the one risk the measurement could only
# partly retire — re-entrancy and idempotence were proven on 94 passes over the
# same already-annotated AST, but not over classes that did not exist during run
# 1. A substituted class that trips a pass is a real finding; a substituted class
# that trips the PIPELINE ORDERING is a defect in this design.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

# DEAD-CANDIDATE 2026-12-03 — imported only by the retired EV_MONO_SHADOW measurement below:
# import json
# import os
#
# from . import crossmodule
from .collect import collect
from .key import ast_key
from .diagnostics import build_reference_graph, check_expansive, check_unresolved

# DEAD-CANDIDATE 2026-12-03 — ground_template_uses was imported only by run_shadow, retired below:
# from .retarget import ground_template_uses, retarget
from .retarget import retarget
from .substitute import fixpoint, templates_of


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired below.
# Remove after a clean full run:
# def _where(node) -> str:
#     """Does:    formats a node's location as `file:line` for a record.
#     When:    run_shadow, listing unavailable templates.
#     Expects: node: an AST node, or None.
#     Returns: `file:line`, with `?` for a missing file; `?` for None.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     return (
#         f"{getattr(node, 'source_file', '') or '?'}:{getattr(node, 'line', 0)}"
#         if node is not None
#         else "?"
#     )


def _seeds_from(res, templates: dict, declared_in: dict | None = None) -> list:
    """Does:    picks the collector items that name a template in `templates` — the module's own
             and every template a dependency PUBLISHES whole — once each.
    When:    substitute_templates, for the full and the reachable-only collection; tests.
    Expects: res: a collect() result, with `items` and `uses`. templates: template name ->
             declaration. declared_in: name -> declaring module, for the argument keys, or None.
    Returns: a list of (name, args, use), the use being the instance's `instantiated_from` (None
             when the result carries no uses).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    De-duplicated on the STRUCTURED key of every argument, the same key `collect` de-duplicates
    on. It used to key on each argument's bare `name`, which is blind to nesting:
    `Collector[Array[int32]]` and `Collector[Array[String]]` both signed as `("Collector",
    ("Array",))`, the first won, and the second was never instantiated.
    """
    seen, out = set(), []
    uses = list(res.uses) or [None] * len(res.items)
    for (name, args), use in zip(res.items, uses):
        if name not in templates:
            continue
        sig = (name, tuple(ast_key(a, declared_in or {}) for a in args))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((name, args, use))  # the use is the instance's `instantiated_from`
    return out


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/: the EV_MONO_SHADOW measurement it runs
# was reached only from maybe_record and tests, both retired. Remove after a clean full run:
# def run_shadow(
#     program, analysis_context, *, build_pipeline, run_pipeline, module_name: str = ""
# ) -> dict:
#   """Does:    runs COLLECT -> SUBSTITUTE -> AUGMENT (a copy) -> RETARGET -> run 2 and records what
#              each step found, then the prefix parity, the dependency ownership and the
#              archetype round.
#     When:    maybe_record, for the EV_MONO_SHADOW measurement (run_shadow), which nothing
#              in the compiler calls, so it runs only from tests/test_templates_shadow.py.
#     Expects: program: the Program run 1 analyzed. analysis_context: the build's context, or None.
#             build_pipeline, run_pipeline: the pipeline builder and runner. module_name: the module
#              being built.
#     Returns: the record: a JSON-ready dict of counts, findings and samples (most lists capped at
#              20).
#     Mutates: nothing in the real program: the instances are analyzed on a copy (golden stays
#            byte-identical by construction); the record notes any table of the program that changed
#              size anyway (`leaked`).
#     Fails:   records `run2: skipped (nothing instantiated)` when no template is instantiated.
#    Errors:  E9063 for clashing instance file names, through the build's engine; E9062 is collected
#              into the record, not reported. Other exceptions propagate to maybe_record, which
#              records them.
#
#     Run 1 is the analyzer pipeline the caller already ran (analyze/driver.py). A dependency's
#     template is instantiated from its PUBLISHED declaration through the same pipeline, and the
#     module's own declaration wins a name.
#     """
#     record: dict = {"module": module_name}
#     collected_uses, own_templates = collect_template_uses(program, record)
#     # A dependency's template is instantiated here from its PUBLISHED
#     # declaration, through the same pipeline. The module's own declaration wins a name.
#     dep_programs = analysis_context.dep_programs if analysis_context is not None else None
#     templates = {**crossmodule.dependency_templates(dep_programs), **own_templates}
#     record["dependency_templates"] = len(templates) - len(own_templates)
#     missing_templates = crossmodule.unavailable(
#         collected_uses, templates, getattr(program, "symbols", None)
#     )
#     record["unavailable"] = [
#         f"{name} (declared in {home}) at {_where(use)}" for name, home, use in missing_templates
#     ][:20]
#     if missing_templates:
#         from compiler.common import ces
#
#         collector, build_engine = ces.DiagnosticCollector(), ces._ces
#         ces._ces = collector
#         try:
#             crossmodule.report_unavailable(missing_templates)
#         finally:
#             ces._ces = build_engine
#         record["unavailable_diagnostics"] = collector.collected[:20]
#     instantiations = substitute_templates(
#         program, collected_uses, templates, record, module_name=module_name, own=own_templates
#     )
#     crossmodule.report_file_name_clashes(instantiations.items)
#     # Run 2 only has something to test when a template was instantiated.
#     if instantiations.items:
#         local = [
#             i for i in instantiations.items if i.decl.template_id.split(":", 1)[0] == module_name
#         ]
#         record["instances"] = {
#             "local": len(local),
#             "dependency": len(instantiations.items) - len(local),
#         }
#         foreigns, missing = crossmodule.dependency_foreigns(
#             program,
#             instantiations.items,
#             analysis_context.foreign_resolver if analysis_context is not None else None,
#         )
#         record["foreign_from_evir"] = sorted({fd.name for fd in foreigns})
#         record["foreign_unresolved"] = [f"{n} ({h})" for n, h in missing][:20]
#       producer_source = analysis_context.producer_source if analysis_context is not None else None
#         if producer_source is not None:
#             from compiler.analyze.type_hierarchy import build_type_hierarchy
#
#             # The same tables and hierarchy SUBSTITUTE used, or a WHEN arm could
#             # resolve differently and the oracle would report its own setup.
#             compared, differences = crossmodule.oracle(
#                 instantiations.items,
#                 templates,
#                 producer_source,
#                 module=module_name,
#                 symbols=program.symbols,
#                 hierarchy=build_type_hierarchy(program.symbols),
#             )
#             record["oracle"] = {"compared": compared, "differences": differences[:20]}
#         augmented_program = augment_program_copy(
#             program,
#             instantiations,
#             analysis_context=analysis_context,
#             module_name=module_name,
#             extra_foreigns=foreigns,
#         )
#         retarget_stats = retarget(augmented_program, instantiations.items, templates)
#         record["retarget"] = {
#             "typerefs": retarget_stats["typerefs"],
#             "creates": retarget_stats["creates"],
#             "misses": retarget_stats["misses"][:20],
#         }
#         record["receipt"] = ground_template_uses(
#             augmented_program, {i.template: None for i in instantiations.items}
#         )[:20]
#         before = table_sizes(program)
#         real_findings = run_second_analysis(
#             augmented_program,
#             analysis_context,
#             record,
#             build_pipeline=build_pipeline,
#             run_pipeline=run_pipeline,
#         )
#         # Run 2 may grow ITS OWN tables only. Any table of the real program
#         # that changed size is the shared-table leak, recorded by name.
#         after = table_sizes(program)
#         record["leaked"] = sorted(
#             k for k in set(before) | set(after) if before.get(k) != after.get(k)
#         )
#         # The vacuity guard over the module's OWN templates; a dependency's is compared
#         # with its home build's baseline by the census gate.
#         record["vacuous"] = vacuity(program, augmented_program, instantiations, own_templates)
#         record["dependency_untyped"] = dependency_vacuity(
#             augmented_program, instantiations, own_templates, module_name
#         )
#     else:
#         # Recorded, not omitted, so a reader can tell "nothing to do" from "did not run".
#         record["run2"] = "skipped (nothing instantiated)"
#         real_findings = []
#     record["prefix_parity"] = prefix_parity(
#         {i.name for i in instantiations.items}, analysis_context, build_pipeline, module_name
#     )
#     if instantiations.items:
#         dependency_ownership(
#             program,
#             templates,
#             own_templates,
#             instantiations,
#             real_findings,
#             record,
#             analysis_context=analysis_context,
#             build_pipeline=build_pipeline,
#             run_pipeline=run_pipeline,
#             module_name=module_name,
#             extra_foreigns=foreigns,
#         )
#     # The home half of the dependency vacuity check: this module's templates, as typed here.
#     record["template_untyped"] = {
#         name: len(_unknown_typed(decl, getattr(program, "expr_types", None)))
#         for name, decl in own_templates.items()
#     }
#     if own_templates:
#         # Archetypes are the HOME build's: a module checks its own templates.
#         archetype_round(
#             program,
#             own_templates,
#             instantiations,
#             real_findings,
#             record,
#             analysis_context=analysis_context,
#             build_pipeline=build_pipeline,
#             run_pipeline=run_pipeline,
#             module_name=module_name,
#         )
#     return record


def _archetype_run(
    program,
    templates: dict,
    instantiations,
    *,
    analysis_context,
    build_pipeline,
    run_pipeline,
    module_name: str,
    extra_foreigns=(),
):
    """Does:    instantiates `templates` over archetypes, beside the real instances, and
             analyzes them by a run 2 of its own.
    When:    flip.check_with_stand_ins (`evc --strict-templates`).
    Expects: program: the Program. templates: template name -> declaration. instantiations: the real
             substitution result. analysis_context: the build's context. build_pipeline,
             run_pipeline: the pipeline builder and runner. module_name: the module being built.
             extra_foreigns: binds a dependency instance calls.
    Returns: (plan, the archetype items, run 2's (finding, detail) pairs, run 2's record, the
             instantiations refused); (plan, (), [], {}, ()) when there is nothing to instantiate.
    Mutates: nothing in the program: the archetypes and their instances live in scratch copies; each
             archetype instance's declaration is marked `is_archetype`.
    Fails:   returns the empty tuple when the plan has no seeds.
    Errors:  none of its own; run 2's diagnostics go to its own sink.

    The WHEN arms and qualifiers are resolved against tables that CONTAIN the archetypes (X5 (a));
    the computed closures run-1 passes fill (blittable, group, serializable) are carried over from
    the home tables, since the archetypes add nothing to them.
    """
    import copy
    from compiler.common.ast_nodes import restamp_nids
    from compiler.analyze.type_hierarchy import build_type_hierarchy
    from .archetypes import synthesize

    plan = synthesize(
        templates,
        program,
        program.symbols,
        module_name,
        parse_source=analysis_context.parse_source if analysis_context is not None else None,
    )
    if not plan.seeds:
        return plan, (), [], {}, ()
    # X5 (a): resolve WHEN arms and qualifiers against tables that CONTAIN the archetypes.
    with_archetypes = augment_program_copy(
        program,
        dataclasses.replace(instantiations, items=()),
        analysis_context=analysis_context,
        module_name=module_name,
        extra_classes=plan.classes,
    )
    # The computed closures run-1 passes fill (blittable, group, serializable) are
    # not rebuilt with the tables; the archetypes add nothing to them.
    tables, home = with_archetypes.symbols, program.symbols
    tables.blittable_types = set(home.blittable_types)
    tables.group_closure = dict(home.group_closure)
    if "serializable_types" in vars(home):  # set by the serde pass, not a declared field
        vars(tables)["serializable_types"] = set(vars(home)["serializable_types"])
    result = fixpoint(
        plan.seeds,
        templates,
        module=module_name,
        hierarchy=build_type_hierarchy(with_archetypes.symbols),
        symbols=with_archetypes.symbols,
    )
    real_names = {i.name for i in instantiations.items}
    archetype_items = [i for i in result.items if i.name not in real_names]
    from compiler.common.ast_nodes import ClassDecl, InterfaceDecl

    for item in archetype_items:
        if isinstance(item.decl, (ClassDecl, InterfaceDecl)):
            item.decl.is_archetype = True
    combined = dataclasses.replace(
        instantiations, items=tuple(instantiations.items) + tuple(archetype_items)
    )
    classes = copy.deepcopy(plan.classes)
    restamp_nids(classes)
    augmented = augment_program_copy(
        program,
        combined,
        analysis_context=analysis_context,
        module_name=module_name,
        extra_classes=classes,
        extra_foreigns=extra_foreigns,
    )
    retarget(augmented, combined.items, templates)
    scratch: dict = {}
    found = run_second_analysis(
        augmented,
        analysis_context,
        scratch,
        build_pipeline=build_pipeline,
        run_pipeline=run_pipeline,
    )
    return plan, archetype_items, found, scratch, result.skipped


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired above.
# Remove after a clean full run:
# def archetype_round(
#     program,
#     templates: dict,
#     instantiations,
#     real_findings: list,
#     record: dict,
#     *,
#     analysis_context,
#     build_pipeline,
#     run_pipeline,
#     module_name: str,
# ) -> None:
#   """Does:    instantiates every template this module declares over archetypes, analyzes them, and
#              records each finding the real run 2 did not report at that place — one report per
#              template line.
#     When:    run_shadow, for the EV_MONO_SHADOW measurement (run_shadow), which nothing
#              in the compiler calls, so it runs only from tests/test_templates_shadow.py.
#     Expects: program: the Program. templates: this module's templates. instantiations: the real
#              substitution result. real_findings: the real run 2's (finding, detail) pairs. record:
#              the shadow record. analysis_context, build_pipeline, run_pipeline, module_name: as
#              _archetype_run takes them.
#     Returns: nothing.
#     Mutates: record: `archetypes`, `archetype_findings` (capped at 100) and `archetype_run2`.
#     Fails:   records only the plan when it has no seeds.
#     Errors:  none of its own.
#     """
#     plan, archetype_items, found, scratch, skipped = _archetype_run(
#         program,
#         templates,
#         instantiations,
#         analysis_context=analysis_context,
#         build_pipeline=build_pipeline,
#         run_pipeline=run_pipeline,
#         module_name=module_name,
#     )
#     record["archetypes"] = {
#         "classes": len(plan.classes),
#         "seeds": len(plan.seeds),
#         "errors": plan.errors[:20],
#     }
#     if not plan.seeds:
#         return
#     record["archetypes"].update(
#         instances=len(archetype_items), refused=[f"{t}[{', '.join(a)}]" for t, a in skipped][:20]
#     )
#     seen_real = {d for d, _ in real_findings} | set(_RUN1)
#     out, seen = [], set()
#     for d, why in found:
#         if d in seen_real or d in seen:
#             continue
#         seen.add(d)
#         out.append(f"{d} — in an archetype instantiation — {why}")
#     record["archetype_findings"] = out[:100]
#     record["archetype_run2"] = scratch.get("run2")


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired above.
# Remove after a clean full run:
# def dependency_ownership(
#     program,
#     templates: dict,
#     own: dict,
#     instantiations,
#     real_findings: list,
#     record: dict,
#     *,
#     analysis_context,
#     build_pipeline,
#     run_pipeline,
#     module_name: str,
#     extra_foreigns=(),
# ) -> None:
#     """Does:    splits the run-2 findings in a dependency's template into those the consumer owns
#              and those its producer does.
#     When:    run_shadow, when something was instantiated, for the EV_MONO_SHADOW measurement
#              (run_shadow), which nothing in the compiler calls, so it runs only from
#              tests/test_templates_shadow.py.
#    Expects: program: the Program. templates: every template by name. own: this module's templates.
#              instantiations: the substitution result. real_findings: run 2's (finding, detail)
#              pairs. record: the shadow record. analysis_context, build_pipeline, run_pipeline,
#              module_name, extra_foreigns: as _archetype_run takes them.
#     Returns: nothing.
#     Mutates: record: `ownership`.
#     Fails:   records empty lists when no finding sits in a dependency's template file.
#     Errors:  none of its own.
#
#     The archetypes are run ALONE — no real instance in that run — so a finding at a template line
#     there is one the arguments did not cause.
#     """
#     import os
#
#     used = {
#         i.decl.template_id.split(":", 1)[1]
#         for i in instantiations.items
#         if i.decl.template_id.split(":", 1)[0] != module_name
#     }
#     dep_used = {n: d for n, d in templates.items() if n in used and n not in own}
#     dep_files = {os.path.basename(getattr(d, "source_file", "") or "") for d in dep_used.values()}
#     dep_files.discard("")
#     in_dependency = [
#         d
#         for d, _ in real_findings
#         if crossmodule._site_key(d)[1] in dep_files and d not in set(_RUN1)
#     ]
#     if not in_dependency:
#         record["ownership"] = {"consumer": [], "producer": []}
#         return
#     # The archetypes ALONE — no real instance in this run — so a finding at a
#     # template line here is one the arguments did not cause.
#     plan, _items, found, _scratch, _skipped = _archetype_run(
#         program,
#         dep_used,
#         dataclasses.replace(instantiations, items=()),
#         analysis_context=analysis_context,
#         build_pipeline=build_pipeline,
#         run_pipeline=run_pipeline,
#         module_name=module_name,
#         extra_foreigns=extra_foreigns,
#     )
#     on_archetype = [d for d, _ in found if crossmodule._site_key(d)[1] in dep_files]
#     mine, theirs = crossmodule.ownership(in_dependency, on_archetype, dep_files)
#     sites = sorted({f"{k[0]} {k[1]}:{k[2]}" for k in map(crossmodule._site_key, theirs)})
#     record["ownership"] = {
#         "consumer": mine[:40],
#         "producer": theirs[:40],
#         "producer_sites": sites,
#         "archetype_errors": plan.errors[:20],
#         "archetype_only": sorted(set(on_archetype) - set(in_dependency))[:20],
#     }


def collect_template_uses(program, record: dict):
    """Does:    COLLECT: finds every use of a template type in the program, and the templates this
             module declares.
    When:    flip.instantiate.
    Expects: program: the Program. record: the dict to note the counts in.
    Returns: (the collect() result, template name -> declaration).
    Mutates: record: `collected`, `templates`, `unresolved_edges`.
    Fails:   never.
    Errors:  none of its own; collect's propagate.
    """
    collected_uses = collect(program)
    templates = templates_of(program)
    record["collected"] = len(collected_uses.items)
    record["templates"] = len(templates)
    record["unresolved_edges"] = len(collected_uses.unresolved)
    return collected_uses, templates


def substitute_templates(
    program,
    collected_uses,
    templates: dict,
    record: dict,
    *,
    module_name: str,
    own: dict | None = None,
):
    """Does:    SUBSTITUTE: instantiates each used template to a fixpoint, then records the
             declaration-time expansiveness and the post-substitution findings.
    When:    flip.instantiate.
    Expects: program: the Program, carrying `symbols`. collected_uses: collect()'s result.
             templates: every template by name. record: the dict to note results in. module_name:
             the module being built. own: this module's templates, or None for all of `templates`.
    Returns: the fixpoint result: its items are the instances.
    Mutates: record: `instantiated`, `dead_only_instances`, `rounds`, `undecided`, `skipped`,
             `expansive`, `post_substitution`, and `hierarchy` when it could not be built.
    Fails:   substitutes without a hierarchy when building it raises, and records that it was
             missing.
    Errors:  none of its own; the fixpoint's propagate.

    `dead_only_instances` counts the instances only UNREACHED authored members need — what the
    entry-point walk would not have generated ("prune later"; a pruning decision rests on this
    number). Expansiveness is checked over the module's OWN templates: a dependency's was checked by
    its home build.
    """
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    try:
        hierarchy = build_type_hierarchy(program.symbols)
    except Exception:  # noqa: BLE001
        # Substitution still runs without a hierarchy; the record says it was missing.
        hierarchy = None
        record["hierarchy"] = "unavailable"

    declared_in = dict(getattr(getattr(program, "symbols", None), "declared_in", {}) or {})
    instantiation_result = fixpoint(
        _seeds_from(collected_uses, templates, declared_in),
        templates,
        module=module_name,
        hierarchy=hierarchy,
        symbols=getattr(program, "symbols", None),
    )
    record["instantiated"] = len(instantiation_result.items)
    # "Prune later": how many instances only UNREACHED authored members need — what
    # the entry-point walk would not have generated. A pruning decision rests on it.
    reachable = collect(program, reachable_only=True)
    reached = fixpoint(
        _seeds_from(reachable, templates, declared_in),
        templates,
        module=module_name,
        hierarchy=hierarchy,
        symbols=getattr(program, "symbols", None),
    )
    record["dead_only_instances"] = len(
        {i.name for i in instantiation_result.items} - {i.name for i in reached.items}
    )
    record["rounds"] = instantiation_result.rounds
    record["undecided"] = list(instantiation_result.undecided[:20])
    record["skipped"] = [f"{t}[{', '.join(a)}]" for t, a in instantiation_result.skipped][:20]

    # declaration-time expansiveness, before anything is generated
    # The module's OWN templates: a dependency's was checked by its home build.
    own_names = set(templates if own is None else own)
    graph = build_reference_graph(program.classes, own_names)
    expansive: list = []
    for class_declaration in program.classes:
        # A type parameter may be held as a bare name or as a node carrying one.
        type_parameter_names = {
            type_parameter
            if isinstance(type_parameter, str)
            else getattr(type_parameter, "name", type_parameter)
            for type_parameter in (getattr(class_declaration, "type_params", ()) or ())
        }
        # Only a template (a class with type parameters) can be expansive.
        if type_parameter_names:
            expansive += check_expansive(class_declaration, own_names, type_parameter_names, graph)
    record["expansive"] = [finding.render() for finding in expansive]

    unresolved: list = []
    for instantiation in instantiation_result.items:
        unresolved += check_unresolved(instantiation, set())
    record["post_substitution"] = [finding.render() for finding in unresolved[:20]]
    return instantiation_result


def augment_program_copy(
    program,
    instantiations,
    *,
    analysis_context=None,
    module_name: str = "",
    extra_classes=(),
    extra_foreigns=(),
):
    """Does:    AUGMENT, on a COPY: builds the program with the instantiated declarations added, and
             with tables of its OWN.
    When:    flip.instantiate; _archetype_run; retarget and tests.
    Expects: program: the Program. instantiations: a substitution result. analysis_context: the
             build's context, or None. module_name: the module being built. extra_classes:
             archetype classes, analysis-only. extra_foreigns: binds a dependency instance
             calls.
    Returns: a new Program: the authored declarations copied and re-stamped, the instances added,
             `conversions` rebound to the copies, run 1's keyed tables dropped, and symbol tables
             rebuilt when the program had them.
    Mutates: nothing in `program`.
    Fails:   never.
    Errors:  none of its own; building the symbol tables may raise.

    `dataclasses.replace` gives a new Program; `classes`/`interfaces` are rebound with the instances
    added. Every keyed table run 1 left on the program is dropped from the copy (run 2 builds its
    own — "run 2 is the only analysis"), and the symbol tables are REBUILT over the augmented
    declaration lists, the way `analyze/driver.py` builds them for run 1. Sharing them was the leak
    the measurement found: run 2 wrote the instances' entries into the real program's `expr_types`,
    `blit_verdicts` and `handle_guarantors`; and reusing run 1's `symbols` left field and method
    lookups inside an instance unresolved, so typing recorded `?` and every downstream check skipped
    it.
    """
    from compiler.common.ast_nodes import InterfaceDecl

    decls = [instantiation.decl for instantiation in instantiations.items]
    # The authored declarations are COPIED and re-stamped: RETARGET rewrites them in
    # place, and run 2's passes stamp facts onto the nodes they analyze, so a shared
    # node would carry instance names and run-2 stamps back into the real program.
    authored = _copy_declarations(program)
    # `conversions` is a VIEW over `classes` (the NAMESPACE hosts carrying
    # operators, parse/decl_toplevel.py), not a list of its own. Copying the
    # classes left it naming the ORIGINALS: run 2 typed the copies, build_ir
    # lowered the originals, and every literal in a conversion body arrived
    # unstamped (the kernel's literal.default_type 5 → 172, fallback census).
    # Rebound to the copies, position for position. Matched by `is`, not an
    # id()-keyed map: the nid sweep (tests/test_nid_grep_zero.py) keeps id()-on-AST
    # out of analyze/, and the copies carry new nids, so a nid key cannot pair them.
    originals = list(program.classes or ())

    def _copy_of(cv):
        """Does:    finds the copy of an authored class, so `conversions`, a VIEW over `classes`,
                 names the copies.
        When:    augment_program_copy, for each conversion host.
        Expects: cv: a class from `program.conversions`.
        Returns: the copy at the same position in the copied classes; `cv` itself when it is not
                 among them.
        Mutates: nothing.
        Fails:   returns `cv` unchanged when no original matches.
        Errors:  never.

        Left naming the ORIGINALS, run 2 typed the copies, build_ir lowered the originals, and every
        literal in a conversion body arrived unstamped (the kernel's literal.default_type 5 → 172,
        fallback census). Matched by `is`, not an id()-keyed map: the nid sweep
        (tests/test_nid_grep_zero.py) keeps id()-on-AST out of analyze/, and the copies carry new
        nids, so a nid key cannot pair them.
        """
        for original, copy in zip(originals, authored["classes"]):
            if original is cv:
                return copy
        return cv

    authored["conversions"] = [_copy_of(cv) for cv in (program.conversions or ())]
    authored["classes"] += list(extra_classes)  # archetype classes, analysis-only
    authored["classes"] += [d for d in decls if not isinstance(d, InterfaceDecl)]
    authored["interfaces"] += [d for d in decls if isinstance(d, InterfaceDecl)]
    authored["foreigns"] += list(extra_foreigns)  # binds a dependency instance calls
    augmented = dataclasses.replace(
        program,
        **authored,
        symbols=None,
        expr_types=None,
        handle_guarantors=None,
        shared_eligible_types=None,
    )
    if getattr(program, "symbols", None) is not None:
        augmented.symbols = _own_symbol_tables(
            augmented, program.symbols, analysis_context, module_name
        )
    return augmented


_COPIED = ("classes", "interfaces", "structs", "unions", "foreigns", "aliases")


def _copy_declarations(program) -> dict:
    """Does:    deep-copies the program's declaration lists (classes, interfaces, structs, unions,
             foreigns, aliases), every node re-stamped with a fresh nid.
    When:    augment_program_copy.
    Expects: program: the Program.
    Returns: attribute name -> the copied list.
    Mutates: nothing in the program.
    Fails:   never.
    Errors:  never.

    "Re-stamp, never inherit": a copy that kept its original's nids would read the original's
    entries in any nid-keyed table.
    """
    import copy
    from compiler.common.ast_nodes import restamp_nids

    out = {}
    for attr in _COPIED:
        decls = copy.deepcopy(list(getattr(program, attr, None) or ()))
        restamp_nids(decls)
        out[attr] = decls
    return out


def _own_symbol_tables(augmented, original, analysis_context, module_name: str):
    """Does:    builds run 2's symbol tables: `analyze/driver.py`'s sequence over the augmented
             program.
    When:    augment_program_copy, when the program has symbol tables.
    Expects: augmented: the augmented Program. original: run 1's symbol tables. analysis_context:
             the build's context, or None. module_name: the module being built.
    Returns: the new tables: built, with the kernel inventory's parametric types, the kernel groups
             and the dependency sidecars carried over from run 1's, the cloneable set populated and
             the hierarchy built.
    Mutates: nothing in the original tables.
    Fails:   never.
    Errors:  none of its own; build_symbol_tables' propagate.
    """
    from compiler.analyze.clone_diagnostics import _CLONEABLE_BUILTINS
    from compiler.analyze.symbols import build_symbol_tables, populate_cloneable
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    dep_programs = analysis_context.dep_programs if analysis_context is not None else None
    tables = build_symbol_tables(augmented, dep_programs=dep_programs, current_module=module_name)
    for type_name, type_parameters in original.parametric.items():
        tables.parametric.setdefault(type_name, list(type_parameters))
    tables.kernel_groups = dict(original.kernel_groups)
    tables.dep_sidecars = dict(getattr(original, "dep_sidecars", None) or {})
    populate_cloneable(tables, set(_CLONEABLE_BUILTINS))
    tables.hierarchy = build_type_hierarchy(tables)
    return tables


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, vacuity and dependency_vacuity, all
# retired. Remove after a clean full run:
# def _unknown_typed(decl, expr_types) -> list:
#   """Does:    lists the expressions inside `decl` that typing recorded as `?` (UNKNOWN_TYPE), each
#              as `Kind@line`.
#     When:    vacuity, dependency_vacuity and run_shadow (`template_untyped`).
#     Expects: decl: a declaration. expr_types: the expression-type table, or None.
#   Returns: the list; the count is the vacuity measure, the places are its triage. Empty when there
#              is no table.
#     Mutates: nothing.
#     Fails:   returns an empty list without a table.
#     Errors:  never.
#     """
#     from compiler.common import ast_nodes as ast
#
#     if not expr_types:
#         return []
#     n: list = []
#     stack: list = [decl]
#     seen: set = set()
#     while stack:
#         node = stack.pop()
#         if node is None or isinstance(node, (str, bytes, int, float, bool)) or id(node) in seen:
#             continue
#         seen.add(id(node))
#         if isinstance(node, (list, tuple)):
#             stack.extend(node)
#             continue
#         if not dataclasses.is_dataclass(node) or isinstance(node, type):
#             continue
#         if isinstance(node, ast.Expr):
#             t = ast.type_by_nid(expr_types, node)
#             if t is not None and getattr(t, "name", None) == "?":
#                 n.append(f"{type(node).__name__}@{getattr(node, 'line', 0)}")
#         stack.extend(getattr(node, f.name, None) for f in dataclasses.fields(node))
#     return n


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired above.
# Remove after a clean full run:
# def dependency_vacuity(augmented_program, instantiations, own: dict, module_name: str) -> list:
#     """Does:    counts a DEPENDENCY instance's untyped expressions, by template.
#     When:    run_shadow, for the EV_MONO_SHADOW measurement (run_shadow), which nothing
#              in the compiler calls, so it runs only from tests/test_templates_shadow.py.
#     Expects: augmented_program: the augmented copy run 2 typed. instantiations: the substitution
#              result. own: this module's templates. module_name: the module being built.
#     Returns: `[instance, home:template, count, up to 8 places]` per dependency instance.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#    Its template's body is never typed here (the consumer reads it, it does not analyze it), so the
#    baseline lives in the HOME build's record (`template_untyped`) and the census gate compares the
#     two across records.
#     """
#     out = []
#     for item in instantiations.items:
#         home, _, name = (getattr(item.decl, "template_id", "") or "").partition(":")
#         if home == module_name or item.template in own:
#             continue
#         mine = _unknown_typed(item.decl, getattr(augmented_program, "expr_types", None))
#         out.append([item.name, f"{home}:{name}", len(mine), sorted(set(mine))[:8]])
#     return out


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired above.
# Remove after a clean full run:
# def vacuity(program, augmented_program, instantiations, templates: dict) -> list:
#     """Does:    applies the vacuity guard: an instance must not leave MORE expressions
#              untyped than its template does.
#     When:    run_shadow, for the EV_MONO_SHADOW measurement (run_shadow), which nothing
#              in the compiler calls, so it runs only from tests/test_templates_shadow.py.
#     Expects: program: the real Program, run 1 typed. augmented_program: the copy run 2 typed.
#              instantiations: the substitution result. templates: this module's templates.
#     Returns: `[instance, unknown in instance, unknown in template, up to 8 new places]` for each
#              instance over its template's count; a dependency's instance is skipped
#              (dependency_vacuity).
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#   Untyped is `?`, which every downstream check skips "conservatively" — so an instance full of `?`
#     passes run 2 by not being analyzed.
#     """
#     out = []
#     for item in instantiations.items:
#         template = templates.get(item.template)
#         if template is None:
#             continue  # a dependency's: `dependency_vacuity`
#         mine = _unknown_typed(item.decl, getattr(augmented_program, "expr_types", None))
#         base = _unknown_typed(template, getattr(program, "expr_types", None))
#         if len(mine) > len(base):
#             out.append([item.name, len(mine), len(base), sorted(set(mine) - set(base))[:8]])
#     return out


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired above.
# Remove after a clean full run:
# def table_sizes(program) -> dict:
#     """Does:    measures every keyed table reachable from the program and its symbol tables: what
#              the no-duplication measurement snapshots.
#     When:    run_shadow, before and after run 2, for the EV_MONO_SHADOW measurement (run_shadow),
#              which nothing in the compiler calls, so it runs only from
#              tests/test_templates_shadow.py.
#     Expects: program: the Program.
#     Returns: `program.<name>` / `symbols.<name>` -> length, for each dict, list, set, tuple or
#              frozenset attribute; `classes`/`interfaces` are the declarations themselves, not
#              tables.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     out: dict = {}
#   for owner_name, owner in (("program", program), ("symbols", getattr(program, "symbols", None))):
#         if owner is None:
#             continue
#         for k, v in vars(owner).items():
#             if isinstance(v, (dict, list, set, tuple, frozenset)) and not (
#                 owner_name == "program" and k in ("classes", "interfaces")
#             ):
#                 out[f"{owner_name}.{k}"] = len(v)
#     return out


def run_second_analysis(
    augmented_program, analysis_context, record: dict, *, build_pipeline, run_pipeline
) -> list:
    """Does:    runs run 2: the analyzer pipeline over the augmented copy, reporting into its own
             diagnostics sink (ces.DiagnosticCollector) rather than the build's.
    When:    _archetype_run.
    Expects: augmented_program: the augmented copy. analysis_context: the build's context (a
             dataclass). record: the dict to note results in. build_pipeline, run_pipeline: the
             pipeline builder and runner.
    Returns: run 2's (finding, detail) pairs.
    Mutates: record: `run2`, `run2_diagnostics`, `run2_new`, `run2_missing`, `run2_new_details`; the
             augmented program, as the passes analyze it; `ces._ces`, swapped for the run and
             restored after.
    Fails:   an exception from run 2 is recorded in `run2` with its type and message, and the pairs
             collected so far are returned.
    Errors:  never; its findings are recorded here and never printed, counted, or reported twice.

    A pass firing on substituted code is a FINDING, not a crash to hide — but it must not fail the
    build. `run2_missing` reads the other direction: run 2 re-analyzes every authored declaration,
    so a run-1 diagnostic it does not repeat is a check RETARGET silenced — a site that matched a
    template by name and stopped matching its instance (M2).
    """
    from compiler.common import ces

    collector = ces.DiagnosticCollector()
    build_engine = ces._ces
    ces._ces = collector
    try:
        second_run_context = dataclasses.replace(analysis_context, instantiation_round=True)
        run_pipeline(build_pipeline(), augmented_program, second_run_context)
        record["run2"] = (
            "clean" if not collector.collected else f"{len(collector.collected)} diagnostic(s)"
        )
    except Exception as error:  # noqa: BLE001
        # A pass firing on substituted code is a FINDING, not a crash to
        # hide — but in shadow it must not fail the build, so it is recorded
        # with its type and message and the compile continues.
        record["run2"] = f"{type(error).__name__}: {str(error)[:400]}"
    finally:
        ces._ces = build_engine
    record["run2_diagnostics"] = collector.collected[:200]
    run1 = set(_RUN1)
    record["run2_new"] = [d for d in collector.collected if d not in run1]
    # The other direction: run 2 re-analyzes every authored declaration, so a
    # run-1 diagnostic it does not repeat is a check RETARGET silenced — a site
    # that matched a template by name and stopped matching its instance (M2).
    run2 = set(collector.collected)
    record["run2_missing"] = sorted({d for d in _RUN1 if d not in run2})
    record["run2_new_details"] = [
        f"{d} — {why}" for d, why in zip(collector.collected, collector.details) if d not in run1
    ]
    return list(zip(collector.collected, collector.details))


# POSSIBLE DEAD-CANDIDATE — nothing appends to _RUN1 since record_run1 is retired, so the
# run-1 comparison in run_second_analysis always reads it empty.
_RUN1: list = []


# DEAD-CANDIDATE 2026-12-03 — read only by snapshot_for_prefix and prefix_parity, retired below.
# Remove after a clean full run:
# _PREFIX_SNAPSHOT: list = []


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: only the retired EV_MONO_SHADOW
# hook in the analyze driver called it. Remove after a clean full run:
# def snapshot_for_prefix(program) -> None:
#     """Does:    keeps a deep copy of the program as run 1 receives it, for the prefix-parity
#              measurement.
#     When:    no caller.
#     Expects: program: the Program before run 1.
#     Returns: nothing.
#     Mutates: the module's prefix snapshot: cleared, then holding the copy.
#     Fails:   keeps no snapshot when the copy raises: a measurement never breaks a build.
#     Errors:  never.
#
#   COLLECT after the resolution prefix must find exactly what it finds after the full run 1. Shadow
#     only.
#     """
#     import copy
#
#     _PREFIX_SNAPSHOT.clear()
#     try:
#         _PREFIX_SNAPSHOT.append(copy.deepcopy(program))
#     except Exception:  # noqa: BLE001 — a measurement never breaks a build
#         pass


# DEAD-CANDIDATE 2026-12-03 — called only by run_shadow, retired below.
# Remove after a clean full run:
# def prefix_parity(full_keys: set, analysis_context, build_pipeline, module_name: str) -> dict:
#    """Does:    runs only the resolution prefix over the snapshot, then COLLECT and SUBSTITUTE, and
#              compares the instance set with the full run 1's.
#     When:    run_shadow, for the EV_MONO_SHADOW measurement (run_shadow), which nothing
#              in the compiler calls, so it runs only from tests/test_templates_shadow.py.
#     Expects: full_keys: the instance names the full run found. analysis_context: the build's
#              context, or None. build_pipeline: the pipeline builder. module_name: the module being
#              built.
#   Returns: `status` (`identical` or `DIFFERENT`), the two counts, the names found by only one side
#             and the prefix's diagnostics, minus E6080-E6082; `{"status": "no snapshot"}` without a
#              snapshot.
#    Mutates: the prefix snapshot: consumed; `ces._ces`, swapped for a collector and restored after.
#     Fails:   returns `{"status": "<error type>: <message>"}` when the measurement raises.
#     Errors:  never.
#     """
#     from compiler.common import ces
#     from compiler.analyze.pass_registry import resolution_prefix
#
#     if not _PREFIX_SNAPSHOT:
#         return {"status": "no snapshot"}
#     snapshot = _PREFIX_SNAPSHOT.pop()
#     saved, ces._ces = ces._ces, ces.DiagnosticCollector()
#     try:
#         for p in resolution_prefix(build_pipeline()):
#             p.fn(snapshot, analysis_context)
#         collected = collect(snapshot)
#         dep_programs = analysis_context.dep_programs if analysis_context is not None else None
#         templates = {**crossmodule.dependency_templates(dep_programs), **templates_of(snapshot)}
#         declared_in = dict(getattr(getattr(snapshot, "symbols", None), "declared_in", {}) or {})
#         from compiler.analyze.type_hierarchy import build_type_hierarchy
#
#         result = fixpoint(
#             _seeds_from(collected, templates, declared_in),
#             templates,
#             module=module_name,
#             symbols=snapshot.symbols,
#             hierarchy=build_type_hierarchy(snapshot.symbols),
#         )
#         printed = list(ces._ces.collected)
#     except Exception as error:  # noqa: BLE001
#         return {"status": f"{type(error).__name__}: {str(error)[:200]}"}
#     finally:
#         ces._ces = saved
#     keys = {i.name for i in result.items}
#     return {
#         "status": "identical" if keys == full_keys else "DIFFERENT",
#         "prefix": len(keys),
#         "full": len(full_keys),
#         "only_full": sorted(full_keys - keys)[:20],
#         "only_prefix": sorted(keys - full_keys)[:20],
#       "prefix_diagnostics": [d for d in printed if not d.startswith(("E6080", "E6081", "E6082"))][
#             :20
#         ],
#     }


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: only the retired EV_MONO_SHADOW
# hook in the analyze driver called it, before run 1. Remove after a clean full run:
# def record_run1(engine) -> None:
#    """Does:    records what run 1 reports, so run 2's findings can be split into NEW and REPEATED,
#              by wrapping the build engine's report methods on the INSTANCE.
#     When:    no caller.
#     Expects: engine: the build's CES engine, or None.
#     Returns: nothing.
#     Mutates: the module's run-1 list: cleared; engine: its report_error, report_warning and
#              report_fatal replaced by recording wrappers.
#     Fails:   only clears the list when engine is None.
#     Errors:  never.
#
#     Shadow run 1 is a full analysis, so every authored-code diagnostic is reported again by run 2.
#     The reports themselves are untouched.
#     """
#     from compiler.common.ces import LINT_ONLY_WARNINGS
#
#     _RUN1.clear()
#     if engine is None:
#         return
#     for kind, original in (
#         ("report_error", engine.report_error),
#         ("report_warning", engine.report_warning),
#         ("report_fatal", engine.report_fatal),
#     ):
#
#         def wrapped(code, file, line, col=0, *a, _original=original, _kind=kind, **k):
#             # Recorded as run 2's collector records: a lint-only advisory is
#             # dropped there, so it is not counted here either.
#             """Does:    records one report as `E<code> file:line:col` (or `W…`), then makes it.
#             When:    in place of the engine's report method, once record_run1 has wrapped it.
#             Expects: code, file, line, col and any further arguments: the report method's own.
#                      _original, _kind: the wrapped method and its name, bound per method.
#             Returns: what the original method returns.
#             Mutates: the module's run-1 list.
#             Fails:   skips recording a lint-only warning, as run 2's collector drops it.
#             Errors:  none of its own; the original report method's propagate.
#             """
#             if not (_kind == "report_warning" and code in LINT_ONLY_WARNINGS):
#                 _RUN1.append(
#                     f"{'W' if _kind == 'report_warning' else 'E'}{code} {file}:{line}:{col}"
#                 )
#             return _original(code, file, line, col, *a, **k)
#
#         setattr(engine, kind, wrapped)


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/: the EV_MONO_SHADOW measurement is retired;
# only tests/test_templates_shadow.py called it (those tests are retired too).
# Remove after a clean full run:
# def maybe_record(
#     program, analysis_context, *, build_pipeline, run_pipeline, module_name: str = ""
# ) -> None:
#     """Does:    runs the shadow measurement and writes its record, when EV_MONO_SHADOW is set.
#     When:    tests/test_templates_shadow.py.
#     Expects: program: the Program run 1 analyzed. analysis_context: the build's context.
#             build_pipeline, run_pipeline: the pipeline builder and runner. module_name: the module
#              being built.
#     Returns: nothing.
#     Mutates: stdout (`mono-shadow: <json>`) when the variable is `1`; otherwise appends one JSON
#              line to the file it names.
#    Fails:   does nothing when the variable is unset; a failure of the round is recorded instead of
#              raised, and a failure to write is ignored.
#     Errors:  never: a shadow measurement that can break a compile is not a shadow.
#     """
#     shadow_destination = os.environ.get("EV_MONO_SHADOW")
#     # Unset: the round costs a full second analysis, so it runs only on request.
#     if not shadow_destination:
#         return
#     try:
#         record = run_shadow(
#             program,
#             analysis_context,
#             build_pipeline=build_pipeline,
#             run_pipeline=run_pipeline,
#             module_name=module_name,
#         )
#     except Exception as error:  # noqa: BLE001
#         # The failure is itself the measurement: record it rather than raise.
#         record = {"module": module_name, "error": f"{type(error).__name__}: {error}"}
#     try:
#         # `1` asks for the record on stdout; any other value names a file to append to.
#         if shadow_destination == "1":
#             print(f"mono-shadow: {json.dumps(record)}")
#             return
#         with open(shadow_destination, "a", encoding="utf-8") as record_file:
#             record_file.write(json.dumps(record) + "\n")
#     except Exception:  # noqa: BLE001
#         pass
