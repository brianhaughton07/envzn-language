# compiler/analyze/driver.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The analysis stage's driver: one merged Program in, an analyzed Program out.

Runs, in order: the symbol tables and everything seeded from the kernel inventory
(the analysis prelude), `--symbols-out`, run 1 of the analyzer pipeline, the
template-instantiation round (run 2, a shadow today: `EV_MONO_SHADOW`), and the CFG
cross-check instrument (`EV_CFG_CROSSCHECK`). Lint mode is a returned outcome, not a
process exit: the caller decides to stop.

Cut out of `module_driver.compile_module` verbatim in Phase 4 of 11 of the compiler
stage restructure (prototype: experiment E17). It imports nothing from driver/; the
pass-list builder arrives as an argument, as the design's `analyze_program`
signature names it.

`analyze_single_file` is the analysis a single file gets (`--single`,
`--emit-cpp`): the same pipeline, over the file as a degenerate module. Moved here
from `module_driver` in Phase 5 of 11, verbatim."""

from __future__ import annotations

# import os  # DEAD-CANDIDATE 2026-10-15: only the commented-out switch read it
from dataclasses import dataclass

from pathlib import Path
from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.analyze.build_conditionals import resolve_build_conditionals
from compiler.analyze.clone_diagnostics import _CLONEABLE_BUILTINS
from compiler.analyze.pass_registry import AnalysisCtx, run_pipeline
from compiler.analyze.pipeline_definition import build_pipeline
from compiler.analyze.module_structure_diagnostics import require_module_line
from compiler.analyze.symbols import build_symbol_tables, populate_cloneable
from compiler.analyze.type_hierarchy import build_type_hierarchy
# DEAD-CANDIDATE 2026-11-17 — used only by the commented-out kernel-build fallback
# in analyze_program. Remove with it.
# from compiler.common.supertype_edges import (
#     class_parent_ref, class_interface_refs, interface_parent_refs, render_edge,
# )

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


@dataclass(frozen=True)
class AnalysisResult:
    """What the analysis stage hands back. `lint_exit_code` is set only when the
    build ran in lint mode: the caller stops there and exits with it."""

    analysis_context: AnalysisCtx
    lint_exit_code: "int | None" = None
    # Under `EV_MONO_EMIT` (#76 Phase 6) the program the build lowers is the
    # AUGMENTED one — the module plus its template instances. None: the program
    # handed in was analyzed in place and is the one to lower.
    program: object = None
    # …and the dependency programs to lower against, their signatures re-pointed at
    # this module's instances (`flip.FlipOutcome`). None: lower against the originals.
    lowering_dep_programs: dict | None = None


def analyze_program(
    program,
    *,
    module_name,
    build_target,
    module_folder,
    entry_point_manifest,
    dependency_programs,
    dependency_sidecars,
    dependency_header_files,
    kernel_headers_path,
    kernel_type_inventory,
    kernel_surface,
    symbols_out_path,
    cloneable_builtin_names,
    build_pipeline,
    foreign_resolver=None,
    producer_source=None,
    parse_source=None,
) -> AnalysisResult:
    """Run the whole analysis stage over `program`, which it analyzes in place
    (symbol tables, expression types and the analyzer's facts all land on it)."""
    # Phase 0 (analyzer-pass plan): build the SymbolTables snapshot once
    # the dep programs are known. Subsequent analyzer phases (expression
    # typing, receiver-class resolution, branch-aware move tracking)
    # consume this rather than rebuilding scattered lookups. For Phase 0
    # we only attach it to `program` so future phases can reach it via
    # `getattr(program, "symbols", None)` without changing every call
    # signature; consumers that already work without it (every existing
    # validator) continue unchanged.
    # Phase 3B — hand the collected sidecars to build_ir. ON THE PROGRAM, matching
    # how `symbols`, `expr_types` and `handle_guarantors` already travel: `build_ir`
    # is reached through four emit entry points, and threading a parameter through
    # all of them to deliver one optional map would be a wider change than the
    # feature. `_build_facts` already reads `program.handle_guarantors` this way.
    program.dep_sidecars = dependency_sidecars
    # A class's nested ENUM at module scope, so an array of it can be a
    # NativeArray instance (analyze/hoist_nested_enums.py).
    from compiler.analyze.hoist_nested_enums import hoist_nested_enums

    hoist_nested_enums(program, dependency_programs)
    program.symbols = build_symbol_tables(
        program, dep_programs=dependency_programs, current_module=module_name
    )
    program.symbols.dep_sidecars = dict(dependency_sidecars or {})
    # THE KERNEL TYPE INVENTORY — its own step, between the lexer and the
    # analyzer (Brian, 2026-09-15). `ENVZN.headers` is scanned off the TOKEN
    # STREAM for every declared type and its parameter list, and the parametric
    # ones are merged into `tables.parametric`.
    #
    # `setdefault`, so a LOCAL declaration always wins: the inventory answers
    # for the kernel, never over the module being compiled.
    #
    # Absent file ⇒ empty inventory ⇒ this is the kernel build itself, where
    # every type is local and `build_symbol_tables` has already recorded it.
    #
    # What this replaces: a hand-written `frozenset` of ten names, consulted to
    # decide whether `Array[T]` was a generic instantiation or a fixed-array
    # bound. The kernel declares 48 parametric types; the list named 10 and had
    # never included `Array`. Nothing could detect the drift, because nothing
    # compared the list to the kernel.
    # The inventory arrives scanned (by the driver, from `ENVZN.headers`): the
    # scan runs the lexer, and the analysis stage imports no other stage.
    for type_name, type_parameters in kernel_type_inventory.parametric.items():
        program.symbols.parametric.setdefault(type_name, list(type_parameters))
    # GROUP membership travels the same way. `GROUP Collectors` — the kernel's
    # own list of collection classes — was mirrored by hand into four separate
    # compiler frozensets, three of which had drifted from it (all three were
    # missing `OwnedList`). Asking the kernel is the fix; a copy that nothing
    # compares to its original will always eventually be wrong.
    program.symbols.kernel_groups = dict(kernel_type_inventory.groups)
    # Publish for the passes that need kernel facts but do not carry `tables`. On a
    # KERNEL build the inventory is derived from the kernel's own sources (the
    # driver's `inventory_from_program`), so the answer does not depend on whether
    # we happen to be compiling the declarer.
    from compiler.common import kernel_inventory

    # DEAD-CANDIDATE 2026-11-17 — the KERNEL-BUILD fallback that seeded groups,
    # supertypes and kinds from the program when the inventory arrived empty. The
    # driver now hands the kernel build `inventory_from_program(<its source>)`, the
    # same derivation a module build gets from the staged headers, so there is no
    # empty inventory to fill. The fallback also spelled each supertype `Iterator<T>`,
    # so a kernel build found 1 of the kernel's 5 iterator interfaces and 1 of
    # `Array`'s 4 descendants (experiment E3, kernel-headers-single-read-design.md).
    # Remove after a clean full-suite run.
    #     if not kernel_type_inventory.groups:
    #         kernel_type_inventory.groups = {
    #             group.name: list(group.qualified_members)   # as written
    #             for group in (getattr(program, "groups", None) or [])}
    #     # SUPERTYPES AND KINDS get the same kernel-build fallback as GROUPS above
    #     # (2026-09-16). Without it `descendants_of` / `interfaces_under` answer EMPTY
    #     # while compiling the kernel — the one module where every one of those types
    #     # is local — so a rule derived from the hierarchy would hold for every module
    #     # EXCEPT the kernel. That is the worst shape for a rule: true almost
    #     # everywhere, silently false where the types are declared.
    #     if not kernel_type_inventory.supers:
    #         supertypes_by_name: dict = {}
    #         kinds_by_name: dict = {}
    #         for class_declaration in (getattr(program, "classes", None) or []):
    #             # Each edge in its written spelling, arguments included, rendered from its ref.
    #             parent_ref = class_parent_ref(class_declaration)
    #             parent_names = [render_edge(parent_ref)] if parent_ref is not None else []
    #             parent_names += [render_edge(implemented)
    #                              for implemented in class_interface_refs(class_declaration)]
    #             # A root class (no EXTENDS, no IMPLEMENTS) has no supertype entry.
    #             if parent_names:
    #                 supertypes_by_name[class_declaration.name] = parent_names
    #             kinds_by_name[class_declaration.name] = "CLASS"
    #         for interface_declaration in (getattr(program, "interfaces", None) or []):
    #             extended_interfaces = interface_parent_refs(interface_declaration)
    #             # A root interface has no supertype entry.
    #             if extended_interfaces:
    #                 supertypes_by_name[interface_declaration.name] = [
    #                     render_edge(extended) for extended in extended_interfaces]
    #             kinds_by_name[interface_declaration.name] = "INTERFACE"
    #         kernel_type_inventory.supers = supertypes_by_name
    #         kernel_type_inventory.kinds = kinds_by_name
    kernel_inventory.set_active(kernel_type_inventory)
    # THE ARRAY SUBSTRATE SURFACE — same seam, same reason (Brian, 2026-09-15).
    # What may legally be called on a storage-shorthand receiver, read from the
    # substrate's own C++ headers instead of a hand-written list. Two candidate
    # homes because both build modes must answer: a MODULE build finds them
    # staged beside `ENVZN.headers` in `lib/`, a KERNEL build finds them in
    # `kernel/native/` (i.e. `kernel/build/../native`), which is where they are
    # authored. Empty from neither = "cannot answer", and the reader guards.
    # Without a headers path there is no kernel tree to look in for the second home.
    # DEAD-CANDIDATE 2026-11-08 — the scanned headers are the retired C++ templates
    # (common/kernel_inventory.py, the matching DEAD-CANDIDATE). An array's surface is
    # its NativeArray / NativeNdArray declaration; remove after a clean full run.
    #     kernel_inventory.set_active_array_substrate(kernel_inventory.scan_array_substrate(
    #         getattr(kernel_headers_path, "parent", None),
    #         (kernel_headers_path.parent.parent / "native")
    #         if getattr(kernel_headers_path, "parent", None) is not None else None,
    #     ))
    populate_cloneable(program.symbols, set(cloneable_builtin_names))
    # L1 type-identity hierarchy (DESIGN_QUEUE #12): attach the owned is-a /
    # implements view now that the class/interface tables are fully built. Pure
    # derived artifact — no diagnostic or emit reads it yet, so golden stays
    # byte-identical; it is the substrate the ~24 ad-hoc walkers migrate onto.
    program.symbols.hierarchy = build_type_hierarchy(program.symbols)

    # #30 Phase 4 (§6.2) — `--symbols-out`: project the symbol tables for the
    # editor. HERE, immediately after the tables are complete and before the
    # analyzer pipeline, so a module that fails analysis still exports what it
    # declared — a file with a type error is exactly when go-to-def is wanted.
    # Off unless the flag is passed; the writer never fails the build.
    if symbols_out_path:
        from compiler.analyze.symbol_json import dump as _dump_symbols

        _dump_symbols(program.symbols, symbols_out_path, dep_files=dependency_header_files)

    # ── Analyzer pipeline ────────────────────────────────────────────
    # Every diagnostic / analysis pass between symbol-table construction
    # and emit. The ordered pass list is built by `build_pipeline()`;
    # `run_pipeline` validates side-table ordering (requires/produces)
    # then runs each pass in order. The pass list in `build_pipeline()`
    # is the source of truth for ordering — see docs/ANALYZER_PIPELINE.md
    # and compiler/pass_registry.py.
    analysis_context = AnalysisCtx(
        dep_programs=dependency_programs,
        module_name=module_name,
        target=build_target,
        folder=module_folder,
        entry_point=entry_point_manifest,
        kernel_surface=kernel_surface,
        foreign_resolver=foreign_resolver,
        producer_source=producer_source,
        parse_source=parse_source,
    )

    # ── Lint front door (--lint; linter-design.md §4) ────────────────────
    # Lint mode runs the analyzer (core diagnostics + lint-only advisory
    # detectors) as a COLLECTING sink, then stops before emit. The manifest
    # `lint` block is resolved into per-code severity overrides; the cap is
    # enforced by LintBudgetExceeded, raised from the sink and caught here.
    if ces._ces and ces._ces.lint_mode:
        # severity_overrides were resolved right after the manifest loaded (so
        # parse-phase findings honour them too). A cap hit during analyze
        # raises LintBudgetExceeded; catch it so the summary still prints.
        try:
            run_pipeline(build_pipeline(lint=True), program, analysis_context)
        except ces.LintBudgetExceeded:
            pass  # cap reached; the capped finding is already recorded
        return AnalysisResult(analysis_context, lint_exit_code=ces._ces.print_lint_summary())

    # Serde plan Phase 11: every AUTO `serialize` / `reconstruct` body is written as
    # Envzn source and parsed in here, before run 1, so the analysis below checks it
    # as ordinary code (design §4.6, revised 2026-10-21).
    from compiler.analyze.auto_codec import synthesize as _synthesize_auto_codecs

    _synthesize_auto_codecs(program, program.symbols, parse_source)
    # Program-entry design §3: an options class's describe / load / forwarded and the
    # entry class's entryRun are written as Envzn source here, before run 1, too.
    from compiler.analyze.entry_options import synthesize as _synthesize_entry_options

    _synthesize_entry_options(program, entry_point_manifest, parse_source)
    # E9070 / E9071 held — the synthesis refuses a disagreement fatally (Phase 9 of
    # 11, step 4); a module with no options has none to disagree.
    from compiler.analyze.acceptance.proof import hold_module_rule

    hold_module_rule(program, "ENTRY_OPTIONS_AGREE")

    from compiler.analyze.templates import flip as template_flip

    # DEAD-CANDIDATE 2026-10-15 — #76 Phase 8: monomorphization is the only path
    # (Brian, 2026-10-15); the EV_MONO_EMIT switch is kept here, commented, in case
    # the default has to be adjusted. Everything below the RETURN is the retired
    # C++-template path, commented out under its own header.
    # if template_flip.enabled():
    # #76 Phase 6: run 1 is the resolution prefix; run 2, over the program with
    # its instances, is the analysis — and its program is what lowers.
    from compiler.analyze.pass_registry import resolution_prefix

    run_pipeline(resolution_prefix(build_pipeline()), program, analysis_context)
    # A format call's arguments become the FormatArgument constructions run 2
    # analyzes (format-argument-design §4); run 1 typed the receivers it needs.
    from compiler.analyze.format_calls import rewrite_format_calls
    from compiler.analyze.opaque_calls import rewrite_opaque_boundaries
    from compiler.analyze.templates import crossmodule as template_crossmodule

    rewrite_opaque_boundaries(program)
    rewrite_format_calls(
        program,
        template_crossmodule.dependency_templates(
            analysis_context.dep_programs if analysis_context is not None else None
        ).values(),
    )
    outcome = template_flip.instantiate(program, analysis_context, module_name=module_name)
    run_pipeline(
        build_pipeline(), outcome.program, template_flip.run_two_context(analysis_context, outcome)
    )
    # §6.7 / R14: this module's templates, analyzed over stand-in types — never emitted.
    template_flip.check_with_stand_ins(
        outcome,
        analysis_context,
        module_name=module_name,
        build_pipeline=build_pipeline,
        run_pipeline=run_pipeline,
    )
    return AnalysisResult(
        analysis_context,
        program=outcome.program,
        lowering_dep_programs=template_flip.lowering_dependencies(outcome, analysis_context),
    )

    # DEAD-CANDIDATE 2026-10-15 — #76 Phase 8: the C++-template path, unreachable
    # since monomorphization became the only path (the RETURN above). Its analysis
    # was one full run over the uninstantiated program; the EV_MONO_SHADOW recorder
    # and the EV_CFG_CROSSCHECK hook rode it. Remove after a clean full-suite run.
    # if os.environ.get("EV_MONO_SHADOW"):
    #     from compiler.analyze.templates import shadow as template_shadow
    #     template_shadow.record_run1(ces._ces)
    #     template_shadow.snapshot_for_prefix(program)
    # run_pipeline(build_pipeline(), program, analysis_context)

    # # #76 §6 monomorphization, in SHADOW (Phase 2 · 2f). COLLECT -> SUBSTITUTE ->
    # # AUGMENT -> run 2, all on a COPY of the program, so the instantiated classes
    # # are analyzed and then dropped: emit is untouched and golden stays
    # # byte-identical BY CONSTRUCTION, which is what §2 locks for v1. Env-gated and
    # # lazily imported on the same argument as the CFG cross-check below — run 2 is
    # # a full extra analyze (§6.4: "roughly doubles analyze"), and a verification
    # # nobody asked for should not be charged to every build. The four steps are
    # # named functions in analyze/templates/shadow.py (collect_template_uses →
    # # substitute_templates → augment_program_copy → run_second_analysis), and run 2
    # # reports into its own diagnostics sink, so nothing it finds is printed,
    # # counted toward this build, or reported twice (Phase 4 of 11, decision 2).
    # if os.environ.get("EV_MONO_SHADOW"):
    #     from compiler.analyze.templates import shadow as template_shadow
    #     template_shadow.maybe_record(program, analysis_context, build_pipeline=build_pipeline,
    #                               run_pipeline=run_pipeline,
    #                               module_name=module_name)

    # # IR transition Step 28 (shadow): cross-check the CFG's definite-return
    # # against the E1119 oracle. Env-gated (EV_CFG_CROSSCHECK) and lazily
    # # imported, so it is a no-op — and does not even load the cfg modules —
    # # on a normal compile. Records only; never raises. Keeps golden byte-identical.
    # if os.environ.get("EV_CFG_CROSSCHECK"):
    #     from compiler.analyze import cfg_crosscheck
    #     cfg_crosscheck.maybe_record(program, module_name=module_name)

    # return AnalysisResult(analysis_context)


# DEAD-CANDIDATE 2026-11-19 — no caller since gh #386 (a single file's entry is
# named by `--entry`, never inferred from a `start` method):
# def _is_entry_start(method) -> bool:
#     """True if `m` is a TaskStarter-shaped entry point: no-arg `start() RETURNS
#     STATUS`. Mirrors analyze_module's local predicate (the module-mode entry
#     check), reused here so single-file entry detection stays in lock-step."""
#     return (method.name == "start" and len(method.params) == 0
#             and method.return_type is not None and method.return_type.name == "STATUS")


from compiler.common.ast_nodes import EntryPoint  # noqa: E402  (gh #386: --entry)


def analyze_single_file(
    program: "Program",
    *,
    source_file: str = "",
    prod_build: bool = False,
    dependency_programs: "dict[str, Program]",
    kernel_surface,
    dependency_sidecars: "dict | None" = None,
    foreign_resolver=None,
    entry_class: "str | None" = None,
    kernel_type_inventory=None,
) -> "tuple[Program, dict[str, Program]]":
    """Full-pipeline analysis for a single file (`--single` / `--emit-cpp`),
    treating the file as a DEGENERATE MODULE (Bug #323).

    Single-file mode used to run the lightweight standalone `analyze()` — move/
    lock/iterator + entry checks only, no type/name resolution — so every other
    analyzer diagnostic (E2051 undefined-variable, E6065 method-not-on-type, …)
    silently fell through to `build_ir`'s generic E9039 crash. This runs the
    SAME `build_symbol_tables` -> `run_pipeline(build_pipeline())` path as
    `compile_module`, so single-file mode is now a first-class citizen of the
    canonical analyzer. Custom surface is only what a manifest / entrypoint.json
    would otherwise supply: kernel-only deps, a synthesized module name / target
    / folder, and no entrypoint.json (a single file can't declare deps and has
    no separate entry manifest). Returns the program to lower — the file plus the
    instances it needs — and the dependency programs for the emit dispatcher.
    """
    # #5 build-mode: resolve `WHEN Build IS …` before analysis (posture = -prod).
    resolve_build_conditionals(program, release=prod_build)
    # Kernel-only deps: a single file can't declare dependencies, but kernel
    # singletons (`System`, `Math`, `printline`, …) must resolve at TYPING time
    # — the kernel is folded into build_symbol_tables so their VarRefs acquire a
    # resolved type in `expr_types` (evir's build_ir consumes expr_types up
    # front). `type_program` reads dep visibility only through the SymbolTables.
    # The driver loads that kernel program (`staged_kernel`)
    # and passes it in as `dependency_programs`.
    # Symbol tables + hierarchy — same prelude compile_module runs before the
    # pipeline (the pipeline's expr_typing pass then builds expr_types).
    # E9049: a single file still opens with its MODULE line, and its types belong
    # to that module — so the symbol table records them under it, exactly as a
    # module build records its own (before this, a single file's classes were
    # recorded under "", and every id minted from them had no module).
    require_module_line(program, source_file or getattr(program, "source_file", "") or "")
    program.symbols = build_symbol_tables(
        program, dep_programs=dependency_programs, current_module=program.module_name or ""
    )
    if kernel_type_inventory is not None:
        # The staged kernel's inventory, published as analyze_program publishes it. A
        # single file never had it, so every kernel-group question (`String` is always
        # present, gh #582) answered EMPTY here and the file was judged by different
        # rules than the same class in a module.
        program.symbols.kernel_groups = dict(kernel_type_inventory.groups)
        from compiler.common import kernel_inventory

        kernel_inventory.set_active(kernel_type_inventory)
    # gh #489: the dependency BODIES, exactly as `analyze_module` hands them over —
    # without them the memory-safety walk cannot follow a borrow into the kernel and
    # falls back to a weaker rule. Loaded by the driver
    # (`kernel_sidecars_for_single_file`); None when no kernel is staged.
    if dependency_sidecars is not None:
        program.dep_sidecars = dependency_sidecars
        program.symbols.dep_sidecars = dict(dependency_sidecars)
    populate_cloneable(program.symbols, set(_CLONEABLE_BUILTINS))
    program.symbols.hierarchy = build_type_hierarchy(program.symbols)
    # Synthesize the degenerate-module context. A single file has no manifest, so
    # `--entry <Class>` names its entry and makes it an executable; without it the
    # file is class definitions only (target library, compile-only .o) — the
    # `no_start` path. Nothing is inferred from a `start` method (gh #386, Brian).
    has_entry = entry_class is not None
    # DEAD-CANDIDATE 2026-11-19 — the `start`-method inference (gh #386):
    #     has_entry = any(_is_entry_start(method) for class_declaration in program.classes
    #                     for method in class_declaration.methods)
    program.no_start = not has_entry  # type: ignore[attr-defined]  # dynamic Program attr (read via getattr in emit())
    # A program built in memory has no source path: it is named `main` and
    # rooted at the working directory.
    source_path = source_file or getattr(program, "source_file", "") or ""
    module_name = (
        getattr(program, "module_name", None)
        or (Path(source_path).stem if source_path else "")
        or "main"
    )
    analysis_context = AnalysisCtx(
        dep_programs=dependency_programs,
        module_name=module_name,
        # No entry point means class definitions only: compiled, never linked.
        target="executable" if has_entry else "shared_library",
        folder=Path(source_path).parent if source_path else Path("."),
        # `--entry` stands in for the manifest's entrypoint: the named class gets
        # the same checks a module's does (E9036 / E9037 / E9069).
        entry_point=EntryPoint(entry_class) if entry_class is not None else None,
        kernel_surface=kernel_surface,
        # The FOREIGN BINDs a kernel template instance calls (ArrayIterator's
        # `ev_convert_u64_to_i64`), found as a module build finds them.
        foreign_resolver=foreign_resolver,
    )
    # As a module build: run 1 types the receivers the format rewrite reads,
    # then the full run analyzes the FormatArgument constructions it wrote.
    from compiler.analyze.pass_registry import resolution_prefix
    from compiler.analyze.format_calls import rewrite_format_calls
    from compiler.analyze.templates import crossmodule as template_crossmodule

    run_pipeline(resolution_prefix(build_pipeline()), program, analysis_context)
    from compiler.analyze.opaque_calls import rewrite_opaque_boundaries

    rewrite_opaque_boundaries(program)
    rewrite_format_calls(
        program, template_crossmodule.dependency_templates(dependency_programs).values()
    )
    # Then instantiated, as a module is: a dependency's generic methods
    # (`opaque[T]->wrap`, routed to `Opaque.wrap[T]`) emit no C++ of their own, so
    # a single file that calls one needs its instance (Brian, 2026-10-29).
    from compiler.analyze.templates import flip as template_flip

    outcome = template_flip.instantiate(program, analysis_context, module_name=module_name)
    run_pipeline(
        build_pipeline(), outcome.program, template_flip.run_two_context(analysis_context, outcome)
    )
    template_flip.check_with_stand_ins(
        outcome,
        analysis_context,
        module_name=module_name,
        build_pipeline=build_pipeline,
        run_pipeline=run_pipeline,
    )
    lowering = template_flip.lowering_dependencies(outcome, analysis_context)
    return outcome.program, (lowering if lowering is not None else dependency_programs)
