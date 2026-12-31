# compiler/analyze/driver.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The analysis stage's driver: one merged Program in, an analyzed Program out.

Runs, in order: the symbol tables and everything seeded from the kernel inventory
(the analysis prelude), `--symbols-out`, run 1 of the analyzer pipeline (the
resolution prefix), the opaque-boundary and format-call rewrites, template
instantiation (`templates/flip`), run 2 over the program with its instances — the
analysis, whose program is the one that lowers — and the stand-in check of this
module's templates. Lint mode is a returned outcome, not a process exit: the caller
decides to stop. It imports nothing from driver/.

`analyze_single_file` is the analysis a single file gets (`--single`,
`--emit-cpp`): the same pipeline, over the file as a degenerate module."""

from __future__ import annotations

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

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


@dataclass(frozen=True)
class AnalysisResult:
    """What the analysis stage hands back. `lint_exit_code` is set only when the
    build ran in lint mode: the caller stops there and exits with it."""

    analysis_context: AnalysisCtx
    lint_exit_code: "int | None" = None
    # The program the build lowers is the AUGMENTED one — the module plus its
    # template instances (monomorphization is the only path). None: the program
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
    """Does:    runs the whole analysis stage over a module's merged Program, analyzing it in place
             (symbol tables, expression types and the analyzer's facts all land on it), and
             instantiates its templates.
    When:    driver/pipeline.py, once per module build, after parse and before lowering.
    Expects: program: the module's merged Program. module_name, build_target, module_folder,
             entry_point_manifest: the manifest's facts. dependency_programs, dependency_sidecars,
             dependency_header_files: the dependencies' Programs, `.evir` sidecars and header paths.
             kernel_headers_path, kernel_type_inventory, kernel_surface: the staged kernel's facts,
             the inventory already scanned by the driver. symbols_out_path: the `--symbols-out`
             path, or empty for none. cloneable_builtin_names: the built-in cloneable types.
             build_pipeline: the pass-list builder. foreign_resolver, producer_source, parse_source:
             optional hooks for FOREIGN BINDs, the producing source and parsing synthesized Envzn.
    Returns: an AnalysisResult. In lint mode only `lint_exit_code` is set and nothing is
             instantiated; otherwise `program` is the module plus its template instances, the one to
             lower, and `lowering_dep_programs` the dependencies to lower against.
    Mutates: program: dep_sidecars, symbols (with parametric, kernel_groups, hierarchy, cloneable),
             the AUTO codec and entry-option methods synthesized into it, module_rules_held, and
             everything the pipeline writes. The process-wide active kernel inventory. The
             `--symbols-out` file when asked for.
    Fails:   a lint run that reaches its cap stops early and still returns the summary's exit code.
    Errors:  none of its own; every diagnostic of every analyzer pass, the synthesis passes and the
             template instantiation propagates (E9070 and E9071 among them).
    """
    # Build the SymbolTables snapshot once the dep programs are known. The
    # analyzer passes (expression typing, receiver-class resolution,
    # branch-aware move tracking) consume it rather than rebuilding scattered
    # lookups. It is attached to `program` so a pass can reach it via
    # `getattr(program, "symbols", None)` without changing every call
    # signature; a validator that works without it is unaffected.
    # Hand the collected sidecars to build_ir. ON THE PROGRAM, matching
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
    # analyzer. `ENVZN.headers` is scanned off the TOKEN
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

    kernel_inventory.set_active(kernel_type_inventory)
    populate_cloneable(program.symbols, set(cloneable_builtin_names))
    # The type-identity hierarchy: attach the owned is-a / implements view now
    # that the class/interface tables are fully built. A pure derived artifact,
    # the one place an is-a question is answered.
    program.symbols.hierarchy = build_type_hierarchy(program.symbols)

    # `--symbols-out`: project the symbol tables for the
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
    # is the source of truth for ordering — see analyze/pass_registry.py.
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

    # ── Lint front door (--lint) ─────────────────────────────────────────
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

    # Every AUTO `serialize` / `reconstruct` body is written as
    # Envzn source and parsed in here, before run 1, so the analysis below checks it
    # as ordinary code.
    from compiler.analyze.auto_codec import synthesize as _synthesize_auto_codecs

    _synthesize_auto_codecs(program, program.symbols, parse_source)
    # An options class's describe / load / forwarded and the
    # entry class's entryRun are written as Envzn source here, before run 1, too.
    from compiler.analyze.entry_options import synthesize as _synthesize_entry_options

    _synthesize_entry_options(program, entry_point_manifest, parse_source)
    # E9070 / E9071 held — the synthesis refuses a disagreement fatally; a module
    # with no options has none to disagree.
    from compiler.analyze.acceptance.proof import hold_module_rule

    hold_module_rule(program, "ENTRY_OPTIONS_AGREE")

    from compiler.analyze.templates import flip as template_flip

    # Run 1 is the resolution prefix; run 2, over the program with its instances, is the
    # analysis — and its program is what lowers.
    # A FOREIGN Dictionary return is written out as the statements that build it
    # (I.N(h.xi)), once, before run 1: its CREATE is a use COLLECT reads, and a call
    # that is not a whole initializer is reported here (E2202), not once per run.
    from compiler.analyze.foreign_marshal import expand_foreign_dictionary_returns

    expand_foreign_dictionary_returns(program)
    from compiler.analyze.pass_registry import resolution_prefix

    run_pipeline(resolution_prefix(build_pipeline()), program, analysis_context)
    # A format call's arguments become the FormatArgument constructions run 2
    # analyzes; run 1 typed the receivers it needs.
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
    # This module's templates, analyzed over stand-in types — never emitted.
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


from compiler.common.ast_nodes import EntryPoint  # noqa: E402  (for --entry)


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
    """Does:    runs the full analysis pipeline over a single file, treating it as a DEGENERATE
             MODULE, and instantiates the templates it needs.
    When:    driver/single_file.py, for `--single` / `--emit-cpp`; tests/test_type_id_module.py.
    Expects: program: the parsed file. source_file: its path, or "" for a program built in memory.
             prod_build: True under -prod, which decides `WHEN Build IS ...`. dependency_programs:
             the staged kernel's Program, the only dependency a single file has. kernel_surface: the
             kernel's surface. dependency_sidecars: the kernel's `.evir` bodies, or None when none
             is staged. foreign_resolver: finds the FOREIGN BINDs a kernel template instance calls.
             entry_class: the `--entry` class, or None for a library of class definitions.
             kernel_type_inventory: the staged kernel's inventory, or None.
    Returns: the program to lower (the file plus the instances it needs) and the dependency programs
             to lower against, which are `dependency_programs` when instantiation re-pointed none.
    Mutates: program: build conditionals resolved, symbols (with kernel_groups, cloneable,
             hierarchy), dep_sidecars, no_start, and everything the pipeline writes. The
             process-wide active kernel inventory when one is given.
    Fails:   never.
    Errors:  none of its own; E9049 from require_module_line and every analyzer pass's diagnostic
             propagate.

    Single-file mode used to run the lightweight standalone `analyze()` — move/
    lock/iterator + entry checks only, no type/name resolution — so every other
    analyzer diagnostic (E2051 undefined-variable, E6065 method-not-on-type, …)
    silently fell through to `build_ir`'s generic E9039 crash. This runs the
    SAME `build_symbol_tables` -> `run_pipeline(build_pipeline())` path as
    `compile_module`, so single-file mode is now a first-class citizen of the
    canonical analyzer. Custom surface is only what a manifest / entrypoint.json
    would otherwise supply: kernel-only deps, a synthesized module name / target
    / folder, and no entrypoint.json (a single file can't declare deps and has
    no separate entry manifest).
    """
    # Build mode: resolve `WHEN Build IS …` before analysis (posture = -prod).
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
        # present) answered EMPTY here and the file was judged by different
        # rules than the same class in a module.
        program.symbols.kernel_groups = dict(kernel_type_inventory.groups)
        from compiler.common import kernel_inventory

        kernel_inventory.set_active(kernel_type_inventory)
    # The dependency BODIES, exactly as `analyze_module` hands them over —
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
    # `no_start` path. Nothing is inferred from a `start` method.
    has_entry = entry_class is not None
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

    # A FOREIGN Dictionary return is written out as the statements that build it
    # (I.N(h.xi)), once, before run 1: its CREATE is a use COLLECT reads, and a call
    # that is not a whole initializer is reported here (E2202), not once per run.
    from compiler.analyze.foreign_marshal import expand_foreign_dictionary_returns

    expand_foreign_dictionary_returns(program)

    run_pipeline(resolution_prefix(build_pipeline()), program, analysis_context)
    from compiler.analyze.opaque_calls import rewrite_opaque_boundaries

    rewrite_opaque_boundaries(program)
    rewrite_format_calls(
        program, template_crossmodule.dependency_templates(dependency_programs).values()
    )
    # Then instantiated, as a module is: a dependency's generic methods
    # (`opaque[T]->wrap`, routed to `Opaque.wrap[T]`) emit no C++ of their own, so
    # a single file that calls one needs its instance.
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
