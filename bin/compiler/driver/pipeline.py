# compiler/driver/pipeline.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""`run_stages` — a module or kernel build as one readable sequence of stages:
analyze → finish the build request → reject a program with errors → lower once,
verify, certify → render and write the artifact units (the kernel's per-class
headers, or a module's `.cpp` and `.hpp`).

The module path and the kernel go through the same call. Parsing and the
build-request work that runs BEFORE analysis (manifests, dependencies, sidecars)
happen in `driver/module_build.compile_module`. Every stage runs in the order it
always has, so every diagnostic still appears in the order it always did.

A single file (`--single`, `--emit-cpp`) does not come through `run_stages`: it
is analyzed differently (`analyze_single_file`), then lowered and rendered by
`lower_and_render_source`, which uses the same lowering, verify and emit drivers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

from dataclasses import dataclass, field
from pathlib import Path

from compiler.common import ces
from compiler.analyze.driver import analyze_program
from compiler.driver.build_request import (
    BuildRequest,
    FinishedBuildRequest,
    finish_build_request_after_analysis,
)
from compiler.driver.build_targets import (
    kernel_build_target,
    module_header_target,
    module_source_target,
)
from compiler.driver.buildinfo import _write_kernel_buildinfo
from compiler.driver.build_targets import _module_source_file_for_line_directives
from compiler.driver.emit_target import emit_bodies as resolved_emit_bodies
from compiler.driver.sidecars import resolve_emit_evir


@dataclass(frozen=True)
class BuildOutcome:
    """How `run_stages` ended; `compile_module` turns it into today's exit behaviour."""

    kind: str  # "emitted" | "lint_finished" | "rejected"
    finished_build_request: "FinishedBuildRequest | None" = None
    lint_exit_code: "int | None" = None  # set for "lint_finished"
    error_count: int = 0  # set for "rejected"
    program: "Program | None" = None  # the program analyzed (and lowered)
    instance_sources: list = field(default_factory=list)  # template instance `.cpp` units
    # …and the directory every instance unit was written to, header-only ones
    # included: a module whose instances are all INTERFACES compiles no instance
    # `.cpp`, yet its own `.cpp` includes their headers (objectIteratorSmoke).
    instance_directory: "Path | None" = None


def run_stages(program, build_request: BuildRequest, analysis_arguments: dict) -> BuildOutcome:
    """Does:    runs a module or kernel build's stages over its merged, parsed program:
             analyze, finish the build request, stop on errors, then lower, verify,
             certify and write the artifact units.
    When:    driver/module_build.compile_module, once parsing and the pre-analysis
             build-request work are done.
    Expects: program: the merged, parsed Program. build_request: the BuildRequest.
             analysis_arguments: the keyword arguments for analyze_program, including
             `dependency_sidecars`.
    Returns: a BuildOutcome: "lint_finished" with the lint exit code when lint mode
             stops after analysis; "rejected" with the error count when the program has
             errors; otherwise "emitted", with the program lowered (the one carrying
             its template instances under `EV_MONO_EMIT`) and the
             instance sources and directory.
    Mutates: the file system, through the stages that write the units.
    Fails:   returns a "rejected" outcome, emitting nothing, when the CES engine has
             counted any error (the stop-before-emit guard).
    Errors:  none of its own; diagnostics from analysis, from
             finish_build_request_after_analysis (E9052) and from lowering (E9039)
             propagate.
    """
    # Analyze: symbol tables, run 1 (the rule passes), run 2 (the template shadow).
    analysis_result = analyze_program(program, **analysis_arguments)
    # Under `EV_MONO_EMIT` the analysis hands back the program WITH its template
    # instances; that is the one lowered and emitted.
    if analysis_result.program is not None:
        program = analysis_result.program
    # Lint mode stops after analysis by design; the caller owns the exit.
    if analysis_result.lint_exit_code is not None:
        return BuildOutcome("lint_finished", lint_exit_code=analysis_result.lint_exit_code)

    # The build-request work that sits between analysis and lowering. It may
    # report its own located diagnostics (E9052), in the same order as before.
    finished_build_request = finish_build_request_after_analysis(build_request)

    # A program with errors never reaches lowering; the developer already has the
    # located diagnostics (the stop-before-emit guard).
    if ces._ces and ces._ces.error_count > 0:
        return BuildOutcome(
            "rejected",
            finished_build_request=finished_build_request,
            error_count=ces._ces.error_count,
        )

    # The bootstrap kernel renders one header per class; every other build
    # renders one `.cpp` and one `.hpp`.
    if finished_build_request.is_bootstrap_kernel:
        instance_sources, instance_directory = _lower_and_emit_kernel(
            program, build_request, finished_build_request
        )
    else:
        instance_sources, instance_directory = _lower_and_emit_module(
            program,
            build_request,
            finished_build_request,
            lowering_dep_programs=analysis_result.lowering_dep_programs,
            dependency_sidecars=analysis_arguments.get("dependency_sidecars") or {},
        )
    return BuildOutcome(
        "emitted",
        finished_build_request=finished_build_request,
        program=program,
        instance_sources=instance_sources,
        instance_directory=instance_directory,
    )


def _lower_and_emit_kernel(
    program, build_request: BuildRequest, finished_build_request: FinishedBuildRequest
) -> "tuple[list, Path | None]":
    """Does:    lowers the bootstrap kernel once, verifies and certifies it, then renders
             and writes its per-class headers in include order, checks the CONVERSIONS
             header order, and writes the kernel's buildinfo.
    When:    run_stages, when the build request is the bootstrap kernel.
    Expects: program: the analyzed kernel Program. build_request: its BuildRequest.
             finished_build_request: the request finished after analysis, giving the
             output directory and kernel paths.
    Returns: (the compiled instance and raw-thread entry `.cpp` paths, the directory
             of the last instance unit written, or None when there is none).
    Mutates: the file system: the headers and instance units under the output
             directory, the `.evir` sidecar when the target names one, and the kernel
             buildinfo.
    Fails:   never.
    Errors:  none of its own; E9039 from lower_and_verify, fatal, so the build fails;
             _check_emitted_conversion_order reports E9039 (and continues) for a
             CONVERSIONS host emitted before one whose operator it calls. Rendering
             runs outside the E9039 guard, as it always has.
    """
    output_directory = finished_build_request.output_directory

    # When compiling the bootstrap kernel, emit one `EV_<name>.hpp`
    # per kernel class (auto-discovered from `program.classes`) plus the
    # three bulk emits — enums, interfaces, error closure. Hand-written
    # `ENVZN.hpp` `#include`s these mid-namespace. See `kernel_emit.py`
    # for the singleton-rename rule, the Error closure walk, and the
    # interfaces forward-declaration logic.
    # Lower once, verify, certify — the same sequence as a module — then
    # render the kernel's headers from that EvIR and write them IN ORDER.
    # Rendering stays outside the E9039 guard, as it always has.
    from compiler.driver.lowering_sequence import lower_and_verify
    from compiler.cxx_emit.driver import emit_kernel, write_artifact_unit
    from compiler.cxx_emit.kernel_headers import kernel_include_order
    from compiler.driver.kernel_header_checks import _check_emitted_conversion_order

    # `output_directory` (NOT kernel_dir) is where the emitted headers go — for a
    # split kernel that is `build/`. `kernel_root` stays the module root, because
    # the manifest and the provenance commit walk are anchored there.
    kernel_target = kernel_build_target(
        output_directory,
        prod_build=build_request.prod_build,
        no_inline=build_request.no_inline,
        debug_build=build_request.debug_build,
    )
    kernel_evir = lower_and_verify(program, build_request.dep_programs, kernel_target)
    instance_sources: list = []
    instance_directory = None
    for unit in emit_kernel(
        kernel_evir, program, output_directory, foreign_meta=build_request.manifest.foreign
    ):
        write_artifact_unit(unit, unit.render_text())
        if unit.kind in ("instance_cpp", "instance_hpp"):  # template instances
            instance_directory = (unit.output_root / unit.relative_path).parent
        # The raw thread's C entry compiles beside the instance units.
        if unit.compiles and unit.kind in ("instance_cpp", "entry_cpp"):
            instance_sources.append(unit.output_root / unit.relative_path)
    # Reads the CONVERSIONS headers just written, so it runs after the units. The
    # order is the kernel's own classes' (no instance, no generic).
    from compiler.cxx_emit.instances import kernel_view

    _check_emitted_conversion_order(
        out_dir=output_directory,
        program=kernel_view(program),
        order=kernel_include_order(kernel_view(program)),
    )
    # Provenance, not emission — written by the driver, not the emitter.
    _write_kernel_buildinfo(output_directory, finished_build_request.kernel_paths.root)
    return instance_sources, instance_directory


def _lower_and_emit_module(
    program,
    build_request: BuildRequest,
    finished_build_request: FinishedBuildRequest,
    *,
    lowering_dep_programs: "dict | None" = None,
    dependency_sidecars: "dict | None" = None,
) -> "tuple[list, Path | None]":
    """Does:    lowers the module once, verifies and certifies it, then renders and writes
             its `.cpp`, `.hpp` and template instance units.
    When:    run_stages, for every build that is not the bootstrap kernel.
    Expects: program: the analyzed Program. build_request: its BuildRequest.
             finished_build_request: the request finished after analysis.
             lowering_dep_programs: dependency signatures re-pointed at this module's
             instances (`flip.instantiate`), or None to use the
             request's dep_programs. dependency_sidecars: dependency name ->
             SidecarIndex, read for an executable's dispatch plan, or None.
    Returns: (the compiled instance `.cpp` paths, the directory of the last instance
             unit written, or None when there is none).
    Mutates: the file system: the `.cpp` (written before the `.hpp` renders, so a header
             that fails still leaves the source on disk), the `.hpp`, the `.evir`
             sidecar when one is wanted, and the instance units.
    Fails:   never.
    Errors:  none of its own; E9039, fatal, so the build fails, when lowering, the
             dispatch plan or a render raises; each render runs under the guard and
             each write outside it.
    """
    # Read often enough below that a local name is clearer than the chain.
    manifest = build_request.manifest
    output_directory = finished_build_request.output_directory

    # Lower ONCE, verify, certify — then render the `.cpp` and `.hpp` from that
    # one EvIR. The `.cpp` is WRITTEN before the `.hpp` is rendered, so a header
    # that fails to render still leaves the source file on disk. Each render runs
    # under the E9039 guard; each write runs outside it, as it always has.
    header_path = output_directory / f"{manifest.name}.hpp"
    # The bootstrap kernel never gets here: its `.cpp` is hand-written
    # (native/ENVZN.cpp) and `_lower_and_emit_kernel` renders its headers.
    from compiler.driver.lowering_sequence import lower_and_verify
    from compiler.driver.stage_guard import lowering_guard
    from compiler.cxx_emit.driver import emit_module, write_artifact_unit

    # Only a module with a manifest `foreign` block names C headers to include.
    module_foreign_headers = (
        getattr(manifest.foreign, "headers", None) if manifest.foreign else None
    )
    source_target = module_source_target(
        program,
        manifest.name,
        build_request.dep_names,
        finished_build_request.native_headers,
        prod_build=build_request.prod_build,
        no_inline=build_request.no_inline,
        # `None` suppresses the sidecar write. A library always gets one; an
        # executable's is optional because nobody links against it — see
        # `resolve_emit_evir`.
        evir_out=(
            str(output_directory / f"{manifest.name}.evir")
            if resolve_emit_evir(
                build_request.emit_evir, build_request.prod_build, manifest.target == "executable"
            )
            else None
        ),
        entry_point=build_request.entry_point,
        foreign_headers=module_foreign_headers,
        debug_build=build_request.debug_build,
        thread_stack_bytes=manifest.thread_stack_bytes,
        manifest_target=manifest.target,
    )
    header_target = module_header_target(
        program,
        manifest.name,
        build_request.dep_names,
        finished_build_request.native_headers,
        prod_build=build_request.prod_build,
        no_inline=build_request.no_inline,
        foreign_headers=module_foreign_headers,
        debug_build=build_request.debug_build,
    )
    # Lower against the dependency signatures re-pointed at this
    # module's instances, when the flag built them (`flip.instantiate`).
    lowering_deps = lowering_dep_programs or build_request.dep_programs
    module_evir = lower_and_verify(program, lowering_deps, source_target)
    target_by_unit_kind = {"cpp": source_target, "hpp": header_target}
    # The paths are the ones compile_module has always written: for every
    # reachable build they equal the unit's output_root / relative_path.
    path_by_unit_kind = {"cpp": finished_build_request.source_path, "hpp": header_path}
    instance_sources: list = []
    instance_directory = None
    # An executable DEFINES every lens dispatcher over its closed world: its own
    # module and each module in its transitive sidecar closure. A library only
    # declares them.
    dispatch_plan = None
    if manifest.target == "executable":
        from compiler.verify.dispatch_plan import plan_for_executable

        with lowering_guard(program, source_target):
            dispatch_plan = plan_for_executable(
                [
                    module_evir.root,
                    *(sidecar.root() for _, sidecar in sorted((dependency_sidecars or {}).items())),
                ]
            )
    for unit in emit_module(
        module_evir,
        source_target,
        header_target,
        output_directory=output_directory,
        dispatch_plan=dispatch_plan,
    ):
        with lowering_guard(program, target_by_unit_kind.get(unit.kind, source_target)):
            unit_text = unit.render_text()
        # A template instance's unit is written where it says.
        write_artifact_unit(unit, unit_text, path_by_unit_kind.get(unit.kind))
        if unit.kind in ("instance_cpp", "instance_hpp"):
            instance_directory = (unit.output_root / unit.relative_path).parent
        if unit.compiles and unit.kind == "instance_cpp":
            instance_sources.append(unit.output_root / unit.relative_path)
    return instance_sources, instance_directory


def lower_and_render_source(
    program,
    dep_programs=None,
    prod_build=False,
    source_label="",
    no_inline=False,
    debug_build=False,
    output_directory: "Path | None" = None,
    dependency_sidecars: "dict | None" = None,
    entry_class: "str | None" = None,
):
    """Does:    lowers a single file once, verifies it, then renders its `.cpp` and writes
             its template instance units: the same sequence a module build runs.
    When:    driver/single_file.compile_file (`--single` / `--emit-cpp`); also
             tests/test_passes.py and tests/test_debug_dump_lowering.py.
    Expects: program: the analyzed Program. dep_programs: dependency Programs by name,
             or None. prod_build, no_inline, debug_build: build flags. source_label: the
             module name when the program carries none ("main" when both are empty).
             output_directory: where instance units go, or None for ".".
             dependency_sidecars: the executable's world, or None to read the staged
             kernel sidecars. entry_class: the `--entry` class, or None.
    Returns: (the `.cpp` text, the compiled instance `.cpp` paths, the directory of the
             last instance unit written, or None). The caller writes the `.cpp`.
    Mutates: the file system: the instance units under the output directory.
    Fails:   never.
    Errors:  none of its own; E9039, fatal, so the build fails, when lowering, the
             dispatch plan or a render raises.

    A single file is an executable exactly when `entry_class` names its entry class
    (the entry is named, never inferred from a `start` method) and the
    program is not marked `no_start`; otherwise it is class definitions only. A single
    file that uses a kernel template (`Array[int32]`) has that template's instances,
    and each is a unit of its own, written under `output_directory` as a module build
    writes them: their `.cpp`s are compiled beside the file's, and the
    directory holding their headers is an include path.
    """
    from compiler.driver.lowering_sequence import lower_and_verify
    from compiler.driver.stage_guard import lowering_guard
    from compiler.cxx_emit.driver import emit_module, write_artifact_unit
    from compiler.evir.module import BuildTarget

    # A single file is an executable exactly when `--entry` names its entry class
    # (the entry is named, never inferred from a `start` method);
    # otherwise it is class definitions only, compiled to an object, not linked.
    is_executable = entry_class is not None and not getattr(program, "no_start", False)
    module_name = getattr(program, "module_name", None) or source_label or "main"
    single_file_target = BuildTarget(
        module_name,
        single_file=True,
        source_file=_module_source_file_for_line_directives(program),
        emit_line_directives=True,
        is_executable=is_executable,
        entry_class=entry_class if is_executable else None,
        dep_names=tuple((dep_programs or {}).keys()),
        prod_build=prod_build,
        debug_build=debug_build,
        no_inline=no_inline,
        emit_bodies=resolved_emit_bodies(),
    )
    single_file_evir = lower_and_verify(program, dep_programs, single_file_target)
    # A single file has no header; its own unit is the `.cpp`, which the caller writes.
    # Any other unit is a template instance's, written here.
    source_text = ""
    instance_sources: list = []
    instance_directory = None
    # A single file's world is itself and the kernel, the one module it can
    # depend on. The executable defines the kernel's dispatchers, so its world reads
    # the staged kernel sidecar even when the caller passed none.
    dispatch_plan = None
    if is_executable:
        from compiler.driver.kernel_paths import kernel_sidecars_for_single_file
        from compiler.verify.dispatch_plan import plan_for_executable

        world_sidecars = (
            dependency_sidecars
            if dependency_sidecars is not None
            else kernel_sidecars_for_single_file()
        )
        with lowering_guard(program, single_file_target):
            dispatch_plan = plan_for_executable(
                [
                    single_file_evir.root,
                    *(sidecar.root() for _, sidecar in sorted((world_sidecars or {}).items())),
                ]
            )
    for unit in emit_module(
        single_file_evir,
        single_file_target,
        None,
        output_directory=output_directory or Path("."),
        dispatch_plan=dispatch_plan,
    ):
        with lowering_guard(program, single_file_target):
            unit_text = unit.render_text()
        if unit.kind == "cpp":
            source_text = unit_text
            continue
        write_artifact_unit(unit, unit_text)
        if unit.kind in ("instance_cpp", "instance_hpp"):
            instance_directory = (unit.output_root / unit.relative_path).parent
        if unit.compiles and unit.kind == "instance_cpp":
            instance_sources.append(unit.output_root / unit.relative_path)
    return source_text, instance_sources, instance_directory
