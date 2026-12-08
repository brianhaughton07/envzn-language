# compiler/driver/single_file.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""`compile_file` — the `--single` entry point: one `.ev` file, parsed without
the module file-organisation rules, analyzed as a degenerate module
(`analyze/driver.analyze_single_file`), then lowered and rendered by
`driver/pipeline.lower_and_render_source`, and published as `<stem>.plan.json`.

Moved here from `compiler/module_driver.py`, which Phase 5 of 11 of the compiler
stage restructure retired."""

from __future__ import annotations

import sys
from pathlib import Path

from compiler.common import ces
from compiler.driver.kernel_paths import (
    find_kernel_dir,
    kernel_paths,
    kernel_sidecars_for_single_file,
    set_building_kernel,
    staged_kernel,
)
from compiler.parse.tokens import tokenize
from compiler.parse.parser import parse
from compiler.parse.driver import _report_parse_escape, _syntax_error_location
from compiler.analyze.driver import analyze_single_file
from compiler.driver.build_plan import _write_single_plan
from compiler.driver.foreign_resolution import dependency_foreign_resolver
from compiler.driver.pipeline import lower_and_render_source


def compile_file(
    ev_path: str,
    prod_build: bool = False,
    no_inline: bool = False,
    debug_build: bool = False,
    no_clang_char_warnings: bool = False,
    emit_only: bool = False,
    dep_bodies: bool = True,
    entry_class: "str | None" = None,
) -> None:
    """Public entry — `--single` mode single-file build (stage examples).

    `--emit-only` stops after the emit and the plan, exactly as module mode does.
    Single mode used to ignore it and compile regardless, which made it the one
    entry point a build system could not drive: it always did the back half
    itself, constructing its own clang line from `_CXX`, `_BASE_CXXFLAGS` and
    `kernel_paths` — the flag construction the plan exists to remove.

    It publishes `<stem>.plan.json`, not `module_plan.json`: several `.ev` files
    can share a directory in single mode, and one plan per directory would have
    them overwrite each other. The plan's SHAPE is identical, so epm and make
    drive a single file with no machinery they do not already have — and when
    `--single` emits `.ll` instead of `.cpp`, only the unit's `lang` changes."""
    source_text = Path(ev_path).read_text()
    # P1a: absolute path so `#line` directives + CES diagnostics are
    # editor-clickable from the terminal.
    absolute_source_path = str(Path(ev_path).resolve())
    tokens = tokenize(source_text, source_file=absolute_source_path)
    # --single mode: the §17 module file-org rules (one-class-per-file,
    # interfaces.ev / enums.ev / structs.ev grouping) don't apply — single-
    # file mode is for stage examples and ad-hoc smokes that mix CLASS /
    # ENUM in one file. The parser skips placement checks when single_file_mode
    # is True.
    try:
        program = parse(tokens, source_file=absolute_source_path, single_file_mode=True)
    except SyntaxError as syntax_error:
        # Bug #79: parser grammar mismatch → clean located error, not a traceback.
        # #30 Phase 2: same escape hatch as the module path
        # (parse/driver.parse_source_files) — E1032.
        error_line, error_column = _syntax_error_location(syntax_error)
        _report_parse_escape(absolute_source_path, error_line, error_column, syntax_error)
    # Full-pipeline analysis over the single file as a degenerate module — the
    # SAME analyzer compile_module runs, so every diagnostic (E2051, E6065, …)
    # fires here too (Bug #323). Loads the kernel dep, builds symbols/expr_types,
    # and runs build_pipeline(). Shared with the `--emit-cpp` entry path.
    # The staged kernel, parsed once (`staged_kernel`): its Program is the single
    # file's one dependency, and its surface answers the analyzer's kernel questions.
    set_building_kernel(False)  # a single file is never the kernel; starts a build
    staged = staged_kernel()
    kernel_programs = {"ENVZN": staged.headers.program}
    kernel_sidecars = kernel_sidecars_for_single_file(dep_bodies)
    program, dependency_programs = analyze_single_file(
        program,
        source_file=absolute_source_path,
        prod_build=prod_build,
        dependency_programs=kernel_programs,
        kernel_surface=staged.surface,
        dependency_sidecars=kernel_sidecars,
        foreign_resolver=dependency_foreign_resolver(kernel_programs, kernel_sidecars or {}),
        entry_class=entry_class,
        kernel_type_inventory=staged.inventory,
    )
    # Bug #98 follow-up: stop-before-emit guard (mirror of the
    # module-build guard in compile_module). Skip emit + clang if any
    # error fired during the parser / analyzer phases.
    if ces._ces and ces._ces.error_count > 0:
        error_count = ces._ces.error_count
        print(
            f"\n[skipping emit — {error_count} "
            f"error{'' if error_count == 1 else 's'} "
            f"reported above]",
            file=sys.stderr,
        )
        sys.exit(1)
    rendered_source, instance_sources, instance_directory = lower_and_render_source(
        program,
        dep_programs=dependency_programs,
        prod_build=prod_build,
        no_inline=no_inline,
        debug_build=debug_build,
        output_directory=Path(ev_path).resolve().parent / "build",
        dependency_sidecars=kernel_sidecars,
        entry_class=entry_class,
    )

    source_path = Path(ev_path).with_suffix(".cpp")
    source_path.write_text(rendered_source)

    single_file_kernel_paths = kernel_paths(find_kernel_dir())
    _stem = Path(ev_path).stem
    is_class_definitions_only = getattr(program, "no_start", False)
    # A class-definition-only file has no entry point, so it is compiled but not
    # linked; its artifact is the object. Stated here so the plan describes the
    # same two shapes a build system produces from it.
    plan_output_path = (
        source_path.with_suffix(".o") if is_class_definitions_only else source_path.with_suffix("")
    )
    _write_single_plan(
        ev_path=Path(ev_path),
        cpp_path=source_path,
        out_path=plan_output_path,
        kp=single_file_kernel_paths,
        is_object_only=is_class_definitions_only,
        prod_build=prod_build,
        instance_sources=instance_sources,
        instance_directory=instance_directory,
    )
    # The emit and the plan are the whole job; a build system compiles and
    # links from the plan, so `--emit-only` and a full run end the same way.
    if emit_only:
        return

    # env here does not run clang or any other compiler; it only generates the code
    return
