# compiler/driver/build_targets.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The BuildTargets a build lowers and renders for: a module's source target (which also carries
the `.evir` sidecar path), its header target, the kernel's target, and the `.ev` file a module's
`#line` directives start from. They live in their own file so `driver/pipeline.run_stages` can build
them without importing the module build (driver/module_build.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

from compiler.common.ast_nodes import EntryPoint
from compiler.common.ast_nodes import Program
from compiler.driver.emit_target import emit_bodies as resolved_emit_bodies


def _monomorphized() -> bool:
    """Does:    answers whether targets are built monomorphized.
    When:    module_source_target, module_header_target and kernel_build_target, filling
             each BuildTarget's `monomorphized` flag.
    Expects: nothing.
    Returns: True, always: every target is monomorphized. It stands in
             for the retired EV_MONO_EMIT switch.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return True


if TYPE_CHECKING:
    from compiler.evir.module import BuildTarget


def _module_source_file_for_line_directives(program) -> str:
    """Does:    finds the `.ev` file a module's `#line` directives start from.
    When:    module_source_target and module_header_target, and
             driver/pipeline.lower_and_render_source, filling a BuildTarget's
             `source_file`.
    Expects: program: the module's Program, possibly only partly built.
    Returns: the first non-empty `source_file` on a top-level statement of a class's
             methods and INITs (a shallow walk, classes in order); "" when none carries one.
    Mutates: nothing.
    Fails:   returns "" when no statement names a file, or when the walk raises on a
             partially built Program (an analysis that stopped early): the default is only
             a hint.
    Errors:  never; every exception from the walk is swallowed.

    A merged multi-file Program has no file of its own, so a statement's file is the best
    default; each statement still stamps its own file where it differs.
    """
    try:
        for class_declaration in program.classes:
            for method in list(class_declaration.methods) + list(
                getattr(class_declaration, "inits", []) or []
            ):
                for statement in getattr(method, "body", None) or []:
                    statement_source_file = getattr(statement, "source_file", "")
                    if statement_source_file:
                        return statement_source_file
    # A partially-built Program (an analysis that stopped early) may lack these
    # fields; the default is only a hint, so it falls back to empty rather than fail.
    except Exception:
        pass
    return ""


def module_source_target(
    program: Program,
    module_name: str,
    dep_names: list[str] | None = None,
    native_headers: list[str] | None = None,
    prod_build: bool = False,
    no_inline: bool = False,
    entry_point: "EntryPoint | None" = None,
    foreign_headers: list[str] | None = None,
    debug_build: bool = False,
    evir_out: str | None = None,
    thread_stack_bytes: int | None = None,
    manifest_target: str | None = None,
) -> "BuildTarget":
    """Does:    builds the BuildTarget a module is LOWERED for, and its `.cpp` rendered for.
    When:    driver/pipeline._lower_and_emit_module; also tests/test_evir_emitter.py and
             tests/test_build_targets_executable.py.
    Expects: program: the module's Program, read only for the `#line` start file.
             module_name: the module's name. dep_names: its dependency module names.
             native_headers: sibling .hpp filenames (not the auto-generated
             {module}.hpp) that the emitter auto-#includes so FOREIGN declarations and
             any other native C++ surface are visible at call sites (I.N.h).
             prod_build, debug_build, no_inline: the build profile.
             entry_point: the named entry point, or None. foreign_headers: the manifest
             `foreign` block's C headers. evir_out: the sidecar path. thread_stack_bytes:
             the thread stack size, or None. manifest_target: the manifest's `target`,
             or None for a build with no manifest.
    Returns: the BuildTarget, with emit_bodies and monomorphized resolved now. It is an
             executable exactly when manifest_target is "executable"; with no manifest
             target, exactly when an entry point is given.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `evir_out` is set only on this target, never on the header target, which is what
    makes the sidecar write happen once per module. A method named `start` is an ordinary
    name and makes no module an executable.
    """
    from compiler.evir.module import BuildTarget

    # The manifest is the only authority: a module is an
    # executable exactly when its target says so, and a method named `start` is an
    # ordinary name — a library or an executable may hold any number of them (every
    # TaskStarter job). A build with no manifest (in-harness) is an executable only
    # when it is handed a named entry point.
    if manifest_target is not None:
        is_executable = manifest_target == "executable"
    else:
        is_executable = entry_point is not None
    return BuildTarget(
        module_name,
        source_file=_module_source_file_for_line_directives(program),
        emit_line_directives=True,
        is_executable=is_executable,
        entry_class=getattr(entry_point, "class_name", None),
        dep_names=tuple(dep_names or ()),
        foreign_headers=tuple(foreign_headers or ()),
        native_headers=tuple(native_headers or ()),
        prod_build=prod_build,
        debug_build=debug_build,
        no_inline=no_inline,
        evir_out=evir_out,
        emit_bodies=resolved_emit_bodies(),
        monomorphized=_monomorphized(),
        thread_stack_bytes=thread_stack_bytes,
    )


def module_header_target(
    program: Program,
    module_name: str,
    dep_names: list[str] | None = None,
    native_headers: list[str] | None = None,
    prod_build: bool = False,
    no_inline: bool = False,
    foreign_headers: list[str] | None = None,
    debug_build: bool = False,
) -> "BuildTarget":
    """Does:    builds the BuildTarget a module's `.hpp` is rendered for: the header with all
             module declarations inside a namespace.
    When:    driver/pipeline._lower_and_emit_module, beside module_source_target.
    Expects: program: the module's Program, read only for the `#line` start file.
             module_name: the module's name. dep_names: its dependency module names.
             native_headers, foreign_headers: as below. prod_build, debug_build,
             no_inline: the build profile.
    Returns: the BuildTarget: never executable and with no `evir_out`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The header renders from the SAME EvIR as the `.cpp` (cxx_emit/driver.py
    re-points a copy of it at this target). It differs from the source target
    only in being neither executable (no `main()` in a header) nor the
    sidecar's writer. Member functions defined inside a class body are
    implicitly inline in C++, so the header is safe to include from multiple
    translation units.

    `native_headers` — sibling .hpp files in the module folder (excluding the
    auto-generated {module}.hpp) that the module exposes to consumers.
    `foreign_headers` — system/local C headers from the manifest `foreign`
    block; emitted here (not just in the .cpp) because a shared_library's
    method bodies are inline in this header, so dependents that include it
    must see the bound C functions/types (e.g. getaddrinfo, struct addrinfo)
    and the FOREIGN BIND CONSTANT `_ev_fbc_<NAME>` symbols those bodies use.
    That makes a staged `<Module>.hpp` self-contained for dependents that
    inline its foreign-using bodies."""
    from compiler.evir.module import BuildTarget

    return BuildTarget(
        module_name,
        source_file=_module_source_file_for_line_directives(program),
        emit_line_directives=True,
        dep_names=tuple(dep_names or ()),
        foreign_headers=tuple(foreign_headers or ()),
        native_headers=tuple(native_headers or ()),
        prod_build=prod_build,
        debug_build=debug_build,
        no_inline=no_inline,
        emit_bodies=resolved_emit_bodies(),
        monomorphized=_monomorphized(),
    )


def kernel_build_target(
    output_directory: Path,
    *,
    prod_build: bool = False,
    no_inline: bool = False,
    debug_build: bool = False,
) -> "BuildTarget":
    """Does:    builds the BuildTarget the kernel is lowered for.
    When:    driver/pipeline._lower_and_emit_kernel.
    Expects: output_directory: where the kernel's artifacts go. prod_build, no_inline,
             debug_build: the build profile.
    Returns: a BuildTarget named "ENVZN" with `#line` directives on and its sidecar at
             `ENVZN.evir` in the output directory.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.evir.module import BuildTarget

    return BuildTarget(
        "ENVZN",
        prod_build=prod_build,
        debug_build=debug_build,
        no_inline=no_inline,
        emit_line_directives=True,
        evir_out=str(Path(output_directory) / "ENVZN.evir"),
        emit_bodies=resolved_emit_bodies(),
        monomorphized=_monomorphized(),
    )
