# compiler/driver/build_targets.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The BuildTargets a build lowers and renders for: a module's source target (which also carries
the `.evir` sidecar path), its header target, the kernel's target, and the `.ev` file a module's
`#line` directives start from. Moved out of module_driver.py in Phase 4 of 11 of the compiler stage
restructure, so `driver/pipeline.run_stages` can build them without importing the module build
(driver/module_build.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

from compiler.common.ast_nodes import EntryPoint
from compiler.common.ast_nodes import Program
from compiler.driver.emit_target import emit_bodies as resolved_emit_bodies


# DEAD-CANDIDATE 2026-10-15 — #76 Phase 8: every target is monomorphized; the
# EV_MONO_EMIT switch is kept, commented, in case the default has to be adjusted.
# from compiler.analyze.templates.flip import enabled as _monomorphized
def _monomorphized() -> bool:
    return True


if TYPE_CHECKING:
    from compiler.evir.module import BuildTarget


def _module_source_file_for_line_directives(program) -> str:
    """The `.ev` file a module's `#line` directives start from: the first
    non-empty `source_file` on a statement, found by a shallow walk over the
    classes' methods and INITs. A merged multi-file Program has no file of its
    own, so a statement's file is the best default; each statement still stamps
    its own file where it differs. Empty when no statement carries one."""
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
    """The BuildTarget a module is LOWERED for, and its `.cpp` rendered for.

    `native_headers` is the list of sibling .hpp filenames (not including the
    auto-generated {module}.hpp) that the emitter auto-#includes so FOREIGN
    declarations and any other native C++ surface are visible at call sites
    (§17 FOREIGN — C++ Interoperability). `evir_out` is the sidecar path; it is
    set only on this target, never on the header target, which is what makes
    the sidecar write happen once per module. `manifest_target` is the manifest's
    `target`; when given, it alone decides whether the module is an executable
    (gh #386)."""
    from compiler.evir.module import BuildTarget

    # The manifest is the only authority (gh #386, Brian 2026-11-19): a module is an
    # executable exactly when its target says so, and a method named `start` is an
    # ordinary name — a library or an executable may hold any number of them (every
    # TaskStarter job). A build with no manifest (in-harness) is an executable only
    # when it is handed a named entry point.
    if manifest_target is not None:
        is_executable = manifest_target == "executable"
    else:
        is_executable = entry_point is not None
    # DEAD-CANDIDATE 2026-11-19 — the `start`-method inference (gh #386):
    #     is_executable = entry_point is not None or any(
    #         any(method.name == "start" for method in class_declaration.methods)
    #         for class_declaration in program.classes)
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
    """The BuildTarget a module's `.hpp` is rendered for — the header with all
    module declarations inside a namespace.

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
    """The BuildTarget the kernel is lowered for. Its sidecar is `ENVZN.evir`
    in the output directory."""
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
