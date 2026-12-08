# compiler/cxx_emit/driver.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""The C++ emitter's driver: an EvIR in, a list of artifact units out.

The emitter only RENDERS. Lowering, verification and the `.evir` sidecar have
already happened by the time an EvIR reaches this file (see
`driver/lowering_sequence.py`), and writing the text to disk is the caller's
job. Keeping all three out of here is what lets an LLVM backend (the root-level
`translate/` engine) take the same EvIR and the same unit shape.

Each unit renders LAZILY: its text is produced only when the caller invokes
`render_text()`. That lets the caller render inside the E9039 guard and write
outside it, and write the `.cpp` to disk before the `.hpp` is even generated
— so a header that fails to render still leaves the source file behind, as it
always has.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class ArtifactUnit:
    """One file the emitter produces.

    The fields beyond `kind`, `relative_path` and `render_text` describe the
    unit the way `module_plan.json` describes a build (`units[].lang`,
    `units[].obj`, `emitted.headers`, `dirs.out`). driver/pipeline reads
    `output_root` and `compiles` to collect the instance sources, and
    `rewrite_when_unchanged` decides a write; `language`, `object_path` and
    `listed_in_plan_headers` have no reader yet. They fix the unit shape once, for
    per-instance units and, later, `.ll` units."""

    kind: str  # "cpp" or "hpp"
    relative_path: str  # file name, relative to `output_root`
    output_root: Path  # the directory the unit is written into
    language: str  # "cxx" — spelled as module_plan.json spells it
    compiles: bool  # True when clang compiles it into an object file
    object_path: str | None  # that object file, relative to `output_root`; None for a header
    listed_in_plan_headers: bool  # True when module_plan.json lists it under emitted.headers
    rewrite_when_unchanged: bool  # True: written on every build, even when the text is the same
    render_text: Callable[[], str]  # produces the file's text on demand


def emit_module(
    evir, cpp_target, hpp_target, *, output_directory: Path, dispatch_plan=None
) -> list[ArtifactUnit]:
    """Does:    builds the artifact units for one module or single file: its `.cpp`, then
             its `.hpp` when there is a header target, then its template instances'
             units; nothing renders until a unit's `render_text()` is called.
    When:    driver/pipeline._lower_and_emit_module (with a header) and
             driver/pipeline.lower_and_render_source (a single file, no header); also
             tests/test_evir_emitter.py.
    Expects: evir: the lowered, verified EvIR. cpp_target: the `.cpp` BuildTarget (its
             `module_name`, `monomorphized`, `is_executable`, optional `single_file`).
             hpp_target: the header's BuildTarget, or None for a build that emits no
             header. output_directory: where the module's own units are written.
             dispatch_plan: the executable's lens dispatch plan, or None.
    Returns: the units in write order. A single file's instance `.cpp`s are marked not
             to compile (its `.cpp` includes them at its end); otherwise the instance
             bodies are grouped by unity_batches.
    Mutates: nothing; each render builds its IrEmitter over a copy of the EvIR.
    Fails:   never.
    Errors:  none of its own; an error from cxx_emit/instances propagates. A unit's
             render raises RuntimeError when an in-memory template instance symbol
             reaches the C++ text (the receipt).

    Both units render from the ONE EvIR the module was lowered to. The `.hpp`
    renders from a copy re-pointed at `hpp_target`, because the two targets differ
    (only the `.cpp` target is an executable with an entry class and a sidecar path
    — the header must not grow a `main()`). Template instances' units are written
    under the build directory, never beside the sources.
    """
    from compiler.cxx_emit.emitter import IrEmitter
    from compiler.cxx_emit import instances as template_instances

    module_name = cpp_target.module_name
    # A module carrying template instances renders them into units of
    # their own and its own units from a renamed view (cxx_emit/instances.py).
    found = template_instances.instances_of(evir)
    single_file = bool(getattr(cpp_target, "single_file", False))
    emission = (
        template_instances.emission(evir, found, module_name=module_name, single_file=single_file)
        if found or cpp_target.monomorphized
        else None
    )
    module_evir = emission.module_evir if emission is not None else evir
    if cpp_target.monomorphized:
        module_evir = template_instances.drop_generic_methods(module_evir)

    def module_emitter(target):
        """Does:    builds an IrEmitter for one of the module's own units.
        When:    render_module_source and render_module_header, at render time.
        Expects: target: the unit's BuildTarget (the `.cpp` or the `.hpp` one).
        Returns: an IrEmitter over a copy of the module's EvIR re-pointed at `target`,
                 carrying the instance prelude and includes when instances exist.
        Mutates: nothing outside the new emitter.
        Fails:   never.
        Errors:  none of its own; an error constructing the IrEmitter propagates.
        """
        e = IrEmitter(dataclasses.replace(module_evir, target=target))
        if emission is not None:
            e._instance_prelude = emission.prelude
            e._instance_includes = emission.includes
            e._instance_iface_includes = emission.iface_includes
        return e

    def receipt(text: str) -> str:
        """Does:    checks that no in-memory template instance symbol reached the C++ text.
        When:    at the end of every unit's render: the module's own two and, through
                 _checked, each instance unit.
        Expects: text: a unit's rendered C++.
        Returns: `text` unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  RuntimeError naming up to five leaked symbols.
        """
        # The receipt: no in-memory instance symbol may reach C++.
        leaked = template_instances.leaks(text, found) if found else []
        if leaked:
            raise RuntimeError(f"template instance symbol(s) reached C++: {leaked[:5]}")
        return text

    def render_module_source() -> str:
        """Does:    renders the module's `.cpp`.
        When:    the `.cpp` unit's `render_text`, called by the pipeline under the E9039
                 guard.
        Expects: nothing; it closes over the targets, the emission and the dispatch plan.
        Returns: the `.cpp` text; for a single file with instances, followed by an
                 `#include` of each compiled instance body.
        Mutates: nothing outside the emitter it builds.
        Fails:   never.
        Errors:  RuntimeError from receipt; an emitter error propagates.
        """
        source_emitter = module_emitter(cpp_target)
        if cpp_target.is_executable:
            source_emitter._dispatch_plan = dispatch_plan
        text = source_emitter.emit_cpp()
        if single_file and emission is not None:
            # A single file is ONE translation unit and has no header to place the
            # instances: their weak bodies are included at its end, after every
            # class they store, instead of compiling as units of their own.
            text += "".join(
                f'#include "{relative_path}"\n'
                for relative_path, _render, compiles in emission.units
                if compiles
            )
        return receipt(text)

    def render_module_header() -> str:
        """Does:    renders the module's `.hpp` from the header target.
        When:    the `.hpp` unit's `render_text`, called by the pipeline under the E9039
                 guard.
        Expects: nothing; it closes over `hpp_target`.
        Returns: the `.hpp` text.
        Mutates: nothing outside the emitter it builds.
        Fails:   never.
        Errors:  RuntimeError from receipt; an emitter error propagates.
        """
        return receipt(module_emitter(hpp_target).emit_hpp())

    units = [
        ArtifactUnit(
            kind="cpp",
            relative_path=f"{module_name}.cpp",
            output_root=output_directory,
            language="cxx",
            compiles=True,
            object_path=f"{module_name}.o",
            listed_in_plan_headers=False,
            rewrite_when_unchanged=False,
            render_text=render_module_source,
        )
    ]
    # A module build always has a header target; only the kernel-probe branch
    # of compile_module (unreachable today) asks for the `.cpp` alone.
    if hpp_target is not None:
        units.append(
            ArtifactUnit(
                kind="hpp",
                relative_path=f"{module_name}.hpp",
                output_root=output_directory,
                language="cxx",
                compiles=False,
                object_path=None,
                listed_in_plan_headers=False,
                rewrite_when_unchanged=False,
                render_text=render_module_header,
            )
        )
    if emission is not None:
        # Generated files live in the build directory, never beside the sources:
        # a second build would pick them up as native sources and link every
        # instance twice.
        instance_root = (
            output_directory if output_directory.name == "build" else output_directory / "build"
        )
        for relative_path, render, compiles in emission.units:
            units.append(
                ArtifactUnit(
                    kind="instance_cpp" if compiles else "instance_hpp",
                    relative_path=relative_path,
                    output_root=instance_root,
                    language="cxx",
                    compiles=compiles,
                    object_path=relative_path[:-4] + ".o" if compiles else None,
                    listed_in_plan_headers=not compiles,
                    rewrite_when_unchanged=False,
                    render_text=_checked(render, receipt),
                )
            )
    if single_file:
        # Written, never compiled on their own: the `.cpp` includes them.
        return [
            dataclasses.replace(u, compiles=False, object_path=None)
            if u.kind == "instance_cpp"
            else u
            for u in units
        ]
    return unity_batches(units, module=module_name)


UNITY_BATCH = 32  # instance bodies per compiled unit


def unity_batches(units: list, batch: int | None = None, *, module: str) -> list:
    """Does:    groups the compiled template instance bodies into batch units, each a
             `.cpp` that `#include`s up to `batch` instance files.
    When:    emit_module, for a module build; kernel_emit.render_kernel_units, with
             module "ENVZN"; also tests/test_cxx_instances.py.
    Expects: units: the artifact units so far. batch: bodies per batch unit, or None to
             read `EV_MONO_UNITY` (default UNITY_BATCH; a value that is not an integer
             falls back to UNITY_BATCH). module: the name the batch files carry.
    Returns: a new list: every unit, the compiled instance `.cpp`s marked not to compile,
             followed by the batch units, `_EV_<module>_templates.cpp` then `_1`, `_2`, ...
             The batch units go in the first body's output_root.
    Mutates: nothing; units are replaced, never changed.
    Fails:   returns `units` unchanged when the batch size is 0 or less or there is no
             compiled instance body.
    Errors:  never.

    Compile the template instances' weak bodies in BATCHES. Each instance `.cpp` is still
    written (one file per instance, so a template change regenerates only its instances), but is no
    longer a unit of its own: `_EV_<module>_templates.cpp` `#include`s `batch` of them, so clang
    parses `ENVZN.hpp` once per batch instead of once per instance. Measured over the whole
    world: one unit per instance 1.69x flag-off, batches of 32 1.19x (8: 1.25x, all
    in one: 1.21x, and no parallelism). `EV_MONO_UNITY=<n>` overrides; 0 is off.

    NAMED FOR ITS MODULE: `_EV_<module>_templates.cpp`, so a
    build log says whose templates it is compiling. A module past one batch spills
    into `_EV_<module>_templates_1.cpp`, `_2`, …
    """
    import os

    if batch is None:
        try:
            batch = int(os.environ.get("EV_MONO_UNITY", str(UNITY_BATCH)) or 0)
        except ValueError:
            batch = UNITY_BATCH
    bodies = [u for u in units if u.kind == "instance_cpp" and u.compiles]
    if batch <= 0 or not bodies:
        return units
    out = [
        dataclasses.replace(u, compiles=False, object_path=None)
        if (u.kind == "instance_cpp" and u.compiles)
        else u
        for u in units
    ]
    root = bodies[0].output_root
    for k in range(0, len(bodies), batch):
        group = bodies[k : k + batch]
        text = "// Template instance bodies, compiled together (#76 Phase 7).\n" + "".join(
            f'#include "{u.relative_path}"\n' for u in group
        )
        idx = k // batch
        name = f"_EV_{module}_templates{f'_{idx}' if idx else ''}.cpp"
        out.append(
            ArtifactUnit(
                kind="instance_cpp",
                relative_path=name,
                output_root=root,
                language="cxx",
                compiles=True,
                object_path=name[:-4] + ".o",
                listed_in_plan_headers=False,
                rewrite_when_unchanged=False,
                render_text=_already(text),
            )
        )
    return out


def _already(text: str) -> Callable[[], str]:
    """Does:    wraps text built before the units are written as a render function.
    When:    unity_batches, for each batch unit's `render_text`.
    Expects: text: the finished file text.
    Returns: a zero-argument callable returning `text`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def render() -> str:
        """Does:    returns the text captured when the render function was made.
        When:    a batch unit's `render_text()`, called by the pipeline before writing.
        Expects: nothing.
        Returns: the captured text.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return text

    return render


def _checked(render: Callable[[], str], receipt: Callable[[str], str]) -> Callable[[], str]:
    """Does:    wraps a render function so its text goes through the instance receipt.
    When:    emit_module, for each template instance unit.
    Expects: render: the instance unit's render function. receipt: emit_module's leak
             check.
    Returns: a zero-argument callable that renders and checks.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def checked() -> str:
        """Does:    renders the instance unit, then checks the text with the receipt.
        When:    the instance unit's `render_text()`, called by the pipeline.
        Expects: nothing; it closes over `render` and `receipt`.
        Returns: the rendered text, unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; RuntimeError from the receipt and a render error
                 propagate.
        """
        return receipt(render())

    return checked


def emit_kernel(evir, program, output_directory: Path, *, foreign_meta=None) -> list[ArtifactUnit]:
    """Does:    builds the kernel's artifact units: its ~140 `EV_*.hpp` headers, in the
             order they must be written.
    When:    driver/pipeline._lower_and_emit_kernel, building the bootstrap kernel.
    Expects: evir: the kernel's lowered, verified EvIR. program: the kernel's Program;
             the class loop walks the AST (error-subclass closure, boundary-POD scan).
             output_directory: where the headers go. foreign_meta: the manifest's
             `foreign` block, or None.
    Returns: kernel_emit.render_kernel_units' units, in write order.
    Mutates: nothing here.
    Fails:   never.
    Errors:  none of its own; an error from kernel_emit.render_kernel_units propagates.

    The kernel is one EvIR rendered by ONE IrEmitter.
    """
    from compiler.cxx_emit.kernel_emit import render_kernel_units

    return render_kernel_units(evir, program, output_directory, foreign_meta)


def write_artifact_unit(unit: ArtifactUnit, text: str, path: Path | None = None) -> None:
    """Does:    writes a rendered unit to disk.
    When:    driver/pipeline, after each unit renders: _lower_and_emit_kernel,
             _lower_and_emit_module and lower_and_render_source.
    Expects: unit: the ArtifactUnit. text: its rendered text. path: where to write it, or
             None for the unit's own output_root / relative_path.
    Returns: nothing.
    Mutates: the file system: creates the parent directory, and writes the file always
             when the unit asks to be rewritten on every build, otherwise only when its
             text changed, so an unchanged file keeps its mtime and does not trigger a
             rebuild.
    Fails:   never.
    Errors:  none of its own; an OSError from the file system propagates.
    """
    from compiler.common.fs_util import write_if_changed

    target_path = path if path is not None else unit.output_root / unit.relative_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if unit.rewrite_when_unchanged:
        target_path.write_text(text)
    else:
        write_if_changed(target_path, text)
