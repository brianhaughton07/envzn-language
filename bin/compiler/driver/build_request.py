# compiler/driver/build_request.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""What a module build is asked to do, in two halves.

`BuildRequest` holds what is known before analysis: the module folder and its
manifest, the build flags, the build switches, and the dependencies. `finish_build_request_after_analysis`
does the build-request work that has to run AFTER analysis — finding the kernel,
the output directory, the module's native sources and headers, and the E9052
checks that keep every one of them inside the project — and returns the result as
a `FinishedBuildRequest`. It runs after analysis because E9052 is fatal: run first,
it would stop the build before any analysis diagnostic is shown (experiment E22).

The result is a value object, so the rest of the build reads one record rather than
11 shared locals."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from compiler.driver.dependencies import _module_out_dir, _reject_escaping_read
from compiler.driver.kernel_paths import KernelPaths, find_kernel_dir, kernel_paths

if TYPE_CHECKING:
    from compiler.common.ast_nodes import BuildFlags, EntryPoint, ModuleManifest


@dataclass(frozen=True)
class BuildRequest:
    """What a module build is asked to do, known before analysis runs."""

    folder: Path
    manifest: "ModuleManifest"
    build_flags: "BuildFlags"  # manifest + dependencies merged
    is_kernel_module_early: bool  # the manifest names the kernel (ENVZN)
    prod_build: bool
    no_inline: bool
    debug_build: bool
    emit_evir: "bool | None"
    entry_point: "EntryPoint | None"
    dep_names: list = field(default_factory=list)
    dep_programs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FinishedBuildRequest:
    """The build-request results the rest of the build reads."""

    kernel_paths: KernelPaths
    output_directory: Path
    source_path: Path  # where the module's `.cpp` is written
    native_source_files: list  # native .c/.cpp compiled with the module
    native_headers: list  # sibling .hpp names the module exposes
    native_subdirectory: Path  # <folder>/native (may not exist)
    is_kernel_module: bool
    is_bootstrap_kernel: bool


def finish_build_request_after_analysis(build_request: BuildRequest) -> FinishedBuildRequest:
    """Does:    does the build-request work that runs between analysis and lowering: finds the
             kernel, makes the output directory, collects the module's native sources and
             headers, and keeps every one of them inside the module folder.
    When:    driver/pipeline.py, once per module build, after analysis.
    Expects: build_request: the module's BuildRequest, built before analysis.
    Returns: a FinishedBuildRequest: the kernel's paths, the output directory, where the
             module's `.cpp` goes (the hand-written `native/ENVZN.cpp` for a split kernel
             building itself), the native `.cpp`/`.c` files (globbed from the folder and an
             existing `native/`, plus the manifest's nativeSources, the generated `.cpp`
             left out), the native `.hpp` names (the generated header left out), and
             whether this is the kernel and the bootstrap kernel.
    Mutates: creates the output directory on disk.
    Fails:   never quietly.
    Errors:  E9052, fatal, so the build fails, when a native directory, source file,
             nativeSources entry or header resolves outside the module folder. A
             FileNotFoundError for a nativeSources entry that does not exist. E9024 from
             find_kernel_dir or kernel_paths when no usable kernel is found.

    It runs after analysis because E9052 is fatal: run first, it would stop the build
    before any analysis diagnostic is shown (experiment E22).
    """
    # Read often enough below that a local name is clearer than the chain.
    folder = build_request.folder
    manifest = build_request.manifest

    # Same bootstrap-kernel exception as earlier: when building the kernel
    # itself, ENVZN.hpp may not exist yet (we're about to emit it).
    if build_request.is_kernel_module_early:
        kernel_directory = folder.resolve()
    else:
        # Every other module builds against the kernel `find_kernel_dir` resolves.
        kernel_directory = find_kernel_dir()

    # Discover module-local native C/C++ files. Any *.cpp or *.c in the
    # folder other than the auto-generated {module}.cpp is compiled and
    # linked into this module. Any *.hpp other than the auto-generated
    # {module}.hpp is auto-#included by the generated .cpp and .hpp (so
    # FOREIGN declarations and any other native C/C++ surface are visible
    # at call sites). Constitution I.N.h covers FOREIGN. No required
    # filename convention; the historical "{module}_native.hpp" name is
    # no longer special-cased. .c files are compiled AS C (clang -std=c11) and
    # .cpp as C++ (clang++ -std=c++20) — see _compile_one / _BASE_CFLAGS. Compiling
    # both as C++ would leave the shims' "C-subset" claim unverifiable: a missing
    # `extern "C"` stays latent, because both sides mangle alike.
    kernel_paths_for_build = kernel_paths(kernel_directory)
    # HOISTED above the native glob and the kernel emit (both below) because both
    # now need it. It used to be computed after them, which was harmless only
    # while the kernel wrote its artifacts beside its sources.
    output_directory = _module_out_dir(folder)
    output_directory.mkdir(parents=True, exist_ok=True)

    # The generated `<Module>.cpp` must be excluded from the native glob, or it
    # is compiled twice. Keyed on the PATH, not the basename: for a split kernel
    # `ENVZN.cpp` is HAND-WRITTEN and lives in `native/`, so a basename test
    # would drop the kernel's entire runtime translation unit from the compile
    # set — silently, since nothing downstream checks that the glob found it.
    # Provably a no-op for every other module: no module ships a
    # `native/<Name>.cpp`, and for a flat module this path equals
    # `folder/<Name>.cpp`, exactly what the basename test matched.
    source_path = (
        kernel_paths_for_build.kernel_cpp
        if (build_request.is_kernel_module_early and kernel_paths_for_build.is_split)
        else output_directory / f"{manifest.name}.cpp"
    )
    generated_header_name = f"{manifest.name}.hpp"
    # Hand-written FFI shims: flat modules keep them beside the .ev at the module
    # root; src/-layout modules put them under native/ (src/ is .ev-only, build/
    # is generated). Scan both — native/ only contributes when it exists, so a
    # flat module without one is unchanged (byte-identical). No-op today (none of
    # the 8 modules ships a hand-written shim).
    native_directories = [folder]
    native_subdirectory = folder / "native"
    # Only a src/-layout module has a native/ directory to scan.
    if native_subdirectory.is_dir():
        native_directories.append(native_subdirectory)
    # same directory-AND-file treatment as the .ev glob. `native/` is
    # `is_dir()`-gated, so it is symlink-traversable exactly like `src/`.
    for native_directory in native_directories:
        _reject_escaping_read(
            native_directory,
            folder,
            "a native source directory",
            native_directory.name,
            str(folder),
        )
    native_source_files = sorted(
        [
            source_file
            for native_directory in native_directories
            for source_file in native_directory.glob("*.cpp")
            if source_file.resolve() != source_path.resolve()
        ]
        + [
            source_file
            for native_directory in native_directories
            for source_file in native_directory.glob("*.c")
        ]
    )
    for native_source_file in native_source_files:
        _reject_escaping_read(
            native_source_file,
            folder,
            "a native source file",
            native_source_file.name,
            str(native_source_file),
        )
    # append explicitly-declared `nativeSources` from the module manifest.
    # Used by modules that vendor a native dependency tree two or more levels
    # deep (e.g. SQLite/SQLiteCpp/src/Database.cpp) — the top-level glob above
    # only sees the module folder's direct children. Paths are resolved
    # against the module folder.
    #
    # #36a, and note the ORDER: contained BEFORE the exists() test. An absolute
    # entry escapes too — in pathlib `folder / "/abs/path"` IS `/abs/path`, the
    # anchor silently discarded — so containment cannot lean on the join having
    # done anything. Reversing these two lines would report an escaping-and-
    # missing entry as FileNotFoundError and hide the real fault.
    #
    # ONE check site, not two — this is where #36a DIFFERS from E9051's ban.
    # `os.path.expandvars` runs over `build_flags.compiler` and `.linker` only
    # (see `_expand_buildflag_vars`); it never touches `nativeSources`. So a
    # manifest entry `"${EVIL}"` stays a literal, non-existent path and there is
    # no post-expansion bypass to catch. Copying E9051's two-site shape here
    # would add a second check that can never fire.
    for relative_native_source in build_request.build_flags.nativeSources:
        native_source_path = (folder / relative_native_source).resolve()
        _reject_escaping_read(
            native_source_path,
            folder,
            "manifest nativeSources",
            str(relative_native_source),
            str(folder),
        )
        # A listed source that is not there is a manifest mistake, not a skip.
        if not native_source_path.exists():
            raise FileNotFoundError(
                f"nativeSources entry not found: {relative_native_source} "
                f"(resolved to {native_source_path}). "
                f"Listed in {folder / f'{manifest.name}.json'}."
            )
        # Already found by the glob above: listing it again would compile it twice.
        if native_source_path not in native_source_files:
            native_source_files.append(native_source_path)
    native_headers = [
        header_file.name
        for native_directory in native_directories
        for header_file in sorted(native_directory.glob("*.hpp"))
        if header_file.name != generated_header_name
    ]
    # The .hpp glob is not optional: these names are auto-#included by the
    # generated .cpp/.hpp, so a symlinked header is direct TU injection.
    for native_directory in native_directories:
        for native_header in sorted(native_directory.glob("*.hpp")):
            # The generated header is the compiler's own output, not an injected one.
            if native_header.name != generated_header_name:
                _reject_escaping_read(
                    native_header, folder, "a native header", native_header.name, str(native_header)
                )

    # kernel emit-path cleanup. When the module name is `ENVZN`,
    # the bootstrap kernel's hand-written `ENVZN.hpp` (in `kernel_directory`) is
    # authoritative and stays the single source of header truth for the
    # kernel. We skip emitting a competing `ENVZN.hpp` from any folder so
    # the generated `.cpp`'s `#include "ENVZN.hpp"` resolves to the
    # bootstrap header via `-I{kernel_directory}` (clang's `""`-include search
    # falls through to `-I` paths when the source file's directory has no
    # match).
    #
    # When compiling the bootstrap kernel from its own folder
    # (`folder == kernel_directory`), the hand-written `ENVZN.cpp` /
    # `ENVZN.headers` are also authoritative — skip those writes too so
    # we don't overwrite. Any folder whose manifest is named ENVZN takes itself as
    # the kernel directory (above), so every ENVZN build is the bootstrap kernel.
    is_kernel_module = manifest.name == "ENVZN"
    # DEAD-CANDIDATE 2026-12-08 the folder test is always true for an ENVZN manifest,
    # because kernel_directory is set to `folder` above, so a "kernel probe" (an ENVZN
    # module outside the kernel's folder) cannot arise; remove after a clean full-suite run.
    #     is_bootstrap_kernel = is_kernel_module and folder.resolve() == kernel_directory.resolve()
    is_bootstrap_kernel = is_kernel_module

    return FinishedBuildRequest(
        kernel_paths=kernel_paths_for_build,
        output_directory=output_directory,
        source_path=source_path,
        native_source_files=native_source_files,
        native_headers=native_headers,
        native_subdirectory=native_subdirectory,
        is_kernel_module=is_kernel_module,
        is_bootstrap_kernel=is_bootstrap_kernel,
    )
