# compiler/driver/module_build.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""`compile_module` — the module build entry point, for the kernel and every
other module: read the manifest, resolve dependencies and build flags, decide
whether the module is already current, parse, load the dependencies' interfaces,
run the stages (`driver/pipeline.run_stages`), then write the `.headers`, the
build plan and the provenance.

Moved here from `compiler/module_driver.py`, which Phase 5 of 11 of the compiler
stage restructure retired. The kernel's inline analyze → lower → emit sequence
became the same `run_stages` call a module makes."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from compiler.common import ces
from compiler.common.ast_nodes import Dependency, Program
from compiler.common.kernel_names import RESERVED_EV_NAMES
from compiler.common.kernel_inventory import inventory_from_program
from compiler.driver.kernel_paths import (
    find_kernel_dir,
    kernel_build_surface,
    kernel_paths,
    parse_headers_file,
    set_building_kernel,
    staged_kernel,
)
from compiler.analyze.clone_diagnostics import _CLONEABLE_BUILTINS
from compiler.analyze.build_conditionals import resolve_build_conditionals
from compiler.driver.c_catalog import load_c_catalog, write_census
from compiler.analyze.module_structure_diagnostics import (
    _resolve_aliases_per_file,
    check_class_file_type_scope,
    check_module_source_set,
    check_signature_types_in_pool,
    check_source_file_structure,
)
from compiler.analyze.pipeline_definition import build_pipeline
from compiler.parse.driver import _merge_programs, parse_source_files
from compiler.driver import build_staleness
from compiler.driver.build_flags import (
    _anchor_buildflag_paths,
    _dedup_flags,
    _expand_buildflag_vars,
    _reject_banned_buildflags,
    _shared_lib_name,
)
from compiler.driver.build_plan import _include_dirs_of, _write_module_plan
from compiler.driver.build_request import BuildRequest
from compiler.driver.buildinfo import _write_module_buildinfo
from compiler.driver.dependencies import (
    _dep_artifact_dir,
    _dep_is_executable,
    _module_out_dir,
    _resolve_dep_path,
    _resolve_libs_dir,
    load_dependencies,
)
from compiler.driver.headers_writer import write_headers_file

# DEAD-CANDIDATE 2026-11-17 — the inventory comes from the one parse of the headers
# (`staged_kernel().inventory`); the token scan is unreferenced. Remove after a clean
# full-suite run.
# from compiler.parse.kernel_scan import scan as scan_kernel_inventory
from compiler.driver.manifests import (
    dependency_anchor,
    _parse_module_deps,
    load_entrypoint_manifest,
    load_module_manifest,
    parse_lint_overrides,
    load_thread_stack_size,
)
from compiler.driver.pipeline import run_stages
from compiler.driver.foreign_resolution import dependency_foreign_resolver
from compiler.driver.mono_oracle import parse_source, producer_source_reader
from compiler.driver.sidecars import (
    _evir_sidecar_enabled,
    _load_dep_sidecar,
    load_transitive_sidecars,
)
from compiler.driver.source_files import _collect_ev_files


# #30 Phase 4 — destination for `--symbols-out`, set by `evc` before it calls in.
# A module-level setting rather than a parameter threaded through four entry
# points: it is a debug/tooling sink, exactly like the diagnostics-json path,
# and it is read at one site.
SYMBOLS_OUT: str = ""


_INSTALL_MODULE: bool = False  # --install: stage a built library into the libs dir


def set_install_module(enabled: bool) -> None:
    """Enable/disable --install (entry-script wiring)."""
    # A module-level switch, not a `compile_module` parameter: it is read once,
    # by the staleness check, and the entry script sets it before the build.
    global _INSTALL_MODULE
    _INSTALL_MODULE = bool(enabled)


_MODULE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


# DEAD-CANDIDATE 2026-10-05 — no caller: `compile_module` stopped running clang
# when the build plan took over the back half (epm and make compile from the
# plan), and nothing else reads clang stderr. Named for removal by the stage
# restructure design (Phase 5 of 11). Remove after a clean full-suite run.
# # ── clang stderr → .ev source location ────────────────────────────────────────
#
# # Match a clang error/warning location whose path ends in `.ev`. The path
# # captured may be absolute (post-P1a `#line` directives use absolute paths)
# # or relative; we only require the `.ev` extension and the standard clang
# # `path:line:col: severity:` shape. Used to translate the first error in
# # a clang failure into a CES report location.
# _EV_ERROR_RE = re.compile(r'^([^:\n]+\.ev):(\d+):(\d+):\s*(?:error|fatal error):',
#                            re.MULTILINE)
#
#
# def _extract_first_ev_error(stderr_text: str) -> tuple[str, int, int] | None:
#     """Scan clang stderr for the first `<file>.ev:LINE:COL: error:` (or
#     `fatal error`) match and return `(path, line, col)`. Warnings and
#     notes are intentionally skipped — for an E9028 fatal report we want
#     the location that actually broke the build, not a warning that
#     happened to fire on an earlier line. If no .ev error location is
#     present, returns None and the caller falls back to the module
#     manifest path with `(line=0, col=0)`."""
#     m = _EV_ERROR_RE.search(stderr_text)
#     if m is None:
#         return None
#     return (m.group(1), int(m.group(2)), int(m.group(3)))


def compile_module(
    folder_path: str,
    prod_build: bool = False,
    no_inline: bool = False,
    emit_only: bool = False,
    debug_build: bool = False,
    no_clang_char_warnings: bool = False,
    force_build: bool = False,
    incremental: bool = False,
    optimize: bool = False,
    emit_evir: "bool | None" = None,
) -> None:
    """Public entry — full module build (parse + analyze + emit + link).

    `emit_evir` is TRI-STATE — see `resolve_emit_evir`. `None` means the caller did
    not say, which `-prod` may override for an executable; an explicit value may not.
    """
    folder = Path(folder_path).resolve()
    manifest = load_module_manifest(folder)

    # Lint config: resolve the manifest `lint` block into per-code severity
    # overrides NOW — before parsing — so the sink honours them even for the
    # warnings that fire during the parse phase (e.g. W10017). Inert in a
    # normal build (severity_overrides is only consulted under lint_mode).
    if ces._ces and ces._ces.lint_mode:
        ces._ces.severity_overrides = parse_lint_overrides(manifest.lint)

    # §17 + PART I Naming Rules: module name must be a legal identifier. It
    # doubles as the emitted C++ namespace, so it also has to satisfy C++'s
    # identifier rules. Leading underscores are reserved for the compiler.
    if not _MODULE_NAME_RE.match(manifest.name):
        # 9047: module name is not a legal identifier.
        # Reported only inside a CES session; a direct API call still gets the ValueError.
        if ces._ces:
            ces._ces.report_fatal(
                9047, str(folder / f"{manifest.name}.json"), 0, 0, detail=f"name: {manifest.name!r}"
            )
        raise ValueError(
            f"Module name '{manifest.name}' in {manifest.name}.json is not a legal "
            f"identifier. Must match [A-Za-z][A-Za-z0-9_]*. Leading underscores "
            f"are reserved for compiler-generated names. See ENVZN_CONSTITUTION.md "
            f"§17 <ModuleName>.json Fields."
        )
    if manifest.name in RESERVED_EV_NAMES:
        # 9048: module name shadows a reserved ENVZN singleton name.
        # Reported only inside a CES session; a direct API call still gets the ValueError.
        if ces._ces:
            ces._ces.report_fatal(
                9048,
                str(folder / f"{manifest.name}.json"),
                0,
                0,
                detail=f"reserved: {sorted(RESERVED_EV_NAMES)}",
            )
        raise ValueError(
            f"Module name '{manifest.name}' shadows a reserved ENVZN name. "
            f"Reserved names {sorted(RESERVED_EV_NAMES)} may not be used as "
            f"module names. See ENVZN_CONSTITUTION.md §17 Reserved ENVZN Names."
        )

    # The module's C signature catalog, made before evc runs; E9064 when it is not
    # there (c-signature-catalog-design.md §3). Read before parsing, so every FOREIGN
    # BIND is checked against it.
    load_c_catalog(folder, manifest)

    # Subgroup 6 (9012): manifest target must be one of the supported values.
    # Caught here so a mistyped target ("library") aborts before any dep work.
    if manifest.target not in ("executable", "shared_library"):
        # Reported only inside a CES session (the evc CLI), where report_fatal stops the build.
        if ces._ces:
            ces._ces.report_fatal(9012, str(folder / f"{manifest.name}.json"), 0, 0)

    # §21 entry-point convention: executable modules carry a sibling
    # entrypoint.json naming the entry class. Shared libraries must
    # not. Manifest-shape errors (9032-9035) fire from inside the
    # loader; semantic checks against the program AST (9036-9038)
    # fire after parse + analyze below.
    entry_point = load_entrypoint_manifest(folder, manifest)
    # M5.D: the executable's thread stack size (E9060); None = the 8 MB default.
    manifest.thread_stack_bytes = load_thread_stack_size(folder, manifest)

    # Note: folder name vs module name mismatch is no longer flagged — the
    # canonical kernel module is named ENVZN but lives in kernel/.
    # The manifest filename stem vs `name` field check is enforced inside
    # load_module_manifest() instead, which is the load-bearing identity
    # check now that the manifest filename encodes the module name.

    # Resolve dependencies (skip kernel — always implicit)
    raw_deps, build_flags = load_dependencies(folder)
    # Bug #274: this module's OWN relative -I/-L anchor at the module folder (not the
    # process cwd, which is `bootstrap/` for a normal build).
    build_flags.compiler = _anchor_buildflag_paths(build_flags.compiler, folder)
    build_flags.linker = _anchor_buildflag_paths(build_flags.linker, folder)

    # Subgroup 6 (9019): module lists itself as a dependency. Detected by name
    # match against the manifest's own name (the import key for the dep).
    for dependency in raw_deps:
        # A module cannot be its own dependency: it would load its own interface.
        if dependency.name == manifest.name:
            # Reported only inside a CES session (the evc CLI), where report_fatal stops the build.
            if ces._ces:
                ces._ces.report_fatal(9019, *dependency_anchor(folder, dependency.name))

    # Subgroup 6 (9020): same dep name listed twice in dependencies.json.
    dependency_names_seen: set[str] = set()
    for dependency in raw_deps:
        # A second listing of the same name leaves its version and path ambiguous.
        if dependency.name in dependency_names_seen:
            # Reported only inside a CES session (the evc CLI), where report_fatal stops the build.
            if ces._ces:
                ces._ces.report_fatal(9020, *dependency_anchor(folder, dependency.name))
        dependency_names_seen.add(dependency.name)

    libs_directory = _resolve_libs_dir()
    resolved_dependencies: list[tuple[Dependency, Path]] = []
    for dependency in raw_deps:
        # The kernel is implicit for every module and is loaded on its own below,
        # never through the dependency list.
        if dependency.name == "ENVZN":
            continue
        dependency_folder = _resolve_dep_path(dependency, folder, libs_directory)
        resolved_dependencies.append((dependency, dependency_folder))

    dependency_names = [dependency.name for dependency, _ in resolved_dependencies]
    dependency_folders = [dependency_folder for _, dependency_folder in resolved_dependencies]

    # Collect buildFlags from all dependencies and merge with module's own flags.
    # A `path` dep carries its manifest at the dep's module root; a flat-libs dep
    # carries it as `lib/<dep.name>.json`, staged there by --install alongside the
    # .headers/.hpp/.dylib. Either way the dep's own buildFlags — notably native
    # C-library link/include flags (e.g. Networking's -lssl/-lcrypto/-I openssl) —
    # must propagate so a consumer can close its transitive link/include set.
    # (One level, matching what each dep's manifest declares for itself.)
    for dependency, dependency_folder in resolved_dependencies:
        # A `path` dependency carries its manifest at its own module root.
        if dependency.path:
            _, dependency_build_flags = load_dependencies(dependency_folder)
        else:
            # Flat-libs dep: read the staged manifest directly. load_module_manifest
            # can't be pointed at lib/ — it requires exactly one manifest per dir and
            # lib/ holds many — so parse the specific <dep.name>.json.
            dependency_manifest_path = libs_directory / f"{dependency.name}.json"
            # Staged without its manifest: no buildFlags to inherit.
            if not dependency_manifest_path.is_file():
                continue
            try:
                _, dependency_build_flags, _ = _parse_module_deps(
                    json.loads(dependency_manifest_path.read_text()), str(dependency_manifest_path)
                )
            except (json.JSONDecodeError, OSError):
                continue
        # Bug #274: anchor the DEP's relative -I/-L at the DEP's own folder, so the
        # consumer inherits paths that still point into the dependency's tree.
        dependency_anchor_folder = dependency_folder
        build_flags.compiler.extend(
            _anchor_buildflag_paths(dependency_build_flags.compiler, dependency_anchor_folder)
        )
        build_flags.linker.extend(
            _anchor_buildflag_paths(dependency_build_flags.linker, dependency_anchor_folder)
        )

    # De-dup the merged flag lists (order-preserving). The same native flag —
    # e.g. -lssl / -L<openssl> / -I<openssl> — legitimately arrives from several
    # sources: this module's own buildFlags plus every dep that links the same
    # C library. Passing it once keeps the clang/ld command clean (no "ignoring
    # duplicate libraries" / "input unused" noise) without changing link order.
    build_flags.compiler = _dedup_flags(build_flags.compiler)
    build_flags.linker = _dedup_flags(build_flags.linker)

    # #33: expand ${OPENSSL_PREFIX} (and any env var) in the merged buildFlags,
    # running the OpenSSL discovery ladder lazily — only if a flag references it.
    # Replaces the old hardcoded /opt/homebrew/opt/openssl@3 paths, so Networking
    # (and epm, which depends on it) build off arm64-Homebrew, Linux included.
    _expand_buildflag_vars(build_flags)

    # #34 Layer A, the AUTHORITATIVE check — AFTER expansion, never before.
    # `"${EVIL}"` with `EVIL=-fplugin=/tmp/x.dylib` passes every earlier check
    # and lands here as the real flag. Runs on the fully MERGED set, so a
    # dependency's flag is checked on the consumer's line too, which is where it
    # would actually execute.
    _reject_banned_buildflags(build_flags, str(folder), expanded=True)

    # Release optimization of the emitted C++. Appended last so it is
    # authoritative over any module/dep -O in buildFlags.
    #
    # The EXPLICIT `-prod` flag, and nothing else. It used to also fire on
    # `_IS_PROD_COMPILER` — "is this compiler file under bin/ rather than
    # compiler-development/" — which made the optimisation level a property of
    # WHERE THE COMPILER LIVES. Two consequences, both bad: the same source
    # compiled differently depending on which tree invoked it, so a DEV/PROD
    # comparison was never comparing like with like; and `bin/evc` optimised
    # every build whether or not anyone asked, which is why the profile split
    # looked like a regression the moment epm stopped inheriting it.
    #
    # Profile is now stated by the caller everywhere — `PROFILE=` for make,
    # `--prod`/`--dev` for epm, `-prod` here — and inferred nowhere.
    # (2026-09-04.)
    # `-prod` implies it; `--optimize` asks for it WITHOUT the posture change.
    # Posture — ASSERT stripping and `WHEN Build IS RELEASE` — remains keyed on
    # `prod_build` alone, a few lines down at resolve_build_conditionals.
    if prod_build or optimize:
        build_flags.compiler += ["-O3", "-march=native"]
    # SNAPSHOT for the build plan, taken after the manifest merge but BEFORE any
    # further policy is folded in. `-O3 -march=native` above is a PROFILE
    # decision, not something a manifest asked for, and publishing it under
    # `manifestBuildFlags` leaks policy into facts — a consumer that also applies
    # its own profile would then apply it twice. (Found in phase 4: epm read the
    # plan and would have double-applied.)
    manifest_build_flags_snapshot = (
        [flag for flag in build_flags.compiler if flag not in ("-O3", "-march=native")]
        if (prod_build or optimize)
        else list(build_flags.compiler)
    )

    # Opt-in silencer for clang's `-Wcharacter-conversion` (NOT Envzn's own
    # W#### char-conversion warning, which the analyzer owns independently). Used
    # e.g. for the kernel build, where the `OPERATOR AS/INTO` family legitimately
    # does many char-type conversions. Default off. Appended to build_flags.compiler
    # so it reaches every compile invocation (the cmd splices build_flags.compiler).
    if no_clang_char_warnings:
        build_flags.compiler += ["-Wno-character-conversion"]

    ev_files = _collect_ev_files(folder)
    if not ev_files:
        # Subgroup 6 (9009): module folder has no .ev files at all.
        # Reported only inside a CES session; a direct API call still gets the ValueError.
        if ces._ces:
            ces._ces.report_fatal(9009, str(folder), 0, 0)
        raise ValueError(f"No .ev files found in {folder}")

    # ── Incremental rebuild (design §3.1c) ───────────────────────────────────
    # Everything the decision needs is resolved by now — the manifest, the
    # dependency folders and the source set — and nothing expensive has happened
    # yet, so this is the last point at which a skip saves the whole cost.
    #
    # Deliberately OFF for --emit-only (a spot check whose entire purpose is to
    # regenerate the C++) and for --force — UNLESS `--incremental` says the emit
    # is the front half of a real build rather than a spot check, in which case
    # the module deserves the same answer a full `evc <module>` would give.
    # Never on for the bootstrap kernel: it
    # is compiled through a different path whose artifact set this does not model.
    # The kernel is compiled through a different path (kernel_glue's topological
    # class walk) whose artifact set this does not model, so it never skips.
    # Computed here rather than reusing `is_bootstrap_kernel`, which is not
    # established until well after this point.
    module_is_the_kernel = manifest.name == "ENVZN"
    # Tell kernel_glue which side of the bootstrap this build is on, BEFORE any
    # kernel lookup. Only the kernel may proceed without `ENVZN.headers`; for
    # every other module their absence is E9024, not a guess.
    set_building_kernel(module_is_the_kernel)
    if not ((emit_only and not incremental) or force_build or module_is_the_kernel):
        output_directory_for_staleness = _module_out_dir(folder)
        # The staged copies are a target only when THIS invocation stages them.
        #
        # An earlier revision counted them under `--incremental` too, reasoning
        # that epm's plan path always stages what it builds. The reasoning was
        # backwards: epm stages, but `evc --emit-only` does NOT, so demanding a
        # staged artifact from a run that cannot produce one makes the module
        # stale forever — `rm lib/Json.hpp` then rebuilt on every single build,
        # emitting each time and never fixing the thing it was rebuilding for.
        #
        # The split is the honest one: evc owns the EMIT and is stale when its
        # own emitted artifacts are missing; whoever stages owns staging, and
        # epm's `outputIsCurrent` already treats a missing staged copy as stale.
        # (2026-09-04.)
        staged_libs_directory_for_targets = _resolve_libs_dir() if _INSTALL_MODULE else None
        staleness_targets = build_staleness.module_targets(
            output_directory_for_staleness,
            manifest.name,
            manifest.target,
            _shared_lib_name(manifest.name),
            staged_libs_directory_for_targets,
        )
        # `buildinfo.json` is written BY the build, into the module folder. Globbing
        # it as an input makes every module permanently stale — it is always newer
        # than the artifacts it was written beside.
        manifest_files = [
            manifest_path
            for manifest_path in sorted(folder.glob("*.json"))
            if manifest_path.name != "buildinfo.json"
        ]
        staleness_inputs = build_staleness.module_inputs(folder, ev_files, manifest_files)
        staleness_inputs += build_staleness.dependency_artifacts(
            (dependency.name, _dep_artifact_dir(dependency_folder))
            for dependency, dependency_folder in resolved_dependencies
        )
        # The compiler's own sources are an input to every module it builds — a
        # compiler change can alter emitted C++, so an unchanged module built by
        # the old compiler is still stale. `__file__` locates the package (this
        # file sits in compiler/driver/, so the package is two levels up), so this
        # follows a DEV/PROD promote automatically instead of hardcoding a path.
        staleness_inputs += build_staleness.compiler_sources(Path(__file__).resolve().parent.parent)
        kernel_staleness_reason = ""
        try:
            kernel_paths_for_staleness = kernel_paths(find_kernel_dir())
            kernel_artifact_files = build_staleness.kernel_artifacts(
                kernel_paths_for_staleness.root,
                artifact_dir=kernel_paths_for_staleness.build,
                prelude_dir=kernel_paths_for_staleness.native,
            )
            # An empty EV_*.hpp set means the kernel is not built. `_mtime`
            # reports -1.0 for a missing file, so WITHOUT this the whole kernel
            # contribution silently evaporates and every consumer reports
            # up to date against a kernel that is not there — no error, wrong
            # binaries. Force stale instead of raising: on a fresh clone
            # `native/ENVZN.hpp` is tracked, so resolution now SUCCEEDS where it
            # used to fail, and raising would break "build a module before
            # `make kernel`". Forcing a rebuild is self-healing — the build
            # proceeds and fails honestly at the link step if the kernel really
            # is missing.
            if not any(
                kernel_artifact.name.startswith("EV_") for kernel_artifact in kernel_artifact_files
            ):
                kernel_staleness_reason = (
                    f"kernel not built: no EV_*.hpp under {kernel_paths_for_staleness.build}"
                )
            staleness_inputs += kernel_artifact_files
        except (RuntimeError, SystemExit):
            # No kernel resolvable (the kernel's own build, a probe tree): the
            # dependency half simply contributes nothing rather than failing the
            # build over a staleness optimisation. NARROW deliberately — a bare
            # `except Exception` here would also swallow the force-stale signal
            # above and any signature error, re-hiding what it is meant to show.
            pass
        # Case 3 — the source SET, which no timestamp can report.
        source_set_change_reason = build_staleness.sources_changed(
            output_directory_for_staleness, manifest.name, ev_files
        )
        module_is_current, rebuild_reason = build_staleness.is_current(
            staleness_targets,
            staleness_inputs,
            stamp=build_staleness.stamp_path(output_directory_for_staleness, manifest.name),
        )
        # A file added or removed is invisible to the timestamps, so it overrides them.
        if source_set_change_reason:
            module_is_current, rebuild_reason = False, source_set_change_reason
        # An unbuilt kernel forces a rebuild whatever the timestamps say (see above).
        if kernel_staleness_reason:
            module_is_current, rebuild_reason = False, kernel_staleness_reason
        # A sidecar written under another EvIR schema is stale however new it is.
        schema_change_reason = build_staleness.schema_changed(staleness_targets)
        if schema_change_reason:
            module_is_current, rebuild_reason = False, schema_change_reason
        # Nothing this module depends on has changed since its last build.
        if module_is_current:
            print(f"{manifest.name} is up to date")
            return
        # "Why did that rebuild?" is the first question an incremental build
        # provokes, and without an answer it is a black box. Off by default so
        # the common path stays quiet; $EV_BUILD_WHY turns it on.
        if os.environ.get("EV_BUILD_WHY"):
            print(f"[evc] rebuilding {manifest.name}: {rebuild_reason}")

    # The staged kernel, read and parsed ONCE for the whole build — after the
    # up-to-date check, so a build with nothing to do parses nothing
    # (kernel-headers-single-read-design.md). The kernel's own build reads none of
    # its previous output: it declares every name it uses.
    staged = None if module_is_the_kernel else staged_kernel()
    kernel_surface = kernel_build_surface() if staged is None else staged.surface

    # Parse every file, running the analyzer's per-file structure checks right
    # after each one, then the checks over the whole set, then the file-scoped
    # ALIAS rewrite, then merge. Same order as before Phase 4 of 11.
    programs = parse_source_files(
        ev_files,
        after_each_file=lambda source_file, parsed_program: check_source_file_structure(
            source_file, parsed_program, manifest
        ),
    )
    # The rules that judge the module before the verdict ledger opens record what
    # they found held, for the merged Program (Phase 9 of 11, step 4). Each name is
    # added only once its rule has run over every file: a failure stops the build
    # (fatal) or fails it (recoverable), and a failed build's census is refused.
    # An aligned table: its columns are how it reads, so the formatter leaves it alone.
    # fmt: off
    held = {"ENTRY_POINT_VALID",                  # load_entrypoint_manifest: E9032 / E9033, fatal
            "FILE_LAYOUT_LEGAL",                  # the parser: E9003/4/7/8/31, fatal
            "FILE_DECLARES_A_TYPE",               # check_source_file_structure: E9025, E9049
            "MODULE_NAME_MATCHES"}                # check_source_file_structure: E9050
    check_module_source_set(ev_files, programs, manifest, kernel_surface)
    held |= {"TYPE_NAMES_UNIQUE",                 # E9010
             "FOREIGN_ALLOWED",                   # _validate_all_foreigns: E3042
             "FOREIGN_REDECLARATIONS_AGREE"}      # validate_foreign_bind_redeclarations: E2097
    # fmt: on
    write_census(folder, manifest)

    # #48 ALIAS — file-scoped dep-import resolution, also before merging (each
    # Program still owns only its own file's aliases + TypeRefs → naturally
    # file-local). Rewrites bare aliased TypeRefs to their qualified form.
    _resolve_aliases_per_file(programs, kernel_surface)
    held.add("ALIASES_UNAMBIGUOUS")  # E2108
    # A class file's own structs and enums are scoped to that file (E9073). After
    # the ALIAS rewrite, so a bare name an ALIAS bound to a dependency is qualified.
    check_class_file_type_scope(ev_files, programs, manifest.name)
    # A STRUCT or ENUM in a method signature lives in structs.ev / enums.ev (E9074).
    check_signature_types_in_pool(ev_files, programs, manifest.name)

    program = _merge_programs(programs)
    from compiler.analyze.acceptance.proof import hold_module_rule

    for claim_name in sorted(held):
        hold_module_rule(program, claim_name)

    # #5 build-mode: resolve `WHEN Build IS DEBUG/RELEASE` BEFORE any analysis,
    # so the unmatched arm is never type-checked or emitted (§8.6). Posture =
    # the explicit `-prod` flag (RELEASE), matching ASSERT stripping — NOT the
    # location-based `_IS_PROD_COMPILER` optimization marker.
    resolve_build_conditionals(program, release=prod_build)

    # Load dependency .headers up-front so both the analyzer (Phase 4 namespace
    # resolution) and the emitter (cross-module type categorization) see the
    # same dep symbol set.
    #
    # Burn-the-ships slice 2: the bootstrap kernel is also loaded as an
    # implicit dep program (under the "ENVZN" key) for every non-kernel
    # compile. This gives the emitter access to interfaces.ev's parsed
    # AST (Cloneable / Hashable / Equatable / Comparable / Iterator /
    # etc.) so consumer-module `IMPLEMENTS Iface` declarations can
    # resolve `override` markers and signature-shape decisions through
    # the same path user-declared interfaces use. The kernel itself
    # (`is_bootstrap_kernel`) skips this load to avoid a self-loop;
    # kernel probes (manifest name == "ENVZN" but folder != kernel_dir)
    # DO pull in the bootstrap kernel — the probe is testing against the
    # kernel's published API.
    # When the target itself is the kernel, skip find_kernel_dir — it looks
    # for an already-built ENVZN.hpp, which is exactly what this build will
    # generate. Use the target folder as the kernel dir.
    is_kernel_module_early = manifest.name == "ENVZN"
    if is_kernel_module_early:
        early_kernel_directory = folder.resolve()
    else:
        # Every other module builds against the kernel `find_kernel_dir` resolves.
        early_kernel_directory = find_kernel_dir()
    is_bootstrap_kernel_early = (
        is_kernel_module_early and folder.resolve() == early_kernel_directory.resolve()
    )
    early_kernel_paths = kernel_paths(early_kernel_directory)
    dependency_programs: dict[str, Program] = {}
    # #30 Phase 4 — module name → the `.headers` file its declarations came
    # from. A header-parsed decl carries a LINE but no `source_file`
    # (`kernel_glue.parse_headers_file` does not pass one), so `--symbols-out`
    # resolves the file from here instead. Stamping it in the parser would be
    # the smaller diff and the wrong one: filling a previously-empty
    # `source_file` can move `#line` rows, which only golden can see (#15,
    # spike 3). This map is read by the symbol export and by nothing else.
    dependency_header_files: dict[str, str] = {}
    # Phase 3B — `{module_name: SidecarIndex}` for every dep whose `.evir` verified.
    # INDEXES, not decoded modules: opening all 13 staged sidecars is 222 ms against
    # 4,611 ms to decode them, and every module build is its own `evc` process.
    dependency_sidecars: dict = {}
    # The bootstrap kernel is not its own dependency; every other build,
    # kernel probes included, checks against the kernel's published interface.
    if not is_bootstrap_kernel_early:
        kernel_headers = early_kernel_paths.headers
        # The one parse `staged_kernel` already made (and its E9024, when the headers
        # are missing or will not parse): the same file, resolved the same way.
        assert staged is not None
        dependency_programs["ENVZN"] = staged.headers.program
        dependency_header_files["ENVZN"] = str(kernel_headers)
        # DEAD-CANDIDATE 2026-11-17 — the kernel's second parse, and its E9024 checks,
        # now made once by `staged_kernel` (kernel-headers-single-read-design.md).
        # Remove after a clean full-suite run.
        #     if not kernel_headers.exists():
        #         # E9024, not silence (2026-09-22). This `if` used to simply skip,
        #         # leaving `dependency_programs` without the kernel — so every kernel type
        #         # the module names became "does not resolve" and the developer was
        #         # handed E2111 / E2051 / E2103 / E2149 against their own correct
        #         # code. A module cannot be built against a kernel that is not
        #         # staged, and saying so once is the whole remedy: `make install`.
        #         kernel_not_found(
        #             f"kernel headers not found at {kernel_headers}; build and "
        #             f"stage the kernel (`make install`) before building a module "
        #             f"against it."
        #         )
        #     # Always true by now — `kernel_not_found` above does not return — kept as
        #     # the guard the block was written under.
        #     if kernel_headers.exists():
        #         try:
        #             parsed_kernel_headers = parse_headers_file(kernel_headers)
        #             dependency_programs["ENVZN"] = parsed_kernel_headers.program
        #             dependency_header_files["ENVZN"] = str(kernel_headers)
        #         except Exception as parse_error:
        #             # NOT swallowed any more (2026-09-22). Continuing without the
        #             # kernel program left every check that needs a kernel interface
        #             # running on local-only logic, which reads to the developer as
        #             # their own types not existing. If the kernel surface will not
        #             # parse, that is a toolchain fault and the build stops on it.
        #             kernel_not_found(
        #                 f"kernel headers at {kernel_headers} could not be parsed "
        #                 f"({parse_error}); a module cannot be checked against a kernel "
        #                 f"surface that will not parse."
        #             )
        # The kernel's sidecar, read under the guard the block above was written in.
        if kernel_headers.exists():
            # The kernel is loaded HERE, not in the dep loop below, so it needs its own
            # sidecar call — the same asymmetry that makes kernel_emit.py carry its own
            # run_verify and its own writer hook.
            #
            # DELIBERATELY OUTSIDE the try/except above. That handler swallows EVERY
            # exception (a documented tolerance for the headers-parser gap), and a
            # sidecar failure landing inside it would be SILENTLY DISCARDED — turning
            # an unconditionally-fatal E9042 into a shrug. A `.evir` that exists but
            # does not verify must stop the build; that is the whole point of the trust
            # boundary, and a silent fallback would hand the memory-safety walk a file
            # nobody vouched for.
            if _evir_sidecar_enabled():
                # `.build`, not the root: `_load_dep_sidecar` RETURNS SILENTLY
                # when the `.evir` is absent (it is documented as additive), so
                # pointing this at the wrong directory would not fail — it would
                # quietly stop validating the kernel's trust boundary for every
                # consumer module. Flat kernels are unaffected (`build == root`).
                # Phase 3B — COLLECTED, not discarded. The return value was
                # dropped here since the reader was written: the file was opened,
                # sealed-checked, and thrown away, which is the behaviour the
                # sidecar design was opened by criticising. `dependency_sidecars` is what
                # carries a dep's BODIES, which `.headers` has never held.
                kernel_sidecar = _load_dep_sidecar(
                    "ENVZN", early_kernel_paths.build, str(early_kernel_paths.headers)
                )
                # An absent `.evir` is not an error (the sidecar is additive): nothing to record.
                if kernel_sidecar is not None:
                    dependency_sidecars["ENVZN"] = kernel_sidecar
    for dependency, dependency_folder in resolved_dependencies:
        dependency_headers_file = (
            _dep_artifact_dir(dependency_folder) / f"{dependency.name}.headers"
        )
        # A dependency with no staged `.headers` has no interface to load yet.
        if dependency_headers_file.exists():
            dependency_headers = parse_headers_file(dependency_headers_file)
            # 5.1 — Version cross-check: dependencies.json `version` must match
            # the VERSION line at the top of the dep's .headers. Protects against
            # linking against a recompiled-but-incompatible dep, or against a
            # stale dep.
            # Build metadata (`+…`) is ignored, as SemVer §10 requires: the
            # `.headers` VERSION drops it when read, so it is dropped here too.
            if (
                dependency.version
                and dependency_headers.version
                and dependency.version.split("+", 1)[0] != dependency_headers.version
            ):
                # Subgroup 7 (9021): dep version in dependencies.json doesn't
                # match the dep's .headers VERSION. Point at the user-fixable
                # artifact (dependencies.json).
                # Reported only inside a CES session; a direct API call still gets the ValueError.
                if ces._ces:
                    ces._ces.report_fatal(9021, *dependency_anchor(folder, dependency.name))
                raise ValueError(
                    f"Dependency '{dependency.name}' version mismatch: "
                    f"dependencies.json declares '{dependency.version}' but "
                    f"{dependency_headers_file} VERSION is '{dependency_headers.version}'. "
                    f"Rebuild the dependency or update dependencies.json."
                )
            dependency_programs[dependency.name] = dependency_headers.program
            dependency_header_files[dependency.name] = str(dependency_headers_file)
            # `.evir` sidecar (Step 2, env-gated, READ-ONLY — see _load_dep_sidecar).
            if _evir_sidecar_enabled():
                dependency_sidecar = _load_dep_sidecar(
                    dependency.name,
                    _dep_artifact_dir(dependency_folder),
                    str(_dep_artifact_dir(dependency_folder)),
                )
                # An absent `.evir` is not an error (the sidecar is additive): nothing to record.
                if dependency_sidecar is not None:
                    dependency_sidecars[dependency.name] = dependency_sidecar

    # TRANSITIVE. The loop above covers DIRECT dependencies; a walk following a
    # `MethodId` whose owner is two hops away needs that module's `.evir` too, and
    # under THE RULING a reference it cannot decide is a REFUSAL — so one-level
    # loading converts working programs into rejected ones rather than merely
    # weakening the walk. `setdefault` keeps the direct entry when both find one:
    # a direct dep's own artifact dir is the more specific location, and a `path`
    # dependency is not staged in `lib/` at all.
    if _evir_sidecar_enabled() and resolved_dependencies:
        # A transitive miss is FATAL (E9018) like a direct one (#76 Phase 4); the
        # closure no longer swallows its own failures.
        direct_dependency_artifact_directories = tuple(
            str(_dep_artifact_dir(dependency_folder))
            for dependency, dependency_folder in resolved_dependencies
        )
        for transitive_module_name, transitive_sidecar_index in load_transitive_sidecars(
            str(_resolve_libs_dir()),
            [dependency.name for dependency, _ in resolved_dependencies],
            direct_dependency_artifact_directories,
            str(_resolve_libs_dir()),
            skip=tuple(dependency_sidecars),
        ).items():
            dependency_sidecars.setdefault(transitive_module_name, transitive_sidecar_index)
        # DEAD-CANDIDATE 2026-10-14 — the silent handler this replaced; a transitive
        # miss is E9018 now (plan Phase 4). Remove after a clean full-suite run.
        #     try:
        #         ... load_transitive_sidecars(...) ...
        #     except Exception:                            # noqa: BLE001
        #         # The closure is ADDITIVE over the direct loop, which has already run.
        #         # A failure here must not take down a build that one-level loading
        #         # would have completed; the walk refuses on a reference it cannot
        #         # follow, not on a registry that could not be assembled.
        #         pass

    # What this build is asked to do (driver/build_request.py), and what the
    # analysis stage needs (analyze/driver.py).
    build_request = BuildRequest(
        folder=folder,
        manifest=manifest,
        build_flags=build_flags,
        is_kernel_module_early=is_kernel_module_early,
        prod_build=prod_build,
        no_inline=no_inline,
        debug_build=debug_build,
        emit_evir=emit_evir,
        entry_point=entry_point,
        dep_names=dependency_names,
        dep_programs=dependency_programs,
    )
    analysis_arguments = dict(
        module_name=manifest.name,
        build_target=manifest.target,
        module_folder=folder,
        entry_point_manifest=entry_point,
        dependency_programs=dependency_programs,
        dependency_sidecars=dependency_sidecars,
        dependency_header_files=dependency_header_files,
        kernel_headers_path=early_kernel_paths.headers,
        kernel_type_inventory=(
            # A KERNEL build reads none of its own previous output. Its `ENVZN.headers`
            # is what the last build wrote, so scanning it made a GROUP edit take effect
            # one build late, and a cold build different from a rebuild. The kernel
            # declares every type, group and supertype it would have read back, and
            # analyze/driver.py seeds them from source when the inventory is empty.
            inventory_from_program(program, str(folder)) if staged is None else staged.inventory
        ),
        kernel_surface=kernel_surface,
        symbols_out_path=SYMBOLS_OUT,
        cloneable_builtin_names=_CLONEABLE_BUILTINS,
        build_pipeline=build_pipeline,
        foreign_resolver=dependency_foreign_resolver(dependency_programs, dependency_sidecars),
        producer_source=producer_source_reader(),
        parse_source=parse_source,
    )

    # Analyze, lower and emit: one stage pipeline for a module and for the kernel
    # (driver/pipeline.py; the kernel joined it in Phase 5 of 11).
    build_outcome = run_stages(program, build_request, analysis_arguments)
    # Lint mode stops after analysis, with the lint summary's exit code.
    if build_outcome.kind == "lint_finished":
        sys.exit(build_outcome.lint_exit_code)
    finished_request = build_outcome.finished_build_request
    # Set on every outcome but "lint_finished", which exited above.
    assert finished_request is not None
    kernel_paths_for_build = finished_request.kernel_paths
    output_directory = finished_request.output_directory
    cpp_path = finished_request.source_path
    native_cpp_files = finished_request.native_source_files
    native_subdirectory = finished_request.native_subdirectory
    is_kernel_module = finished_request.is_kernel_module
    # Bug #98 follow-up: stop-before-emit guard. The parser + analyzer
    # passes recover from RecoverableError at their per-method catch
    # boundaries and keep printing additional errors up to the
    # `--max-errors` cap. If even one error fired, every downstream
    # phase (kernel-class emit, module-cpp emit, module-hpp emit, the
    # clang invocation that depends on them) would produce cascading
    # noise from an inconsistent program tree. Exit cleanly here
    # instead — the user has the actionable per-method errors and
    # doesn't need a wall of derived clang diagnostics on top.
    if build_outcome.kind == "rejected":
        error_count = build_outcome.error_count
        print(
            f"\n[skipping emit — {error_count} "
            f"error{'' if error_count == 1 else 's'} "
            f"reported above]",
            file=sys.stderr,
        )
        sys.exit(1)

    # Write Envzn declaration file. As of 2026-05-08, the kernel
    # `ENVZN.headers` is auto-generated alongside every other module's
    # `.headers`: STATUS / ProcessResult moved to `structs.ev` and Process
    # moved to `Process.ev` so the parsed kernel program now carries the
    # full surface. Doc-comments captured by the tokenizer's `///` collation
    # pass round-trip through this writer (see `_doc_lines`).
    # The ANALYZED program: under `EV_MONO_EMIT` it is the augmented one (run 2
    # analyzed it; the original only ran the resolution prefix), and the writer
    # leaves its instances out. Otherwise it is `program` itself.
    write_headers_file(
        build_outcome.program if build_outcome.program is not None else program,
        manifest.version,
        output_directory / f"{manifest.name}.headers",
        module_name=manifest.name,
    )

    # The GENERATED provenance unit. `EV_buildinfo_data.c` carries the values that
    # change every build; the kernel branch above writes it after emit, so it does not exist
    # at native-discovery time and the `native/` glob cannot find it. Appended by
    # NAME — the mechanism `nativeSources` already uses — rather than by widening
    # the glob to `build/`, which would sweep up unrelated artifacts. It lives in
    # build/, not native/: `.gitignore` carries `!kernel/native/**`, so a file
    # rewritten every build would leave the tree permanently dirty. (2026-09-03.)
    buildinfo_c_source = output_directory / "EV_buildinfo_data.c"
    if buildinfo_c_source.exists() and buildinfo_c_source not in native_cpp_files:
        native_cpp_files.append(buildinfo_c_source)

    # ── the build plan (phase 3) ─────────────────────────────────────────────
    # Derived HERE, above the `--emit-only` return, so `evc --emit-only` is
    # exactly the front half a build system drives: emit the sources, publish what
    # was emitted and what it needs, stop. Everything below is pure derivation
    # from data already resolved — no clang runs, nothing is written but the plan.
    #
    # The derivations are HOISTED rather than duplicated: the compile loop and the
    # link below consume these same lists, so the plan cannot drift from what evc
    # actually does. `.native.o` naming mirrors the loop exactly — a native source
    # must never collide with the generated `<Module>.o`.
    obj_path = output_directory / f"{manifest.name}.o"
    # #76 Phase 6: each template instance's `.cpp` (written under the build
    # directory by emit) is one more compiled unit, beside the native ones.
    for instance_source in build_outcome.instance_sources:
        if instance_source not in native_cpp_files:
            native_cpp_files.append(instance_source)
    native_obj_paths: list[Path] = [
        output_directory / f"{native_source.stem}.native.o" for native_source in native_cpp_files
    ]
    dependency_link_flags: list[str] = []
    for dependency, dependency_folder in resolved_dependencies:
        # An executable dependency orders the build and links nothing (see
        # `_dep_is_executable`): there is no lib<name> to name.
        if _dep_is_executable(dependency_folder, dependency.name):
            continue
        dependency_artifact_directory = _dep_artifact_dir(dependency_folder)
        dependency_link_flags += [
            f"-L{dependency_artifact_directory}",
            f"-l{dependency.name}",
            f"-Wl,-rpath,{dependency_artifact_directory}",
        ]
    # Bug #34: a kernel-named module IS the kernel and must not link -lENVZN
    # against itself (clang refuses; the install_name collides).
    kernel_link_flags = (
        []
        if is_kernel_module
        else [
            f"-L{kernel_paths_for_build.link_dir}",
            "-lENVZN",
            f"-Wl,-rpath,{kernel_paths_for_build.link_dir}",
        ]
    )

    # Compile generated C++ and any native .cpp siblings to object files.
    # `obj_path` is derived above, with the build plan.
    # Consumer kernel/dep resolution consistency: a dependency that resolves
    # from the staged libs dir ships a `<Dep>.hpp` whose quoted
    # `#include "ENVZN.hpp"` binds to its OWN sibling `<libs>/ENVZN.hpp`. The
    # consumer's bare `#include "ENVZN.hpp"` must resolve to that SAME physical
    # prelude, or the kernel headers reach the TU twice (two inodes → `#pragma
    # once` can't dedupe → `_ev_fbc_*` / class redefinitions). `find_kernel_dir`
    # prefers the kernel SOURCE tree (right for a kernel/self build), but when a
    # dep is consumed from the staged libs dir AND the kernel is staged there
    # too, point the kernel -I at that libs dir so every `ENVZN.hpp` in the TU
    # resolves to one file. Source-resolved deps (explicit `path` → `build/`,
    # no sibling prelude) are unaffected: their quoted include falls through to
    # this same -I, which still agrees with the consumer's.
    # A SPLIT kernel contributes TWO dirs (native/ + build/): the hand-written
    # prelude includes five emitted headers, so a TU that includes ENVZN.hpp
    # reaches across the split. A flat kernel contributes one, byte-identically.
    kernel_include_directories = kernel_paths_for_build.include_dirs()
    if (libs_directory / "ENVZN.hpp").is_file() and any(
        _dep_artifact_dir(dependency_folder) == libs_directory
        for dependency_folder in dependency_folders
    ):
        # The staged libs dir is flat by construction, so one dir still suffices.
        kernel_include_directories = [libs_directory]
    includes = (
        [f"-I{include_directory}" for include_directory in kernel_include_directories]
        + [f"-I{_dep_artifact_dir(dependency_folder)}" for dependency_folder in dependency_folders]
        + [f"-I{output_directory}"]
    )
    if build_outcome.instance_directory is not None:  # #76 Phase 6: the instance headers'
        includes.append(f"-I{build_outcome.instance_directory}")
    if native_subdirectory.is_dir():  # src/-layout native/ shim headers
        includes.append(f"-I{native_subdirectory}")
    # Bug #273: a FOREIGN dependency's PUBLIC header includes its native shim header
    # (Regex's emitted `Regex.hpp` does `#include "native.hpp"`, and inlines calls to the
    # `ev_regex_*` functions it declares), so that header must resolve from the CONSUMER's
    # translation unit as well. The module gets `-I` for its OWN native/ dir just above;
    # a dependency's native/ dir was never added, so every consumer of a FOREIGN module
    # failed to compile ("'native.hpp' file not found" — the Data module build).
    for dependency_folder in dependency_folders:
        dependency_native_directory = dependency_folder / "native"
        # Only a FOREIGN dependency carries a native/ directory.
        if dependency_native_directory.is_dir():
            includes.append(f"-I{dependency_native_directory}")
    # V1 Part E: native include / library flags from the manifest `foreign`
    # block. `foreign_link_flags` is published in the build plan below.
    foreign_link_flags: list[str] = []
    if manifest.foreign is not None:
        includes += [
            f"-I{include_path}" for include_path in getattr(manifest.foreign, "include_paths", [])
        ]
        for foreign_library in getattr(manifest.foreign, "libraries", []):
            # A library on the default search path needs no -L.
            if foreign_library.path:
                foreign_link_flags.append(f"-L{foreign_library.path}")
            foreign_link_flags.append(f"-l{foreign_library.name}")

    # PUBLISHED UNCONDITIONALLY, not only under `--install`. The plan is a
    # DESCRIPTION of what staging this module means, not a record of what this
    # invocation chose to do — and the consumer that most needs it is
    # `--emit-only`, which never passes `--install` and was therefore handed an
    # empty list. epm's plan path then linked the library and staged nothing, so
    # the next module in the chain resolved against whatever an earlier build had
    # left in `lib/`. Gating a fact on a flag that does not change the fact is
    # what made that invisible. (2026-09-04.)
    # WHERE A MODULE INSTALLS DEPENDS ON WHAT IT IS (Brian, 2026-09-04):
    # an EXECUTABLE goes to `bin/`, a LIBRARY and its faces go to `lib/`. The
    # Makefile has always done this (`bin/epm: $(E_OUTPUT)`); the plan did not
    # say so, and an earlier revision of this list ran the LIBRARY shape for
    # both — so an executable's plan advertised `lib<name>.dylib`, a file no
    # executable build produces. Harmless while nothing checked it, and exactly
    # the entry that turns "a missing stage source means stale" into a module
    # that rebuilds forever.
    staged_libs_directory = _resolve_libs_dir()
    stage_pairs = []
    target_kind = getattr(manifest, "target", "")
    # Nothing to stage without a libs directory; the kernel is staged by
    # `make install`, never through this list.
    if staged_libs_directory and not is_kernel_module:
        if target_kind == "shared_library":
            # The four faces plus the manifest: interface (.headers), body
            # (.evir), C++ prelude (.hpp), the library, and the manifest whose
            # buildFlags a consumer inherits.
            for source_directory, staged_file_name in (
                (output_directory, f"{manifest.name}.headers"),
                (output_directory, f"{manifest.name}.evir"),
                (output_directory, f"{manifest.name}.hpp"),
                (output_directory, _shared_lib_name(manifest.name)),
                (folder, f"{manifest.name}.json"),
            ):
                stage_pairs.append(
                    (
                        source_directory / staged_file_name,
                        Path(staged_libs_directory) / staged_file_name,
                    )
                )
            # A template instance's header (#76 Phase 6): the staged prelude
            # `#include`s it by name, so it is part of the interface face — unless
            # the KERNEL stages the same instance. Its copy is authoritative: every
            # consumer includes ENVZN.hpp first, so the shared guard (§9.3) is set
            # before this module's header asks for the file, and the copies differ
            # in shape (the kernel's sits inside `namespace ENVZN`). Overwriting it
            # broke every later kernel include (§9.2: a clash is refused, never
            # overwritten; monoLinkageSmoke, flag-on).
            kernel_owned = _kernel_instance_headers(Path(staged_libs_directory))
            for instance_header in sorted(output_directory.glob("_*.hpp")):
                if instance_header.name in kernel_owned:
                    continue
                stage_pairs.append(
                    (instance_header, Path(staged_libs_directory) / instance_header.name)
                )
        else:
            # An executable installs the BINARY, and only that. Nothing consumes
            # an executable, so its interface and body faces have no reader and
            # are build artifacts rather than deliverables.
            staged_bin_directory = Path(staged_libs_directory).parent / "bin"
            stage_pairs.append(
                (output_directory / manifest.name, staged_bin_directory / manifest.name)
            )
    _write_module_plan(
        stage_pairs=stage_pairs,
        out_dir=output_directory,
        folder=folder,
        manifest=manifest,
        resolved=resolved_dependencies,
        ev_files=ev_files,
        cpp_path=cpp_path,
        obj_path=obj_path,
        native_cpp_files=native_cpp_files,
        native_obj_paths=native_obj_paths,
        include_dirs=_include_dirs_of(includes),
        dep_link=dependency_link_flags,
        kernel_link=kernel_link_flags,
        foreign_link=foreign_link_flags,
        build_flags=build_flags,
        manifest_flags=manifest_build_flags_snapshot,
        is_kernel_module=is_kernel_module,
        prod_build=prod_build,
    )

    # Provenance moves ABOVE the seam (2026-09-04). `_write_module_buildinfo`
    # used to run after a successful LINK — inside the half epm and make took
    # over — so once the plan path became the default, every module built
    # through epm silently stopped getting a `buildinfo.json`, which is exactly
    # the file `run_provenance_audit.sh` reads. A successful EMIT is the right
    # trigger anyway: the provenance describes the sources that produced the
    # artifacts, and emit is what consumes them.
    _write_module_buildinfo(output_directory, folder, manifest)

    # `--emit-only` (golden-harness mode): the analyzer pipeline + emit have
    # run, the `.cpp` / `.hpp` / `.headers` are on disk and the plan is written.
    # Skip the clang compile + link steps — the harness only byte-diffs emitted
    # source, and a build system drives the steps itself from the plan.
    if emit_only:
        # The emit FINISHED, so stamp it. This is the half `--incremental` gates
        # on, and without a stamp here the next run has nothing to compare the
        # compiler's own mtime against but artifacts whose mtimes do not move.
        build_staleness.write_stamp(output_directory, manifest.name)
        build_staleness.write_sources(output_directory, manifest.name, ev_files)
        return

    return


def _kernel_instance_headers(libs_directory: Path) -> set:
    """The instance headers the staged kernel includes (`EV_kernel_includes.hpp`
    names each one) — the files a module must never overwrite in `lib/`."""
    import re

    aggregator = libs_directory / "EV_kernel_includes.hpp"
    try:
        text = aggregator.read_text()
    except OSError:
        return set()
    return set(re.findall(r'#include "(_[^"]+\.hpp)"', text))
