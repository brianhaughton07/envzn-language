# compiler/driver/dependencies.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Finding a module's dependencies and where they live: the libs directory (and its `--libs`
override), dependency paths and the containment checks that keep reads inside the project,
and a module's output directory."""

from __future__ import annotations

from pathlib import Path
import json
import os

from compiler.common import ces
from compiler.common.ast_nodes import BuildFlags
from compiler.common.ast_nodes import Dependency
from compiler.driver.manifests import load_module_manifest


def load_dependencies(folder: Path) -> tuple[list[Dependency], BuildFlags]:
    """Does:    reads a module folder's dependencies and build flags from its manifest.
    When:    driver/module_build.compile_module, once for the module and once per
             dependency folder (for the dependency's build flags).
    Expects: folder: the module folder.
    Returns: (dependencies, build_flags); an empty BuildFlags() when the manifest has none.
    Mutates: nothing.
    Fails:   never of its own.
    Errors:  none of its own; whatever load_module_manifest reports propagates.

    V1 Part E: dependencies + buildFlags + nativeSources now live inline in the
    `<ModuleName>.json` manifest; the legacy `dependencies.json` is read transitionally
    when the manifest declares none of those keys. This is a thin accessor over
    `load_module_manifest`, which performs the merge.
    """
    manifest = load_module_manifest(folder)
    return manifest.dependencies, (manifest.build_flags or BuildFlags())  # type: ignore[return-value]  # loosely-typed manifest fields


# Where installed modules stage their name-stamped artifacts
# (<Name>.headers / <Name>.hpp / lib<Name>.dylib). One default search dir means a
# consumer compiles + links with a single -I/-L. Resolution: the --libs override
# (set via set_libs_dir from the entry script) > $EV_LIBS > the default,
# found cwd-independently by the same ancestor walk find_kernel_dir uses for
# `anc/lib`. find_kernel_dir itself is untouched (the kernel resolves source-
# first with lib/ as its fallback).
_LIBS_DIR_OVERRIDE: "Path | None" = None


def set_libs_dir(p) -> None:
    """Does:    sets or clears the --libs override that _resolve_libs_dir consults first.
    When:    the `evc` entry script, when `--libs` is given.
    Expects: p: the libs directory as a path or string, or None to clear the override.
    Returns: nothing.
    Mutates: the module-global _LIBS_DIR_OVERRIDE, set to the resolved path or None.
    Fails:   never.
    Errors:  never.
    """
    global _LIBS_DIR_OVERRIDE
    _LIBS_DIR_OVERRIDE = Path(p).resolve() if p is not None else None


def _default_libs_dir() -> Path:
    """Does:    finds the default libs directory by walking up from this source file.
    When:    _resolve_libs_dir, when neither --libs nor $EV_LIBS is set.
    Expects: nothing.
    Returns: the nearest ancestor's `lib/` directory that exists; `<cwd>/lib` when no
             ancestor has one, whether or not that exists.
    Mutates: nothing.
    Fails:   never; the cwd fallback is the quiet outcome.
    Errors:  never.
    """
    here = Path(__file__).resolve()
    for anc in here.parents:
        cand = anc / "lib"
        if cand.is_dir():
            return cand
    return Path.cwd() / "lib"


def _resolve_libs_dir() -> Path:
    """Does:    picks the flat libs directory that installed modules stage their artifacts in.
    When:    driver/module_build.compile_module, to resolve dependencies, stage an install
             and pass `-I`/`-L` paths, and when planning what an install stages.
    Expects: nothing; it reads _LIBS_DIR_OVERRIDE, $EV_LIBS and $ENVZN_ROOT.
    Returns: the --libs override, else $EV_LIBS resolved, else the default Envzn/lib from
             _default_libs_dir, else $ENVZN_ROOT/lib, consulted only when the default does
             not exist and ENVZN_ROOT is absolute with a `lib/`.
    Mutates: nothing.
    Fails:   returns the default even when it does not exist and ENVZN_ROOT cannot stand in.
    Errors:  never.
    """
    if _LIBS_DIR_OVERRIDE is not None:
        return _LIBS_DIR_OVERRIDE
    env = os.environ.get("EV_LIBS")
    if env:
        return Path(env).resolve()
    default = _default_libs_dir()
    # ENVZN_ROOT — the LAST RESORT, shared with epm's resolver:
    # an ABSOLUTE path to an Envzn tree, consulted only when the compiler-relative
    # default does not exist (a compiler installed away from its tree). A relative
    # value is ignored — a fallback that depends on the cwd is not a fallback.
    if not default.is_dir():
        root = os.environ.get("ENVZN_ROOT", "")
        if root and os.path.isabs(root) and (Path(root) / "lib").is_dir():
            return Path(root) / "lib"
    return default


#
# The compiler reads files whose paths come from a manifest. They were resolved
# but never BOUNDED, so a manifest could steer a read anywhere on disk — into the
# translation unit, or into a diagnostic. Measured, not theorised: before this
# check `"nativeSources": ["../_outside/leak.cpp"]` compiled and linked; a
# symlinked `src/Leaked.ev` was parsed and its class reached the TU; and a
# symlinked `src/` DIRECTORY put the whole scan outside the module, with the
# outside path emitted into a `#line` directive — the read-back channel that
# makes this exploitable rather than merely ugly.
#
# It is NOT a `..` ban. Legitimate sibling dependencies traverse upward
# (`"path": "../../evTest"` is the standard module-test pattern), so a `..` ban
# would break the dependency system on day one. Canonicalize, THEN contain: one
# check defuses both escape vectors, because `resolve()` has already followed any
# symlink by the time `is_relative_to` runs. No separate symlink ban is needed,
# and none is wanted.
#
# TOCTOU is ACCEPTED. This is a build tool, not a kernel: an attacker who can
# race the filesystem between our `resolve()` and our `open()` already has local
# write access to the project directory.
#
# The dependency `path` check reuses this helper with a different root.
def _contained(path: Path, root: Path) -> bool:
    """Does:    tests whether `path`, resolved, lies inside `root`.
    When:    _reject_escaping_read and _reject_escaping_dep_path.
    Expects: path: any path, existing or not. root: an ALREADY canonical path —
             `compile_module` resolves `folder` on entry, so a module read passes one that is.
    Returns: True when the resolved path is `root` or below it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Two properties worth knowing before you reuse this:

      * `resolve()` on a NON-EXISTENT path does not raise in modern pathlib; it
        returns a resolved candidate, which contains correctly. So this is safe
        to call BEFORE an existence check — and it must be, or an escaping-and-
        missing path reports FileNotFoundError and hides the real fault.
      * `is_relative_to` is case-SENSITIVE while APFS is not. A case-differing
        spelling therefore fails CLOSED (rejects), which is the safe direction.
    """
    return path.resolve().is_relative_to(root)


def _reject_escaping_read(
    path: Path, root: Path, surface: str, declared: str, report_at: str
) -> None:
    """Does:    rejects a read whose path resolves outside the module folder.
    When:    driver/source_files._collect_ev_files (the source directory and each `.ev`
             file) and driver/build_request.finish_build_request_after_analysis (native
             source directories and files, manifest nativeSources, native headers), before
             any file is opened.
    Expects: path: the path to be read. root: the canonical module folder. surface: what
             named the path, for the message. declared: the spelling the developer wrote
             (or the file name the glob yielded). report_at: the file the diagnostic is
             reported against.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the path is contained.
    Errors:  E9052, fatal, so the build fails; with no CES engine active, a ValueError
             carrying E9052.

    The RESOLVED path goes in the detail too, because when the culprit is a symlink the
    declared spelling looks entirely innocent.
    """
    if _contained(path, root):
        return
    resolved = path.resolve()
    if ces._ces:
        ces._ces.report_fatal(
            9052,
            report_at,
            0,
            0,
            detail=(
                f"{surface} names {declared!r}, which resolves to {resolved} "
                f"— outside the module folder {root}. The compiler only "
                f"reads files inside the module it is building. Move the "
                f"file into the module (or vendor it in) rather than "
                f"pointing outside."
            ),
        )
    raise ValueError(f"E9052: {surface} {declared!r} resolves to {resolved}, outside {root}")


#
# The module-read check bounds what a module may read of ITSELF. This bounds where a module may
# say its DEPENDENCIES live. Same primitive, wider root: a dependency legitimately
# sits outside the consuming module (`"path": "../../evTest"` is the standard
# module-test pattern), so the module folder alone is far too tight.
#
# THREE FIXED ROOTS, none discovered by searching upward from the module. An
# earlier draft defined the root as "the nearest ancestor containing a lib/",
# which is unbounded: a module under /usr/local climbs to /usr/lib and yields
# /usr as the allowed root, silently, and differently depending on where the
# module sits. A containment root inferred from the POSITION of the thing being
# contained is not a bound. R2/R3 come from the driver instead, so the root is
# the same wherever the module is.
#
# The roots are grounded in epm's own resolver rather than guessed at.
# `epm/src/Resolver.ev` searches exactly four places, and every one is under the
# project root: the declared `path`, `./<name>/`, `./lib/<name>/`, and
# `<cacheDir>/<name>@<version>/` — where `Config.ev` defaults cacheDir to the
# project-local `./.epm/packages`. (`install_location = "global"` is declared in
# a comment and implemented nowhere, so no epm configuration today puts a
# dependency outside these roots. When global lands it brings an explicit
# `--allow-read-root` grant; do not widen these roots for it in advance.)
#
# NOTE for anyone comparing the two tools: the compiler anchors a dependency
# `path` at the DECLARING manifest, epm anchors it at the WORKSPACE ROOT. Both
# are correct — the compiler builds one module and is reading that module's own
# manifest; epm resolves a graph within one workspace where packages are
# siblings. That is not a defect and does not need reconciling here.
def _dep_path_roots(module_folder: Path, libs_dir: Path) -> tuple[Path, Path, Path]:
    """Does:    lists the three roots a dependency `path` may resolve inside.
    When:    _reject_escaping_dep_path.
    Expects: module_folder: the consuming module's folder. libs_dir: the libs directory,
             possibly unresolved.
    Returns: (R1, R2, R3), each resolved, as described below.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    R1 the consuming module's own folder — a self-contained package's internal
       `./vendor/Bar`, wherever on disk that package happens to live;
    R2 `libs_dir` — where `--install` stages dependencies, and which may sit
       outside the project when `--libs` / `$EV_LIBS` says so;
    R3 `libs_dir.parent` — the project the driver is operating in, which is what
       makes `../../evTest` and every sibling pattern legal.

    A fourth root, the module's own parent, is narrower and is tested
    separately: see `_is_parent_module`.

    Resolved here because `_contained` requires a canonical root and `--libs`
    may arrive unresolved."""
    libs = libs_dir.resolve()
    return (module_folder.resolve(), libs, libs.parent)


def _is_parent_module(p: Path, dep: Dependency, module_folder: Path) -> bool:
    """Does:    tests R4: the dependency IS the consuming module's immediate parent, and that
             folder is the module the dependency names.
    When:    _reject_escaping_dep_path, after the three roots fail to contain the path.
    Expects: p: the dependency's path. dep: the Dependency. module_folder: the consuming
             module's folder.
    Returns: True when `p` resolves to the parent folder and that folder holds
             `<dep.name>.json` whose `name` is dep.name.
    Mutates: nothing.
    Fails:   returns False when the manifest is missing, unreadable or not valid JSON.
    Errors:  never.

    This is how a module's `tests/` reaches the module it tests (`"path": "../"`).
    Inside the Envzn repo R3 already covers it; outside,
    R3 is the Envzn checkout, so without R4 a scaffolded module could not build
    its own tests before installing itself.

    Deliberately narrow, because read-path containment exists to bound what a
    manifest can reach. It is ONE fixed folder, never a search (the unbounded
    ancestor search would bound nothing), and the folder must
    hold `<dep.name>.json` declaring that same name — so `../` reaches the parent
    module and nothing else: not an arbitrary directory, not a grandparent."""
    parent = module_folder.resolve().parent
    if p.resolve() != parent:
        return False
    try:
        data = json.loads((parent / f"{dep.name}.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("name") == dep.name


def _reject_escaping_dep_path(
    p: Path, dep: Dependency, module_folder: Path, libs_dir: Path
) -> None:
    """Does:    rejects a dependency path that resolves outside the three roots and is not
             the module's own parent module (R4).
    When:    _resolve_dep_path, for a dependency with an explicit `path`; also
             tests/test_dep_path_parent_root.py.
    Expects: p: the dependency's path. dep: the Dependency. module_folder: the consuming
             module's folder. libs_dir: the libs directory.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the path is contained.
    Errors:  E9053, fatal, so the build fails; with no CES engine active, a ValueError
             carrying E9053.

    Ordered BEFORE the `is_dir()` test in `_resolve_dep_path`, so an escaping
    path is diagnosed as an escape rather than as a missing directory."""
    roots = _dep_path_roots(module_folder, libs_dir)
    if any(_contained(p, r) for r in roots) or _is_parent_module(p, dep, module_folder):
        return
    resolved = p.resolve()
    if ces._ces:
        ces._ces.report_fatal(
            9053,
            str(module_folder),
            0,
            0,
            detail=(
                f"dependency {dep.name!r} declares path {dep.path!r}, which "
                f"resolves to {resolved} — outside the module ({roots[0]}), "
                f"the library directory ({roots[1]}), the project "
                f"({roots[2]}) and the module's parent module. Install the dependency so it resolves by "
                f"name, or move it inside the project."
            ),
        )
    raise ValueError(
        f"E9053: dependency {dep.name!r} path {dep.path!r} resolves to "
        f"{resolved}, outside the module, the libs dir and the project"
    )


def _dep_is_executable(dep_base: Path, name: str) -> bool:
    """Does:    tests whether the dependency at `dep_base` builds an EXECUTABLE.
    When:    driver/module_build.compile_module, gathering link flags, so an executable
             dependency adds no `-l`; also tests/test_dep_path_parent_root.py.
    Expects: dep_base: the dependency's folder. name: the dependency's name.
    Returns: True when `<name>.json` there declares `"target": "executable"`.
    Mutates: nothing.
    Fails:   returns False when the manifest is missing, unreadable or not valid JSON.
    Errors:  never.

    A dependency on an executable is BUILD ORDER ONLY: it guarantees the
    executable is built first and contributes nothing to the link, because there
    is no library to link. The case is a module's `tests/` naming its executable
    parent: the parent is the only
    module above `tests/`, and the dependency is how `epm build test` builds it
    first. Linking it as `-l<name>` would fail.

    Read from the dependency's own `<name>.json`; a folder without one (a staged
    flat `lib/` entry) is a library, since executables are never staged there."""
    try:
        data = json.loads((dep_base / f"{name}.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("target") == "executable"


def _dep_artifact_dir(dep_base: Path) -> Path:
    """Does:    finds the directory holding a dependency's emitted artifacts
             (.headers/.hpp/.dylib).
    When:    driver/module_build.compile_module, wherever it reads a dependency's
             headers, includes or libraries.
    Expects: dep_base: the dependency's folder, or the flat libs dir.
    Returns: `dep_base/build` when it exists (a src/-layout dependency), else dep_base (a
             flat dependency, and the flat libs dir), so flat deps stay byte-identical.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    build = dep_base / "build"
    return build if build.is_dir() else dep_base


def _resolve_dep_path(dep: Dependency, module_folder: Path, libs_dir: Path) -> Path:
    """Does:    resolves a dependency's base directory.
    When:    driver/module_build.compile_module, once per declared dependency.
    Expects: dep: the Dependency. module_folder: the consuming module's folder, which a
             relative `path` is anchored at. libs_dir: the flat libs directory.
    Returns: with an explicit `path` (back-compat: smokes + unmigrated trees), the dep's
             module folder (manifest at root; artifacts located via `_dep_artifact_dir`);
             otherwise `libs_dir`, when it holds `<Name>.headers` (the name-stamped flat
             files `<Name>.headers` + `<Name>.hpp` + `lib<Name>.dylib`).
    Mutates: nothing.
    Fails:   never quietly.
    Errors:  E9053 through _reject_escaping_dep_path for an escaping `path`; E9002 for a
             `path` that is not a directory, or for a dependency with no `path` and no
             `<Name>.headers` in libs_dir. Each is fatal, so the build fails; with no CES
             engine active, a FileNotFoundError for E9002.
    """
    if dep.path:
        p = Path(dep.path)
        if not p.is_absolute():
            p = (module_folder / p).resolve()
        # #36b: contained BEFORE the is_dir() test below, so an escaping path
        # reports the escape rather than 9002 "path doesn't exist". An ABSOLUTE
        # `path` skips the join above and is therefore never resolved here —
        # `_contained` resolves internally, so both spellings are checked alike.
        # The rule is about the RESOLVED location, never the spelling: absolute
        # dependency paths are legitimate and in use (two in the corpus today).
        _reject_escaping_dep_path(p, dep, module_folder, libs_dir)
        if not p.is_dir():
            # Subgroup 6 (9002): explicit path doesn't exist on disk.
            if ces._ces:
                ces._ces.report_fatal(9002, str(p), 0, 0)  # RESOURCE: the missing folder
            raise FileNotFoundError(f"Dependency path not found: {p}")
        return p
    # Flat libs model: name-stamped files in the libs dir (no per-name subfolder).
    if (libs_dir / f"{dep.name}.headers").is_file():
        return libs_dir
    # Subgroup 6 (9002): no explicit path and not installed in the libs dir.
    if ces._ces:
        ces._ces.report_fatal(9002, str(libs_dir / f"{dep.name}.headers"), 0, 0)  # RESOURCE
    raise FileNotFoundError(
        f"Cannot resolve dependency '{dep.name}@{dep.version}' — no 'path' and "
        f"no '{dep.name}.headers' in libs dir {libs_dir}. Add a 'path', set "
        f"--libs DIR / $EV_LIBS, or install the dependency."
    )


def _module_out_dir(folder: Path) -> Path:
    """Does:    picks where a module's EMITTED artifacts go.
    When:    driver/module_build.compile_module (the staleness check) and
             driver/build_request.finish_build_request_after_analysis.
    Expects: folder: the module folder.
    Returns: `folder/build` when `folder/src` exists, else `folder` itself.
    Mutates: nothing; the directory is not created.
    Fails:   never.
    Errors:  never.

    src/-layout modules emit into a gitignored `build/`; flat modules (smokes,
    negatives, kernel_probe, unmigrated trees) keep writing to the module root,
    so `out_dir is folder` there → byte-identical.

    Note the gate is `src/` existing, NOT the module's identity — which is why
    giving the kernel a `src/` flips its artifact location too, and why this had
    to become one function instead of the same expression written twice."""
    build = folder / "build"
    return build if (folder / "src").is_dir() else folder
