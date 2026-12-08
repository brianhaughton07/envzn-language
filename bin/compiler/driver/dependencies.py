# compiler/driver/dependencies.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Finding a module's dependencies and where they live: the libs directory (and its `--libs`
override), dependency paths and the containment checks that keep reads inside the project,
and a module's output directory. Moved out of module_driver.py in Phase 3 of 11 of the
compiler stage restructure."""

from __future__ import annotations

from pathlib import Path
import json
import os

from compiler.common import ces
from compiler.common.ast_nodes import BuildFlags
from compiler.common.ast_nodes import Dependency
from compiler.driver.manifests import load_module_manifest


def load_dependencies(folder: Path) -> tuple[list[Dependency], BuildFlags]:
    """Return (dependencies, build_flags) for a module folder.

    V1 Part E: dependencies + buildFlags + nativeSources now live inline in
    the `<ModuleName>.json` manifest; the legacy `dependencies.json` is read
    transitionally when the manifest declares none of those keys. This is a
    thin accessor over `load_module_manifest`, which performs the merge.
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
    """Set/clear the --libs override (entry-script wiring)."""
    global _LIBS_DIR_OVERRIDE
    _LIBS_DIR_OVERRIDE = Path(p).resolve() if p is not None else None


def _default_libs_dir() -> Path:
    here = Path(__file__).resolve()
    for anc in here.parents:
        cand = anc / "lib"
        if cand.is_dir():
            return cand
    return Path.cwd() / "lib"


def _resolve_libs_dir() -> Path:
    """Flat libs dir: --libs override > $EV_LIBS > default Envzn/lib > $ENVZN_ROOT/lib."""
    if _LIBS_DIR_OVERRIDE is not None:
        return _LIBS_DIR_OVERRIDE
    env = os.environ.get("EV_LIBS")
    if env:
        return Path(env).resolve()
    default = _default_libs_dir()
    # ENVZN_ROOT — the LAST RESORT (Brian, 2026-09-27), shared with epm's resolver:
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
# Design: docs/specifications-drafted/read-path-containment-design.md (Phase 1).
# Phase 2 (#36b, a dependency `path`) reuses this helper with a different root.
def _contained(path: Path, root: Path) -> bool:
    """True if `path` resolves inside `root`.

    `root` must ALREADY be canonical — `compile_module` resolves `folder` on
    entry, so Phase 1 passes one that is.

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
    """Fire E9052 unless `path` is contained by `root`.

    `declared` is the spelling the developer wrote (or the file name the glob
    yielded); the RESOLVED path goes in the detail too, because when the culprit
    is a symlink the declared spelling looks entirely innocent."""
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
# Phase 1 bounds what a module may read of ITSELF. This bounds where a module may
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
#
# Design: docs/specifications-drafted/read-path-containment-design.md (Phase 2).
def _dep_path_roots(module_folder: Path, libs_dir: Path) -> tuple[Path, Path, Path]:
    """The three roots a dependency `path` may resolve inside.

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
    """R4: the dependency IS the consuming module's immediate parent, and that
    folder is the module the dependency names.

    This is how a module's `tests/` reaches the module it tests (`"path": "../"`,
    epm-upgrade-design C20). Inside the Envzn repo R3 already covers it; outside,
    R3 is the Envzn checkout, so without R4 a scaffolded module could not build
    its own tests before installing itself (Brian, 2026-10-08).

    Deliberately narrow, because read-path containment exists to bound what a
    manifest can reach. It is ONE fixed folder, never a search (the unbounded
    ancestor search is what allow-read-root-design.md rejects), and the folder must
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
    """Fire E9053 unless `p` is inside one of the three roots, or is the
    module's own parent module (R4).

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
    """Does the dependency at `dep_base` build an EXECUTABLE?

    A dependency on an executable is BUILD ORDER ONLY: it guarantees the
    executable is built first and contributes nothing to the link, because there
    is no library to link. The case is a module's `tests/` naming its executable
    parent (epm-upgrade-design §3.2, Brian 2026-10-08): the parent is the only
    module above `tests/`, and the dependency is how `epm build test` builds it
    first. Before this, the parent became `-l<name>` and the link failed.

    Read from the dependency's own `<name>.json`; a folder without one (a staged
    flat `lib/` entry) is a library, since executables are never staged there."""
    try:
        data = json.loads((dep_base / f"{name}.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("target") == "executable"


def _dep_artifact_dir(dep_base: Path) -> Path:
    """Directory holding a dependency's emitted artifacts (.headers/.hpp/.dylib).
    A src/-layout dep emits into build/; a flat dep (and the flat libs dir) keeps
    them at the base. Gated on build/ existing → flat deps unchanged (byte-id)."""
    build = dep_base / "build"
    return build if build.is_dir() else dep_base


def _resolve_dep_path(dep: Dependency, module_folder: Path, libs_dir: Path) -> Path:
    """Resolve a dependency's base directory.

    - Explicit `path` wins (back-compat: smokes + unmigrated trees) → the dep's
      module folder (manifest at root; artifacts located via `_dep_artifact_dir`).
    - Otherwise the dependency resolves from the flat `libs_dir` as name-stamped
      files (`<libs>/<Name>.headers` + `<Name>.hpp` + `lib<Name>.dylib`) → returns
      `libs_dir`.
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
    """Where a module's EMITTED artifacts go.

    src/-layout modules emit into a gitignored `build/`; flat modules (smokes,
    negatives, kernel_probe, unmigrated trees) keep writing to the module root,
    so `out_dir is folder` there → byte-identical.

    Note the gate is `src/` existing, NOT the module's identity — which is why
    giving the kernel a `src/` flips its artifact location too, and why this had
    to become one function instead of the same expression written twice."""
    build = folder / "build"
    return build if (folder / "src").is_dir() else folder
