# compiler/driver/kernel_paths.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Where the kernel is, and what its staged `ENVZN.headers` declares: kernel
discovery (`find_kernel_dir`, `kernel_paths`, the `--kernel-dir` override), the
`.headers` reader (`parse_headers_file`), and `staged_kernel`, the one reader of
`ENVZN.headers`. The analyzer receives the kernel surface as a value
(`KernelSurface`); no analyzer file imports this module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy

from compiler.common.ast_nodes import restamp_nids
from typing import Any, NoReturn

from compiler.common import ces
from compiler.common.ast_nodes import *  # noqa: F401,F403  (AST node types)
from compiler.parse.parser import Parser
from compiler.parse.tokens import tokenize
from compiler.analyze.kernel_surface_names import _declared_type_names
from compiler.common.kernel_surface import KernelSurface
from compiler.common.kernel_inventory import KernelInventory, inventory_from_program
from compiler.common.ces import CompilerInvariantError


_KERNEL_DIR_OVERRIDE: "Path | None" = None

# `find_kernel_dir` is called ~8x per build and now stats more candidates per
# ancestor; the walk is pure filesystem lookup, so memoize it. Keyed on the cwd
# because two of the candidate groups are cwd-relative.
_FIND_KERNEL_DIR_MEMO: dict[str, Path] = {}


def set_kernel_dir_override(path) -> None:
    """Does:    records an explicit kernel directory, the one find_kernel_dir checks first.
    When:    evc, when `--kernel-dir` is given.
    Expects: path: the directory, or a falsy value to clear the override.
    Returns: nothing.
    Mutates: _KERNEL_DIR_OVERRIDE; clears the find_kernel_dir memo and the staged-kernel
             memo, so no earlier answer outlives the change.
    Fails:   never; the path is not checked here (find_kernel_dir checks it).
    Errors:  never.
    """
    global _KERNEL_DIR_OVERRIDE
    _KERNEL_DIR_OVERRIDE = Path(path) if path else None
    _FIND_KERNEL_DIR_MEMO.clear()
    _STAGED_KERNEL.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Kernel directory SHAPE — flat vs split.
#
# A kernel directory comes in two shapes, and every consumer needs to know
# which it is holding:
#
#   FLAT   — everything in one directory. This is the staged `lib/` that
#            `make install` writes (the redistributable form a downloaded
#            module builds against), and it is what the kernel source tree
#            itself looked like before the `kernel/` re-layout.
#   SPLIT  — the standard module layout:
#            authored `.ev` under `src/`, hand-written C/C++ under `native/`,
#            and every emitted artifact under `build/`.
#
# The shape is decided by AUTHORED, TRACKED content — never by `build/`.
# `build/` is gitignored, so a fresh clone has none; keying the shape on it
# would flip the answer between "before the first build" and "after", which is
# precisely the half-formed hazard this type exists to rule out.
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class KernelPaths:
    """Where each kind of kernel file lives, for either shape.

    For a FLAT directory every field collapses back to `root`, so each derived
    value is the identical `Path` the pre-split code computed by hand — that
    identity is what lets this land while the kernel is still flat."""

    root: Path  # holds ENVZN.json
    src: Path  # authored .ev
    native: Path  # hand-written .hpp/.h/.c/.cpp, incl. ENVZN.{hpp,cpp}
    build: Path  # every emitted artifact, the .o files, and the dylib
    is_split: bool

    def include_dirs(self) -> list[Path]:
        """Does:    lists the kernel's `-I` directories, in search order.
        When:    driver/module_build.py, building the native compile line; driver/build_plan.py,
                 writing the plan's includeDirs.
        Expects: nothing.
        Returns: [native, build] for a split kernel; [root] for a flat one.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Two dirs are REQUIRED when split, not a stylistic choice: the
        hand-written `ENVZN.hpp` includes EMITTED headers (`EV_foreign.hpp`,
        `EV_kernel_includes.hpp`, `EV_buildinfo_data.hpp`), so a TU that includes
        the prelude reaches across the split and needs both sides on the path.
        """
        return [self.native, self.build] if self.is_split else [self.root]

    @property
    def link_dir(self) -> Path:
        """Does:    names the directory for `-L` and `-rpath`, where `libENVZN.*` is written.
        When:    driver/module_build.py and driver/build_plan.py, building the link arguments.
        Expects: nothing.
        Returns: the `build` directory, which is `root` for a flat kernel.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.build

    @property
    def headers(self) -> Path:
        """Does:    names the kernel's `ENVZN.headers` file.
        When:    staged_kernel, kernel_sidecars_for_single_file, driver/module_build.py; tests.
        Expects: nothing.
        Returns: `<build>/ENVZN.headers`; the file may not exist.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.build / "ENVZN.headers"

    @property
    def evir(self) -> Path:
        """Does:    names the kernel's `ENVZN.evir` sidecar.
        When:    no reader in compiler/ or tests/ today; the sidecar loader takes `build` instead.
        Expects: nothing.
        Returns: `<build>/ENVZN.evir`; the file may not exist.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.build / "ENVZN.evir"

    @property
    def prelude(self) -> Path:
        """Does:    names the hand-written kernel prelude, `ENVZN.hpp`.
        When:    no reader in compiler/ or tests/ today.
        Expects: nothing.
        Returns: `<native>/ENVZN.hpp`, which is `<root>/ENVZN.hpp` for a flat kernel.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.native / "ENVZN.hpp"

    @property
    def kernel_cpp(self) -> Path:
        """Does:    names the hand-written kernel translation unit, `ENVZN.cpp`.
        When:    driver/build_request.finish_build_request_after_analysis, when a split kernel
                 builds itself: this is its source path, kept out of the native glob.
        Expects: nothing.
        Returns: `<native>/ENVZN.cpp`, which is `<root>/ENVZN.cpp` for a flat kernel.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.native / "ENVZN.cpp"

    @property
    def manifest(self) -> Path:
        """Does:    names the kernel's manifest, `ENVZN.json`.
        When:    no reader in compiler/ or tests/ today.
        Expects: nothing.
        Returns: `<root>/ENVZN.json`; the file may not exist.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.root / "ENVZN.json"


def looks_like_kernel_dir(p: Path) -> bool:
    """Does:    tests whether a directory is a kernel directory of either shape.
    When:    find_kernel_dir, for the `--kernel-dir` override and every candidate it tries.
    Expects: p: a directory path; it need not exist.
    Returns: True when `ENVZN.hpp` is a file at `p` or in `p/native`; else False.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (p / "ENVZN.hpp").is_file() or (p / "native" / "ENVZN.hpp").is_file()


_KERNEL_PATHS_MEMO: dict[str, KernelPaths] = {}


def kernel_not_found(msg: str) -> NoReturn:
    """Does:    reports a kernel fault as E9024 and stops: THE E9024 door.
    When:    find_kernel_dir (a bad `--kernel-dir`, no kernel at any origin), staged_kernel
             (headers missing or unparseable), and _kernel_shape_error (a half-formed tree).
    Expects: msg: the operator-facing detail; the catalog carries the sentence.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E9024, fatal, so the build fails, reported with no location. With no CES
             engine (a unit test, a tool), a RuntimeError carrying msg.

    Every E9024 condition comes through here because all of them share one
    property: there is no `.ev` location to attribute the fault to. The
    build is wrong about its TOOLCHAIN, not about the developer's program.

    One door rather than seven also settles this code's standing with the
    span census: `at=` cannot be supplied where no node exists, so the honest
    arrangement is a single location-less reporter that the ratchet counts
    once, not a fresh one at every site that notices.
    """
    # Outside a CES session (a unit test, a tool) there is no reporter; the raise still stops.
    if ces._ces:
        ces._ces.report_fatal(9024, "", 0, 0)
    raise RuntimeError(msg)


def _kernel_shape_error(msg: str) -> NoReturn:
    """Does:    reports a half-formed kernel tree as E9024 and stops: FATAL, never a guess.
    When:    kernel_paths, on a bad directory shape; find_kernel_dir, on two source trees at
             one origin.
    Expects: msg: what is wrong with the tree, and what to delete or move.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E9024 through kernel_not_found, fatal, so the build fails; a RuntimeError with
             no CES engine.

    Every condition routed here is a state in which the compiler would
    otherwise build silently against the wrong sources — and a warning in a
    scripted `make`/harness run scrolls past unread.
    """
    kernel_not_found(msg)


def kernel_paths(root: Path) -> KernelPaths:
    """Does:    resolves a kernel directory into its per-kind sub-paths, after checking that its
             shape is whole.
    When:    driver/build_request.py, driver/module_build.py and driver/single_file.py, on
             the directory find_kernel_dir returns (or the kernel's own folder);
             staged_kernel; kernel_sidecars_for_single_file; tests.
    Expects: root: the kernel's root directory, as a Path or a string.
    Returns: a KernelPaths: split (src/, native/, build/) when `native/ENVZN.hpp` exists,
             otherwise flat, every field `root`. Memoized on the resolved root for the
             process, so a directory is checked once.
    Mutates: _KERNEL_PATHS_MEMO.
    Fails:   never quietly; an unreadable `native/EV_*.hpp` is skipped in the stale-header
             scan.
    Errors:  E9024 (_kernel_shape_error), fatal, so the build fails, when both preludes
             exist, when neither does, when a split kernel has no src/, when src/ exists
             beside a root prelude (a half-migrated tree), or when an AUTO-GENERATED header
             sits in native/, where it would shadow the emitted copy in build/.
    """
    memo_key = str(Path(root).resolve())
    memo_hit = _KERNEL_PATHS_MEMO.get(memo_key)
    # The shape checks below stat the filesystem; once a directory has passed
    # them in this process, its answer cannot change.
    if memo_hit is not None:
        return memo_hit

    root = Path(root)
    flat_prelude = (root / "ENVZN.hpp").is_file()
    split_prelude = (root / "native" / "ENVZN.hpp").is_file()
    has_src = (root / "src").is_dir()

    # Neither shape can be chosen when both preludes exist.
    if flat_prelude and split_prelude:
        _kernel_shape_error(
            f"{root}: ENVZN.hpp exists BOTH at the root and in native/. "
            "Two preludes means whichever wins is a coin flip — delete one."
        )
    # No prelude at all: this is not a kernel directory of either shape.
    if not flat_prelude and not split_prelude:
        _kernel_shape_error(f"{root}: no ENVZN.hpp at the root or in native/.")
    if split_prelude and not has_src:
        # Without this, `_collect_ev_files` would scan the root, find zero
        # `.ev`, and fail far downstream with something that reads like a
        # source bug rather than a layout one.
        _kernel_shape_error(
            f"{root}: native/ENVZN.hpp is present but there is no src/. "
            "A split kernel keeps its .ev sources in src/."
        )
    if flat_prelude and has_src:
        # A move left half done: sources moved, prelude did not.
        _kernel_shape_error(
            f"{root}: src/ exists but ENVZN.hpp is still at the root. "
            "The kernel is half-migrated — finish moving the hand-written "
            "C/C++ into native/."
        )
    if split_prelude:
        # A stale EMITTED header sitting in native/ SHADOWS the real one in
        # build/, because a quoted include searches the including file's own
        # directory first. It is the one way to build a silently wrong kernel,
        # so it is worth ~30 first-line reads once per process.
        for native_header in sorted((root / "native").glob("EV_*.hpp")):
            try:
                with open(native_header, encoding="utf-8", errors="replace") as header_file:
                    first_line = header_file.readline()
            except OSError:
                continue
            # The first-line marker is what separates an emitted header from a hand-written one.
            if "AUTO-GENERATED" in first_line:
                _kernel_shape_error(
                    f"{native_header}: an AUTO-GENERATED header is sitting in native/, "
                    "where it shadows the emitted copy in build/. native/ is "
                    "hand-written only — delete this and rebuild."
                )

    resolved_paths = (
        KernelPaths(
            root=root, src=root / "src", native=root / "native", build=root / "build", is_split=True
        )
        if split_prelude
        else KernelPaths(root=root, src=root, native=root, build=root, is_split=False)
    )
    _KERNEL_PATHS_MEMO[memo_key] = resolved_paths
    return resolved_paths


# Set by `compile_module` (driver/module_build.py) before any kernel lookup: True only while the module
# being built IS the kernel (`manifest.name == "ENVZN"`). The kernel cannot read
# its own not-yet-written headers, and that is the ONLY condition under which a
# missing `ENVZN.headers` is not a fatal toolchain error.
_BUILDING_KERNEL: bool = False

# The staged kernel for THIS build, keyed on the resolved headers path. Cleared by
# `set_building_kernel` at the start of every build (see there). Filled by
# `staged_kernel`.
_STAGED_KERNEL: "dict[Path, StagedKernel]" = {}


def set_building_kernel(flag: bool) -> None:
    """Does:    records whether this build IS the kernel, and forgets the staged kernel.
    When:    at the START of every build: driver/module_build.py (compile_module) and
             driver/single_file.py (always False); tests/test_staged_kernel.py.
    Expects: flag: True only when the module being built is the kernel.
    Returns: nothing.
    Mutates: _BUILDING_KERNEL; clears _STAGED_KERNEL.
    Fails:   never.
    Errors:  never.

    The staged kernel's memo lives for ONE build. The analyzer stamps the kernel
    Program it is handed as a dependency (parameter `owns` flags, template bodies,
    hoisted nested declarations), so a second build in the same process — pytest —
    must not be handed the first build's stamped copy. A real build is one `evc`
    process per module, so it still parses `ENVZN.headers` exactly once.
    """
    global _BUILDING_KERNEL
    _BUILDING_KERNEL = bool(flag)
    _STAGED_KERNEL.clear()


def find_kernel_dir() -> Path:
    """Does:    finds the kernel ROOT directory the build reads.
    When:    driver/build_request.py, driver/module_build.py and driver/single_file.py, on
             every build that is not the kernel's own from its folder; staged_kernel;
             kernel_sidecars_for_single_file; tests.
    Expects: nothing; it reads the `--kernel-dir` override, _BUILDING_KERNEL, this file's
             location and the cwd.
    Returns: the root directory. For a SPLIT kernel that is the parent of the directory
             holding `ENVZN.hpp` (that lives in `native/`): call `kernel_paths()` on it,
             never join file names onto it directly.
    Mutates: _FIND_KERNEL_DIR_MEMO, keyed on the cwd; the override bypasses it.
    Fails:   never quietly.
    Errors:  E9024, fatal, so the build fails, when the override holds no kernel, when two
             source trees sit at one origin (the kernel's own build), or when no origin has a
             kernel; a RuntimeError instead with no CES engine.

    Resolution order:

      0. The `--kernel-dir` override, if set (explicit escape hatch).
      1. Ascend from this source file's own location. For a CONSUMER build the
         only candidate at each origin is the staged `lib/`; a module builds
         against the published kernel, never against `kernel/*`. For the
         KERNEL's own build the source trees lead (`kernel/`, then the
         pre-re-layout `bootstrap/envznKernel/` or a co-located
         `envznKernel/`), with `lib/` behind them. Either way discovery is
         independent of the current working directory — `python3
         <repo>/bin/evc <module>` works from any cwd, and survives the
         compiler files moving between subpackages.
      2. The same, relative to `<cwd>` — covering both the canonical
         `cd bootstrap` invocation and a run from the repo root.

    Apart from an explicit `--kernel-dir`, no absolute path is ever baked
    in, so the repo can be zipped and dropped anywhere and still build.
    """
    # 0. explicit override (--kernel-dir). If given, it must be valid.
    if _KERNEL_DIR_OVERRIDE is not None:
        # An override is trusted only when it really holds a kernel.
        if looks_like_kernel_dir(_KERNEL_DIR_OVERRIDE):
            return _KERNEL_DIR_OVERRIDE
        kernel_not_found(f"--kernel-dir '{_KERNEL_DIR_OVERRIDE}' has no ENVZN.hpp.")
    memo_key = str(Path.cwd())
    memo_hit = _FIND_KERNEL_DIR_MEMO.get(memo_key)
    # Already resolved from this cwd in this process.
    if memo_hit is not None:
        return memo_hit

    here = Path(__file__).resolve()
    # A CONSUMER BUILDS AGAINST WHAT IS PUBLISHED: a consumer never looks in
    # kernel/* for any file. `lib/` is the redistributable
    # form — `make install` stages ENVZN.hpp + the EV_*.hpp set, ENVZN.headers,
    # ENVZN.evir and libENVZN.dylib there, which is a complete kernel for the C++
    # backend — and a module has no business reading another module's BUILD tree.
    # So for every build but the kernel's own, `lib/` is not the fallback: it is
    # the only candidate, and its absence is E9024 rather than a quiet walk into
    # `kernel/build`.
    #
    # What this deliberately ends: `make kernel` alone no longer reaches
    # consumers. Staging is the publish step, and until it runs a module sees
    # the previous kernel. That is the honest reading of "resolve the kernel
    # from lib/", and epm now refuses to start the compiler when the three
    # staged artifacts are not all there.
    #
    # The KERNEL's own build still resolves its source tree — it is building the
    # thing `lib/` would otherwise supply, and `compile_module` (driver/module_build.py)
    # never calls this for the kernel anyway (it passes the target folder). `_BUILDING_KERNEL`
    # covers the paths that DO reach here, notably the symbol-table readers.
    #
    # Each GROUP is one search origin. Within a group `kernel` still leads for
    # the kernel's own build: after the re-layout a LEFTOVER
    # `kernel/src/ENVZN.hpp` would otherwise win the walk and the compiler would
    # build, quietly and successfully, against dead sources.
    groups: list[list[Path]] = []
    for ancestor in here.parents:  # 1. relative to the compiler
        groups.append(
            [
                ancestor / "kernel",  #    tree (cwd-independent,
                ancestor / "bootstrap" / "envznKernel",  # move-resilient)
                ancestor / "envznKernel",
            ]
        )
    cwd = Path.cwd()  # 2./3. relative to the cwd
    groups.append([cwd / "kernel", cwd / "envznKernel", cwd / "bootstrap" / "envznKernel"])

    for group_index, group in enumerate(groups):
        # CONSUMER: the staged `lib/` at this origin, and nothing else. The
        # source-tree candidates below are skipped entirely rather than ranked
        # second, so no arrangement of stale trees can win the walk.
        if not _BUILDING_KERNEL:
            anchor = here.parents[group_index] if group_index < len(here.parents) else cwd
            staged = anchor / "lib"
            # The first origin with a staged kernel wins; otherwise try the next origin.
            if looks_like_kernel_dir(staged):
                _FIND_KERNEL_DIR_MEMO[memo_key] = staged
                return staged
            continue
        found = [candidate for candidate in group if looks_like_kernel_dir(candidate)]
        if len(found) > 1:
            # Two SOURCE trees at one origin — the half-migrated repo. Refuse
            # rather than pick, for the same reason as the shape checks above.
            # `lib/` is deliberately not in this set: the staged flat twin
            # coexisting with the source kernel is the normal, intended state.
            _kernel_shape_error(
                "ambiguous kernel: "
                + " and ".join(str(candidate) for candidate in found)
                + " both look like kernel directories. Delete the stale one."
            )
        # Exactly one source tree at this origin: that is the kernel being built.
        if found:
            _FIND_KERNEL_DIR_MEMO[memo_key] = found[0]
            return found[0]
        # KERNEL BUILD only (a consumer returned or continued above): `lib/` is
        # checked after this origin's source trees have missed.
        anchor = here.parents[group_index] if group_index < len(here.parents) else cwd
        staged = anchor / "lib"
        if looks_like_kernel_dir(staged):
            _FIND_KERNEL_DIR_MEMO[memo_key] = staged
            return staged
    # Subgroup 7 (9024): no kernel candidate exists.
    kernel_not_found(
        "Cannot find a staged kernel. A module builds against `lib/` "
        "(`make install` stages it); only the kernel's own build reads "
        "`kernel/`. Use --kernel-dir to point elsewhere."
    )


# ─────────────────────────────────────────────────────────────────────────────
# The `.headers` reader. `parse_headers_file` turns a `.headers` file into a
# declaration-only Program. `staged_kernel` (below) reads the kernel's once; its
# KernelSurface answers "what names does the ENVZN kernel own?" for the
# cross-module namespace checks in `analyze/cross_module_diagnostics.py`.
# `find_kernel_dir` (above) is the discovery entry point.
# ─────────────────────────────────────────────────────────────────────────────


def parse_headers_file(path: Path, source_folder: "Path | None" = None) -> ModuleHeaders:
    """Does:    parses a `.headers` file into a ModuleHeaders: its version and a
             declaration-only Program.
    When:    staged_kernel, for the kernel; driver/module_build.py, for each dependency's
             headers; tests.
    Expects: path: the `.headers` file. source_folder: the folder of the module that
             published it (a dependency's folder; the kernel's root), which a template's
             relative `@source` path is resolved against; None leaves it as written.
    Returns: the ModuleHeaders. Every ClassDecl is tagged `is_forward_decl=True`. A template
             published whole (it carries an `@source` tag) is added to the Program's
             `published_templates` as a fresh copy with new nids, its home-module names
             qualified and every body kept, while the declaration consumers read is cut
             back to its signature-only form.
    Mutates: nothing outside the new Program.
    Fails:   never quietly.
    Errors:  none of its own; an OSError reading the file and a lexer or parser error
             propagate.

    The forward-decl tag lets downstream passes distinguish dep-class shapes
    (signature-only, no method bodies — the implementation lives in the linked
    dylib) from locally-authored classes. The inliner reads this flag to
    decline inlining of dep methods; without it, the inliner would splice empty
    bodies and silently skip the real implementation.
    """
    tokens = tokenize(path.read_text(), source_file=str(path))
    headers_parser = Parser(tokens, headers_mode=True)
    version = headers_parser.parse_version()
    program = headers_parser.parse_program()
    for class_decl in program.classes:
        class_decl.is_forward_decl = True
    module = getattr(program, "module_name", None) or path.stem
    for decl in list(program.classes) + list(program.interfaces):
        if _restore_published_source(decl, source_folder, module):
            # The whole declaration goes to `published_templates`, which a consumer
            # instantiates the module's templates from; the one consumers read today
            # is cut back to the signature-only form the headers always carried, so
            # publication changes nothing they see.
            # Re-stamped, never inherited: a copy keeping its original's nids
            # collides with it in every nid-keyed table (3150 in Networking).
            whole = copy.deepcopy(decl)
            restamp_nids(whole)
            qualify_home_names(whole, program)
            # The whole declaration is not a forward declaration: it carries every
            # body, exactly as the source declares it (the cross-module oracle
            # checks that).
            if hasattr(whole, "is_forward_decl"):
                whole.is_forward_decl = False
            program.published_templates.append(whole)
            _signature_only(decl)
    return ModuleHeaders(version=version, program=program)


def qualify_home_names(decl, program) -> None:
    """Does:    qualifies every bare name in a published template that its HOME module declares
             with that module: `IColumn` -> `mda::IColumn` (D-a).
    When:    parse_headers_file, on the whole copy of each published template;
             tests/test_published_template_home_names.py.
    Expects: decl: the published class or interface declaration. program: the home
             module's headers Program, carrying `module_name`.
    Returns: nothing.
    Mutates: decl in place: sets `namespace` on each matching TypeRef and `class_namespace`
             on each matching CreateExpr.
    Fails:   does nothing for the kernel or a Program with no module name. Type parameters,
             the declaration's and its methods', stay bare.
    Errors:  never.

    The consumer that instantiates the template must read the home's declaration,
    not one of its own by the same name (`Data` declares an `IColumn` too: E6020 on
    every `mda:Column[X]`, flag-on). The kernel is exempt: no module may shadow a
    kernel name (E9040), so a bare kernel name is unambiguous.
    """
    import dataclasses
    from compiler.common.ast_nodes import CreateExpr, TypeRef

    home = getattr(program, "module_name", None)
    if not home or home == "ENVZN":
        return
    own = {
        d.name
        for d in (
            list(program.classes)
            + list(program.interfaces)
            + list(getattr(program, "structs", None) or ())
            + list(getattr(program, "enums", None) or ())
            + list(getattr(program, "groups", None) or ())
        )
    }
    tparams: set = set(getattr(decl, "type_params", None) or ())
    for m in getattr(decl, "methods", None) or ():
        tparams |= set(getattr(m, "type_params", None) or ())
    own -= tparams
    stack, seen = [decl], set()
    while stack:
        n = stack.pop()
        if n is None or isinstance(n, (str, bytes, int, float, bool)) or id(n) in seen:
            continue
        seen.add(id(n))
        if isinstance(n, (list, tuple)):
            stack.extend(n)
            continue
        if not dataclasses.is_dataclass(n) or isinstance(n, type):
            continue
        if isinstance(n, TypeRef) and n.namespace is None and n.name in own:
            n.namespace = home
        elif isinstance(n, CreateExpr) and n.class_namespace is None and n.class_name in own:
            n.class_namespace = home
        stack.extend(getattr(n, f.name, None) for f in dataclasses.fields(n))


def _signature_only(decl) -> None:
    """Does:    drops every body from a declaration, as `headers_mode` parsing of a
             signature-only line leaves it.
    When:    parse_headers_file, on a published template after its whole copy is taken.
    Expects: decl: a class or interface declaration.
    Returns: nothing.
    Mutates: decl: each method's body, the INIT's and every extra INIT's body, and
             `cleanup` (when present) become empty lists.
    Fails:   never; a missing part is skipped.
    Errors:  never.
    """
    for m in list(getattr(decl, "methods", None) or []):
        m.body = []
    init = getattr(decl, "init", None)
    if init is not None:
        init.body = []
    for extra in getattr(decl, "extra_inits", None) or []:
        extra.body = []
    if hasattr(decl, "cleanup"):
        decl.cleanup = []


def _published_source_path(path: str, source_folder: "Path | None", module: str = "") -> str:
    """Does:    resolves the path an `@source` tag names to the file it names on this machine,
             or to the template's module-qualified location when that file is not here.
    When:    _restore_published_source.
    Expects: path: the tagged path, relative to the module's source base when the writer
             could make it so. source_folder: the module's folder (a dependency's folder;
             the kernel's root), or None. module: the publishing module's name, or "".
    Returns: an absolute path unchanged; a relative one joined to the module's source base,
             `<folder>/src` or, when the file sits there instead, the folder itself, when
             that file exists; otherwise `<module>:<path>` (`ENVZN:Array.ev`), the location
             qualified by its module. The path unchanged when no module is known.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The published `.headers` stays machine-neutral, and nothing beyond it is staged: a
    consumer of the staged kernel has no `.ev` to point at, so a kernel template is named
    by module and file, and its text is the copy the `.headers` carries verbatim.
    """
    if Path(path).is_absolute():
        return path
    if source_folder is not None:
        for chosen in (Path(source_folder) / "src" / path, Path(source_folder) / path):
            if chosen.is_file():
                return str(chosen.resolve())
    if not module:
        return path
    from compiler.common.spans import module_location

    return module_location(module, path)


def _restore_published_source(decl, source_folder: "Path | None" = None, module: str = "") -> bool:
    """Does:    gives a template published whole its own source back: its `source_file`, and
             every node its line in that file rather than in the `.headers` (D-b).
    When:    parse_headers_file, on every class and interface it parses.
    Expects: decl: a declaration whose doc comment may carry `/// @source <path>:<line>`.
             source_folder: the publishing module's folder, or None. module: the
             publishing module's name, or "".
    Returns: True when the tag was found and applied; False otherwise.
    Mutates: decl and every node below it: drops the tag line from the doc comment, shifts
             `line`, `end_line` and `source_line` by the distance to the source line, and
             sets `source_file` to the tagged path, resolved by _published_source_path.
    Fails:   returns False, changing nothing, when there is no tag.
    Errors:  never.

    A finding about a dependency's template then points at the template, not at a
    generated file.
    """
    import dataclasses
    import re
    from compiler.driver.headers_writer import SOURCE_TAG

    doc = getattr(decl, "doc_comment", "") or ""
    m = re.search(rf"^\s*{re.escape(SOURCE_TAG)} (.+):(\d+)\s*$", doc, re.M)
    if not m:
        return False
    path, start = _published_source_path(m.group(1), source_folder, module), int(m.group(2))
    # The writer APPENDS the tag as the doc's last line, so exactly that line and
    # the newline before it go; anything else (a leading blank `///`) is the doc.
    tag_at = m.start() - 1 if m.start() > 0 and doc[m.start() - 1] == "\n" else m.start()
    decl.doc_comment = doc[:tag_at] + doc[m.end() :].lstrip("\n")
    qual = getattr(decl, "qualifier", None)
    published_at = getattr(qual, "line", 0) or decl.line
    delta = start - published_at
    seen: set = set()
    stack: list = [decl]
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, (str, bytes, int, float, bool)) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if not dataclasses.is_dataclass(node) or isinstance(node, type):
            continue
        # A node's span fields vary by class (`line` is declared per node, not on
        # `_NodeMeta`), so they are found by name.
        spanned: Any = node
        names = {f.name for f in dataclasses.fields(node)}
        if "line" in names and spanned.line:
            spanned.line += delta
        if "end_line" in names and spanned.end_line:
            spanned.end_line += delta
        # Some statements (ASSERT) carry the line their message names in a field of
        # their own; it is a line in the same file and moves with the rest.
        if "source_line" in names and spanned.source_line:
            spanned.source_line += delta
        if "source_file" in names:
            spanned.source_file = path
        stack.extend(getattr(node, f.name, None) for f in dataclasses.fields(node))
    return True


# ─────────────────────────────────────────────────────────────────────────────
# THE STAGED KERNEL — the one reader of `ENVZN.headers`.
#
# A module build used to parse the staged headers six times — once per reader of
# the kernel surface, once for the dependency Program, once more for single-file
# mode — and lex them a seventh time for the type inventory: ~5 s of every module
# build. Now the first ask reads and parses them once, derives every set and the
# inventory IMMEDIATELY (before any analysis can touch the Program), and memoizes
# the lot on the resolved path.
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StagedKernel:
    """The staged kernel as one build sees it: read once, parsed once, everything derived at load."""

    headers_path: Path
    headers: ModuleHeaders  # .program is dependency_programs["ENVZN"]
    symbols: frozenset[str]  # every declared type name (_declared_type_names)
    namespace_names: frozenset[str]
    namespace_members: dict[str, frozenset[str]]
    toplevel_types: frozenset[str]
    structs: frozenset[str]
    inventory: KernelInventory  # inventory_from_program
    surface: KernelSurface  # callables returning the sets above


def staged_kernel() -> StagedKernel:
    """Does:    reads and parses the staged `ENVZN.headers` once, derives every name set and the
             inventory from it, and memoizes the lot: THE ONLY reader of ENVZN.headers.
    When:    driver/module_build.py, for every module but the kernel; driver/single_file.py;
             tests.
    Expects: nothing; it reads _BUILDING_KERNEL and find_kernel_dir's answer.
    Returns: the StagedKernel; the memo on later calls with the same headers path.
    Mutates: _STAGED_KERNEL, keyed on the resolved headers path.
    Fails:   never quietly.
    Errors:  CompilerInvariantError when called while the kernel builds: a compiler bug,
             never a user error. E9024, fatal, so the build fails, when the headers are
             missing or do not parse, and from find_kernel_dir; a RuntimeError instead with
             no CES engine.

    Never called by the kernel's own build: its `ENVZN.headers` is the previous build's
    output, and reading it back made a kernel edit take effect one build late.
    """
    if _BUILDING_KERNEL:
        raise CompilerInvariantError(
            "staged_kernel() called while the kernel itself is building: the kernel "
            "reads none of its own previous output (kernel_build_surface)"
        )
    path = kernel_paths(find_kernel_dir()).headers  # find_kernel_dir reports its own E9024
    key = path.resolve()
    memo = _STAGED_KERNEL.get(key)
    if memo is not None:
        return memo
    # A staged kernel must exist before any module can be checked against it.
    if not path.exists():
        kernel_not_found(
            f"kernel headers not found at {path}; build and stage the kernel "
            f"(`make install`) before building a module against it."
        )
    try:
        headers = parse_headers_file(path, find_kernel_dir())
    except Exception as parse_error:
        # The parse failure's own text is carried in the message rather than chained:
        # `kernel_not_found` is the single E9024 door and it raises.
        kernel_not_found(
            f"kernel headers at {path} could not be parsed ({parse_error}); a module "
            f"cannot be checked against a kernel surface that will not parse."
        )
    program = headers.program
    classes = getattr(program, "classes", None) or []
    namespaces = [
        declaration for declaration in classes if getattr(declaration, "is_namespace", False)
    ]
    symbols = frozenset(_declared_type_names(program))
    namespace_names = frozenset(namespace.name for namespace in namespaces)
    namespace_members = {
        namespace.name: frozenset(method.name for method in getattr(namespace, "methods", []))
        for namespace in namespaces
    }
    toplevel_types = frozenset(
        declaration.name
        for list_name in ("classes", "structs", "interfaces", "groups", "enums")
        for declaration in (getattr(program, list_name, None) or [])
    )
    structs = frozenset(struct.name for struct in (getattr(program, "structs", None) or []))
    staged = StagedKernel(
        headers_path=path,
        headers=headers,
        symbols=symbols,
        namespace_names=namespace_names,
        namespace_members=namespace_members,
        toplevel_types=toplevel_types,
        structs=structs,
        inventory=inventory_from_program(program, str(path)),
        surface=KernelSurface(
            symbols=lambda: symbols,
            namespace_names=lambda: namespace_names,
            namespace_members=lambda: namespace_members,
            toplevel_types=lambda: toplevel_types,
            structs=lambda: structs,
        ),
    )
    _STAGED_KERNEL[key] = staged
    return staged


def kernel_build_surface() -> KernelSurface:
    """Does:    builds the kernel surface for the kernel's own build: every set empty.
    When:    driver/module_build.py, when the module being built is the kernel;
             tests/test_staged_kernel.py.
    Expects: nothing.
    Returns: a KernelSurface whose readers return an empty frozenset or dict.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The kernel declares every name it uses.
    """
    return KernelSurface(
        symbols=frozenset,
        namespace_names=frozenset,
        namespace_members=dict,
        toplevel_types=frozenset,
        structs=frozenset,
    )


def kernel_sidecars_for_single_file(load: bool = True) -> "dict | None":
    """Does:    opens the kernel's dependency BODIES for `--single` / `--emit-cpp`: the staged
             `ENVZN.evir`, lazily, seal-checked by the same mandatory loader a module build
             uses.
    When:    driver/single_file.py; driver/pipeline.py, for a single file's dispatch plan
             when no sidecars were handed in; tests/test_passes.py.
    Expects: load: ignored; no caller passes False.
    Returns: {"ENVZN": index}; None when EV_EVIR_SIDECAR turns sidecars off, when no staged
             `ENVZN.headers` exists, or when the loader returns None.
    Mutates: nothing.
    Fails:   returns None when there is no staged kernel to pair with.
    Errors:  none of its own; E9018 / E9042 from the loader for a missing or stale
             `.evir`, and E9024 from find_kernel_dir, propagate.

    A single file can depend on nothing but the kernel, so the kernel is the whole
    closure.
    """
    from compiler.driver.sidecars import _evir_sidecar_enabled, _load_dep_sidecar

    if not _evir_sidecar_enabled():
        return None
    paths = kernel_paths(find_kernel_dir())
    if not paths.headers.exists():
        return None  # no staged kernel at all: nothing to pair with
    idx = _load_dep_sidecar("ENVZN", paths.build, str(paths.headers))
    return {"ENVZN": idx} if idx is not None else None
