# compiler/driver/kernel_paths.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Where the kernel is, and what its staged `ENVZN.headers` declares: kernel
discovery (`find_kernel_dir`, `kernel_paths`, the `--kernel-dir` override), the
`.headers` reader, and the kernel-surface readers the namespace checks ask.

Split out of `compiler/kernel_glue.py` in Phase 6 of 11 of the compiler stage
restructure (experiment E26). Every function is unchanged. The surface readers
are read by two analyzer files; making the kernel surface a value handed to the
analyzer, rather than read from here, is the remaining step (listed in
`run_stage_layering.sh`'s allowlist)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
# DEAD-CANDIDATE 2026-11-10 — used only by the `--no-dep-bodies` note below:
# import sys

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
    """Record an explicit kernel directory (from `--kernel-dir`). Pass a
    falsy value to clear it. `find_kernel_dir` checks this first."""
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
#   SPLIT  — the module layout of `docs/specifications-drafted/MODULE_LAYOUT.md`:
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

    root: Path  # holds ENVZN.json (+ CLAUDE.md)
    src: Path  # authored .ev
    native: Path  # hand-written .hpp/.h/.c/.cpp, incl. ENVZN.{hpp,cpp}
    build: Path  # every emitted artifact, the .o files, and the dylib
    is_split: bool

    def include_dirs(self) -> list[Path]:
        """The `-I` set, in search order.

        Two dirs are REQUIRED when split, not a stylistic choice: the
        hand-written `ENVZN.hpp` includes EMITTED headers (`EV_foreign.hpp`,
        `EV_kernel_includes.hpp`, `EV_buildinfo_data.hpp`), so a TU that includes
        the prelude reaches across the split and needs both sides on the path.
        (It was five until 2026-08-21: `EV__valuearray.hpp` went with the veneer
        in 4e874b72 and `EV_rawinline.hpp` with the RawBuffer removal.)"""
        return [self.native, self.build] if self.is_split else [self.root]

    @property
    def link_dir(self) -> Path:
        """`-L` / `-rpath` / where `libENVZN.*` is written."""
        return self.build

    @property
    def headers(self) -> Path:
        return self.build / "ENVZN.headers"

    @property
    def evir(self) -> Path:
        return self.build / "ENVZN.evir"

    @property
    def prelude(self) -> Path:
        return self.native / "ENVZN.hpp"

    @property
    def kernel_cpp(self) -> Path:
        return self.native / "ENVZN.cpp"

    @property
    def manifest(self) -> Path:
        return self.root / "ENVZN.json"


def looks_like_kernel_dir(p: Path) -> bool:
    """True if `p` is a kernel directory of EITHER shape."""
    return (p / "ENVZN.hpp").is_file() or (p / "native" / "ENVZN.hpp").is_file()


_KERNEL_PATHS_MEMO: dict[str, KernelPaths] = {}


def kernel_not_found(msg: str) -> NoReturn:
    """THE E9024 door. Report the kernel fault and stop.

    Every E9024 condition comes through here — a half-formed kernel tree, a
    bad `--kernel-dir`, no kernel at any search origin, headers missing or
    unparseable — because all of them share one property: there is no `.ev`
    location to attribute the fault to (Bug #152). The build is wrong about
    its TOOLCHAIN, not about the developer's program.

    One door rather than seven also settles this code's standing with the
    span census: `at=` cannot be supplied where no node exists, so the honest
    arrangement is a single location-less reporter that the ratchet counts
    once, not a fresh one at every site that notices (2026-09-23).

    `msg` is the operator-facing detail; the catalog carries the sentence."""
    # Outside a CES session (a unit test, a tool) there is no reporter; the raise still stops.
    if ces._ces:
        ces._ces.report_fatal(9024, "", 0, 0)
    raise RuntimeError(msg)


def _kernel_shape_error(msg: str) -> NoReturn:
    """A half-formed kernel tree is FATAL, never a guess.

    Every condition routed here is a state in which the compiler would
    otherwise build silently against the wrong sources — and a warning in a
    scripted `make`/harness run scrolls past unread."""
    kernel_not_found(msg)


def kernel_paths(root: Path) -> KernelPaths:
    """Resolve a kernel directory into its per-kind sub-paths."""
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
        # The exact mid-`git mv` state: sources moved, prelude did not.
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
    """Record whether this build IS the kernel, at the START of every build (module and
    single-file alike). See `_BUILDING_KERNEL`.

    Also forgets the staged kernel: its memo lives for ONE build. The analyzer stamps
    the kernel Program it is handed as a dependency (parameter `owns` flags, template
    bodies, hoisted nested declarations), so a second build in the same process — pytest
    — must not be handed the first build's stamped copy. A real build is one `evc`
    process per module, so it still parses `ENVZN.headers` exactly once."""
    global _BUILDING_KERNEL
    _BUILDING_KERNEL = bool(flag)
    _STAGED_KERNEL.clear()
    # DEAD-CANDIDATE 2026-11-17 — the reader caches these reset are commented out
    # below; `staged_kernel` is keyed on the headers path, so no entry outlives a
    # flag change. Remove after a clean full-suite run.
    #     _envzn_kernel_symbols_cached = None
    #     _envzn_kernel_toplevel_cached = None


# DEAD-CANDIDATE 2026-11-17 — the E9024 door for the five readers below; `staged_kernel`
# now says the same thing at load (kernel-headers-single-read-design.md). Remove after
# a clean full-suite run.
#     def _kernel_headers_or_stop(what: str) -> "ModuleHeaders | None":
#         """The parsed kernel headers, or E9024 and STOP.
#
#         There is no symbol-list fallback any more. A hardcoded list cannot be kept
#         in step with the kernel, and substituting one turns "the kernel is not
#         built" into a cascade of diagnostics against the developer's own code: a
#         missing `ENVZN.headers` produced E2111 on `Serializable`, E2051 on
#         `CharClassifier`, E2103 on `DataValue` and E2149 on a condition — every one
#         of them a lie, in a module whose only fault was building before the kernel.
#         E9024 says the true thing once (2026-09-22, Brian: "if the compiler cannot
#         find the headers then it needs to stop immediately").
#
#         Returns None while the KERNEL itself is building: it legitimately has no
#         headers yet, and it declares every name it uses."""
#         # The kernel's own build has no headers yet and needs none.
#         if _BUILDING_KERNEL:
#             return None
#         path = None
#         try:
#             path = kernel_paths(find_kernel_dir()).headers
#         except BaseException:
#             path = None            # find_kernel_dir already reported E9024
#         # No kernel directory, or one whose headers were never staged: stop with E9024.
#         if path is None or not path.exists():
#             kernel_not_found(
#                 f"{what}: the kernel headers are missing "
#                 f"({path if path is not None else 'no kernel directory found'}). "
#                 f"Build and stage the kernel (`make install`) before building a "
#                 f"module against it."
#             )
#         try:
#             return parse_headers_file(path)
#         except Exception as exc:
#             # The parse failure's own text is carried in the message rather than
#             # chained: `kernel_not_found` is the single E9024 door and it raises.
#             kernel_not_found(
#                 f"{what}: the kernel headers at {path} could not be parsed "
#                 f"({exc}). A module cannot be checked against a kernel surface "
#                 f"that will not parse."
#             )


def find_kernel_dir() -> Path:
    """Return the kernel ROOT directory. Resolution order:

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

    NOTE it returns the root, which for a SPLIT kernel is the parent of the
    directory holding `ENVZN.hpp` (that lives in `native/`). Call
    `kernel_paths()` on the result to get the per-kind sub-paths; do not
    join file names onto this return value directly.

    Apart from an explicit `--kernel-dir`, no absolute path is ever baked
    in, so the repo can be zipped and dropped anywhere and still build.
    Raises (and reports CES 9024) if none match."""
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
    # A CONSUMER BUILDS AGAINST WHAT IS PUBLISHED (2026-09-23, Brian: consumers
    # should never look in kernel/* for any files). `lib/` is the redistributable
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
# Kernel NAME TABLES + the `.headers` reader (relocated from module_driver.py,
# 2026-07-24, phase 3b). These answer "what names does the ENVZN kernel own?" —
# consumed by the cross-module namespace checks in
# `analyze/cross_module_diagnostics.py` AND by the orchestrator itself, so they
# belong in this shared kernel-paths leaf (split out of kernel_glue.py in Phase 6
# of 11) rather than in either caller. The four
# `_envzn_kernel_*_cached` memos are populated once per process; `find_kernel_dir`
# (above) is their discovery entry point.
# ─────────────────────────────────────────────────────────────────────────────


def parse_headers_file(path: Path) -> ModuleHeaders:
    """Parse a .headers file into a ModuleHeaders (version + declaration-only Program).

    Tags every parsed `ClassDecl` with `is_forward_decl=True` so downstream
    passes can distinguish dep-class shapes (signature-only, no method
    bodies — the implementation lives in the linked dylib) from
    locally-authored classes. The Bug #27 inliner reads this flag to
    decline inlining of dep methods; without it, the inliner would
    splice empty bodies and silently skip the real implementation."""
    tokens = tokenize(path.read_text(), source_file=str(path))
    headers_parser = Parser(tokens, headers_mode=True)
    version = headers_parser.parse_version()
    program = headers_parser.parse_program()
    for class_decl in program.classes:
        class_decl.is_forward_decl = True
    for decl in list(program.classes) + list(program.interfaces):
        if _restore_published_source(decl):
            # The whole declaration goes to `published_templates` (§7's input); the
            # one consumers read today is cut back to the signature-only form the
            # headers always carried, so publication changes nothing they see.
            # Re-stamped, never inherited: a copy keeping its original's nids
            # collides with it in every nid-keyed table (3150 in Networking).
            whole = copy.deepcopy(decl)
            restamp_nids(whole)
            qualify_home_names(whole, program)
            # The whole declaration is not a forward declaration: it carries every
            # body, exactly as the source declares it (the §7 oracle checks that).
            if hasattr(whole, "is_forward_decl"):
                whole.is_forward_decl = False
            program.published_templates.append(whole)
            _signature_only(decl)
    return ModuleHeaders(version=version, program=program)


def qualify_home_names(decl, program) -> None:
    """D-a (#76 §7.4): every bare name in a published template that its HOME module
    declares, qualified with that module — `IColumn` → `mda::IColumn` — so the
    consumer that instantiates it reads the home's declaration, not one of its own
    by the same name (`Data` declares an `IColumn` too: E6020 on every
    `mda:Column[X]`, flag-on). Type parameters stay bare. The kernel is exempt: no
    module may shadow a kernel name (E9040), so a bare kernel name is unambiguous.
    In place."""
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
    """Drop every body, as `headers_mode` parsing of a signature-only line leaves it."""
    for m in list(getattr(decl, "methods", None) or []):
        m.body = []
    init = getattr(decl, "init", None)
    if init is not None:
        init.body = []
    for extra in getattr(decl, "extra_inits", None) or []:
        extra.body = []
    if hasattr(decl, "cleanup"):
        decl.cleanup = []


def _restore_published_source(decl) -> bool:
    """D-b (#76 §7.4): a template published whole carries `/// @source <path>:<line>`.
    Give the declaration back its `source_file`, and every node in it its line in
    that file rather than in the `.headers` — so a finding about a dependency's
    template points at the template, not at a generated file. The tag line is
    dropped from the doc comment it rode in."""
    import dataclasses
    import re
    from compiler.driver.headers_writer import SOURCE_TAG

    doc = getattr(decl, "doc_comment", "") or ""
    m = re.search(rf"^\s*{re.escape(SOURCE_TAG)} (.+):(\d+)\s*$", doc, re.M)
    if not m:
        return False
    path, start = m.group(1), int(m.group(2))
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


# Fallback kernel symbol list — used if ENVZN.headers can't be parsed for any
# reason (file missing, parser failure on an unsupported shape). Kept in sync
# with the actual ENVZN.headers by spot-audit.
#
# Current parser gaps that keep this fallback in play:
#   • Nested `GROUP Kind { ... }` inside a STRUCT body (ENVZN.headers STATUS).
# `INTERFACE X EXTENDS Y` is now supported (Phase 5). When the nested-GROUP gap
# is closed, ENVZN.headers will parse and this fallback will quietly become
# unused (see `_envzn_kernel_symbols()`).
# DEAD-CANDIDATE 2026-09-22 — the kernel-symbol FALLBACK, now unreferenced.
# Both readers (`_envzn_kernel_symbols`, `_envzn_kernel_toplevel_types`) go
# through `_kernel_headers_or_stop`, which reports E9024 instead of guessing.
# A hardcoded list cannot track the kernel: this one carried 26 names while the
# kernel declares hundreds, so when it engaged, `Serializable`, `CharClassifier`
# and `DataValue` all 'did not exist' and the errors landed on the developer's
# own code. Remove after a clean full-suite run (Brian's call, per the
# comment-out-before-delete rule).
#     _EV_KERNEL_SYMBOLS_FALLBACK: frozenset[str] = frozenset({
#         "Hashable", "Equatable", "Comparable", "Iterator", "BidirectionalIterator",
#         "STATUS", "ProcessResult",
#         "String", "Array", "Dictionary", "Set", "Queue", "Stack",
#         "Deque", "LinkedList", "SortedList",
#         "System", "Process", "Math", "Convert", "File", "Path",
#         "Error", "FileError", "CompileError", "MathError",
#         "IndexOutOfBoundsError", "NetworkError",
#     })


# ─────────────────────────────────────────────────────────────────────────────
# THE STAGED KERNEL — the one reader of `ENVZN.headers` (2026-11-17,
# docs/specifications-drafted/kernel-headers-single-read-design.md).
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
    """THE ONLY reader of ENVZN.headers. The first call resolves the path, reads and
    parses the headers, derives every set and the inventory, and memoizes them; later
    calls return the memo. Missing or unparseable headers are E9024 (`kernel_not_found`).

    Never called by the kernel's own build: its `ENVZN.headers` is the previous build's
    output, and reading it back made a kernel edit take effect one build late. Asking
    while the kernel builds is a compiler defect, raised as one."""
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
        headers = parse_headers_file(path)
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
    """The kernel's own build: every set empty. The kernel declares every name it uses."""
    return KernelSurface(
        symbols=frozenset,
        namespace_names=frozenset,
        namespace_members=dict,
        toplevel_types=frozenset,
        structs=frozenset,
    )


# DEAD-CANDIDATE 2026-11-17 — the five lazy readers, each of which parsed
# ENVZN.headers on its own, `staged_kernel_surface` that bundled them, and
# `kernel_program_for_single_file` (a sixth parse). All replaced by `staged_kernel`
# above (kernel-headers-single-read-design.md). Remove after a clean full-suite run.
#     _envzn_kernel_symbols_cached: "frozenset[str] | None" = None
#
#
#     def _envzn_kernel_symbols() -> frozenset[str]:
#         """Return the set of type names ENVZN exposes to user modules.
#         Parsed once from the staged `ENVZN.headers` and cached. There is no
#         fallback list: a missing or unparseable kernel surface is E9024 and stops
#         the build (`_kernel_headers_or_stop`). Empty only while the KERNEL itself
#         is building, which is the one case with no headers to read."""
#         global _envzn_kernel_symbols_cached
#         # Parsed once per process; the staged headers do not change mid-build.
#         if _envzn_kernel_symbols_cached is not None:
#             return _envzn_kernel_symbols_cached
#         kernel_headers = _kernel_headers_or_stop("kernel symbol table")
#         _envzn_kernel_symbols_cached = frozenset(
#             _declared_type_names(kernel_headers.program) if kernel_headers is not None else set())
#         return _envzn_kernel_symbols_cached
#
#
#     _envzn_kernel_namespaces_cached: "frozenset[str] | None" = None
#
#
#     def _envzn_kernel_namespace_names() -> frozenset[str]:
#         """Kernel NAMESPACE names (CharClassifier, HexCodec, …; post-Phase-C also
#         Math, FloatFormat, UTFCodec). Parsed once from ENVZN.headers, where a
#         namespace is declared `NAMESPACE Name` → ClassDecl(class_kind=NAMESPACE).
#         A consumer module needs this to know `CharClassifier.isDigit(...)` is a
#         namespace `.`-call (not an instance method requiring `->`)."""
#         global _envzn_kernel_namespaces_cached
#         # Parsed once per process; the staged headers do not change mid-build.
#         if _envzn_kernel_namespaces_cached is not None:
#             return _envzn_kernel_namespaces_cached
#         try:
#             kernel_directory = find_kernel_dir()
#             path = kernel_paths(kernel_directory).headers
#             # Unstaged headers fall through to the empty answer below.
#             if path.exists():
#                 kernel_program = parse_headers_file(path).program
#                 _envzn_kernel_namespaces_cached = frozenset(
#                     class_decl.name for class_decl in (getattr(kernel_program, "classes", None) or [])
#                     if getattr(class_decl, "is_namespace", False))
#                 return _envzn_kernel_namespaces_cached
#         except BaseException:
#             pass
#         _envzn_kernel_namespaces_cached = frozenset()
#         return _envzn_kernel_namespaces_cached
#
#
#     _envzn_kernel_ns_members_cached: "dict[str, frozenset[str]] | None" = None
#
#
#     def _envzn_kernel_namespace_members() -> "dict[str, frozenset[str]]":
#         """Kernel NAMESPACE → the set of its function names, parsed once from
#         ENVZN.headers. The whole-namespace ALIAS (`ALIAS Math`) needs this to know which
#         bare calls to retarget at the namespace (`sqrt(x)` → `Math.sqrt(x)`) — expanding
#         the import into one func-alias per member."""
#         global _envzn_kernel_ns_members_cached
#         # Parsed once per process; the staged headers do not change mid-build.
#         if _envzn_kernel_ns_members_cached is not None:
#             return _envzn_kernel_ns_members_cached
#         members_by_namespace: "dict[str, frozenset[str]]" = {}
#         try:
#             kernel_directory = find_kernel_dir()
#             path = kernel_paths(kernel_directory).headers
#             # Unstaged headers leave the map empty.
#             if path.exists():
#                 kernel_program = parse_headers_file(path).program
#                 for class_decl in (getattr(kernel_program, "classes", None) or []):
#                     # Only a NAMESPACE's functions can be retargeted by a whole-namespace ALIAS.
#                     if getattr(class_decl, "is_namespace", False):
#                         members_by_namespace[class_decl.name] = frozenset(
#                             method.name for method in getattr(class_decl, "methods", []))
#         except BaseException:
#             pass
#         _envzn_kernel_ns_members_cached = members_by_namespace
#         return members_by_namespace
#
#
#     _envzn_kernel_toplevel_cached: "frozenset[str] | None" = None
#
#
#     def _envzn_kernel_toplevel_types() -> frozenset[str]:
#         """TOP-LEVEL kernel type names — classes/structs/interfaces/groups/enums
#         declared at module scope in ENVZN. EXCLUDES class-nested types (e.g. the
#         `GROUP Kind` nested inside `_EvStatus`), which a module may legitimately
#         reuse as its own top-level name. This is the set the 4B.1b no-shadow rule
#         keys on; it is intentionally narrower than `_envzn_kernel_symbols()`,
#         which includes nested names for the bare-reference check (4B.3)."""
#         global _envzn_kernel_toplevel_cached
#         # Parsed once per process; the staged headers do not change mid-build.
#         if _envzn_kernel_toplevel_cached is not None:
#             return _envzn_kernel_toplevel_cached
#         kernel_headers = _kernel_headers_or_stop("kernel top-level type set")
#         names: set[str] = set()
#         # None only while the kernel itself builds, when there is nothing to shadow yet.
#         if kernel_headers is not None:
#             kernel_program = kernel_headers.program
#             for declaration_list_name in ("classes", "structs", "interfaces", "groups", "enums"):
#                 for declaration in (getattr(kernel_program, declaration_list_name, None) or []):
#                     names.add(declaration.name)
#         _envzn_kernel_toplevel_cached = frozenset(names)
#         return _envzn_kernel_toplevel_cached
#
#
#     _envzn_kernel_structs_cached: "frozenset[str] | None" = None
#
#
#     def _envzn_kernel_struct_names() -> frozenset[str]:
#         """The kernel's STRUCT names (`EvArr`, `DateTimeFields`, …). Empty while the
#         kernel itself builds: its STRUCTs are then the module's own."""
#         global _envzn_kernel_structs_cached
#         if _envzn_kernel_structs_cached is not None:
#             return _envzn_kernel_structs_cached
#         kernel_headers = _kernel_headers_or_stop("kernel STRUCT set")
#         names = (frozenset(s.name for s in (getattr(kernel_headers.program, "structs", None) or []))
#                  if kernel_headers is not None else frozenset())
#         _envzn_kernel_structs_cached = names
#         return names
#
#
#     def staged_kernel_surface() -> KernelSurface:
#         """The staged kernel's surface, for the analyzer: the readers above,
#         unchanged, so each still parses `ENVZN.headers` on first use and is memoized."""
#         return KernelSurface(symbols=_envzn_kernel_symbols,
#                              namespace_names=_envzn_kernel_namespace_names,
#                              namespace_members=_envzn_kernel_namespace_members,
#                              toplevel_types=_envzn_kernel_toplevel_types,
#                              structs=_envzn_kernel_struct_names)
#
#
#     def kernel_program_for_single_file() -> "dict[str, Program]":
#         """The kernel as a dependency program for `--single` / `--emit-cpp`: a single
#         file cannot declare dependencies, but kernel singletons (`System`, `Math`,
#         `printline`, …) must resolve at typing time. Empty when the kernel headers are
#         missing or do not parse — the single-file analysis then runs without them, as
#         it always has. Moved out of `analyze_single_file` (Phase 6 of 11) so the
#         analyzer no longer finds and parses the kernel itself."""
#         dependency_programs: "dict[str, Program]" = {}
#         kernel_headers_path = kernel_paths(find_kernel_dir()).headers
#         # Without staged headers the single file is analyzed with no kernel program.
#         if kernel_headers_path.exists():
#             try:
#                 dependency_programs["ENVZN"] = parse_headers_file(kernel_headers_path).program
#             except Exception:
#                 pass
#         return dependency_programs


def kernel_sidecars_for_single_file(load: bool = True) -> "dict | None":
    """The kernel's dependency BODIES for `--single` / `--emit-cpp` (gh #489): the
    staged `ENVZN.evir`, opened lazily and seal-checked by the same mandatory loader
    a module build uses, so a missing or stale file is the same refusal (E9018 /
    E9042). A single file can depend on nothing but the kernel, so the kernel is the
    whole closure.

    `load` has no caller that passes False since `--no-dep-bodies` was retired."""
    # DEAD-CANDIDATE 2026-11-10 — `--no-dep-bodies`: no caller anywhere (tests, harnesses,
    # epm, corpora), and an executable built with it cannot link (it must define the
    # kernel's lens dispatchers). Remove after a clean full-suite run, on Brian's call.
    #     if not load:
    #         print("note: --no-dep-bodies: the kernel's method bodies are not loaded, so a "
    #               "borrow through a kernel method is checked against its declaration only",
    #               file=sys.stderr)
    #         return None
    from compiler.driver.sidecars import _evir_sidecar_enabled, _load_dep_sidecar

    if not _evir_sidecar_enabled():
        return None
    paths = kernel_paths(find_kernel_dir())
    if not paths.headers.exists():
        return None  # no staged kernel at all: nothing to pair with
    idx = _load_dep_sidecar("ENVZN", paths.build, str(paths.headers))
    return {"ENVZN": idx} if idx is not None else None
