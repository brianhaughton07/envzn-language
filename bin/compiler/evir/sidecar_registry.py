# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/sidecar_registry.py — transitive dependency resolution (§3.2).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.sidecar_registry
#
# THE DEFECT THIS FIXES. Dependency resolution is strictly ONE LEVEL —
# compile_module's own comment (driver/module_build.py) says "(One level, matching what each dep's manifest
# declares for itself.)" — so a walk following a `MethodId` whose owner lives two
# hops away has no path to that file:
#
#     app ──► mlearn ──► AdvancedMath ──► ENVZN         (three hops)
#                  └───► stats ────────► AdvancedMath   (shared — two paths)
#
# An app declaring only `mlearn` cannot locate `AdvancedMath.evir` or
# `stats.evir`. Only `ENVZN` survives, and only because the kernel is implicit.
#
# NO FORMAT CHANGE IS NEEDED, and an earlier draft's sealed `deps:` list was CUT
# for that reason: the data is already on disk and already parsed. compile_module
# reads each staged `lib/<dep>.json`, calls `_parse_module_deps` on it, and then
# discards the dependency list as `_`, keeping only the build flags. This is that
# value un-discarded and iterated to a fixpoint.
#
# What the cut field would have bought is that a manifest cannot drift from the
# sidecar it describes. Both routes still produce a located E9018 on a missing
# hop, which is the property that mattered.
#
# RESOLUTION IS BY NAME. Staged manifest `path` strings are SOURCE-relative and
# resolve correctly only by coincidence of this repo's layout, so a resolver that
# followed them would work here and break anywhere else.
#
# TERMINATION IS BY FIXPOINT, NOT A DEPTH CAP. A module is visited once; the
# bound is the number of modules in the program. Memoization is per MODULE, never
# per path — the graph is a DAG with sharing, and P0.1 measured 7 reach attempts
# collapsing to 4 opens for `mlearn` (Data 6→4, quant 4→3).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import json
from pathlib import Path


class SidecarRegistry:
    """Transitive module closure + `.evir` location, from the staged manifests."""

    # THE KERNEL IS AN IMPLICIT DEPENDENCY OF EVERY MODULE. No manifest declares
    # it — verified against the real staged workspace, where `mlearn`, `Data` and
    # `quant` name their siblings and never `ENVZN`. A closure built purely from
    # declarations therefore omits the one module every program depends on, which
    # is why §3.2 notes "only ENVZN survives because the kernel is implicit".
    #
    # Found by running against `lib/` rather than the fixture: the synthetic
    # workspace had modules declaring ENVZN explicitly, so it agreed with a
    # resolver that could not have worked on real data.
    KERNEL = "ENVZN"

    def __init__(self, libs_dir, extra_dirs=()) -> None:
        """Does:    sets up a registry over the staged `lib/` directory and any dependency artifact
                 directories, with empty caches.
        When:    driver/sidecars.py, which builds one per closure or load. Also
                 tests/test_sidecar_registry.py.
        Expects: libs_dir: the staged `lib/` directory. extra_dirs: dependency artifact directories,
                 searched before `lib/`.
        Returns: nothing.
        Mutates: the new registry's fields: `search_dirs` is `extra_dirs` then `libs_dir`.
        Fails:   never.
        Errors:  never.
        """
        self.libs_dir = Path(libs_dir)
        # Search path: a dependency's own artifact dir first, then flat `lib/`.
        self.search_dirs = [Path(d) for d in extra_dirs] + [self.libs_dir]
        self._deps_cache: dict = {}
        self._path_cache: dict = {}

    # ── manifests ───────────────────────────────────────────────────────────
    def declared_deps(self, name: str) -> tuple:
        """Does:    lists the module names `name` declares, from its staged manifest `<name>.json`.
        When:    SidecarRegistry.closure, for each module it visits.
        Expects: name: a module name.
        Returns: the `name` of each dict entry in the manifest's `dependencies`, in order; () when
                 no manifest is found, the first one found cannot be read or parsed, or it lists
                 none.
        Mutates: self._deps_cache: memoized per module.
        Fails:   () for a module with NO manifest: it declares nothing, which is not an error. 12 of
                 13 staged modules carry a `<name>.json`; the exception is `ENVZN`, the implicit
                 zero-dep kernel, and demanding a manifest would drop the one module every program
                 depends on. An unreadable or malformed manifest also answers (), silently.
        Errors:  none of its own; a manifest whose JSON is not an object would raise AttributeError.
        """
        if name in self._deps_cache:
            return self._deps_cache[name]
        out: tuple = ()
        for d in self.search_dirs:
            mf = d / f"{name}.json"
            if not mf.is_file():
                continue
            try:
                data = json.loads(mf.read_text())
            except (json.JSONDecodeError, OSError):
                break
            deps = data.get("dependencies") or []
            out = tuple(x.get("name") for x in deps if isinstance(x, dict) and x.get("name"))
            break
        self._deps_cache[name] = out
        return out

    # ── closure ─────────────────────────────────────────────────────────────
    def closure(self, direct) -> tuple:
        """Does:    collects every module reachable from `direct`, `direct` itself and the implicit
                 kernel included.
        When:    driver/sidecars.py (`sidecar_closure`), and SidecarRegistry.unresolved.
        Expects: direct: the module names the program declares directly.
        Returns: a tuple of module names, each once, in visit order. Names, not paths: a name that
                 cannot be located is still IN the closure.
        Mutates: the manifest cache, through declared_deps.
        Fails:   never.
        Errors:  never.

        That distinction is the whole point: the caller needs to know a hop exists before
        it can refuse over the missing artifact, and a resolver that silently omitted it
        would leave nothing to refuse about. Visited per MODULE, never per path: the graph
        is a DAG with sharing.
        """
        seen: dict = {}
        stack = list(direct) + [self.KERNEL]
        while stack:
            n = stack.pop()
            if n in seen:
                continue  # per MODULE, never per path — the DAG shares
            seen[n] = True
            stack.extend(self.declared_deps(n))
        return tuple(seen)

    def unresolved(self, direct) -> tuple:
        """Does:    lists the closure members with no `.evir` on the search path: the E9018 set.
        When:    driver/sidecars.py (`sidecar_closure`), whose second result is the E9018
                 population.
        Expects: direct: the module names the program declares directly.
        Returns: a tuple of module names; empty when every member is located.
        Mutates: the manifest and path caches, through closure and locate.
        Fails:   never.
        Errors:  never; reporting E9018 is the caller's.
        """
        return tuple(n for n in self.closure(direct) if self.locate(n) is None)

    # ── location ────────────────────────────────────────────────────────────
    def locate(self, name: str):
        """Does:    finds the module's `.evir` on the search path.
        When:    SidecarRegistry.unresolved, and driver/sidecars.py when it loads each sidecar. Also
                 tests/test_sidecar_registry.py.
        Expects: name: a module name.
        Returns: the first `<name>.evir` path found, searching the dependency artifact directories
                 before `lib/`; None when there is none.
        Mutates: self._path_cache: memoized per module, a miss included.
        Fails:   None when no file is found.
        Errors:  never.
        """
        if name in self._path_cache:
            return self._path_cache[name]
        found = None
        for d in self.search_dirs:
            p = d / f"{name}.evir"
            if p.is_file():
                found = p
                break
        self._path_cache[name] = found
        return found
