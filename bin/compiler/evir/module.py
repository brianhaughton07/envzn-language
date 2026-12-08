# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/module.py — IrModule, EvIR, BuildTarget: the top-level boundary object.
# Step 45: landed definitional layer, INERT until build_ir (step 46).
# Design: evir-step2-design/DESIGN.md §1.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# `EvIR` is what the analyzer hands the emitter, replacing today's
# `program + getattr(program, "<table>", <empty default>)` contract
# (emitter.py:484/:612). There is NO default-tolerant path: a field is populated
# by build_ir or the build is malformed — which forces compile_module and
# compile_file to converge on one construction entry point (IR_DESIGN §4 / U10).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Mapping

from compiler.common.type_universe import TypeUniverse
from .facts import AnalysisFacts
from .nodes import (
    SiteEntry,
    IrClass,
    IrNamespace,
    IrInterface,
    IrStruct,
    IrUnion,
    IrEnum,
    IrGroup,
    IrConversions,
    IrForeignBind,
    IrForeignConstant,
    IrForeignTypeBind,
    IrMain,
    IrThreadEntry,
)


@dataclass(frozen=True)
class BuildTarget:
    """Build context that today rides as Emitter ctor kwargs (module_driver.py:
    931): prod/debug/no_inline/single flags, source labels, line-directive
    policy. First-class so the emitter reads a field, not a kwarg default."""

    module_name: str
    prod_build: bool = False
    debug_build: bool = False
    no_inline: bool = False
    single_file: bool = False
    emit_line_directives: bool = True
    is_executable: bool = False
    entry_class: str | None = None  # entrypoint.json class for `int main()`
    # M5.D: the manifest's validated "thread-stack-size" in bytes, or None for
    # the 8 MB default; `int main` passes it to ev_stack_main_enter. TRANSIENT,
    # like emit_bodies: a build option, never on the wire, so it must not move
    # schema_hash.
    thread_stack_bytes: int | None = field(default=None, metadata={"transient": True})
    source_file: str = ""  # the .ev source path for `#line` directives
    dep_names: tuple[str, ...] = ()  # sibling-module names → `#include "{dep}.hpp"`
    foreign_headers: tuple[str, ...] = ()  # manifest `foreign.headers` → `#include <...>` / `"..."`
    native_headers: tuple[str, ...] = ()  # sibling native `.hpp` files → `#include "..."`
    # Where to write the `.evir` sidecar, or None to write none. Set ONLY on the
    # `.cpp` target (driver/build_targets.module_source_target); the `.hpp` target leaves it None,
    # which is what makes the sidecar WRITE-ONCE by construction — exactly mirroring
    # run_verify's own once-per-module placement, which it is hooked beside.
    # Carried on the target, never SERIALIZED: the tree is provably target-independent
    # (nothing under evir/ reads prod_build / no_inline / is_executable / debug_build /
    # entry_class — every consumer is in cxx_emit/), so a `.evir` is canonical across
    # build variants.
    evir_out: str | None = None
    # Method-body placement for the C++ emitter: "outofline" (the default since the
    # 2026-07-16 cutover) or "inline". Resolved by the driver from `--emit-bodies` /
    # EV_EMIT_BODIES (driver/emit_target.emit_bodies) and set on every target it
    # builds, so the emitter reads a field instead of the environment.
    # TRANSIENT: a build option, never on the wire. serialize.schema() hashes every
    # dataclass in this module, BuildTarget included, so without the marker this
    # field would change `schema_hash` and invalidate every staged `.evir` for a
    # value no `.evir` holds.
    emit_bodies: str = field(default="outofline", metadata={"transient": True})
    # #76 Phase 6: the build was monomorphized (`EV_MONO_EMIT`, resolved by the
    # driver). A generic template then emits no C++ (§10.3) whether or not this
    # module instantiated anything — every use of it is an instance now. TRANSIENT,
    # like emit_bodies: a build option, never on the wire.
    monomorphized: bool = field(default=False, metadata={"transient": True})


@dataclass(frozen=True)
class IrModule:
    """One compilation unit (or a dep), uniform. Deps are IrModules too — NOT a
    `dep_programs` dict of raw ASTs — so cross-module method-return resolution is
    a table read, not a re-run of resolution against unresolved dep ASTs
    (lookup.py:212/:275)."""

    name: str
    classes: tuple[IrClass, ...] = ()
    namespaces: tuple[IrNamespace, ...] = ()
    interfaces: tuple[IrInterface, ...] = ()
    structs: tuple[IrStruct, ...] = ()
    unions: tuple[IrUnion, ...] = ()  # Stage 0: kernel-internal UNION storage decls
    enums: tuple[IrEnum, ...] = ()
    groups: tuple[IrGroup, ...] = ()
    conversions: tuple[IrConversions, ...] = ()
    foreign_binds: tuple[IrForeignBind, ...] = ()
    foreign_constants: tuple[IrForeignConstant, ...] = ()
    foreign_type_binds: tuple[IrForeignTypeBind, ...] = ()
    is_dep: bool = False  # came from a .headers file (signatures only)

    # THE MODULE-LEVEL SITE INDEX (S0 D11). Every marked statement in this module,
    # gathered once at `build_ir`, so a consumer decoding a DEPENDENCY's `.evir`
    # reads its site list WITHOUT walking the decoded tree.
    #
    # Flat on purpose: a consumer that wants only the sites should be able to take
    # this field and stop, which is what makes §G.1's partial decode possible later
    # (the 2.40 s kernel decode is the cost mandatory loading imposes, and this
    # summary plus the per-build-session cache are its two named mitigations).
    # Nested under the hosts it would be no cheaper to reach than the tree it
    # exists to avoid walking.
    #
    # A plain tuple, NOT `| None`: the stamper is total and always runs, so empty
    # honestly means "computed, and this module has no marked sites". Contrast
    # `AnalysisFacts`, whose fields ARE `None`-able because their producers may not
    # have run — the distinction there is load-bearing, and it would be a lie here.
    site_index: "tuple[SiteEntry, ...]" = ()
    # The program entry — present if and only if the build is an executable
    # (translate request entry_main). A library, the kernel included, has none.
    main: "IrMain | None" = None
    # The raw thread's C entry — present if and only if the module is the kernel
    # and declares `ThreadEntry.run` (native-array-primitive-design §12.3).
    thread_entry: "IrThreadEntry | None" = None


@dataclass(frozen=True)
class EvIR:
    """The frozen analyzer→emitter boundary object. Everything reachable from it
    is frozen (IR_DESIGN §1): immutability is what makes node-attached typing
    safe and lets a second consumer (LLVM) run without fearing the C++ emitter
    mutated shared state."""

    root: IrModule  # the module being compiled
    deps: tuple[IrModule, ...]  # dependency modules, already lowered
    types: TypeUniverse  # the frozen, promoted type universe
    facts: AnalysisFacts  # first-class flow/analysis facts
    target: BuildTarget
    # Two-axis blittability (evir/blittability.BlitTable). Every ResolvedType
    # reachable from `root`/`deps` carries a `.blit` stamp by the time this object
    # exists; the table is kept so a consumer can classify a type minted LATER
    # (an instantiation the emitter forms on the fly) rather than guessing.
    # Optional so the pass-unit harnesses can build an EvIR without it.
    blit: object | None = None
    #: Phase 3B — `{module_name: SidecarIndex}` for every dependency whose `.evir`
    #: verified. The dep TIER (`deps`) carries structure and signatures lowered from
    #: `.headers`, which has never held a body; the sidecar is where the bodies are.
    #: Held as INDEXES, not decoded modules: opening all 13 staged sidecars costs
    #: 222 ms, decoding them 4,611 ms, and every module build is a separate `evc`
    #: process. Optional so every existing construction site keeps working.
    sidecars: "Mapping[str, Any] | None" = dataclasses.field(
        default=None, metadata={"transient": True}
    )

    @property
    def modules(self) -> tuple[IrModule, ...]:
        """Does:    lists the module being compiled and its dependencies: the merged addressing
                 space.
        When:    tests (tests/test_evir_nodes.py); no caller in the compiler today.
        Expects: nothing.
        Returns: `(root, *deps)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (self.root, *self.deps)

    def dep_body(self, mid) -> "object | None":
        """Does:    materializes ONE dependency method body, on demand: the overlay.
        When:    the verify walk (verify/ir_cfg.py, verify/ref_lifecycle.py) and the C++ emitter's
                 decl_init.py, when they need a dependency's body. Also
                 tests/test_dep_body_overlay.py, tests/test_dep_cfgs.py and tests/test_seam_key.py.
        Expects: mid: a MethodId whose `owner.module` names the dependency.
        Returns: the body SidecarIndex.body decodes (an IrMethod, an IrInit, a conversion operator,
                 or a CLEANUP's statements); None when there are no sidecars, the owner names no
                 module, that module has no sidecar, or the sidecar holds no such body.
        Mutates: nothing here; the index memoizes what it decodes.
        Fails:   None for every miss: it REFUSES rather than scans.
        Errors:  none of its own; EvirFormatError from the sidecar decode propagates.

        `modules` already gave callers a merged addressing space — `(root, *deps)` — but a
        dep method reached through it had no body, because the tier is lowered from
        `.headers`. Measured before this existed: 841 dep methods, 0 bodies, against 893
        in the kernel sidecar.

        ROUTED BY `mid.owner.module`, AND IT REFUSES RATHER THAN SCANS. When the
        owner names no module the answer is None, not a search across every sidecar
        for a matching signature. Two modules can hold the same signature, so a scan
        would eventually splice one module's body into another module's call — the
        silent miscompile the full-signature `MethodId` exists to prevent, and the
        same reason `facts_build` skips-and-counts rather than guessing which
        overload a bare `(class, method)` key meant.

        Materializing is memoized inside the index, so repeated lookups of one
        method decode once. This method never calls `SidecarIndex.root()`, the eager
        decode of a whole module; that path is not body lookup. driver/pipeline.py does
        call `sidecar.root()` for every dependency sidecar when it builds an
        executable's dispatch plan, which needs whole modules.
        """
        table = self.sidecars
        if not table:
            return None
        owner = getattr(mid, "owner", None)
        mod = getattr(owner, "module", None)
        if not mod:
            return None
        idx = table.get(mod)
        return idx.body(mid) if idx is not None else None
