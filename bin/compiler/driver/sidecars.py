# compiler/driver/sidecars.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Reading dependencies' `.evir` sidecars and deciding whether a build writes its own.
Moved out of module_driver.py in Phase 3 of 11 of the compiler stage restructure."""

from __future__ import annotations

from pathlib import Path
import os

from compiler.common import ces


# DEFAULT ON since 2026-09-29 (Brian): every module but the kernel reads its
# dependencies' sidecars. The reference walk judges a holder handed to a dependency
# method by that method's BODY, and a body the walk cannot read is a refusal — so
# with the reader off, every such site would fail the build once the walk fires.
# The kernel has no dependencies, so it reads none. `EV_EVIR_SIDECAR=0` turns the
# reader off for diagnosis. (It was env-gated and default OFF until Step 3's
# consumers existed; the writer has always been on, so the artifact never rotted.)
#
# THE TRUST BOUNDARY. This is a NEW ENTRANCE INTO THE COMPILER that bypasses parse AND
# analyze. Every IR node is otherwise built by build_ir from an already-analyzed,
# known-legal AST — which is precisely why build_ir "makes no legality decisions". A
# node read from a file has had NO such proof. So the load is: seals (integrity) ->
# schema/compiler fingerprint (staleness) -> STRUCTURAL VALIDATION (sanity), and any
# failure is E9042, unconditionally fatal.
#
# READ ONLY, deliberately. The bodies are NOT spliced into dep IrModules and the
# dep-internal type declarations are NOT registered into the consumer's TypeUniverse —
# that is Step 3, and it is not file I/O: build_ir/driver.py runs TEN index builders
# over raw `Program` ASTs before lower_module is ever called, so consuming IrModules
# means re-homing that whole front half.
def _evir_sidecar_enabled() -> bool:
    return os.environ.get("EV_EVIR_SIDECAR", "1") not in ("", "0", "false", "no")


def sidecar_registry(libs_dir, dep_artifact_dirs=()):
    """The transitive `.evir` registry for this compile (design §3.2).

    Dependency resolution elsewhere in this file is deliberately ONE LEVEL —
    "matching what each dep's manifest declares for itself" — which is right for
    build flags and wrong for sidecars: a walk following a `MethodId` whose owner
    is two hops away has no path to that file. `app -> mlearn -> AdvancedMath ->
    ENVZN` is three hops, and an app declaring only `mlearn` reaches neither
    `AdvancedMath` nor `stats`.

    The search path puts each dependency's OWN artifact dir ahead of flat `lib/`,
    because a `path` dependency is not staged.
    """
    from compiler.evir.sidecar_registry import SidecarRegistry

    return SidecarRegistry(libs_dir, extra_dirs=tuple(dep_artifact_dirs))


def sidecar_closure(libs_dir, direct, dep_artifact_dirs=()):
    """(reachable module names, names with no locatable `.evir`).

    Returned as a PAIR because the two answer different questions. The first is
    what the walk may follow; the second is the E9018 set — a hop the program
    genuinely has and the compiler cannot open. Collapsing them would leave
    nothing to refuse over, which is the shape the mandatory-load ruling needs.
    """
    reg = sidecar_registry(libs_dir, dep_artifact_dirs)
    return reg.closure(direct), reg.unresolved(direct)


def load_transitive_sidecars(
    libs_dir, direct, dep_artifact_dirs=(), report_at: str = "", skip=()
) -> dict:
    """`{module_name: SidecarIndex}` for the WHOLE dependency closure.

    ONE LEVEL IS NOT ENOUGH, and the reason is THE RULING rather than tidiness. A
    walk following a `MethodId` whose owner is two hops away has no path to that
    file; it cannot decide; and an undecidable suspicious reference is a REFUSAL. So
    one-level loading does not merely weaken the walk — it converts working programs
    into rejected ones. `app -> mlearn -> AdvancedMath -> ENVZN` is three hops, and
    an app naming only `mlearn` reaches neither `AdvancedMath` nor `stats`.

    `closure()` is what the program DECLARES it needs; `unresolved()` is the subset
    with no openable `.evir`. A missing name appears in both, deliberately, so the
    two questions stay separable — and the walk is handed the DIFFERENCE, never a
    name with no file behind it. The unresolved set is the E9018 population: a hop
    the program genuinely has and the compiler cannot open, which is the thing the
    mandatory-load ruling exists to refuse over.

    LAZY: each entry is a `SidecarIndex`, opened and seal-checked, decoding no body.

    `skip` NAMES ALREADY LOADED, and it is not an optimization detail. Without it
    this re-opened every DIRECT dependency the caller had just opened — measured on
    `pathSmoke`: 4 opens for 2 sidecars. `setdefault` at the call site kept the right
    object but the file had already been read and both seals re-verified, which for
    the kernel is ~107 ms thrown away per build, per module, in a separate process.
    """
    reach, missing = sidecar_closure(libs_dir, direct, dep_artifact_dirs)
    # A HOP WITH NO SIDECAR IS FATAL (#76 Phase 4), exactly as a direct one is in
    # `_load_dep_sidecar`: the unresolved set IS the E9018 population, and dropping
    # it left the walk nothing to refuse over.
    for name in sorted(set(missing) - set(skip)):
        if ces._ces:
            ces._ces.report_fatal(
                9018,
                report_at or str(libs_dir),
                0,
                0,
                detail=f"transitive dependency '{name}' has no .evir",
            )
        raise ValueError(
            f"transitive dependency '{name}' has no .evir sidecar in {libs_dir} or the "
            f"dependency artifact directories — rebuild it."
        )
    reg = sidecar_registry(libs_dir, dep_artifact_dirs)
    out: dict = {}
    for name in sorted(set(reach) - set(missing) - set(skip)):
        path = reg.locate(name)
        if path is None:
            continue
        idx = _load_dep_sidecar(name, Path(path).parent, report_at or str(path))
        if idx is not None:
            out[name] = idx
    return out


def _load_dep_sidecar(name: str, artifact_dir: "Path", report_at: str, mandatory: bool = True):
    """Open + verify `<dep>.evir` LAZILY, returning the index (design §3.1/§5.2).

    LAZY, NOT EAGER, AND THAT IS THE WHOLE ORDERING. This used to call
    `read_evir`, which decodes the entire module — 2,741 ms for the kernel on
    today's tree. Every module is a separate `evc` process, so an unconditional
    eager load adds +126 s to `run_fallback_census.sh`, an ENFORCED PROMOTE GATE
    (45 s -> 171 s, 3.8x). `SidecarIndex.open` verifies the same seals and builds
    no `Ir*`: 107 ms, 20.6x cheaper, measured. §3.1 gates §5.2 for this reason —
    the mandatory load only becomes affordable once the reader is lazy.

    ABSENCE IS NOW A REFUSAL, AND THAT IS THE DEFAULT. Historically absence was
    fine, because the sidecar was purely additive. Once a correctness fact lives
    only there, absence stops being harmless: the consumer silently computes the
    wrong answer and mis-emits. §5.2 makes the load MANDATORY, so `mandatory`
    defaults to True — a parameter that defaulted to False would leave every
    existing call on the old behaviour and make "mandatory" a word rather than a
    property.

    MEASURED BEFORE ENABLING, per the design's own scoping guardrail. Across 22
    module roots and 432 smokes/negatives exactly ONE would trip:
    `negatives/depPathEscape`, whose dependency is DELIBERATELY outside
    containment and which already fails with E9053 before this is reached. The
    real tripping set is zero.

    The caller only reaches here when the dep's `.headers` exists, i.e. the
    dependency IS built. So a missing `.evir` here is not "not built yet"; it is a
    module that was built and left an artifact behind, which `module_targets`
    already classifies as incomplete.

    A file that EXISTS but does not verify is fatal either way — a half-trusted
    sidecar is worse than no sidecar.
    """
    from compiler.evir import serialize as _ser
    from compiler.evir.sidecar_index import SidecarIndex, cached_schema

    path = artifact_dir / f"{name}.evir"
    if not path.is_file():
        if mandatory:
            if ces._ces:
                # A RESOURCE diagnostic: it names the file that is missing, never a line.
                ces._ces.report_fatal(
                    9018, str(path), 0, 0, detail=f"dependency '{name}' has no .evir"
                )  # raises
            raise ValueError(
                f"dependency '{name}' has no .evir sidecar at {path} — its "
                f".headers is present, so the module was built and left the "
                f"artifact behind. Rebuild the dependency."
            )
        return None
    try:
        sch = cached_schema()
        idx = SidecarIndex.open(
            path, _ser.schema_hash(sch), sch, compiler_fp=_ser.compiler_fingerprint()
        )
    except _ser.EvirFormatError as exc:
        # The DETAIL names the file and why: for a format bump, the version it was
        # written in and the one this compiler reads (`parse_head`). Without it E9042
        # said only "a dependency is stale", and finding which one meant opening every
        # `.evir` by hand (gh #475).
        if ces._ces:
            # A RESOURCE diagnostic: it names the sidecar, never a line (the code's
            # `scope`). The detail says which dependency and why — for a format bump,
            # the version it was written in and the one this compiler reads (gh #475).
            why = str(exc)
            why = why[len(f"{path}: ") :] if why.startswith(f"{path}: ") else why  # `in` names it
            ces._ces.report_fatal(
                9042, str(path), 0, 0, detail=f"dependency '{name}': {why}"
            )  # raises
        raise ValueError(f"{path}: {exc}") from exc
    # ANNOUNCE EVERY LOAD (Brian, 2026-09-13). One line per `.evir` actually opened,
    # and this is the ONE place every load passes through — direct dependencies, the
    # implicit kernel, and the transitive closure alike — so the printed set is the
    # real set rather than a hopeful one.
    #
    # It is also the cheapest check that the cache is working: a name appearing
    # twice means a file was opened twice. That is how the direct/transitive
    # double-open was found (4 opens for 2 sidecars on `pathSmoke`).
    #
    # Suppressed by `--quiet`, which the harnesses pass; errors still print.
    if not (ces._ces and getattr(ces._ces, "quiet_warnings", False)):
        print(f"evir: loaded {name} <- {path}", flush=True)
    return idx


def resolve_emit_evir(requested: "bool | None", prod_build: bool, is_executable: bool) -> bool:
    """Should this build write a `.evir`?

    `requested` is TRI-STATE, and that is the feature rather than fussiness:
    `None` means nobody said, `True`/`False` mean the operator did. `-prod` may only
    override the DEFAULT — collapsing the two into a bool would make
    `-prod --emit-evir` silently drop the file the operator just asked for.

    A LIBRARY always gets one, at every posture: a consumer's memory-safety walk reads
    the dependency's bodies out of it, so suppressing it does not save a file, it
    disables a check in someone else's build.

    An EXECUTABLE's is consumed by NOBODY in production — nothing links against `epm`.
    It exists for us: `translate/`'s dictionary mines it as a corpus and the round-trip
    gate reads it back. So it defaults on, and `-prod` turns it off.

    NOT A CODEGEN INPUT. The `.evir` is a DUMP of the in-memory EvIR, written as a side
    effect of emission. The LLVM emitter will walk that same in-memory IR to produce
    `.ll`, exactly as `cxx_emit` walks it to produce C++ — nothing reads a `.evir` file
    to generate code, which is what makes an executable's optional at all.
    """
    if not is_executable:
        return True  # a library's is not the operator's to decline
    if requested is not None:
        return requested  # an explicit word wins over posture
    return not prod_build
