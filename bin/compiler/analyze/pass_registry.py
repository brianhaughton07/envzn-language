# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/pass_registry.py — declarative analyzer-pipeline machinery
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.pass_registry
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Declarative machinery for the analyzer pipeline. Defines the `Pass`
#   data structure, the `AnalysisCtx` context bundle, an ordering validator,
#   and the pipeline runner with per-pass error recovery. Pure machinery —
#   imports no compiler passes; stays a dependency leaf.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Every diagnostic / analysis pass that runs between symbol-table
#   construction and emit is expressed as an ordered list of `Pass`
#   objects. Each `Pass` declares the side-tables it READS (`requires`)
#   and the ones it PRODUCES (`produces`); `validate_pipeline` checks,
#   before any pass runs, that every input is produced by an earlier
#   pass (or is in `BASE_TABLES`), turning a silent mis-order into a
#   loud, located error.
#
#   `run_pipeline` validates then iterates, skipping gated-out passes
#   and absorbing `RecoverableError` so a single-error pass doesn't halt
#   the rest. High-volume diagnostic passes still wrap their per-method
#   walks for finer-grained recovery; this module is the coarse safety
#   net for everything else.
#
#   The pipeline itself — the concrete `Pass` list — is built by
#   `analyze/pipeline_definition.build_pipeline()`, where every pass function is in
#   scope. See `docs/ANALYZER_PIPELINE.md` for the full pass map.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `requires` / `produces` are free-form string tokens (e.g.
#   `"expr_types"`, `"clone_diagnostics"`). Ordering is enforced
#   declaratively from these tokens; there is no graph solver.
#   `after` names passes that must run EARLIER for a reason that is not a
#   side-table: which of two diagnostics about the same code reaches the
#   developer first (the specific one before the generic backstop).
#   `gate(ctx) -> bool` is optional per-pass; a False return skips the
#   pass without altering `available`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   BASE_TABLES                              — side-tables present at start
#   class AnalysisCtx                        — non-program inputs bundle
#   class Pass                               — one analyzer-pipeline pass
#   validate_pipeline(pipeline)              — ordering / duplicate check
#   run_pipeline(pipeline, program, ctx)     — validate then run
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.pass_registry — declarative analyzer-pipeline machinery.

The analyzer pipeline — every diagnostic / analysis pass that runs
between symbol-table construction and emit — is expressed as an ordered
list of `Pass` objects instead of a hand-ordered call sequence buried
in `compile_module`.

Each `Pass` declares the side-tables it READS (`requires`) and the
ones it PRODUCES (`produces`). `validate_pipeline` checks, before any
pass runs, that every pass's inputs are produced by an earlier pass
(or are in `BASE_TABLES`) — turning a silent mis-order into a loud,
located error. `run_pipeline` validates then runs.

This module is pure machinery: it imports no compiler passes, so it
stays a dependency leaf. The `Pass` list itself is built by
`analyze/pipeline_definition.build_pipeline()`, where every pass function is in
scope. See `docs/ANALYZER_PIPELINE.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from compiler.common.ces import CompilerInvariantError

# Side-tables already attached to `program` before the pipeline runs.
# `compile_module` builds `program.symbols` (and runs populate_cloneable)
# up front; everything else is produced by a pass.
BASE_TABLES = frozenset({"symbols"})


@dataclass
class AnalysisCtx:
    """Non-`program` inputs the analyzer passes need. One per compile."""

    dep_programs: dict
    module_name: str
    target: str
    folder: Path
    entry_point: object = None
    # What the staged kernel declares (common/kernel_surface.KernelSurface),
    # handed in by the driver so the namespace checks never read the kernel
    # themselves. None only where no namespace check runs (no module name).
    kernel_surface: object = None
    # The program's node index (common/ast_node_index.NodeIndex), built ONCE by
    # the `node_index` prepare after every pass that reshapes the tree, and read
    # by every check that asks for nodes of a kind (Phase 7 of 11, step 2). One
    # per pipeline run, so the template instantiation round gets its own.
    node_index: object = None
    # The verdict ledger (analyze/acceptance/verdict_ledger.VerdictLedger): one
    # entry per indexed node, owing what its kind declares, opened by the
    # `verdict_ledger` prepare straight after the node index (Phase 7 of 11,
    # step 18). Report-only: no build fails on it before Phase 10 of 11.
    verdict_ledger: object = None
    # The type universe the `resolve_names` prepare builds once per pipeline run
    # (common/type_universe.TypeUniverse; Phase 8 of 11, step 7) and resolves every
    # declaration-position name against. Built before the closures are computed,
    # so it answers what a name MEANS, not whether its type is cloneable.
    type_universe: object = None
    # `(module, name) -> ForeignDecl | None`: a dependency's `FOREIGN BIND`,
    # `.headers` first then `.evir` (driver/foreign_resolution.py; plan Phase 5).
    # A dependency's template body calls substrate binds `.headers` never publishes.
    foreign_resolver: object = None
    # `(module, relative_path, name) -> declaration | None | str`: the producer's
    # source for the §6-vs-§7 oracle (driver/mono_oracle.py). None unless
    # `EV_MONO_ORACLE` names the producers' source directories.
    producer_source: object = None
    # `(text, file) -> Program`: the parser, for analysis that synthesizes source
    # (the §6.7 archetypes). Handed in by the driver, since `analyze/` may not
    # import `parse/`. None where nothing synthesizes.
    parse_source: object = None

    # #76 §6.4 — TRUE while the pipeline is re-run over SUBSTITUTED code.
    #
    # Run 2 exists because 30 of 94 passes `require` side tables that only 10
    # `produce`, so a hand-picked subset would re-derive by hand an ordering
    # `validate_pipeline` already checks — and because the diagnostics are the
    # safety win: the concrete form catches what the template hides.
    #
    # No pass gates off (design §6.4, LOCKED 2026-09-14), and no pass skips an
    # instance (Brian, 2026-10-15): every instance is checked in full, and CES
    # reports a finding once per place, so a template line all instances share is
    # reported once.
    instantiation_round: bool = False
    # The instances run 2 analyzes, and every template they came from: run 2
    # re-points the expression types that name a template at the instance
    # (`retarget.retarget_expr_types`, rule 3). Empty outside run 2.
    instance_items: tuple = ()
    instance_templates: object = None


@dataclass
class Pass:
    """One analyzer-pipeline pass.

    `fn` is invoked as `fn(program, ctx)`. `requires` / `produces` name
    side-tables (free-form string tokens, e.g. "expr_types"); they drive
    the ordering check only. `after` names passes that must run earlier
    for a reporting reason rather than a data one: when two passes can
    report on the same code, the specific diagnostic has to reach the
    developer before the generic one. `gate`, when set, is
    `gate(ctx) -> bool` — the pass is skipped when it returns False.

    `stage` is one of PASS_STAGES (what kind of work the pass does) and
    `family` one of PASS_FAMILIES (which language construct it is about). The
    pipeline is ordered by them: stage first, then — among the checks —
    family, in the order the two tuples list them (Phase 7 of 11 of the
    compiler stage restructure, step 1). `analyze/pipeline_definition` sets
    both on every pass, refuses an untagged one, and refuses a list that is
    not in that order.
    """

    name: str
    fn: Callable
    requires: frozenset = field(default_factory=frozenset)
    produces: frozenset = field(default_factory=frozenset)
    gate: Optional[Callable] = None
    after: frozenset = field(default_factory=frozenset)
    stage: str = ""
    family: str = ""


# What kind of work a pass does, in pipeline order.
#   prepare    — builds facts later passes read (typing, closures, stamps, AST rewrites); reports
#                nothing except the closures' own consistency errors (a GROUP cycle)
#   check      — a legality or advisory check; reports diagnostics
#   optimize   — decides a code-generation optimisation (e.g. proven-in-range array reads)
#   instrument — measures; changes nothing and reports nothing (e.g. the call-site census)
#   hand-off   — packages what the analyzer decided for the stages after it (the facts build_ir
#                reads); runs last because it reads everything before it
PASS_STAGES = ("prepare", "check", "optimize", "instrument", "hand-off")

# Which language construct a pass is about, in the order the CHECKS run: the
# module's shape and names first, then declarations, then the expressions and
# statements inside bodies, then what bodies do with ownership and returns, then
# the boundary and advisory rules. Where two families meet over the same code,
# the specific family comes first (serde before the generic qualifier check that
# backstops it, arrays and types before generics).
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
PASS_FAMILIES = (
    "module",                 # module-level shape: targets, entry point, names and namespaces, manifest contract
    "object-oriented",        # classes, singletons, value classes, namespaces, members, access, inheritance
    "primitives",             # octets, shifts, character/numeric primitive rules
    "arrays-collections",     # fixed arrays, N-D arrays, dictionaries, blittability
    "serde",                  # Serializable codecs
    "types-expressions",      # expression typing, conversions, coercion, call arguments, identity
    "generics-groups",        # GROUPs, template qualifiers and instantiations
    "control-flow",           # loops, labels, reachability, definite return, RECOVER/CATCH, matches
    "references-ownership",   # REFERENCE / MUTABLE REFERENCE, moves, borrows, lifetimes, ARC
    "returns",                # return slots, PIPE returns, multi-return
    "concurrency",            # concurrent scopes, MUTEX data, UNSAFE access
    "foreign",                # FOREIGN / C++ boundary rules
    "performance",            # hot-loop advice and loop elision
    "style",                  # style and usage advisories
)
# fmt: on


# What COLLECT reads (design §6.0.8 #1): the typed program, and the closures the
# qualifier skip consults (`_type_satisfies_constraint`: groups, BLITTABLE,
# Serializable). The resolution prefix is derived from this, never listed by name.
COLLECT_REQUIRES = frozenset(
    {"expr_types", "group_closure", "blittable_types", "serializable_types", "foreign_marshal"}
)


def resolution_prefix(pipeline: list[Pass], requires: frozenset = COLLECT_REQUIRES) -> list[Pass]:
    """The passes run 1 runs (design §6.0.8: "run 1 is resolution-only"): every
    pass that produces, directly or through what IT requires, something in
    `requires` — in pipeline order. Declared by `requires`/`produces`, so adding a
    side table COLLECT needs pulls its producer in, and `validate_pipeline`
    already enforces the order."""
    needed = set(requires)
    chosen: list[Pass] = []
    for p in reversed(pipeline):
        if p.produces & needed:
            chosen.append(p)
            needed |= set(p.requires)
    return list(reversed(chosen))


def validate_pipeline(pipeline: list[Pass]) -> None:
    """Raise ValueError if a pass requires a side-table that no earlier
    pass (nor `BASE_TABLES`) produces, names in `after` a pass that does not
    run earlier, or if a pass name repeats.

    Pure ordering check — cheap, side-effect free; `run_pipeline` calls
    it and the pass-unit tests call it directly with crafted lists.
    """
    available = set(BASE_TABLES)
    seen: set[str] = set()
    for p in pipeline:
        if p.name in seen:
            raise CompilerInvariantError(f"pass_registry: duplicate pass name {p.name!r}")
        seen.add(p.name)
        not_earlier = p.after - seen
        if not_earlier:
            raise CompilerInvariantError(
                f"pass_registry: pass {p.name!r} must run after "
                f"{sorted(not_earlier)}, which do not run earlier"
            )
        missing = p.requires - available
        if missing:
            raise CompilerInvariantError(
                f"pass_registry: pass {p.name!r} requires {sorted(missing)} "
                f"but no earlier pass produces them "
                f"(available at this point: {sorted(available)})"
            )
        available |= p.produces


def run_pipeline(pipeline: list[Pass], program, ctx: AnalysisCtx) -> None:
    """Validate ordering, then run every gated-in pass in list order.

    Multi-error gate (Bug #98 follow-up): each pass invocation is
    wrapped in `try/except RecoverableError` so a pass that fires a
    single error doesn't halt the entire pipeline. The next pass runs
    on the same (possibly partial) `program` and `ctx.dep_programs`
    state. This is coarser than method-level recovery (a pass aborts
    on its FIRST error, losing any further errors that pass would have
    found) but provides a safety net for passes whose walkers don't
    yet have per-method recovery. The high-volume passes
    (expr_diagnostics, clone_diagnostics, receiver_diagnostics,
    lifetime_analysis) wrap their per-method walks for finer
    granularity; everything else falls back to this pass-level catch.

    The per-pass try/except matches the entry-script safety net: the
    error was already printed at its origin, so we just absorb the
    sentinel and move on.
    """
    # Local import — pass_registry is loaded very early in compiler
    # startup and ces.py is loaded after, so a top-of-file import
    # creates a circular dependency. The import inside the function
    # runs after every module is loaded.
    from compiler.common.ces import RecoverableError

    validate_pipeline(pipeline)
    for p in pipeline:
        if p.gate is not None and not p.gate(ctx):
            continue
        try:
            p.fn(program, ctx)
        except RecoverableError:
            # Error already printed at the origin call site.
            # Continue with the next pass; do not abort the pipeline.
            continue
