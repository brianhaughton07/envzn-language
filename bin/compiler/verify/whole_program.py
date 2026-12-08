# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/whole_program.py — assemble the whole-program view ONCE.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.whole_program
#
# WHY IT IS ITS OWN FILE. `CallGraph`, `DepCfgs` and `compute_summaries` were each
# built, measured against the real kernel, committed — and called by NOTHING outside
# their own tests. A grep is what found that, not a failing test, because every piece
# worked perfectly in isolation. One named assembly point makes "is the whole-program
# walk live?" a question with a greppable answer instead of an assumption.
#
# LAZY THROUGHOUT. `DepCfgs` builds a dependency CFG only when an edge reaches it, so
# assembling costs the root module's graph plus whatever the walk actually follows —
# not the 1,053 dep bodies the kernel offers.
# ─────────────────────────────────────────────────────────────────────────────
"""The root + dependency call graph and its escape summaries, assembled once."""

from __future__ import annotations

from .callgraph import CallGraph
from .escape_summary import compute_summaries
from .ir_cfg import DepCfgs


def build(evir, cfgs: dict):
    """Does:    assembles the whole-program call graph and its escape summaries, once.
    When:    verify/driver.py run_verify, right after the root CFG cache is built; tests
             (test_whole_program_wiring, test_verify_instruments, test_residence_kernel).
    Expects: evir: the EvIR. cfgs: the root module's `{MethodId: IrCfg}` map, which
             `run_verify` already built; dependency bodies arrive through `DepCfgs`, which
             reads them from the `.evir` overlay.
    Returns: `(CallGraph, {MethodId: MethodContract})` over root + reachable dep bodies.
    Mutates: nothing here; DepCfgs builds a dependency CFG lazily when an edge reaches it.
    Fails:   never.
    Errors:  none of its own; an error building the graph or a summary propagates.
    """
    graph = CallGraph(cfgs, dep_cfgs=DepCfgs(evir))
    return graph, compute_summaries(graph)
