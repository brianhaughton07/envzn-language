# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/lowering_env.py — the read-only context the emitter threads into type
# lowering. STEP 49a: landed. A trivial frozen view over EvIR.types. INERT until
# the IrEmitter uses it. Design: evir-step2-design/DESIGN.md §6.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Today `LoweringEnv` (bin/compiler/emit/type_lowering.py) is built inside the
# Emitter from program scans + the analyzer side-tables. In the IR design it
# becomes a trivial VIEW over the EvIR: every field it needs is already on
# `EvIR.types` (TypeUniverse) or `EvIR.facts`. It carries no derived state — that
# is the point (the emitter stops re-deriving).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass

from compiler.evir.module import EvIR
from compiler.common.type_universe import TypeUniverse


@dataclass(frozen=True)
class LoweringEnv:
    """A thin, frozen view the emitter passes to `type_lowering`. Construction is
    just `LoweringEnv(evir.types)` — no scans, no closures rebuilt."""

    types: TypeUniverse

    @classmethod
    def of(cls, evir: EvIR) -> "LoweringEnv":
        return cls(types=evir.types)
