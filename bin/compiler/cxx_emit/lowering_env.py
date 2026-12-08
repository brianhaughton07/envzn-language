# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/lowering_env.py — the read-only context the emitter threads into type
# lowering. A trivial frozen view over EvIR.types; the IrEmitter builds one
# (emitter/shell.py).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The first-gen emitter built its `LoweringEnv` from program scans + the analyzer
# side-tables. Here it is a trivial VIEW over the EvIR: every field it needs is
# already on `EvIR.types` (TypeUniverse) or `EvIR.facts`. It carries no derived
# state — that is the point (the emitter does not re-derive).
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
        """Does:    builds the view over one EvIR: its TypeUniverse and nothing else.
        When:    the IrEmitter's constructor (cxx_emit/emitter/shell.py), once per emitter.
        Expects: evir: the EvIR being emitted; its `types` is already built.
        Returns: a new LoweringEnv holding `evir.types`; no scan, nothing derived.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return cls(types=evir.types)
