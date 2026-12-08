# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/ — the whole-program memory-safety walk (the OFA).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The FOURTH compiler phase: a post-build_ir, pre-emit verification layer that
# walks the typed, validated EvIR to prove the memory-safety floor (no leaks, no
# dangling) over the escape-site residue the analyzer's structural fast-path
# cannot decide. It LAYERS on the structural passes (which stay in analyze/,
# pre-build_ir, and guard build_ir's precondition) — it does not replace them.
#
# Design: docs/specifications-drafted/whole-program-memory-safety-design.md
# (AMENDMENT 2026-07-07); companion substrate:
# docs/c-backend-sketch/EVIR_SIDECAR_DESIGN.md (Part C).
#
# Import direction: verify -> evir, one-way (reads Ir* nodes), the same shape
# cxx_emit already uses. evir imports nothing back; there is no cycle.
#
# Layers:
#   ir_cfg         — Layer 1: the IR-keyed control-flow graph (walk substrate).
#   ownership_flow — Layer 2: the move/consume lattice + (later) loans/escape.
#   strong_dag     — Layer 3: the leak proof (later; Step 2+).
# ─────────────────────────────────────────────────────────────────────────────
