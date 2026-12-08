# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/native_gate.py — the native-array switch gate (temporary).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.native_gate
# ─────────────────────────────────────────────────────────────────────────────
"""The native-array switch gate — TEMPORARY (Brian, 2026-11-03; remove at the switch).

native-array-primitive-design §19: the lowerings that put `T[]`, `T[,]` and the
CONSTANT tables onto the C floor are proven by unit tests BEFORE any of them is
routed, so the switch is a flip, not a build. Until then each new lowering sits
behind `EV_NATIVE_ARRAYS=1`; with the variable unset the emitter writes exactly
what it wrote before. The switch deletes this module and every `native_arrays_on()`
test with it, keeping the gated arm.
"""

from __future__ import annotations

# import os


# DEAD-CANDIDATE 2026-11-04 — the native-array switch (Brian, 2026-11-04): native
# arrays are the only arrays, every `native_arrays_on()` test is gone (its gate-off
# arms are commented out where they stood) and nothing imports this module. Remove
# the file after a clean full run:
# def native_arrays_on() -> bool:
#     return os.environ.get("EV_NATIVE_ARRAYS") == "1"
