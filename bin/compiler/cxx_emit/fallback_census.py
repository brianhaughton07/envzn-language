# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/fallback_census.py — re-export shim.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# MOVED to compiler/common/fallback_census.py (Phase 4d.1, 2026-09-09): the counter has
# no cxx_emit dependency, and evir/build_ir/coerce_pass.py needs it too — evir/
# may import root modules but never cxx_emit/, so a coerce_pass import of the
# old location would be a layering violation. This shim keeps every existing
# `from compiler.cxx_emit import fallback_census as _census` /
# `from compiler.cxx_emit.fallback_census import FallbackFired` import working
# unchanged: the re-exported names are the SAME function/class objects as
# compiler.common.fallback_census's, so `_census.note(...)` still mutates the one
# shared `_COUNTS` dict there — not a second, split counter.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common.fallback_census import (  # noqa: F401
    FallbackFired,
    note,
    note_covered,
    counts,
    dump,
)
