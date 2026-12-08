# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/literal_counters.py — how many literals `build_ir`
# had to type BY ITSELF.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.build_ir.literal_counters
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The analyzer decides a literal's type; `build_ir` transports that decision
#   (Phase 4 of docs/specifications-drafted/literal-typing-authority-design.md,
#   2026-09-08). A literal the analyzer never saw — a node synthesized after
#   analysis, or one under a node the analyzer did not recurse into — has no
#   entry in `expr_types`, so the lowerer falls back to
#   `compiler.common.literal_types.default_type`. That fallback is COUNTED here, never
#   taken silently: a hole is "nobody decided", not "the ladder's turn", the
#   same distinction `AnalysisFacts` draws between None (not computed) and ()
#   (computed and empty).
#
#   Same shape as `sidecar_index.COUNTERS`: a module-level dict, reset per
#   build. The ratchet is on `fallbacks`; `stamped` is the denominator, so a
#   census can say "312 of 2,830" rather than "312".
#
#   Phase 5 (2026-09-10): the counters ALSO feed `compiler.common.fallback_census`,
#   as `literal.default_type` (ratcheted — `#` in the census output, ideally
#   zero) and `literal.stamped.covered` (the denominator, INFO). So there is
#   ONE census and one baseline (`golden/fallback_census.baseline`), and
#   `run_fallback_census.sh` — the enforced promote gate — is what holds the
#   line, rather than a second script modelled on it. A literal the analyzer
#   never typed is exactly "a decision build_ir re-derived", which is the
#   census's one question; giving it its own instrument would have meant two
#   baselines that answer the same question and drift apart.
#   `EV_LITERAL_DEBUG=1` prints each fallback's node and span to stderr so a
#   rise can be located, the way `EV_COERCE_DEBUG` does for `coerce.unstated`.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
import sys

from compiler.common import fallback_census

COUNTERS: dict[str, int] = {"stamped": 0, "fallbacks": 0, "authored": 0}

_DEBUG = bool(os.environ.get("EV_LITERAL_DEBUG"))


def reset_counters() -> None:
    for key in COUNTERS:
        COUNTERS[key] = 0


def count_stamped() -> None:
    """The analyzer's answer was present and transported."""
    COUNTERS["stamped"] += 1
    fallback_census.note_covered("literal")


def count_authored() -> None:
    """A literal node build_ir wrote for itself, typed by its author — not the
    analyzer's to stamp and not a hole. Reported as `literal.authored.covered`."""
    COUNTERS["authored"] += 1
    fallback_census.note_covered("literal.authored")


def count_fallback(node=None) -> None:
    """No analyzer answer; `literal_types.default_type` was used."""
    COUNTERS["fallbacks"] += 1
    fallback_census.note("literal.default_type")
    if (
        _DEBUG
        and node is not None
        and not (getattr(node, "line", 0) or 0)
        and os.environ.get("EV_LITERAL_TRACE")
    ):
        import traceback

        traceback.print_stack(limit=6, file=sys.stderr)
    if _DEBUG and node is not None:
        print(
            f"EV_LITERAL_FALLBACK {type(node).__name__} "
            f"value={getattr(node, 'value', None)!r} "
            f"at {getattr(node, 'source_file', '') or '?'}:"
            f"{getattr(node, 'line', None)}:{getattr(node, 'col', None)}",
            file=sys.stderr,
        )
