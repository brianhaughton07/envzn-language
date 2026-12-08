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
#   The analyzer decides a literal's type; `build_ir` transports that decision.
#   A literal the analyzer never saw — a node synthesized after
#   analysis, or one under a node the analyzer did not recurse into — has no
#   entry in `expr_types`, so the lowerer falls back to
#   `compiler.common.literal_types.default_type`. That fallback is COUNTED here, never
#   taken silently: a hole is "nobody decided", not "the ladder's turn", the
#   same distinction `AnalysisFacts` draws between None (not computed) and ()
#   (computed and empty).
#
#   Same shape as `sidecar_index.COUNTERS`: a module-level dict, one per
#   process (each module build is its own `evc` process); only tests call
#   `reset_counters`. The ratchet is on `fallbacks`; `stamped` is the denominator, so a
#   census can say "312 of 2,830" rather than "312".
#
#   The counters ALSO feed `compiler.common.fallback_census`,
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
    """Does:    sets every literal counter (`stamped`, `fallbacks`, `authored`) back to zero.
    When:    tests, before a compile whose counts they read (test_literal_stamp_once.py); no
             caller in the compiler, so the counters run on across every module one process
             builds.
    Expects: nothing.
    Returns: nothing.
    Mutates: COUNTERS, every entry set to 0. The fallback census is not reset.
    Fails:   never.
    Errors:  never.
    """
    for key in COUNTERS:
        COUNTERS[key] = 0


def count_stamped() -> None:
    """Does:    counts one literal whose type the analyzer stamped and build_ir transported.
    When:    the lowerer's _literal_type, on the branch that reads the analyzer's stamp.
    Expects: nothing.
    Returns: nothing.
    Mutates: COUNTERS["stamped"], incremented by one; the census site `literal.covered`, through
             fallback_census.note_covered.
    Fails:   never.
    Errors:  never.
    """
    COUNTERS["stamped"] += 1
    fallback_census.note_covered("literal")


def count_authored() -> None:
    """Does:    counts one literal node build_ir wrote for itself, typed by its author: not the
             analyzer's to stamp, and not a hole.
    When:    the lowerer's _literal_type, for a node marked `authored_after_typing`.
    Expects: nothing.
    Returns: nothing.
    Mutates: COUNTERS["authored"], incremented by one; the census site
             `literal.authored.covered`, through fallback_census.note_covered.
    Fails:   never.
    Errors:  never.
    """
    COUNTERS["authored"] += 1
    fallback_census.note_covered("literal.authored")


def count_fallback(node=None) -> None:
    """Does:    counts one literal the analyzer never typed, so `literal_types.default_type` chose
             its type.
    When:    the lowerer's _literal_type, on the branch where no stamp, slot or author decided.
    Expects: node: the literal AST node, or None. It is read only for the EV_LITERAL_DEBUG
             report.
    Returns: nothing.
    Mutates: COUNTERS["fallbacks"], incremented by one; the census site `literal.default_type`,
             through fallback_census.note. Under EV_LITERAL_DEBUG it prints the node's kind,
             value and span to stderr, and with EV_LITERAL_TRACE also a short stack for a node
             with no line.
    Fails:   never.
    Errors:  none of its own; FallbackFired from fallback_census.note propagates under
             EV_FALLBACK_STRICT when the site is not allowed.
    """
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
