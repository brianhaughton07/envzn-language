# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/fallback_census.py — count the emitter's RE-DERIVATION fallbacks.
#
# ROOT MODULE (moved from compiler/cxx_emit/fallback_census.py, Phase 4d.1):
# evir/build_ir/coerce_pass.py needs this counter too (coerce.unstated /
# coerce.unslotted), and evir/ may import root modules but never cxx_emit/ —
# so the counter lives at the root and cxx_emit/fallback_census.py becomes a
# one-line re-export, keeping every existing `from compiler.cxx_emit import
# fallback_census` import working unchanged.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# WHY. The #48 direction is to move decisions upstream: build_ir stamps a fact,
# the emitter reads it. But every one of those moves left a FALLBACK behind — a
# branch that re-derives the same answer when the stamp is absent. A fallback is
# not neutral. It is the thing that makes a missing stamp SILENT: the emitter
# quietly produces a plausible answer and nothing reports that upstream failed.
#
# That is not hypothetical. `CallStmt` carried no owner, so `resolve_params`
# returned None and normalize_shapes skipped every statement-position call for
# YEARS. Nothing noticed, because the emitter's residual adapter re-derived the
# same bridging. It surfaced only when one change moved ONE decision upstream that
# the fallback could not cover — and then it surfaced as a clang error in a
# benchmark, with golden, smokes, negatives and the battery all green.
#
# `_borrow_norm_stat` was the right instinct and shows why measurement alone is
# not enough: it is opt-in, record-only, and its verdict is frozen in a comment
# ("every residual fallback was examined 2026-07-18 — no defect"). True when
# written; unmaintained by construction. A comment cannot notice a count rising.
#
# WHAT THIS IS. A per-site counter with a BASELINE that may only DECREASE — the
# same ratchet shape as the mypy and emitter-purity gates. A fallback firing more
# often means a stamp that used to arrive has stopped arriving, which is exactly
# the CallStmt failure. A site that reaches 0 is a fallback that can be deleted
# and replaced with an assertion, because the IR always stamps it now.
#
# Counting is env-gated (`EV_FALLBACK_CENSUS=1`) so an ordinary build pays
# nothing — the gate script sets it.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os

# site name -> times the emitter had to fill in for a missing upstream stamp.
_COUNTS: dict[str, int] = {}
_ON = bool(os.environ.get("EV_FALLBACK_CENSUS"))
# STRICT: raise instead of re-deriving. Sites listed in EV_FALLBACK_ALLOW are
# known-live and stay silent, so strict mode isolates exactly the sites believed
# dead — the ones whose fallback can be deleted.
_STRICT = bool(os.environ.get("EV_FALLBACK_STRICT"))
_ALLOW = frozenset(f for f in (os.environ.get("EV_FALLBACK_ALLOW") or "").split(",") if f)

if _ON:
    # Reported at process exit rather than from a call site: emission has several
    # entry points (module, kernel-per-class artifact, headers) and the census is
    # only meaningful once ALL of them have run.
    import atexit as _atexit

    _atexit.register(lambda: dump())


class FallbackFired(Exception):
    """A re-derivation fallback fired under STRICT mode.

    Internal only — never reaches a developer. Strict mode is how a site PROVES
    it is dead: run the corpus with EV_FALLBACK_STRICT=1 and any site that never
    raises can have its fallback deleted for an assertion, because the IR always
    stamps it. Ordinary builds keep the fallback, so an unproven edge case
    degrades to correct-but-re-derived rather than a crash in front of a user."""


def note(site: str) -> None:
    """Does:    records one firing of the named re-derivation fallback.
    When:    on the branch that RE-DERIVES, not the one that reads a stamp: the emitter's
             call_args and call_core, and build_ir's coerce_pass and literal_counters.
    Expects: site: the fallback's dotted site name, e.g. `coerce.unstated`.
    Returns: nothing.
    Mutates: _COUNTS[site], incremented by one when EV_FALLBACK_CENSUS is set.
    Fails:   does nothing when neither EV_FALLBACK_CENSUS nor EV_FALLBACK_STRICT is set.
    Errors:  FallbackFired under EV_FALLBACK_STRICT when `site` is not listed in
             EV_FALLBACK_ALLOW; the count is then not taken.

    The number that matters is "how often was the IR silent", so a site that never
    fires is the goal, not a site that fires consistently.

    The emitter is meant to walk nodes and select a C++ template — nothing else.
    Every count here is a DECISION being made in the backend instead of read off
    the IR, and each one is a hidden unknown the LLVM backend would have to
    rediscover independently (and could rediscover differently).
    """
    if _STRICT and site not in _ALLOW:
        raise FallbackFired(
            f"emitter re-derivation fallback fired: {site}. Under "
            f"EV_FALLBACK_STRICT the IR must carry this decision — find why the "
            f"upstream pass did not stamp it."
        )
    if _ON:
        _COUNTS[site] = _COUNTS.get(site, 0) + 1


def note_covered(site: str) -> None:
    """Does:    records that the stamp WAS present at the named site.
    When:    on the branch that reads a stamp: the emitter's call_args, and build_ir's
             coerce_pass and literal_counters.
    Expects: site: the same site name the matching `note` call uses.
    Returns: nothing.
    Mutates: _COUNTS["<site>.covered"], incremented by one when EV_FALLBACK_CENSUS is set.
    Fails:   does nothing when EV_FALLBACK_CENSUS is not set.
    Errors:  never.

    Kept distinct from `note` so a site can report coverage as a ratio — a fallback
    count of 12 means something different at 12 total args than at 12,000.
    """
    if _ON:
        k = f"{site}.covered"
        _COUNTS[k] = _COUNTS.get(k, 0) + 1


def counts() -> dict[str, int]:
    """Does:    reads the census so far.
    When:    tests/no_duplication.py, snapshotting the counts per phase and at the end;
             no caller in the compiler.
    Expects: nothing.
    Returns: a copy of the site -> count table, `<site>.covered` entries included; empty
             when EV_FALLBACK_CENSUS is not set.
    Mutates: nothing; the copy is the caller's to change.
    Fails:   never.
    Errors:  never.
    """
    return dict(_COUNTS)


def dump() -> None:
    """Does:    prints the census to stderr, one `EV_FALLBACK <site> <count>` line per
             site, sorted by site name.
    When:    at process exit, through the atexit hook this module registers when
             EV_FALLBACK_CENSUS is set; run_fallback_census.sh reads the lines.
    Expects: nothing.
    Returns: nothing.
    Mutates: nothing; writes to stderr.
    Fails:   does nothing when EV_FALLBACK_CENSUS is not set.
    Errors:  never.

    The output is stable so the gate can diff it against the baseline.
    """
    if not _ON:
        return
    import sys

    for site in sorted(_COUNTS):
        print(f"EV_FALLBACK {site} {_COUNTS[site]}", file=sys.stderr)
