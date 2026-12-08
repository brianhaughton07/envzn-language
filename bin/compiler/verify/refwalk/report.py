# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk/report.py — step 5: the remainder.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk.report
#
# WHY ACCOUNTING IS A STEP AND NOT A PRINTOUT. The suspicious list is DEFAULT-DENY:
# every reference is guilty until ruled safe. Under that rule a site which quietly
# disappears from the list is indistinguishable from one that was ruled safe — and
# the disappearing kind is the dangerous kind, because nobody looks for it.
#
# So the population is CONSERVED and checked: `total` in, every site out with a
# verdict, `unaccounted` naming any that did not make it. A non-empty `unaccounted`
# is a defect in the WALK, not in the program, and must say so — telling a developer
# their code is unsafe when the analyzer simply lost track of it is the same lie as
# telling them it is safe.
#
# `clean` REQUIRES BOTH: no refusals AND no remainder. Either alone is a partial
# answer wearing a complete one's name.
# ─────────────────────────────────────────────────────────────────────────────
"""Account for every suspicious reference: counts, refusals, and the remainder."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .disposition import REFUSING


def _key(site):
    """Does:    builds a site's value identity: everything that locates it in the source.
    When:    account, counting the sites wanted and the sites that received a verdict.
    Expects: site: a RefSite, or any object; a missing attribute reads as None.
    Returns: the tuple `(module, owner, member, kind, name)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        getattr(site, "module", None),
        getattr(site, "owner", None),
        getattr(site, "member", None),
        getattr(site, "kind", None),
        getattr(site, "name", None),
    )


@dataclass(frozen=True)
class Report:
    """What the walk concluded, and what it failed to conclude."""

    total: int
    counts: Counter
    dispositions: tuple
    refusals: tuple
    unaccounted: tuple = field(default_factory=tuple)

    @property
    def clean(self) -> bool:
        """Does:    tells whether the walk concluded everything: no refusal and nothing left over.
        When:    the refwalk tests; no caller in the compiler reads it today.
        Expects: nothing.
        Returns: True only when both `refusals` and `unaccounted` are empty.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return not self.refusals and not self.unaccounted

    def summary(self) -> str:
        """Does:    formats the report as one line: the total, each verdict's count, the remainder.
        When:    no caller in the compiler or its tests; refwalk_shadow.run_walk prints its own
                 line.
        Expects: nothing.
        Returns: `refwalk: N site(s) K=V ...`, with ` UNACCOUNTED=n` appended when sites are
                 missing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        parts = " ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        tail = f" UNACCOUNTED={len(self.unaccounted)}" if self.unaccounted else ""
        return f"refwalk: {self.total} site(s) {parts}{tail}"


def account(sites, dispositions) -> Report:
    """Does:    reconciles the suspicious list against the verdicts reached, so a site that got no
             verdict is named rather than lost.
    When:    refwalk.walk, step 5, after every site is decided; also the refwalk tests.
    Expects: sites: the RefSites the walk set out to decide. dispositions: the Dispositions it
             produced.
    Returns: a Report: the site total, a count per verdict, every disposition, the refusals
             (UNSAFE and CANNOT_DECIDE), and in `unaccounted` each site, in list order, that
             no disposition covers.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    MULTISET, not identity. Two sites can compare equal — same module, class, member,
    kind and name — while being different occurrences, so a plain set would let one
    verdict discharge both. A Counter keeps the multiplicity, which is the property
    that matters: N occurrences need N verdicts.

    `id()` would also work and was tried; `test_nid_grep_zero` bans it, and the ban is
    right — `ast_nodes.py` records that the emit-time rewrite sites produce copies, and
    a copy has a new `id()`, so the table would miss silently on the path hardest to
    notice.
    """
    ds = tuple(dispositions)
    want = Counter(_key(s) for s in sites)
    have = Counter(_key(d.site) for d in ds)
    short = want - have
    found: list = []
    for s in sites:
        k = _key(s)
        if short.get(k, 0) > 0:
            found.append(s)
            short[k] -= 1
    missing = tuple(found)
    return Report(
        total=len(tuple(sites)),
        counts=Counter(d.verdict for d in ds),
        dispositions=ds,
        refusals=tuple(d for d in ds if d.verdict in REFUSING),
        unaccounted=missing,
    )
