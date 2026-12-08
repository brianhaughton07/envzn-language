# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk/worklist.py — step 2: dependency order.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk.worklist
#
# WHY THE LIST IS NOT A FOR-LOOP. References CHAIN. Measured in the tree today:
# `Data.BoolColumn.rebuildSource` borrows from `mda::TextColumn.offsets`, and `mda`
# in turn borrows from `ENVZN` — three modules deep. Walking Data's site first would
# decide it using a fact about mda that has not been established, and a "safe"
# reached that way is a guess wearing a verdict's name.
#
# So sites are ordered by the SCC-CONDENSED CALL GRAPH: every callee's sites are
# walked before its callers'. Recursion is condensed rather than refused — mutual
# recursion is ordinary Envzn, and a group is walked to a fixpoint as a unit.
#
# STABLE WITHIN A RANK. Two sites in one method keep their collection order, so the
# walk's output is reproducible run to run — a census that reorders itself cannot be
# diffed, and this one is meant to be watched across phases.
# ─────────────────────────────────────────────────────────────────────────────
"""Order the suspicious list so a reference is walked after what it depends on."""

from __future__ import annotations


def _method_rank(graph) -> dict:
    """Does:    ranks each method by its position in the call graph's SCC postorder, callees first.
    When:    order_sites, before it sorts the suspicious list.
    Expects: graph: a CallGraph with `postorder()` (groups of MethodIds), or None.
    Returns: `{(owner_name, member_name): rank}`, a member with no name keyed as "INIT"; the
             lowest rank wins when two methods share a key. Empty when graph is None.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from graph.postorder propagates.

    KEYED BY NAME, NOT `MethodId`, and the imprecision is deliberate. A `RefSite`
    records where it was written — a class and a member name — which cannot
    distinguish overloads. That is fine HERE: this decides visit ORDER, not identity,
    and two overloads sharing a rank costs nothing. Step 3 roots through full
    `MethodId`s, where the distinction does matter and is available.
    """
    rank: dict = {}
    for i, group in enumerate(graph.postorder() if graph is not None else ()):
        for mid in group:
            key = (
                getattr(getattr(mid, "owner", None), "name", None),
                getattr(mid, "name", None) or "INIT",
            )
            rank.setdefault(key, i)
    return rank


def order_sites(sites, graph=None) -> tuple:
    """Does:    puts the suspicious list in dependency order: every callee's sites before its
             callers'.
    When:    refwalk.walk, step 2, on the sites collect_sites returned; also the worklist tests.
    Expects: sites: the RefSites to order. graph: the CallGraph, or None for no ordering.
    Returns: the sites as a tuple, sorted by their method's rank, collection order kept within a
             rank. With no graph every site ranks the same, so the input order comes back.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from graph.postorder propagates.

    A site whose method the graph does not know — a field declaration, or a member
    with no body — sorts LAST. It has no callees to wait for, and putting it after
    the ranked work keeps it from displacing anything that does.
    """
    rank = _method_rank(graph)
    last = len(rank) + 1

    def key(item):
        """Does:    builds the sort key for one numbered site: its method's rank, then its position.
        When:    order_sites, as the `key` of its sort.
        Expects: item: an `(index, RefSite)` pair from enumerate.
        Returns: `(rank, index)`; the rank is `last` for a method the graph does not know.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        idx, s = item
        return (rank.get((s.owner, s.member or "INIT"), last), idx)

    return tuple(s for _k, s in sorted(enumerate(sites), key=key))
