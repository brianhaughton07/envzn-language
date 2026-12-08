# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk/disposition.py — step 4: the verdict on one reference.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk.disposition
#
# FIVE VERDICTS, NEVER A BOOLEAN:
#
#   SAFE         the owner outlives every use — drains off the suspicious list
#   UNSAFE       the owner dies first — a refusal, E3040's family
#   CANNOT_DECIDE the walk could not establish it — ALSO a refusal (THE RULING)
#   BY_DESIGN    undecidable before monomorphization — proceeds, counted
#   CONDITIONAL  decidable only in the caller — proceeds WITH an obligation
#
# WHY `CANNOT_DECIDE` IS NOT MERGED INTO `SAFE`. That merge is the single failure this
# workstream has repeated four times — `None` vs `False`, "lookup missed" vs "answer
# is no", "not computed" vs "computed and empty", and a bad grep read as success.
# Every one produced a clean bill of health from a dead lookup.
#
# WHY `CONDITIONAL` EXISTS, with numbers. 246 of 654 sites (37%) are PARAM, and ALL
# of them sit in `shared_library` modules — ENVZN 175, Networking 50, Data 20, Json 1.
# A library has no in-tree call sites for its public surface, so those references can
# never reach SAFE locally, and a drain-or-fail rule would make the kernel fail its own
# compile. The obligation ships in the `.evir`; the consumer discharges it. A library
# holding unmet obligations is correct. A CONSUMER that cannot discharge one is the
# failure, and that is where the refusal belongs.
#
# WHY `BY_DESIGN` IS NOT A REFUSAL. P0.8 measured 188 sites unresolvable before
# monomorphization — a type-param receiver has nothing to follow YET, which is not the
# same as failing to follow. Refusing them rejects every generic program.
# ─────────────────────────────────────────────────────────────────────────────
"""Decide one suspicious reference: safe, unsafe, undecided, by-design, conditional."""

from __future__ import annotations

from dataclasses import dataclass

from ..lifetime import outlives

SAFE = "SAFE"
UNSAFE = "UNSAFE"
CANNOT_DECIDE = "CANNOT_DECIDE"
BY_DESIGN = "BY_DESIGN"
CONDITIONAL = "CONDITIONAL"

#: The two that stop a build. Kept as a set rather than spelled at each call site so
#: adding a verdict forces a decision about which side it lands on.
REFUSING = frozenset({UNSAFE, CANNOT_DECIDE})


@dataclass(frozen=True)
class Disposition:
    """A verdict, the site it applies to, and WHY — the reason is not decoration.

    A refusal a developer cannot act on is a worse outcome than the dangle it
    prevents, so every verdict carries the sentence a diagnostic would print.
    """

    site: object
    verdict: str
    reason: str
    obligation: "str | None" = None
    # THE DIAGNOSTIC CODE A REFUSAL FIRES AS (gh #445), decided HERE, where the
    # verdict's cause is in hand, and never re-derived downstream from `reason`'s
    # wording. §10's mapping: PROVEN UNSAFE -> 3040; CANNOT_DECIDE -> 3045 when the
    # verdict rests on a callee that could not be read, 3046 when the walk could not
    # name the owner or follow the reference in this frame. `None` on every verdict
    # that does not refuse — a code on a SAFE site would be a diagnostic waiting for
    # a bug to fire it.
    code: "int | None" = None


def decide(site, origin, cfg=None, by_design: bool = False) -> Disposition:
    """Does:    gives one suspicious site its verdict, from where its reference was rooted to.
    When:    refwalk._decide_one, step 4, once per site after rooting; also the disposition tests.
    Expects: site: the RefSite. origin: its Origin (kind SELF, PARAM, LOCAL, NONE, DANGLING,
             TYPE_PARAM, or UNKNOWN, whose `cause` may say "callee"). cfg: the enclosing
             method's IrCfg, or None. by_design: True to mark an N1 type-parameter shape.
    Returns: a Disposition. BY_DESIGN for a TYPE_PARAM origin or `by_design`; SAFE for SELF,
             NONE, and a LOCAL owner `lifetime.outlives` clears; CONDITIONAL, with its
             obligation, for PARAM; UNSAFE, code 3040, for DANGLING, a temporary, a RETURN
             site rooted to a local, or a local freed while still reachable.
    Mutates: nothing.
    Fails:   answers CANNOT_DECIDE rather than SAFE when an input is missing: code 3046 for a
             LOCAL with no CFG, a LOCAL with no drop, or an unreadable origin; code 3045 when
             the origin is UNKNOWN because a callee could not be read.
    Errors:  never. The verdict carries the code; refwalk_shadow fires it.

    `by_design` marks an N1 shape — a type-param receiver awaiting monomorphization.
    It is passed in rather than inferred here because the caller knows the call
    context; inferring it from an UNKNOWN origin would turn every unreadable shape
    into a pass, which is exactly backwards.
    """
    kind = getattr(origin, "kind", None)

    # N1 — either the caller knew the shape, or the resolver reported it by rooting
    # to TYPE_PARAM. The second path exists so the fact travels with the origin
    # instead of every call site having to re-derive it.
    if by_design or kind == "TYPE_PARAM":
        return Disposition(
            site,
            BY_DESIGN,
            "undecidable before monomorphization — nothing to follow "
            "yet, which is not the same as failing to follow",
        )

    if kind == "SELF":
        return Disposition(site, SAFE, "rooted in the receiver, which outlives the call")

    if kind == "PARAM":
        idx = getattr(origin, "index", None)
        nm = getattr(origin, "name", None) or "?"
        return Disposition(
            site,
            CONDITIONAL,
            f"rooted in parameter {idx} (`{nm}`) — the owner is in the caller's frame",
            obligation=f"argument {idx} must outlive the result",
        )

    if kind == "DANGLING":
        nm = getattr(origin, "name", None) or "a local"
        return Disposition(
            site,
            UNSAFE,
            f"the callee returns a borrow of its own `{nm}`, which is "
            f"freed before this frame can use it",
            code=3040,
        )

    if kind == "NONE":
        return Disposition(site, SAFE, "an owned value — it borrows nothing")

    if kind == "LOCAL":
        owner = getattr(origin, "name", None)
        if owner is None:
            return Disposition(
                site,
                UNSAFE,
                "rooted in a temporary — no name, no scope, freed at the end of the statement",
                code=3040,
            )
        # A RETURNED BORROW OF THIS FRAME'S OWN LOCAL IS ALWAYS A DANGLE (gh #445).
        # The lifetime comparison below asks whether a USE of the reference is
        # reachable from the owner's drop — inside this body. A RETURN site's uses
        # are not inside this body: they are in the CALLER, after the frame and every
        # local in it is gone. So the comparison has nothing to find (a `<ret>` site
        # has no name to read at all, and a named return's only read is the RETURN
        # itself), and it answered SAFE for exactly the shape `leak()` names.
        #
        # `LOCAL` here is already the END of the alias chain — `return_borrow` roots
        # through REFERENCE locals (an alias's drop frees nothing) — so the name is an
        # OWNING local, and no ordering inside the body can save it. This is the
        # callee-side half of DANGLING: `resolve_call` turns this same summary into
        # DANGLING at every call site; the return site is where the defect is
        # committed and where it is reported.
        if getattr(site, "kind", None) == "RETURN":
            return Disposition(
                site,
                UNSAFE,
                f"returns a borrow of local `{owner}`, which is freed "
                f"when the method returns — the caller would hold it "
                f"after the frame is gone",
                code=3040,
            )
        if cfg is None:
            return Disposition(
                site,
                CANNOT_DECIDE,
                f"rooted in local `{owner}` but no control flow was available to compare lifetimes",
                code=3046,
            )
        verdict = outlives(cfg, owner, getattr(site, "name", ""))
        if verdict == "SAFE":
            return Disposition(site, SAFE, f"local `{owner}` outlives every use")
        if verdict == "UNSAFE":
            return Disposition(
                site,
                UNSAFE,
                f"local `{owner}` is freed while the reference is still reachable",
                code=3040,
            )
        return Disposition(
            site,
            CANNOT_DECIDE,
            f"local `{owner}` has no drop in this body — a missing input, not evidence of safety",
            code=3046,
        )

    # UNREADABLE. Which refusal it is depends on WHERE the walk lost the thread —
    # see `Origin.cause` — not on anything this function would have to guess.
    if getattr(origin, "cause", None) == "callee":
        return Disposition(
            site,
            CANNOT_DECIDE,
            "the reference is the result of a call whose callee could "
            "not be read — its body or summary is unavailable, so what "
            "it borrows is unknown",
            code=3045,
        )
    return Disposition(
        site, CANNOT_DECIDE, "the reference could not be rooted to any storage", code=3046
    )
