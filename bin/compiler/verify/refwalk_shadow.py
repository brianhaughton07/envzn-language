# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk_shadow.py — the reference walk's in-compiler hook.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk_shadow
#
# IT FIRES (gh #445, 2026-10-24). Brian's ruling: "turn on the reference walk — if
# it cannot be proven to be safe, reject and fail the build." So the walk runs on
# EVERY build (no env gate), and `fire_refusals` turns each refusal into a located
# diagnostic with §10's codes:
#
#     PROVEN UNSAFE                     -> E3040
#     CANNOT_DECIDE, rests on a callee  -> E3045
#     CANNOT_DECIDE, owner not named    -> E3046
#     lost mid-walk (an exception)      -> E3046, the detail naming the failure
#     a site left with no verdict       -> E3046, same reason
#     BY_DESIGN (N1) / CONDITIONAL      -> nothing: N1 is not a refusal, and a PARAM
#                                          obligation ships for the consumer
#
# The code is chosen where the verdict is reached (`Disposition.code`), never
# re-read from the reason's wording.
#
# THE HISTORY THIS REVERSES. Until gh #445 this file was MEASURE-ONLY and env-gated,
# and it NEVER raised: a defect in a walk with no verdict to fire must not fail a
# build by crashing. That rule was right for an instrument and is wrong for a gate —
# under THE RULING a walk that falls over has not proven anything safe, so the crash
# BECOMES the refusal (located, with the defect named) instead of being swallowed.
# `EV_REFWALK_DEBUG` still re-raises the raw exception for whoever is debugging it.
#
# THE INSTRUMENTS STAY. `EV_REFWALK` still prints the per-module verdict split (the
# census tooling reads it), and still runs the three Phase-5 cross-module checks,
# which remain measure-only and never raise. `EV_REFWALK_REPORT_ONLY=1` is the
# census's escape hatch, and the census's ONLY: it prints each would-be diagnostic as
# one `REFWALK_WOULD_FIRE` line on stderr instead of stopping the build, so a whole
# corpus can be measured in one pass rather than one refusal at a time. A build with
# it set has proven nothing — it must never be the setting a gate runs under.
#
# Cost: dependency summaries are built from the dep modules the overlay has ALREADY
# made visible — no materialization is forced (3B keeps dep bodies lazy; eager decode
# of all 13 staged sidecars is 4.6 s).
# ─────────────────────────────────────────────────────────────────────────────
"""Run the reference walk over a built EvIR and turn its refusals into diagnostics."""

from __future__ import annotations

import os


def run_walk(evir, cfgs, graph):
    """Does:    walks the live program's references — ALWAYS, on every build — over the root
             module, with dependency summaries from whatever the overlay already made
             visible.
    When:    verify/driver.py run_verify, before the holder walk; tests
             (test_refwalk_shadow, test_verify_instruments, test_residence_kernel).
    Expects: evir: the EvIR, with `root` and `deps`. cfgs: `{MethodId: IrCfg}` for the
             root. graph: the whole-program call graph, or None.
    Returns: the walk's `Report`, or None when the EvIR has no root module (nothing to
             walk, which is not "nothing found").
    Mutates: stdout, only under `EV_REFWALK`: the per-module verdict split (not when it is
             `quiet`) and the Phase-5 instruments' lines.
    Fails:   a Phase-5 instrument that raises is printed as `phase-5 checks SKIPPED` and
             swallowed (instruments never stop a build).
    Errors:  WalkLost when the walk itself fails, before or at a site; run_verify turns
             that into E3046 through fire_refusals. Under `EV_REFWALK_DEBUG` the ORIGINAL
             exception is re-raised instead, traceback intact.
    """
    from .refwalk import WalkLost, cached_method_summaries, walk

    root = getattr(evir, "root", None)
    if root is None:
        return None
    name = getattr(root, "name", None) or "?"
    try:
        # Dependency tiers, from whatever the overlay has ALREADY made visible. No
        # materialization is forced here: a dep the build never touched stays
        # undecoded, and its sites simply are not in this module's population.
        deps = {
            getattr(d, "name", f"dep{i}"): d for i, d in enumerate(getattr(evir, "deps", ()) or ())
        }
        rep = walk(
            root,
            name,
            cfgs,
            graph,
            dep_summaries={n: cached_method_summaries(m) for n, m in deps.items()},
            dep_modules=deps,
        )
    except WalkLost as lost:
        if os.environ.get("EV_REFWALK_DEBUG"):
            raise lost.cause from None
        raise
    except Exception as exc:
        # Lost BEFORE any site — building the summaries or the body map. Still R2,
        # still a refusal; there is just no site to locate it at.
        if os.environ.get("EV_REFWALK_DEBUG"):
            raise
        raise WalkLost(None, exc) from exc

    if os.environ.get("EV_REFWALK"):
        # PHASE 5's two cross-module checks plus the closed-world certificate —
        # measure-only, so they keep the old never-raise rule: they are instruments,
        # not the verdict.
        try:
            _cross_module_retention(root, evir)
            _contract_cache(root, evir, graph)
            _certify_closed_world(root, evir)
        except Exception as exc:  # instruments never stop a build
            if os.environ.get("EV_REFWALK_DEBUG"):
                raise
            print(f"refwalk: phase-5 checks SKIPPED ({type(exc).__name__}: {exc})", flush=True)
        if os.environ.get("EV_REFWALK") != "quiet":
            parts = " ".join(f"{k}={v}" for k, v in sorted(rep.counts.items()))
            print(f"refwalk: {name} {rep.total} site(s) {parts}", flush=True)
    return rep


def _method_span(root, site):
    """Does:    finds the span of the declaration `site` lives in.
    When:    _locate, when the site carries no usable span of its own.
    Expects: root: the root IrModule. site: a RefSite with `owner` and `ordinal`.
    Returns: the span of member number `site.ordinal` of the class named `site.owner`,
             counting the INIT, then extra INITs, then methods — exactly as
             `collect_sites` numbers them, so the ordinal picks the right overload.
    Mutates: nothing.
    Fails:   None when no class matches, the ordinal is out of range, or the member is
             None.
    Errors:  never.
    """
    for cl in getattr(root, "classes", ()) or ():
        if getattr(getattr(cl, "id", None), "name", None) != getattr(site, "owner", None):
            continue
        members = (
            [getattr(cl, "init", None)]
            + list(getattr(cl, "extra_inits", ()) or [])
            + list(getattr(cl, "methods", ()) or [])
        )
        ordinal = getattr(site, "ordinal", 0) or 0
        if 0 <= ordinal < len(members) and members[ordinal] is not None:
            return getattr(members[ordinal], "span", None)
    return None


def _first_span(root):
    """Does:    finds any declaration span in the module, the location of last resort.
    When:    _locate, for a walk that failed before it reached a site or a site whose
             method span is unusable.
    Expects: root: the root IrModule.
    Returns: the first INIT or method span, class by class, that has a nonzero line.
    Mutates: nothing.
    Fails:   None when no declaration has one.
    Errors:  never.
    """
    for cl in getattr(root, "classes", ()) or ():
        for d in [getattr(cl, "init", None)] + list(getattr(cl, "methods", ()) or []):
            sp = getattr(d, "span", None)
            if sp is not None and getattr(sp, "line", 0):
                return sp
    return None


def _usable(sp) -> bool:
    """Does:    tests whether a span can locate a diagnostic.
    When:    _locate, before accepting a site's or a method's span.
    Expects: sp: a Span, or None.
    Returns: True when `sp` is present with a nonzero line.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return sp is not None and bool(getattr(sp, "line", 0))


def _locate(root, site):
    """Does:    picks where to report `site`: its own span, else its method's, else the
             module's.
    When:    refusals_to_fire, for every refusal it builds.
    Expects: root: the root IrModule. site: a RefSite, or None for a walk lost before any
             site.
    Returns: a Span; as a last resort a bare `Span(file=<module name>)`, never None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    sp = getattr(site, "span", None) if site is not None else None
    if not _usable(sp) and site is not None:
        sp = _method_span(root, site)
    if not _usable(sp):
        sp = _first_span(root)
    if sp is None:
        from ..evir.nodes import Span

        sp = Span(file=str(getattr(root, "name", "?")))
    return sp


def _where(site) -> str:
    """Does:    names the member a site is in, as `Owner.member`.
    When:    refusals_to_fire, in each detail; fire_refusals, in a REFWALK_WOULD_FIRE line.
    Expects: site: a RefSite, or None.
    Returns: `owner.member`, with `<field>` for a site with no member and `?` for a missing
             owner; `?` for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if site is None:
        return "?"
    member = getattr(site, "member", "") or "<field>"
    return f"{getattr(site, 'owner', '?')}.{member}"


def _describe(site) -> str:
    """Does:    describes a site in words by its kind (RETURN, PARAM, FIELD, a rebind, LOCAL).
    When:    refusals_to_fire, building each detail.
    Expects: site: a RefSite with `kind` and `name`.
    Returns: a phrase such as "the reference parameter `p`"; an unknown kind is just the
             name in backticks.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    kind = getattr(site, "kind", "?")
    nm = getattr(site, "name", "?")
    return {
        "RETURN": f"the returned reference `{nm}`",
        "PARAM": f"the reference parameter `{nm}`",
        "FIELD": f"the reference field `{nm}`",
        "FIELD-REBIND": f"the field rebind `.{nm} =@`",
        "LOCAL": f"the reference `{nm}`",
        "LOCAL-REBIND": f"the rebind `{nm} =@`",
    }.get(kind, f"`{nm}`")


def refusals_to_fire(root, rep, lost=None) -> list:
    """Does:    lists every diagnostic this walk owes, in walk order.
    When:    fire_refusals; tests/test_refwalk_shadow.py.
    Expects: root: the root IrModule. rep: the walk's Report, or None. lost: a `WalkLost`
             the walk raised instead of returning `rep`, or None.
    Returns: `[(code, span, site, detail)]`: one 3046 when `lost` is set (and nothing
             else); otherwise each refusal with its own code (3046 when it has none: a
             walk defect, never guessed from the verdict), then a 3046 for each site left
             with no verdict. Empty when `rep` is None and nothing was lost.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Pure: no reporter, no printing — so a test can read exactly what would fire.
    """
    out: list = []
    if lost is not None:
        site = getattr(lost, "site", None)
        out.append(
            (
                3046,
                _locate(root, site),
                site,
                f"the reference walk failed while deciding "
                f"{_describe(site) if site is not None else 'this module'} "
                f"({lost}) — a compiler defect, not a proof that the program "
                f"dangles; the walk refuses rather than pass what it could not "
                f"check",
            )
        )
        return out
    if rep is None:
        return out
    for d in rep.refusals:
        site = d.site
        code = d.code
        if code is None:
            # A refusal with no code is a WALK defect (every refusing branch of
            # `decide` sets one). Reported as lost, never guessed from the verdict.
            code = 3046
        out.append(
            (code, _locate(root, site), site, f"in `{_where(site)}`, {_describe(site)}: {d.reason}")
        )
    for site in rep.unaccounted:
        out.append(
            (
                3046,
                _locate(root, site),
                site,
                f"in `{_where(site)}`, {_describe(site)} left the reference walk "
                f"with no verdict — a compiler defect; the walk refuses rather "
                f"than pass what it could not check",
            )
        )
    return out


def fire_refusals(root, rep, fire, lost=None, already=frozenset()) -> None:
    """Does:    reports every refusal through `fire(code, span, detail=...)`.
    When:    verify/driver.py run_verify, after the holder walk, with `fire` the driver's
             `_fire_escape` (the same path `reference_flow` reports through); tests.
    Expects: root: the root IrModule. rep: the walk's Report, or None. fire: the reporter.
             lost: the WalkLost run_walk raised, or None. already: `(file, line, col)`
             places another walk already refused.
    Returns: nothing.
    Mutates: stderr, under `EV_REFWALK_REPORT_ONLY`.
    Fails:   skips a refusal located at a place in `already`.
    Errors:  none of its own; whatever `fire` raises propagates. Through `_fire_escape`
             that is E3040 / E3045 / E3046, fatal, so the build fails.

    `already` is the set of `(file, line, col)` the holder walk (`reference_flow`)
    refused at. A site both walks refuse is ONE defect, and the developer gets the
    first report of it, not two. (Today the holder walk's report is fatal and stops
    the build before this runs; the set keeps that true if it ever stops being so.)

    `EV_REFWALK_REPORT_ONLY=1` — THE CENSUS ESCAPE HATCH, and nothing else may set
    it: print each would-be diagnostic as one line on stderr,

        REFWALK_WOULD_FIRE <code> <file>:<line>:<col> <owner>.<member> <reason>

    and fire nothing, so one pass over a corpus measures every refusal instead of
    stopping at the first.
    """
    import sys

    report_only = bool(os.environ.get("EV_REFWALK_REPORT_ONLY"))
    for code, sp, site, detail in refusals_to_fire(root, rep, lost):
        key = (getattr(sp, "file", None), getattr(sp, "line", None), getattr(sp, "col", None))
        if key in already:
            continue
        if report_only:
            print(
                f"REFWALK_WOULD_FIRE E{code} {key[0]}:{key[1]}:{key[2]} {_where(site)} {detail}",
                file=sys.stderr,
                flush=True,
            )
            continue
        fire(code, sp, detail=detail)


# DEAD-CANDIDATE 2026-10-24 gh #445 — the env-gated, never-raising hook, replaced by
# `run_walk` (always runs, a failure is a refusal) + `fire_refusals`. The driver was
# its only caller. Commented out rather than deleted, per the two-commit rule:
#
# def maybe_walk(evir, cfgs, graph):
#     """Walk the live program when `EV_REFWALK` is set. Returns the report, or None.
#
#     `None` means "did not run" — not "nothing found". The two are different facts and
#     the caller must not read one as the other.
#     """
#     if not os.environ.get("EV_REFWALK"):
#         return None
#     try:
#         from .refwalk import method_summaries, walk
#
#         root = getattr(evir, "root", None)
#         if root is None:
#             return None
#         name = getattr(root, "name", None) or "?"
#
#         # Dependency tiers, from whatever the overlay has ALREADY made visible. No
#         # materialization is forced here: a dep the build never touched stays
#         # undecoded, and its sites simply are not in this module's population.
#         deps = {getattr(d, "name", f"dep{i}"): d
#                 for i, d in enumerate(getattr(evir, "deps", ()) or ())}
#         rep = walk(root, name, cfgs, graph,
#                    dep_summaries={n: method_summaries(m) for n, m in deps.items()},
#                    dep_modules=deps)
#         # PHASE 5's two cross-module checks, both measure-only, both here because
#         # this is where the whole-program view already exists.
#         _cross_module_retention(root, evir)
#         _contract_cache(root, evir, graph)
#         _certify_closed_world(root, evir)
#
#         if os.environ.get("EV_REFWALK") != "quiet":
#             parts = " ".join(f"{k}={v}" for k, v in sorted(rep.counts.items()))
#             print(f"refwalk: {name} {rep.total} site(s) {parts}", flush=True)
#         return rep
#     except Exception as exc:                      # never stop a build — see banner
#         if os.environ.get("EV_REFWALK_DEBUG"):
#             raise
#         print(f"refwalk: SKIPPED ({type(exc).__name__}: {exc})", flush=True)
#         return None


def _cross_module_retention(root, evir) -> None:
    """Does:    asks, where a dependency retains a borrow of something the CALLER owns,
             whether the caller's place outlives the holder; prints the verdict counts.
    When:    run_walk, under `EV_REFWALK` (a measure-only Phase-5 instrument).
    Expects: root: the root IrModule. evir: the EvIR, whose `sidecars` maps a dependency
             name to its SidecarIndex.
    Returns: nothing.
    Mutates: stdout: each UNSAFE site and the verdict counts (not under `quiet`).
    Fails:   does nothing with no sidecars or no retaining dependency member; a sidecar
             whose facts cannot be read is skipped.
    Errors:  none of its own; an error from a CFG build or a verdict propagates (run_walk
             catches it).

    THE FIRST CHECK IN THIS WORKSTREAM THAT COULD NOT HAVE BEEN WRITTEN WITHOUT THE
    SIDECAR. `.headers` publishes signatures; `.source =@ src` is a BODY fact, so a
    consumer had no way to know a dep method retained anything at all.

    IT READS CONTRACTS, NOT BODIES, and that is not an optimization — it is what keeps
    3B's laziness intact. Materializing dep bodies to answer this costs 4.6 s on every
    module build; `SidecarIndex.contract(mid)` is tier 1, O(1), no body decode. This
    is `facts.contracts` being the CACHE it was specified as, and it is why the two
    remaining Phase-5 items belong in one phase: the cache is what makes the
    cross-module check affordable. Its correctness is not assumed either — the
    cross-check below compares it against the bodies it came from.

    DEMAND-DRIVEN: only callees the root actually calls are queried, so nothing
    enumerates a dependency.
    """
    from .cross_escape import verdict
    from .ir_cfg import build_ir_cfg
    from .retention_flow import collect_retain_sites_in, module_retaining_summary

    sidecars = getattr(evir, "sidecars", None)
    if not sidecars:
        return
    own = module_retaining_summary(root)

    def _members(cl):
        """Does:    lists a class's bodies as `(member name, declaration)`.
        When:    _cross_module_retention, over every root class.
        Expects: cl: an IR class.
        Returns: the INIT and each extra INIT (all named "INIT"), then each method by name;
                 the INIT entry's declaration may be None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            [("INIT", getattr(cl, "init", None))]
            + [("INIT", x) for x in (getattr(cl, "extra_inits", ()) or [])]
            + [(getattr(x, "name", "?"), x) for x in (getattr(cl, "methods", ()) or [])]
        )

    # EVERY DEP'S RETAINING SURFACE, FROM ITS CONTRACTS — not from its bodies.
    # `SidecarIndex.facts` decodes the facts block alone; the bodies stay untouched,
    # which is the 3B constraint (eager decode of all staged sidecars is 4.6 s).
    #
    # KEYED BY NAME because a call site cannot build a `MethodId`: that needs the
    # builder's overload table, and `method_id_of` reads a DECLARATION rather than a
    # call. Overloads therefore union — conservative in the direction that matters,
    # since a site wrongly considered retaining still gets a lifetime verdict, while
    # a site wrongly skipped is never looked at again.
    cross: dict = {}
    for mod_name, idx in sidecars.items():
        try:
            facts = idx.facts()
        except Exception:
            continue
        for mid, c in (getattr(facts, "contracts", None) or {}).items():
            esc = frozenset(i for i, v in enumerate(getattr(c, "param_escapes", ()) or ()) if v)
            if not esc:
                continue
            key = (
                getattr(getattr(mid, "owner", None), "name", None),
                getattr(mid, "name", None) or "INIT",
            )
            if key[0] is None or key in own:
                continue
            cross[key] = cross.get(key, frozenset()) | esc

    if not cross:
        return

    # 2. the caller's own sites against them.
    counts: dict = {}
    for cl in getattr(root, "classes", ()) or ():
        for mn, d in _members(cl):
            if d is None:
                continue
            body = getattr(d, "body", ()) or ()
            sites = [s for st in body for s in collect_retain_sites_in(st, cross)]
            if not sites:
                continue
            cfg = build_ir_cfg(body, mn)
            for s in sites:
                v = verdict(cfg, s)
                counts[v] = counts.get(v, 0) + 1
                if v == "UNSAFE" and os.environ.get("EV_REFWALK") != "quiet":
                    print(f"refwalk: CROSS-MODULE DANGLE {cl.id.name}.{mn}: {s}", flush=True)
    if counts and os.environ.get("EV_REFWALK") != "quiet":
        parts = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"refwalk: cross-module retention {parts}", flush=True)


def _contract_cache(root, evir, graph) -> None:
    """Does:    checks the `facts.contracts` cache AGAINST the bodies it was derived from.
    When:    run_walk, under `EV_REFWALK` (a measure-only Phase-5 instrument).
    Expects: root: the root IrModule (unused). evir: the EvIR, with `facts`. graph: the
             whole-program call graph, or None.
    Returns: nothing.
    Mutates: stdout: the disagree / not-cached counts (not under `quiet`) and up to five
             CONTRACT MISMATCH lines.
    Fails:   does nothing with no cached contracts or no graph.
    Errors:  none of its own; an error computing summaries propagates (run_walk catches
             it).

    The cache is the suspect; the body is the truth. A miss costs time, a wrong hit
    costs correctness — so only a present-and-wrong entry is reported.
    """
    from .escape_summary import compute_summaries, cross_check_contracts

    facts = getattr(evir, "facts", None)
    cached = getattr(facts, "contracts", None) if facts is not None else None
    if not cached or graph is None:
        return
    bad, missing = cross_check_contracts(compute_summaries(graph), cached)
    if os.environ.get("EV_REFWALK") != "quiet":
        print(f"refwalk: contract cache {len(bad)} disagree, {missing} not cached", flush=True)
    for k, d, c in bad[:5]:
        print(f"refwalk: CONTRACT MISMATCH {k} body={d} cached={c}", flush=True)


def _certify_closed_world(root, evir) -> None:
    """Does:    certifies, for an EXECUTABLE build, that the symbol world is now closed,
             and prints the result.
    When:    run_walk, under `EV_REFWALK` (a measure-only Phase-5 instrument).
    Expects: root: the root IrModule. evir: the EvIR, with `target` and `deps`.
    Returns: nothing.
    Mutates: stdout: WORLD NOT CLOSED (always), or the CLOSED / NOT CLOSED verdict (not
             under `quiet`).
    Fails:   does nothing for a non-executable target; a ClosureIncomplete is printed,
             not raised.
    Errors:  none of its own; any other error from build_closure propagates (run_walk
             catches it).

    This is what the catalog exists for, and it is the only place the question has an
    answer. A `shared_library` is open by construction — a consumer may implement its
    interfaces and pass anything to its parameters — which is exactly why all 385 of
    the walk's CONDITIONAL obligations sit in libraries and none in an executable. An
    executable has no consumer, so both the implementer set and the call-site set are
    complete, and the obligations its dependencies shipped become discharge-able.

    The catalog is built over the ROOT PLUS EVERY DEPENDENCY, because a world missing
    a module is not a closed one — `build_closure` refuses a class whose edges are
    NOT COMPUTED rather than skipping it, for the same reason.

    Measure-only. Certification is REPORTED, not enforced: nothing in this workstream
    fires before its number has been watched on a real corpus.
    """
    from .closure import ClosureIncomplete, build_closure

    target = getattr(evir, "target", None)
    if not getattr(target, "is_executable", False):
        return
    mods = [root, *(getattr(evir, "deps", ()) or ())]
    try:
        cat = build_closure(mods, root_is_executable=True)
    except ClosureIncomplete as exc:
        print(f"refwalk: WORLD NOT CLOSED — {exc}", flush=True)
        return
    ok, why = cat.certify()
    if os.environ.get("EV_REFWALK") != "quiet":
        verdict = "CLOSED" if ok else "NOT CLOSED"
        print(f"refwalk: symbol world {verdict} — {why}", flush=True)
