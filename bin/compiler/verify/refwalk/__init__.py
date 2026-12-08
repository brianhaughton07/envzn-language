# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk — the suspicious-REFERENCE walk.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk
#
# EVERY REFERENCE IS SUSPICIOUS UNTIL RULED SAFE. The walk starts
# WIDE — all 654 sites across the staged modules — and exceptions are carved with
# evidence, one at a time. The opposite order, starting narrow and widening on
# discovery, is how the escape walk came to enumerate "four shapes" and then find a
# fifth in the field and a sixth by accident.
#
# THE FIVE STEPS: collect (sites) -> order (worklist) -> walk origin to end
# (origin, callresolve) -> disposition -> remainder (report). `walk` here drives
# all five.
#
# A SUBPACKAGE, because `verify/` already holds many files and this is one concern
# with several parts. It CONSUMES `ir_cfg`, `lifetime` and `escape_flow`'s peel;
# it reimplements none of them. One authority per question.
# ─────────────────────────────────────────────────────────────────────────────
"""The suspicious-REFERENCE walk: collect, order, root, decide, account."""

from .sites import RefSite, collect_sites  # noqa: F401
from .worklist import order_sites  # noqa: F401


def method_summaries(module) -> dict:
    """Does:    summarizes, for every INIT and method in a module, what its RETURN borrows.
    When:    cached_method_summaries, which every consumer goes through.
    Expects: module: an IrModule; its class declarations, not the CFG cache, are read.
    Returns: `{(class, member): Origin}`, every INIT keyed as "INIT"; when names collide
             (overloads, several INITs) the last declaration's answer is kept.
    Mutates: nothing.
    Fails:   an answer the fixed point does not reach in 4 rounds stays as the last round left
             it, often UNKNOWN: a refusal, never a guess.
    Errors:  none of its own; an error from return_borrow or build_ir_cfg propagates.

    Built from the CLASS DECLARATIONS, not from the CFG cache, because `return_borrow`
    needs two things a `MethodId` does not carry: the parameter NAMES (its `params`
    are ResolvedTypes) and whether the SIGNATURE returns a reference. Reading the
    declaration gets both from the same place they were written.

    Phrased in each callee's own vocabulary — SELF, or PARAM i — so a dependency can
    state it without knowing any caller. `resolve_call` translates at the call site.
    """
    from .callresolve import return_borrow, resolve_call
    from .origin import pipe_producers
    from ..ir_cfg import build_ir_cfg
    from compiler.common.resolved_type import TypeKind

    # Everything `return_borrow` needs, gathered once.
    decls: list = []
    for cl in getattr(module, "classes", ()) or ():
        cn = getattr(getattr(cl, "id", None), "name", None)
        members = (
            [("INIT", getattr(cl, "init", None))]
            + [("INIT", x) for x in (getattr(cl, "extra_inits", ()) or [])]
            + [(getattr(x, "name", "?"), x) for x in (getattr(cl, "methods", ()) or [])]
        )
        for mn, d in members:
            if d is None:
                continue
            body = getattr(d, "body", ()) or ()
            ref = getattr(
                getattr(d, "return_type", None), "kind", None
            ) is TypeKind.REFERENCE or any(
                getattr(getattr(er, "type", er), "kind", None) is TypeKind.REFERENCE
                for er in (getattr(d, "extra_returns", ()) or [])
            )
            decls.append(
                (
                    cn,
                    mn,
                    tuple(getattr(x, "name", "") for x in (getattr(d, "params", ()) or ())),
                    ref,
                    build_ir_cfg(body, mn),
                    pipe_producers(body),
                )
            )

    # TWO THINGS THE FIRST VERSION OMITTED, and they cost the last three sites.
    #
    # `pipes` — a pipe-XOR method RETURNS a temp that nothing binds:
    #   `IF b->lookupRef(h, key) THEN { value =@ $RETURNED  RETURN (value) }`.
    # Without the producer map the temp roots to UNKNOWN, so EVERY pipe-returning
    # method in the kernel summarized as a refusal.
    #
    # `resolve` — and that producer is itself a CALL, so answering needs the callee's
    # summary, which is the table being built. Hence a FIXED POINT: round 1 answers
    # what needs no callee, each later round uses the previous table. It converges
    # because `Origin` only moves from UNKNOWN toward an answer; the cap is a
    # backstop for a recursive cycle, not the expected exit.
    # The EXTENDS chain, so an INHERITED callee is found. `Queue.peek` calls
    # `peekFirst()` — body on `Stack` — with no receiver, so a lookup keyed on the
    # callee's owner misses and the summary reads UNKNOWN. The parent arrives as a
    # C++ spelling (`Stack<T>`); the base name is what identifies the body.
    from .callresolve import resolve_in_hierarchy

    parents: dict = {}
    for cl in getattr(module, "classes", ()) or ():
        ex = getattr(cl, "extends", None)
        nm = getattr(ex, "name", None) if ex is not None else None
        if nm:
            parents[getattr(getattr(cl, "id", None), "name", None)] = nm.split("<", 1)[0]

    out: dict = {}
    for _ in range(4):
        prev = dict(out)

        def _res(c, _t=prev):
            """Does:    resolves a CALL a method returns, using the previous round's summaries.
            When:    return_borrow, as its `resolve`, in every fixed-point round after the first.
            Expects: c: the IrCall. _t: the previous round's table, bound when the function is made.
            Returns: resolve_call's Origin for the callee's summary, found on the callee's class or
                     its nearest ancestor. The caller's parameter names are passed as `()`.
            Mutates: nothing.
            Fails:   returns UNKNOWN (cause "callee") when no summary is found.
            Errors:  never.
            """
            mid = getattr(c, "callee", None)
            cn_ = getattr(getattr(mid, "owner", None), "name", None)
            mn_ = getattr(mid, "name", None) or "INIT"
            got = resolve_in_hierarchy(cn_, mn_, lambda a, b: _t.get((a, b)), parents.get)
            return resolve_call(c, got, ())

        for cn, mn, params, ref, cfg, pipes in decls:
            out[(cn, mn)] = return_borrow(
                cfg, params, ref_return=ref, pipes=pipes, resolve=_res if prev else None
            )
        if out == prev:
            break
    return out


#: `[(module, summaries)]`, matched by IDENTITY (`is`), never by `id()`: the
#: compiler keys nothing on `id()` (test_nid_grep_zero), and a scan of a list this
#: short costs nothing. One build has a handful of modules; the cache is
#: process-lifetime and bounded below.
_SUMMARY_CACHE: list = []


def cached_method_summaries(module) -> dict:
    """Does:    hands back method_summaries for a module, building it once per module object.
    When:    walk, for the root; refwalk_shadow.run_walk, for each dependency; and
             loan_flow.build_call_ctx, for the root and each dependency.
    Expects: module: an IrModule; matched by identity.
    Returns: the summary table, the cached one when this module object was seen before.
    Mutates: `_SUMMARY_CACHE`: appends the new table, clearing the cache first once it holds 64.
    Fails:   never.
    Errors:  none of its own; an error from method_summaries propagates.

    TWO consumers per build — the reference walk and the
    loan analysis (`verify/loan_flow.py`) both ask what each callee's return
    borrows — and the dependency tables are the expensive ones (the kernel alone
    is ~1,000 bodies). Sharing the table is also what keeps ONE resolver: both
    passes read the same answers rather than two copies that could drift.
    """
    for held, table in _SUMMARY_CACHE:
        if held is module:
            return table
    got = method_summaries(module)
    if len(_SUMMARY_CACHE) >= 64:  # bound a long test session's growth
        _SUMMARY_CACHE.clear()
    _SUMMARY_CACHE.append((module, got))
    return got


def walk(
    module,
    module_name: str,
    cfgs: dict,
    graph=None,
    dep_summaries=None,
    dep_bodies=None,
    dep_inits=None,
    dep_modules=None,
):
    """Does:    runs all five steps of the reference walk on one module: collect -> order ->
             root -> decide -> account.
    When:    refwalk_shadow.run_walk, on every build, from verify/driver.py.
    Expects: module: the root IrModule. module_name: its name. cfgs: the CFG cache (not read:
             the walk builds its own CFG per body). graph: the CallGraph that orders sites,
             or None. dep_summaries: `{module name: summary table}`, or None. dep_bodies:
             `{module name: {(class, method): IrCfg}}`, or None. dep_inits:
             `{module name: {class: [INIT bodies]}}`, or None. dep_modules:
             `{module name: IrModule}`, or None.
    Returns: the Report from account: every site's Disposition, the refusals, the remainder.
    Mutates: `_SUMMARY_CACHE`, through cached_method_summaries.
    Fails:   never; a site it cannot decide is a CANNOT_DECIDE disposition in the Report.
    Errors:  WalkLost, carrying the site and the original exception, when deciding a site
             raises (a refusal); an error collecting sites or building the summaries or
             body maps propagates unwrapped. Fires no diagnostic itself.

    Firing is the caller's — `verify/driver.py`, through `refwalk_shadow.fire_refusals` —
    so the walk stays a pure function of the program that tests and the census can call
    without a reporter. The census is this walk's evidence, as `escape_flow`'s proof of
    0 METHOD_LOCAL across the corpus is that walk's.
    """
    from .report import account

    sites = order_sites(collect_sites(module, module_name), graph)

    # THE CALLEE SUMMARIES. Without these every CALL-rooted site is CANNOT_DECIDE —
    # 163 of 654, which read as "the corpus is undecidable" when the truth was that
    # nothing had asked. `dep_summaries` carries the same map for dependencies,
    # keyed by module, so a cross-module call resolves the same way a local one does.
    summaries = cached_method_summaries(module)
    deps = dep_summaries or {}

    # Per-method (cfg, parameter NAMES). The names matter: rooting cannot tell a
    # parameter from a local without them, and a `MethodId`'s `params` are
    # ResolvedTypes with no names. An earlier version passed `()` here, so every
    # PARAM-rooted expression read as LOCAL.
    from ..ir_cfg import build_ir_cfg

    bodies: dict = {}
    for cl in getattr(module, "classes", ()) or ():
        cn = getattr(getattr(cl, "id", None), "name", None)
        members = (
            [("INIT", getattr(cl, "init", None))]
            + [("INIT", x) for x in (getattr(cl, "extra_inits", ()) or [])]
            + [(getattr(x, "name", "?"), x) for x in (getattr(cl, "methods", ()) or [])]
        )
        for ordinal, (mn, d) in enumerate(members):
            if d is None:
                continue
            from .origin import pipe_producers

            # KEYED BY ORDINAL TOO — see `RefSite.ordinal`. `setdefault` on
            # `(cn, mn)` alone silently dropped every overload after the first.
            bodies.setdefault(
                (cn, mn, ordinal),
                (
                    build_ir_cfg(getattr(d, "body", ()) or (), mn),
                    tuple(getattr(x, "name", "") for x in (getattr(d, "params", ()) or ())),
                    pipe_producers(getattr(d, "body", ()) or ()),
                ),
            )

    inits: dict = {}
    init_params: dict = {}
    for cl in getattr(module, "classes", ()) or ():
        cn = getattr(getattr(cl, "id", None), "name", None)
        ds = [getattr(cl, "init", None)] + list(getattr(cl, "extra_inits", ()) or [])
        inits[cn] = [getattr(d, "body", ()) or () for d in ds]
        # The same INITs with their PARAMETER NAMES, for the fourth hop: a field
        # assigned from a parameter needs that parameter's POSITION to read the
        # matching argument at a construction site.
        init_params[cn] = [
            (
                tuple(getattr(x, "name", "") for x in (getattr(d, "params", ()) or ())),
                tuple(getattr(x, "type", None) for x in (getattr(d, "params", ()) or ())),
                getattr(d, "body", ()) or (),
            )
            for d in ds
            if d is not None
        ]

    # class -> its EXTENDS parent, over this module and every dep. `Queue EXTENDS
    # Stack[T]` and calls the `peekFirst()` Stack declares; without this the body is
    # simply not found and the site refuses.
    parents: dict = {}
    for _m in (module, *(dep_modules or {}).values()):
        for cl in getattr(_m, "classes", ()) or ():
            ex = getattr(cl, "extends", None)
            if ex is not None:
                # `Queue EXTENDS Stack[T]` arrives as `TypeId(name='Stack<T>')` — the
                # C++ SPELLING, the same disease as the IMPLEMENTS edges, because
                # TypeId has nowhere to put the arguments.
                #
                # Taking the text before `<` is acceptable HERE and is not acceptable
                # for a closed-world catalog, and the difference is worth stating: a
                # catalog needs to tell `ValueIterator<binary>` from
                # `ValueIterator<char32>`, which is exactly the part the spelling
                # cannot be trusted for. This needs only the BASE CLASS IDENTITY —
                # which body declares `peekFirst` — and a class name cannot itself
                # contain `<`, so the split is unambiguous for that question.
                nm = getattr(ex, "name", None)
                if nm:
                    parents[getattr(getattr(cl, "id", None), "name", None)] = nm.split("<", 1)[0]

    from .callresolve import construction_sites as _csites

    creates: dict = _csites(module)
    for dm in (dep_modules or {}).values():
        for k, v in _csites(dm).items():
            creates.setdefault(k, []).extend(v)

    def _fields(class_name, field_name, _stack=()):
        """Does:    finds the concrete class behind a field: what the INITs CREATE into it (hop 3),
                 else what construction sites pass for it (hop 4).
        When:    _callee_borrow, through concrete_receiver; and itself, recursively, through hop 4.
        Expects: class_name: the class declaring the field. field_name: the field. _stack: the
                 `(class, field)` questions already open in this chain.
        Returns: the class name; SELFREF when the question re-enters one already open.
        Mutates: nothing.
        Fails:   returns None when neither hop resolves, when the class has no INIT parameters,
                 or when the chain is 4 questions deep.
        Errors:  none of its own; an error from the callresolve hops propagates.

        HOP 3 then HOP 4. Hop 3 asks what the class's own INITs CREATE into the field;
        hop 4 asks, when the field is assigned from an INIT PARAMETER, what the
        construction sites pass in that position. `DataValue.objectValue` needs the
        second — it is never created, only supplied.
        """
        from .callresolve import field_impl_from_inits, field_impl_via_construction

        for tbl in (inits, *(dep_inits or {}).values()):
            got = tbl.get(class_name)
            if got:
                nm = field_impl_from_inits(got, field_name)
                if nm is not None:
                    return nm
        from .callresolve import SELFREF

        if (class_name, field_name) in _stack:
            # Re-entered the question being asked — `.objectValue->clone()` feeding a
            # `CREATE DataValue(oc)`. Not an answer and not a failure; see SELFREF.
            return SELFREF
        if len(_stack) >= 4:  # a construction chain that long is a refusal
            return None
        ips = init_params.get(class_name)
        if ips:
            nxt = (*_stack, (class_name, field_name))
            return field_impl_via_construction(
                class_name,
                field_name,
                ips,
                creates.get(class_name),
                resolve_field=lambda c, f: _fields(c, f, nxt),
            )
        return None

    def _lookup(class_name, method_name):
        """Does:    finds the CFG of a method by name, on the class or an ancestor, in this module
                 or any dependency.
        When:    _callee_borrow, through concrete_receiver, following a delegation chain.
        Expects: class_name: the class, or None. method_name: the method.
        Returns: the IrCfg of the first body found, the nearest class first and this module
                 before dependencies; for an overloaded name, the first overload.
        Mutates: nothing.
        Fails:   returns None when no body is found.
        Errors:  never.

        Delegation crosses modules — a consumer's iterator can be the kernel's — so a
        lookup scoped to one module would stop the chain at the first seam, which is
        the seam that matters.
        """
        # NAME-based, deliberately: a delegation names a method, not an overload.
        # Any body under that name answers "what class does this yield".
        from .callresolve import resolve_in_hierarchy

        def _direct(cn_, mn_):
            """Does:    looks a method's CFG up on exactly one class, ignoring overload ordinals.
            When:    _lookup, as resolve_in_hierarchy's per-class lookup.
            Expects: cn_: the class name. mn_: the method name.
            Returns: the CFG from this module's body map, else from the first dependency with it.
            Mutates: nothing.
            Fails:   returns None when no body is found.
            Errors:  never.
            """
            for (cn, mn, _o), v in bodies.items():
                if (cn, mn) == (cn_, mn_):
                    return v[0]
            for tbl in (dep_bodies or {}).values():
                got = tbl.get((cn_, mn_))
                if got is not None:
                    return got
            return None

        hit = resolve_in_hierarchy(class_name, method_name, _direct, parents.get)
        if hit is not None:
            return hit
        for tbl in (dep_bodies or {}).values():
            got = tbl.get((class_name, method_name))
            if got is not None:
                return got
        return None

    out: list = []
    for s in sites:
        try:
            out.append(
                _decide_one(s, bodies, summaries, deps, module_name, parents, _lookup, _fields)
            )
        except Exception as exc:
            # LOST MID-WALK — and it has to be LOCATED. A defect in the walk
            # refuses the build now that the walk fires, so the refusal must point at
            # the reference it was holding when it fell over; a bare traceback names
            # the walk's line, never the developer's.
            raise WalkLost(s, exc) from exc
    return account(sites, out)


class WalkLost(Exception):
    """The walk raised while deciding `site` — it "gets lost mid-walk".

    Carries the site so the refusal is located, and the original exception as its
    `__cause__` so the defect itself is not lost behind the refusal it became.
    `site` is None when the walk failed before it reached any site (building the
    summaries or the body map).
    """

    def __init__(self, site, cause):
        """Does:    builds the refusal for a walk that raised, keeping the site and the cause.
        When:    walk, when deciding a site raises; refwalk_shadow.run_walk, when the walk fails
                 before reaching any site.
        Expects: site: the RefSite being decided, or None. cause: the original exception.
        Returns: nothing.
        Mutates: self: the message `<CauseType>: <cause>`, `site` and `cause`.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.site = site
        self.cause = cause


def _decide_one(s, bodies, summaries, deps, module_name, parents, _lookup, _fields):
    """Does:    roots one site and decides it: the body of walk's site loop, lifted out so a
             failure inside it can be attributed to the site it was deciding.
    When:    walk, once per ordered site.
    Expects: s: the RefSite. bodies: `{(class, member, ordinal): (cfg, param names, pipes)}`.
             summaries, deps: this module's and the dependencies' summary tables.
             module_name: this module. parents: `class -> EXTENDS parent`. _lookup, _fields:
             walk's body and field resolvers.
    Returns: decide's Disposition. A RETURN site is rooted through return_borrow, a PARAM
             site is its own PARAM origin (index 0 when the name is not a parameter), and
             every other site through _origin_for.
    Mutates: nothing.
    Fails:   a RETURN site whose body is missing is rooted UNKNOWN: a refusal.
    Errors:  none of its own; any error propagates, and walk turns it into WalkLost.
    """
    from .callresolve import resolve_call
    from .disposition import decide
    from .origin import Origin, root_origin
    from ...evir import nodes as ir

    cfg, params, pipes = bodies.get((s.owner, s.member or "INIT", s.ordinal), (None, (), {}))
    if s.kind == "RETURN":
        # ROUTE RETURN SITES THROUGH `return_borrow`. They have no `=@` statement
        # to find, so `_origin_for` fell straight to UNKNOWN — 23 of the 48
        # undecided sites, including every `DataFrame.column` and
        # `Array.__op_index__`. The function that answers this already existed
        # and was simply not called here.
        from .callresolve import return_borrow

        # `cfg`/`params`/`s.owner` bound as defaults, not captured: the lambda is
        # built inside the site loop and a late-binding closure would hand the
        # NEXT site's frame to this one's resolver.
        def _res(c, _cfg=cfg, _ps=params, _own=s.owner):
            """Does:    resolves a CALL a RETURN site's method returns, in that method's frame.
            When:    return_borrow, as its `resolve`, while _decide_one decides a RETURN site.
            Expects: c: the IrCall. _cfg, _ps, _own: the site's CFG, parameter names and class,
                     bound as defaults so a later site's frame is never used.
            Returns: resolve_call's Origin for what _callee_borrow finds.
            Mutates: nothing.
            Fails:   returns UNKNOWN (cause "callee") when _callee_borrow finds nothing.
            Errors:  none of its own; an error from _callee_borrow propagates.
            """
            return resolve_call(
                c,
                _callee_borrow(
                    c, summaries, deps, module_name, _cfg, _lookup, _fields, _own, parents
                ),
                _ps,
            )

        origin = (
            return_borrow(cfg, params, ref_return=True, pipes=pipes, resolve=_res)
            if cfg is not None
            else Origin("UNKNOWN")
        )
    elif s.kind == "PARAM":
        # A parameter IS the reference; its owner is the caller's argument.
        idx = params.index(s.name) if s.name in params else 0
        origin = Origin("PARAM", s.name, idx)
    else:
        origin = _origin_for(
            s,
            cfg,
            params,
            ir,
            root_origin,
            resolve_call,
            summaries,
            deps,
            module_name,
            pipes,
            _lookup,
            _fields,
            s.owner,
            parents,
        )
    return decide(s, origin, cfg)


def _callee_borrow(
    call,
    summaries,
    deps,
    module_name,
    cfg=None,
    bodies_lookup=None,
    fields_lookup=None,
    owner_class=None,
    parents=None,
):
    """Does:    finds the callee's own answer to what its return borrows: this module first,
             then dependencies, then ancestors, then the receiver's concrete class.
    When:    _origin_for and _decide_one's resolver, for a CALL; also loan_flow's
             _call_result_places, so both passes share one resolver.
    Expects: call: the IrCall. summaries: this module's table. deps: `{module name: table}`.
             module_name: this module. cfg: the calling method's IrCfg, or None.
             bodies_lookup, fields_lookup: walk's resolvers, or None. owner_class: the
             calling class, or None. parents: `class -> EXTENDS parent`, or None.
    Returns: the summary for the callee, else for the nearest ancestor with one (when parents
             is given), else for the receiver's concrete class (when cfg is given); TYPE_PARAM
             when the receiver's stamped type is a type parameter; RECV_OR_ARGS otherwise.
    Mutates: nothing.
    Fails:   returns None only when the callee's owner has no name; resolve_call turns that
             into UNKNOWN, a refusal.
    Errors:  none of its own; an error from the resolvers propagates.

    `None` reaches `resolve_call` as UNKNOWN, a refusal. It must never fall back to a
    default: an unidentified callee that read as "borrows nothing" would be a clean
    verdict manufactured from a failed lookup. The last resort, RECV_OR_ARGS, is not
    such a default: it is derived from the only doors a callee reaches storage through,
    its receiver and its arguments.
    """
    mid = getattr(call, "callee", None)
    owner = getattr(mid, "owner", None)
    cn = getattr(owner, "name", None)
    mn = getattr(mid, "name", None) or "INIT"
    if cn is None:
        return None
    from .callresolve import concrete_receiver

    mod = getattr(owner, "module", None)
    table = summaries if mod in (None, module_name) else (deps.get(mod) or {})
    hit = table.get((cn, mn))
    if hit is not None:
        return hit

    # THE SAME EXTENDS HOP, on the SUMMARY side. `Queue.peek` calls `peekFirst()`
    # with no receiver, so there is nothing to resolve concretely — the body simply
    # lives on `Stack`. Without this the summary misses and the site refuses.
    if parents is not None:
        from .callresolve import resolve_in_hierarchy

        def _sum(c, m):
            """Does:    looks a summary up on one class, in this module then each dependency.
            When:    _callee_borrow, as resolve_in_hierarchy's per-class lookup.
            Expects: c: the class name. m: the method name.
            Returns: the first summary found.
            Mutates: nothing.
            Fails:   returns None when no table has it.
            Errors:  never.
            """
            for tbl in (summaries, *(deps or {}).values()):
                g = tbl.get((c, m))
                if g is not None:
                    return g
            return None

        got = resolve_in_hierarchy(cn, mn, _sum, parents.get)
        if got is not None:
            return got

    # THE CALLEE IS AN INTERFACE METHOD — a body-less declaration, so the lookup
    # above finds nothing. Resolve the receiver's CONCRETE class and ask that
    # implementation instead. `Deque.clone` binds `ReferenceIterator iter` from an
    # initializer whose type is `LinkedListIterator`; the implementation is named in
    # the IR, so this resolves rather than infers.
    if cfg is not None:
        # A lookup so the resolution can follow a DELEGATION chain rather than stop
        # at the first hop: `Set.iterator()` is `RETURN (.data->iterator())`, and
        # `.data` is itself an interface, so the implementation is three calls away.
        impl = concrete_receiver(
            call, cfg, lookup=bodies_lookup, fields=fields_lookup, owner=owner_class
        )
        if impl is not None and impl != cn:
            for tbl in (summaries, *(deps or {}).values()):
                got = tbl.get((impl, mn))
                if got is not None:
                    return got

    # N1 — THE RECEIVER IS A BARE TYPE PARAMETER. `T.clone()` has no implementation to
    # resolve YET; it arrives at monomorphization. Reported as its own origin rather
    # than as None, because None becomes UNKNOWN becomes a REFUSAL, and refusing here
    # rejects generic code for something that is not a defect.
    #
    # NOT inferred from the lookup having failed: this reads the receiver's STAMPED
    # type. A missing summary and an open type parameter are different facts and must
    # not collapse into one verdict.
    from compiler.common.resolved_type import TypeKind
    from .origin import Origin as _O
    from .callresolve import _peel_recv as _pr

    rt = getattr(_pr(getattr(call, "recv", None)), "type", None)
    if getattr(rt, "kind", None) is TypeKind.TYPE_PARAM:
        return _O("TYPE_PARAM")

    # LAST RESORT, AND IT IS A DERIVATION RATHER THAN A SHRUG. The callee could not
    # be identified or has no summary, so what it borrows is unknown — but WHERE it
    # can borrow FROM is not: a callee reaches storage only through its receiver and
    # its arguments (Envzn has no globals; a borrow of its own frame is a dangle
    # caught at the callee's own return site). `resolve_call` takes the worst of that
    # set. Returning None here instead would refuse every interface-typed PARAM
    # receiver — the shape the HIDDEN dictionaries made ordinary.
    return _O("RECV_OR_ARGS")


def _origin_for(
    site,
    cfg,
    params,
    ir,
    root_origin,
    resolve_call,
    summaries,
    deps,
    module_name,
    pipes=None,
    bodies_lookup=None,
    fields_lookup=None,
    owner_class=None,
    parents=None,
):
    """Does:    roots one LOCAL, LOCAL-REBIND, FIELD-REBIND or FIELD site to the storage it borrows.
    When:    _decide_one, for every site that is not a RETURN or a PARAM.
    Expects: site: the RefSite. cfg: its method's IrCfg, or None. params: the parameter
             names. ir: the evir nodes module. root_origin: not read. resolve_call: the
             translator. summaries, deps, module_name: as for _callee_borrow. pipes: the
             body's pipe_producers map, or None. bodies_lookup, fields_lookup, owner_class,
             parents: passed on to _callee_borrow.
    Returns: the Origin of the first `=@` binding of the site's name, rooted through local
             aliases; a CALL is translated through the callee's summary, a LOCAL that
             comes back is rooted through this body's locals again, and a CALL that
             rooting lands on is asked in turn (callresolve.follow_calls).
    Mutates: nothing.
    Fails:   returns UNKNOWN, a refusal, when there is no CFG or no `=@` binding of the name,
             never an assumption of safety.
    Errors:  none of its own; an error from _callee_borrow propagates.
    """
    from .origin import Origin

    if cfg is None:
        return Origin("UNKNOWN")
    for b in cfg.blocks.values():
        for s in b.stmts:
            if not isinstance(s, (ir.IrLet, ir.IrAssign)):
                continue
            if getattr(s, "name", None) != site.name:
                continue
            if s.kind != ir.AssignKind.REFBIND:
                continue
            src = getattr(s, "init", None) or getattr(s, "value", None)
            # THE SHARED ROOTING, not a second copy. A `REFERENCE` local is an ALIAS,
            # and its drop ends the alias — it does NOT free the referent. Stopping
            # at the first local name produced 24 false UNSAFE verdicts in the kernel
            # alone (`HashBucket.lookupRef` roots `value` through `node`, itself an
            # alias of `.data[i]`, i.e. SELF), and each would have rejected a build.
            from .origin import root_through_locals

            lets, writes = _defs(cfg, ir)
            o = root_through_locals(src, params, lets, writes, frozenset(), pipes)
            if o.kind == "CALL":
                # The callee's own summary is resolved by the caller of `walk`, which
                # holds the cross-module registry. Unresolved here means UNKNOWN —
                # a refusal — never an assumption of safety.
                #
                # RE-ROOT WHAT THE CALLEE HANDED BACK — the step `return_borrow`
                # also takes. `resolve_call` translates a callee's SELF into the
                # RECEIVER expression and roots it one hop, so `value =@ $RETURNED`
                # after `b->lookupRef(...)` comes back `LOCAL b`. `b` is a REFERENCE
                # local — an ALIAS of `.buckets[idx]`, i.e. SELF — and its drop frees
                # nothing. When that alias was itself bound from a call, the
                # re-rooting lands on another CALL, and follow_calls asks that
                # callee too.
                from .callresolve import follow_calls

                def _ask(call):
                    """Does:    translates one call's result into this frame through its
                             callee's summary.
                    When:    follow_calls, for each CALL rooting lands on.
                    Expects: call: the IrCall.
                    Returns: resolve_call's Origin over _callee_borrow's summary.
                    Mutates: nothing.
                    Fails:   an unread callee comes back UNKNOWN, a refusal.
                    Errors:  none of its own; an error from _callee_borrow propagates.
                    """
                    callee = _callee_borrow(
                        call,
                        summaries,
                        deps,
                        module_name,
                        cfg,
                        bodies_lookup,
                        fields_lookup,
                        owner_class,
                        parents,
                    )
                    return resolve_call(call, callee, params)

                return follow_calls(
                    o,
                    _ask,
                    lambda name, lets=lets, writes=writes: root_through_locals(
                        ir.IrVarRef(name=name, binding=ir.Binding.LOCAL),
                        params,
                        lets,
                        writes,
                        frozenset(),
                        pipes,
                    ),
                )
            return o
    return Origin("UNKNOWN")


def _defs(cfg, ir):
    """Does:    collects the local definitions alias-following needs for one body.
    When:    _origin_for, before rooting a site through locals.
    Expects: cfg: the method's IrCfg. ir: the evir nodes module.
    Returns: `(lets, writes)`: `{name: IrLet}` (the last declaration wins) and
             `{name: [values]}` for every assignment to a bare local.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    lets: dict = {}
    writes: dict = {}
    for b in cfg.blocks.values():
        for s in b.stmts:
            if isinstance(s, ir.IrLet):
                lets[s.name] = s
            elif (
                isinstance(s, ir.IrAssign)
                and not getattr(s, "self_root", False)
                and not (s.chain or ())
                and s.name
            ):
                writes.setdefault(s.name, []).append(s.value)
    return lets, writes
