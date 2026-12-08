# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/refwalk/callresolve.py — step 3b: root THROUGH a call.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.refwalk.callresolve
#
# 11% of `=@` bindings root to a CALL, and rooting stops there because the answer
# lives in another method — for `Data -> mda -> ENVZN`, in another module two hops
# away. This is where the sidecar earns its keep.
#
# TWO HALVES, and keeping them apart is what makes the cross-module case work:
#
#   `return_borrow` asks the CALLEE, in the callee's own vocabulary: does my return
#   borrow my receiver, or my parameter i, or a local of mine, or nothing? A
#   dependency can answer that about itself with no knowledge of any caller.
#
#   `resolve_call` TRANSLATES that answer into the caller's frame — SELF becomes the
#   receiver expression, PARAM i becomes argument i. The dependency states an
#   obligation in terms of its own parameters; the consumer discharges it against
#   storage the dependency never sees.
#
# EVERY FAILURE IS `UNKNOWN`, NEVER A GUESS. An absent summary, a missing receiver,
# an index past the arguments — each is a refusal under THE RULING. The arity case is
# not hypothetical bookkeeping: a summary and a call site disagreeing about parameter
# count is exactly how a lifetime fact gets attached to the wrong expression, and
# silently picking argument 0 would produce a confident, wrong verdict.
# ─────────────────────────────────────────────────────────────────────────────
"""Translate a callee's borrow summary into the caller's frame."""

from __future__ import annotations

from .origin import Origin, root_origin, root_through_locals

_root_local = root_through_locals

_UNKNOWN = Origin("UNKNOWN")
_UNKNOWN_CALLEE = Origin("UNKNOWN", cause="callee")


def resolve_call(call, callee_borrow, caller_params=()) -> Origin:
    """Does:    translates what a callee's return borrows into the caller's frame.
    When:    refwalk's method_summaries and _decide_one (through their `_res` resolvers) and
             _origin_for, wherever rooting stopped at a CALL; also the callresolve tests.
    Expects: call: the IrCall. callee_borrow: the callee's own Origin (from return_borrow or
             refwalk._callee_borrow), or None when no summary was found. caller_params: the
             caller's parameter names.
    Returns: an Origin in the caller's frame: NONE, DANGLING and TYPE_PARAM passed on;
             DANGLING named after the callee's local for a LOCAL answer; the rooted receiver
             for SELF; the rooted argument i for PARAM i; for RECV_OR_ARGS, the worst-ranked
             root of the receiver and every argument.
    Mutates: nothing.
    Fails:   returns UNKNOWN with `cause="callee"` when callee_borrow is None or UNKNOWN, so
             the refusal fires as E3045; plain UNKNOWN for SELF with no receiver, a PARAM
             index outside the arguments, RECV_OR_ARGS with nothing to root, or an unknown kind.
    Errors:  never.
    """
    # THE CALLEE IS THE GAP — no summary, or a summary that is itself UNKNOWN. Marked
    # `cause="callee"` so the firing step reports E3045 (the verdict rests on a callee
    # it could not read) rather than E3046 (the walk lost the owner in this frame).
    if callee_borrow is None:
        return _UNKNOWN_CALLEE
    kind = getattr(callee_borrow, "kind", None)

    if kind in (None, "UNKNOWN"):
        return _UNKNOWN_CALLEE
    if kind == "NONE":
        return Origin("NONE")  # an owned return borrows nothing
    if kind == "DANGLING":
        return Origin("DANGLING")  # already decided; propagate the finding
    if kind == "TYPE_PARAM":
        return Origin("TYPE_PARAM")  # N1 — nothing to follow YET, not a failure

    if kind == "LOCAL":
        # The callee returns a borrow of ITS OWN frame local. There is nothing in the
        # caller to translate it to — the storage is gone by the time the caller
        # holds the result. This is `leak()`, and it is a finding about the CALLEE
        # reported at the call site.
        return Origin("DANGLING", callee_borrow.name)

    if kind == "SELF":
        recv = getattr(call, "recv", None)
        if recv is None:
            return _UNKNOWN
        return root_origin(recv, caller_params)

    if kind == "PARAM":
        idx = getattr(callee_borrow, "index", None)
        args = getattr(call, "args", ()) or ()
        if idx is None or idx < 0 or idx >= len(args):
            return _UNKNOWN
        return root_origin(args[idx], caller_params)

    if kind == "RECV_OR_ARGS":
        # THE CALLEE COULD NOT BE RESOLVED, AND IT STILL DOES NOT NEED TO BE.
        #
        # `equals(Dictionary other)` iterates `other->iterator()` and binds
        # `b_key =@ $RETURNED`. `other` is a PARAM typed as the INTERFACE, so the
        # implementation is the caller's choice and no hop inside this module can
        # name it. That is a fact about the RECEIVER's type, not about what the
        # result borrows — and the second question is answerable without the first.
        #
        # A callee can reach storage through exactly two doors: its RECEIVER and its
        # ARGUMENTS. Envzn has no globals and no statics (the four singletons are
        # namespace-scope and static-lifetime, so a borrow of one is safe under any
        # reading). The remaining possibilities — a borrow of its own frame local, or
        # of something it freshly allocated — are dangles, and they are caught where
        # they are committed: the callee's OWN return site roots to LOCAL and is
        # reported there. This is the compositional half of a whole-program walk, and
        # it is why assuming it here is sound rather than optimistic.
        #
        # WORST OF THE SET, not the receiver alone: if the receiver is SELF but an
        # argument is a frame local, the result may borrow the local.
        srcs = [getattr(call, "recv", None), *(getattr(call, "args", ()) or ())]
        best = None
        for s in srcs:
            if s is None:
                continue
            o = root_origin(s, caller_params)
            if best is None or _rank(o.kind) < _rank(best.kind):
                best = o
        return best or _UNKNOWN

    return _UNKNOWN


def follow_calls(origin, resolve, reroot, max_hops=None) -> Origin:
    """Does:    follows a rooted CALL through its callee's summary, and keeps following while
             the answer roots, through this body's locals, to another CALL: `st =@
             c->storeRef()` then `offs =@ st->offsets()` is two calls deep, and the
             first answer (`st`) is an alias whose own definition is the second call.
    When:    return_borrow, rooting a RETURN value; refwalk._origin_for, rooting a site.
    Expects: origin: an Origin, followed only when its kind is CALL. resolve: a function
             taking an IrCall to its Origin in the caller's frame (resolve_call over the
             callee's summary). reroot: a function taking a local's name to its Origin
             rooted through the body's locals. max_hops: the call budget, or None for
             _MAX_HOPS.
    Returns: the first Origin that is not a CALL; a LOCAL with a name that `resolve` hands
             back is rooted through `reroot` before it is judged.
    Mutates: nothing.
    Fails:   returns the last CALL when the budget runs out (a cycle of aliases does):
             return_borrow counts it UNKNOWN, and disposition.decide refuses it as
             unrooted (CANNOT_DECIDE, E3046), never a guess.
    Errors:  none of its own; an error from `resolve` or `reroot` propagates.
    """
    budget = _MAX_HOPS if max_hops is None else max_hops
    o = origin
    while o.kind == "CALL" and budget > 0:
        budget -= 1
        o = resolve(o.call)
        if o.kind == "LOCAL" and o.name:
            o = reroot(o.name)
    return o


def _rank(kind) -> int:
    """Does:    ranks an origin kind by severity: lower is worse.
    When:    resolve_call, choosing the worst root among a RECV_OR_ARGS call's receiver and
             arguments.
    Expects: kind: an Origin kind string.
    Returns: its index in this module's `_SEVERITY`; -1, the worst, for a kind not listed
             (CALL among them).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _SEVERITY.index(kind) if kind in _SEVERITY else -1


#: Worst-first. A method is as dangerous as its worst return path, so a conflict
#: resolves to the more severe verdict rather than to an average. UNKNOWN outranks
#: the safe answers because an undecided path is not a decided-safe one.
_SEVERITY = ("LOCAL", "UNKNOWN", "PARAM", "SELF", "NONE")


def _is_status(expr) -> bool:
    """Does:    tells whether a returned expression is the STATUS arm of a pipe-XOR return.
    When:    return_borrow, to skip the STATUS half of a `(REFERENCE T | STATUS)` method.
    Expects: expr: the IrReturn's value.
    Returns: True for an IrStatusLit, or an expression typed STATUS (the peeled node's type,
             else the expression's own); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind
    from ..escape_flow import _peel

    e = _peel(expr)
    if type(e).__name__ == "IrStatusLit":
        return True
    t = getattr(e, "type", None) or getattr(expr, "type", None)
    return getattr(t, "kind", None) is TypeKind.STATUS


def return_borrow(
    cfg, param_names=(), ref_return: bool = False, pipes=None, resolve=None
) -> Origin:
    """Does:    finds what a method's RETURN borrows, in the method's own vocabulary.
    When:    refwalk.method_summaries, building each method's summary; refwalk._decide_one,
             deciding a RETURN site; also the callresolve tests.
    Expects: cfg: the method's IrCfg, read only when ref_return is True. param_names: its
             parameter names. ref_return: True when the SIGNATURE returns a reference.
             pipes: the body's pipe_producers map, or None. resolve: a function taking a
             rooted CALL to its translated Origin, or None.
    Returns: NONE when the signature returns no reference or no value-carrying non-STATUS
             RETURN exists; otherwise the worst Origin over every such RETURN, in the
             order DANGLING, LOCAL, UNKNOWN, PARAM, SELF, TYPE_PARAM, NONE. A CALL answer is
             handed to `resolve` through follow_calls: a LOCAL it hands back is rooted
             again through this body's locals, and a CALL that lands on is asked in turn.
    Mutates: nothing.
    Fails:   a CALL still unrooted after follow_calls, or any kind that order does not
             name, counts as UNKNOWN on its path, never as absent.
    Errors:  none of its own; an error from `resolve` propagates.

    `ref_return` comes from the SIGNATURE, and asking there rather than at the
    expression is deliberate: `Array.subscript` returns `(REFERENCE T, STATUS)`, and
    58 of the kernel's 107 stamped ref-return sites are the STATUS half. A method
    whose signature hands out no reference borrows nothing, whatever its returns
    happen to look like.

    The answer is phrased in the CALLEE's vocabulary — SELF, or PARAM i — so a
    dependency can state it with no knowledge of any caller. `resolve_call`
    translates it at each call site.
    """
    if not ref_return:
        return Origin("NONE")

    from ...evir import nodes as ir

    seen: list = []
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
    for b in cfg.blocks.values():
        for s in b.stmts:
            if not isinstance(s, ir.IrReturn):
                continue
            v = getattr(s, "value", None)
            if v is None:
                continue
            # SKIP THE STATUS HALF. A pipe-XOR method returns `(REFERENCE T | STATUS)`
            # and BOTH arms are `IrReturn`s. Rooting the STATUS one yields UNKNOWN,
            # which outranks the real answer and buried 47 of 62 ref-returning
            # methods — `Array.subscript`, `peekLast`, `ArrayIterator.next`.
            #
            # This is the THIRD time this distinction has bitten in this workstream:
            # the site index stamps 107 ref-returns where only 45 are reference-typed
            # (58 STATUS halves), `classify_cfg_ref_returns` had to be corrected for
            # it, and now this. The signature says a reference is returned SOMEWHERE;
            # only the expression says which arm carries it.
            if _is_status(v):
                continue
            o = _root_local(v, param_names, lets, writes, frozenset(), pipes)
            # A RETURN rooted to a CALL needs the callee asked, exactly as a rebind
            # does. Without `resolve` this stopped at CALL and fell through to
            # UNKNOWN — 12 sites (`Deque.peekFront`, `ChainedHashDictionary.lookup`,
            # every `peek`) whose answers were already sitting in the summaries.
            if o.kind == "CALL" and resolve is not None:
                # RE-ROOT WHAT THE CALLEE HANDED BACK. `resolve_call` translates the
                # callee's SELF into the RECEIVER EXPRESSION — for
                # `ChainedHashDictionary.lookup` that is `b`, and `b =@ .buckets[idx]`
                # is the dictionary's own storage. Left as `LOCAL b` the summary says
                # "borrows a frame local", which reads as a dangling return; rooted,
                # it says SELF, which is the truth.
                o = follow_calls(
                    o,
                    resolve,
                    lambda name: _root_local(
                        ir.IrVarRef(name=name, binding=ir.Binding.LOCAL),
                        param_names,
                        lets,
                        writes,
                        frozenset(),
                        pipes,
                    ),
                )
            seen.append(o)

    if not seen:
        return Origin("NONE")
    # EVERY RETURN PATH COUNTS. A CALL still standing after follow_calls is unrooted,
    # so it reads UNKNOWN, and so does any kind no list names. Every kind that carries
    # a refusal (DANGLING, LOCAL, UNKNOWN) or an obligation on the caller (PARAM, SELF)
    # ranks above TYPE_PARAM, which the disposition accepts as BY_DESIGN; none of them
    # may be passed over for an accepted kind on another path.
    order = ("DANGLING", "LOCAL", "UNKNOWN", "PARAM", "SELF", "TYPE_PARAM", "NONE")
    ranked = [o if o.kind in order else _UNKNOWN for o in seen]
    for k in order:
        for o in ranked:
            if o.kind == k:
                return o
    return _UNKNOWN


#: How far the walk will follow a delegation chain before giving up.
#:
#: FIFTEEN, NOT ONE. A single hop is a trap set for whoever adds
#: the next layer of indirection: it works until it silently does not. The real chain
#: in this kernel is already three deep —
#:
#:     Set.iterator -> Dictionary.iterator -> ChainedHashDictionary.iterator -> CREATE
#:
#: because `Set.iterator()` is `RETURN (.data->iterator())` and `.data` is ITSELF an
#: interface. A budget is still needed, because a chain can cycle; what matters is
#: that exhausting it returns None — a refusal — rather than a guess.
_MAX_HOPS = 15


def _returns_concrete(
    cfg, lookup, hops: int, fields=None, owner: "str | None" = None
) -> "str | None":
    """Does:    finds the concrete class a method's RETURN produces, following delegations.
    When:    _through_call, on the callee's body and on the field implementation's body.
    Expects: cfg: the method's IrCfg, or None. lookup: `(class, method) -> IrCfg or None`.
             hops: the delegation budget left. fields: `(class, field) -> class name or None`,
             or None. owner: the class whose body this is, or None.
    Returns: the class of the first RETURN that CREATEs one or is typed as a concrete class,
             or that returns a call _through_call resolves; None otherwise.
    Mutates: nothing.
    Fails:   returns None for no CFG, an exhausted budget, or no readable RETURN.
    Errors:  none of its own; an error from `lookup` or `fields` propagates.

    Three shapes: it CREATEs the class (done), it returns another call (recurse), or
    it returns something this walk cannot read (None).
    """
    if cfg is None or hops <= 0:
        return None
    ir = _ir()
    from ..escape_flow import _peel

    for b in cfg.blocks.values():
        for s in b.stmts:
            if not isinstance(s, ir.IrReturn):
                continue
            v = _peel(getattr(s, "value", None))
            if isinstance(v, ir.IrCreate):
                return getattr(getattr(v, "cls", None), "name", None)
            nm = _class_name(getattr(v, "type", None))
            if nm is not None:
                return nm
            if isinstance(v, ir.IrCall) and lookup is not None:
                got = _through_call(v, lookup, hops - 1, fields, owner)
                if got is not None:
                    return got
    return None


def _through_call(call, lookup, hops, fields, owner) -> "str | None":
    """Does:    finds the concrete class a CALL ultimately yields: through the callee's body, else
             through the field the call is made on.
    When:    _returns_concrete, for a returned call; concrete_receiver, for a receiver that a
             call initializes.
    Expects: call: the IrCall. lookup: `(class, method) -> IrCfg or None`. hops: the budget
             left. fields: `(class, field) -> class name or None`, or None. owner: the class
             whose body holds the call, or None.
    Returns: the class name, or None.
    Mutates: nothing.
    Fails:   returns None with no budget left, or when neither the callee's body nor the
             receiving field's implementation names a class.
    Errors:  none of its own; an error from `lookup` or `fields` propagates.

    TWO WAYS IN, and the second is not a fallback for the first failing generally: it
    is the answer whenever the callee's owner is an INTERFACE, which is body-less by
    construction. `.objectValue->iterator()` names `Dictionary.iterator`; there is no
    body to follow, and the implementation is whatever the INITs put in the field.

    THE FIELD BELONGS TO THE CLASS WHOSE BODY THIS IS — `owner` — not to the callee's
    declaring class. `.data->iterator()` inside `Set.iterator` has callee owner
    `Dictionary` (the interface) while the field `data` is `Set`'s.
    """
    if hops <= 0:
        return None
    mid = getattr(call, "callee", None)
    cn = getattr(getattr(mid, "owner", None), "name", None)
    mn = getattr(mid, "name", None) or "INIT"
    got = _returns_concrete(lookup(cn, mn), lookup, hops, fields, cn)
    if got is not None:
        return got
    fld = _self_field_name(_peel_recv(getattr(call, "recv", None)), _ir())
    if fld is not None and fields is not None and owner is not None:
        impl = fields(owner, fld)
        if impl is not None:
            return _returns_concrete(lookup(impl, mn), lookup, hops, fields, impl)
    return None


def _self_field_name(expr, ir) -> "str | None":
    """Does:    names the field when an expression reads one of the receiver's own fields
             (`.data` -> "data").
    When:    _through_call, concrete_receiver and _arg_impl, before asking for a field's
             implementation.
    Expects: expr: a peeled IR expression, or None. ir: the evir nodes module.
    Returns: the field name for a SELF_FIELD variable or a field read on `self`; None
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(expr, ir.IrVarRef) and expr.binding == ir.Binding.SELF_FIELD:
        return expr.name
    if isinstance(expr, ir.IrFieldRead):
        obj = _peel_recv(getattr(expr, "obj", None))
        if isinstance(obj, ir.IrSelf):
            return getattr(expr, "name", None) or getattr(expr, "field", None)
    return None


def concrete_receiver(
    call, cfg, lookup=None, max_hops: int = _MAX_HOPS, fields=None, owner: "str | None" = None
) -> "str | None":
    """Does:    finds the CONCRETE class of a call's receiver from the binding that produced it.
    When:    refwalk._callee_borrow, when the callee is a body-less interface method.
    Expects: call: the IrCall. cfg: the calling method's IrCfg, or None. lookup:
             `(class, method) -> IrCfg or None`, or None. max_hops: the delegation budget.
             fields: `(class, field) -> class name or None`, or None. owner: the calling
             class, or None.
    Returns: for a self-field receiver, the field's implementation when `fields` names one;
             otherwise, over the statements binding the receiver's name, the first class an
             initializer's type, else a declared type, names; a binding from a call (with
             `lookup` given) ends the search with what _through_call finds for it.
    Mutates: nothing.
    Fails:   returns None when no binding is visible (a genuinely dynamic handle), when
             there is no CFG, or when the binding names no class: a refusal.
    Errors:  none of its own; an error from `lookup` or `fields` propagates.

    RESOLVE, DO NOT INFER. An interface method is a body-less
    declaration — `ReferenceIterator.next()` — so asking the interface yields nothing
    and 24 of the corpus's sites ended UNKNOWN there.

    The tempting shortcut was to JOIN the answers of every implementer, because in
    this kernel they all agree (every iterator returns SELF). That is inference from a
    coincidence: unsound the moment one implementer differs, and unnecessary, because
    THE RULING has lens lowering removing the vtable — the concrete type is meant to
    be determinable, and `build_ir` already stamps it:

        LET 'iter' declared type = ReferenceIterator (INTERFACE)
              init type = LinkedListIterator            <- the implementation

    So the receiver's BINDING names which implementation to ask. The declared type is
    the interface; the INITIALIZER's type is the class.
    """
    recv = _peel_recv(getattr(call, "recv", None))

    # A SELF-FIELD receiver has no local binding to find. `.objectValue->lookup(key)`
    # calls through a field declared as the `Dictionary` INTERFACE; the implementation
    # is whatever the INITs construct into it. Searching for a binding found nothing
    # and left five sites undecided while the field hop that answers them existed.
    fld = _self_field_name(recv, _ir())
    if fld is not None and fields is not None and owner is not None:
        got = fields(owner, fld)
        if got is not None:
            return got

    name = getattr(recv, "name", None)
    if not name or cfg is None:
        return None
    for b in cfg.blocks.values():
        for s in b.stmts:
            if not isinstance(s, (_ir().IrLet, _ir().IrAssign)):
                continue
            if getattr(s, "name", None) != name:
                continue
            init = getattr(s, "init", None) or getattr(s, "value", None)
            # The initializer first: it carries the concrete class when the declared
            # type is an interface. Fall back to the declared type when it is already
            # a class — a concrete binding needs no resolution.
            for ty in (getattr(init, "type", None), getattr(s, "type", None)):
                nm = _class_name(ty)
                if nm is not None:
                    return nm
            # The binding is an INTERFACE handle produced by a call. Follow that
            # call's body to whatever concrete class it ultimately constructs —
            # `Set.iterator()` delegates twice before anything is CREATEd.
            if isinstance(init, _ir().IrCall) and lookup is not None:
                return _through_call(init, lookup, max_hops, fields, owner)
    return None


def resolve_in_hierarchy(class_name, method_name, lookup, parent_of, max_depth=15):
    """Does:    finds a method's body, or summary, on a class or its nearest ANCESTOR that has one.
    When:    refwalk.method_summaries and refwalk._callee_borrow (summaries), and refwalk.walk's
             `_lookup` (bodies).
    Expects: class_name: where to start, or None. method_name: the method. lookup:
             `(class, method) -> answer or None`. parent_of: `class -> parent name or None`.
             max_depth: the most classes to try.
    Returns: the first non-None `lookup` answer walking up the EXTENDS chain, nearest first.
    Mutates: nothing.
    Fails:   returns None when the chain ends, revisits a class, or runs past max_depth.
    Errors:  none of its own; an error from `lookup` or `parent_of` propagates.

    `Queue EXTENDS Stack[T]`, and `Queue.peek()` calls `peekFirst()` whose body is
    declared on `Stack`. The call carries no receiver expression — it is an implicit
    self call — so `concrete_receiver` has nothing to resolve, and a lookup keyed on
    the callee's owner simply misses. The walk refused two real sites for want of
    walking one `EXTENDS` edge.

    THE CHAIN IS WALKED, NOT GUESSED. `peekFirst` is declared on THREE kernel classes
    (LinkedList, Stack, SortedList), so a name-only fallback would attach one class's
    lifetime facts to another class's call — a confident, wrong verdict, which is the
    failure mode this whole walk exists to avoid.

    NEAREST WINS, so an OVERRIDE is preferred over the body it overrides: `Queue.peek`
    is FIFO and `Stack.peek` is LIFO, and binding the parent's would be the wrong
    method outright.
    """
    seen: set = set()
    cur = class_name
    for _ in range(max_depth):
        if cur is None or cur in seen:
            return None
        seen.add(cur)
        got = lookup(cur, method_name)
        if got is not None:
            return got
        cur = parent_of(cur)
    return None


def _ir():
    """Does:    imports and hands back the evir nodes module.
    When:    the helpers in this module that test node types, importing late.
    Expects: nothing.
    Returns: the `compiler.evir.nodes` module.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from ...evir import nodes as ir

    return ir


def _peel_recv(expr):
    """Does:    strips the wrappers off an expression with escape_flow's `_peel`, allowing None.
    When:    _through_call, concrete_receiver, field_impl_from_inits, the construction-site
             helpers, and refwalk._callee_borrow, reading a receiver's stamped type.
    Expects: expr: an IR expression, or None.
    Returns: the peeled expression, or None for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from ..escape_flow import _peel

    return _peel(expr) if expr is not None else None


def _class_name(t) -> "str | None":
    """Does:    names the class a resolved type denotes, when it is a concrete class.
    When:    _returns_concrete and concrete_receiver.
    Expects: t: a ResolvedType, or None.
    Returns: the class declaration's name for a CLASS type; None for None, any other kind,
             or a type with no declaration.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind

    if t is None or getattr(t, "kind", None) is not TypeKind.CLASS:
        return None
    return getattr(getattr(t, "decl", None), "name", None)


def field_impl_from_inits(init_bodies, field_name: str) -> "str | None":
    """Does:    finds the concrete class a field is CONSTRUCTED with, across every INIT.
    When:    refwalk.walk's `_fields`, hop 3, before trying construction sites.
    Expects: init_bodies: the class's INIT bodies, each a statement sequence or None.
             field_name: the self field.
    Returns: the one class every `.field := CREATE X(...)` names.
    Mutates: nothing.
    Fails:   returns None when no INIT CREATEs into the field, or when INITs name different
             classes: a refusal.
    Errors:  never.

    THE THIRD HOP KIND. Following a delegation through method returns stops dead at
    `Set.iterator()`, which is `RETURN (.data->iterator())` — because `.data` is
    declared as the INTERFACE:

        INTERNAL Dictionary[V, int64, H] data          <- declared
        .data := CREATE ChainedHashDictionary[...]()   <- constructed

    Three kinds of hop reach an implementation, and a chain can need all three: a
    LOCAL's binding, a METHOD's return, and a FIELD's construction.

    DISAGREEMENT IS A REFUSAL. `Set` has two INITs and both CREATE the same class, so
    the answer is unambiguous — but if they differed, picking one would attach a
    lifetime fact to whichever implementation happened to be written first. None is
    the honest answer, and None is a refusal.
    """
    ir = _ir()
    found: set = set()
    for body in init_bodies or ():
        for s in body or ():
            for nd in _iter(s):
                if not (
                    isinstance(nd, ir.IrAssign)
                    and getattr(nd, "self_root", False)
                    and getattr(nd, "name", None) == field_name
                ):
                    continue
                v = _peel_recv(getattr(nd, "value", None))
                if isinstance(v, ir.IrCreate):
                    nm = getattr(getattr(v, "cls", None), "name", None)
                    if nm:
                        found.add(nm)
    return found.pop() if len(found) == 1 else None


SELFREF = "<self>"
"""A resolution that re-entered the question it was asked. NOT a failure.

`DataValue.clone()` does `Dictionary oc := .objectValue->clone()` then
`CREATE DataValue(oc)`. The class of `oc` is DEFINITIONALLY the class of
`.objectValue` — the very field being resolved — so that site constrains nothing
beyond what is already being computed. Treating it as UNKNOWN would refuse; treating
it as agreeing with whatever answer emerges would be inference. It contributes
nothing, which is the honest third option.
"""


def field_impl_via_construction(
    class_name: str, field_name: str, inits, sites, resolve_field=None
) -> "str | None":
    """Does:    finds the concrete class of a field an INIT fills from a parameter, by reading
             what the construction sites pass in that position.
    When:    refwalk.walk's `_fields`, hop 4, when hop 3 found nothing.
    Expects: class_name, field_name: the class and its field (class_name is not read).
             inits: `[(param_names, param_types, body)]`, one per INIT. sites:
             `[(owner_class, args, enclosing_body)]` for every CREATE of the class, or None.
             resolve_field: `(class, field) -> class name, SELFREF or None`, or None.
    Returns: the one class every attributed site supplies, a SELFREF answer contributing
             nothing.
    Mutates: nothing.
    Fails:   returns None when an attributed site cannot be resolved, when sites name
             different classes, or when no site is attributed.
    Errors:  none of its own; an error from `resolve_field` propagates.

    THE FOURTH HOP KIND — a field supplied by a CONSTRUCTION SITE.

    Hop 3 asks what a class's own INITs CREATE into a field. `DataValue.objectValue`
    is never created:

        INTERNAL Dictionary[String, DataValue, H] objectValue   <- the INTERFACE
        .objectValue := entries                                 <- from an INIT PARAM

    so hop 3 stops, and the first read of that was "the implementation is chosen by a
    caller, therefore undecidable here". IT IS NOT UNDECIDABLE — the concrete class is
    still on a node, one hop further out, at the site that constructs the object:

        DataValueFrame.ev:26   .entries := CREATE ChainedHashDictionary[...]()
        DataValueFrame.ev:68   DataValue dv := CREATE DataValue(.entries)

    RESOLVE, DO NOT INFER: nothing here consults what the five `Dictionary`
    implementers have in common.

    ATTRIBUTION BY THE ARGUMENT'S STAMPED TYPE, and it is load-bearing. `DataValue`
    has SIX INITs and fourteen construction sites, every arity-1 one of them landing
    on position 0 — `boolValue`, `numberValue`, `items`, `entries`. Pooled, they
    "disagree" and the hop refuses for a reason that is pure bookkeeping. The
    argument type (`Array` vs `Dictionary` vs `boolean`) is on the node and says which
    INIT each site is calling.

    TWO WAYS TO REFUSE, kept apart: attributed sites that name DIFFERENT classes
    (a genuine disagreement), and an attributed site that cannot be resolved at all
    (silence, which under THE RULING is not permission).
    """
    ir = _ir()
    found: set = set()
    for params, ptypes, body in inits or ():
        for s in body or ():
            for nd in _iter(s):
                if not (
                    isinstance(nd, ir.IrAssign)
                    and getattr(nd, "self_root", False)
                    and getattr(nd, "name", None) == field_name
                ):
                    continue
                v = _peel_recv(getattr(nd, "value", None))
                if not (isinstance(v, ir.IrVarRef) and v.name in (params or ())):
                    continue
                idx = list(params).index(v.name)
                want = _decl_name(ptypes[idx]) if idx < len(ptypes or ()) else None
                for owner, args, sbody in sites or ():
                    if idx >= len(args or ()):
                        continue  # arity disagreement — never guess position 0
                    a = _peel_recv(args[idx])
                    if want is not None and _decl_name(getattr(a, "type", None)) != want:
                        continue  # a different INIT's site
                    nm = _arg_impl(a, owner, sbody, resolve_field, ir)
                    if nm is SELFREF:
                        continue
                    if nm is None:
                        return None  # attributed and unresolved — refuse
                    found.add(nm)
    return found.pop() if len(found) == 1 else None


def _arg_impl(a, owner, body, resolve_field, ir) -> "str | None":
    """Does:    finds the concrete class of one construction ARGUMENT.
    When:    field_impl_via_construction, for each attributed site.
    Expects: a: the peeled argument. owner: the class whose body holds the site. body: that
             enclosing body. resolve_field: `(class, field) -> class name, SELFREF or None`,
             or None. ir: the evir nodes module.
    Returns: the CREATEd class; for a self field, what resolve_field answers for it; for a
             local, the class its binding CREATEs, or what resolve_field answers for the
             self field a call binding it is made on.
    Mutates: nothing.
    Fails:   returns None when none of those shapes applies or resolve_field is None.
    Errors:  none of its own; an error from `resolve_field` propagates.
    """
    if isinstance(a, ir.IrCreate):
        return getattr(getattr(a, "cls", None), "name", None)
    fld = _self_field_name(a, ir)
    if fld is not None and resolve_field is not None:
        return resolve_field(owner, fld)
    # A LOCAL: read its binding. `oc := .objectValue->clone()` names the field whose
    # implementation the clone inherits.
    nm = getattr(a, "name", None)
    if nm and resolve_field is not None:
        for s in body or ():
            for nd in _iter(s):
                if not (
                    isinstance(nd, (ir.IrLet, ir.IrAssign)) and getattr(nd, "name", None) == nm
                ):
                    continue
                init = getattr(nd, "init", None) or getattr(nd, "value", None)
                init = _peel_recv(init)
                if isinstance(init, ir.IrCreate):
                    return getattr(getattr(init, "cls", None), "name", None)
                if isinstance(init, ir.IrCall):
                    f2 = _self_field_name(_peel_recv(getattr(init, "recv", None)), ir)
                    if f2 is not None:
                        return resolve_field(owner, f2)
    return None


def _decl_name(t) -> "str | None":
    """Does:    names a type's declaration.
    When:    field_impl_via_construction, matching a site's argument type to an INIT
             parameter type.
    Expects: t: a ResolvedType, or None.
    Returns: the declaration's name, or None when there is no type or no declaration.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(getattr(t, "decl", None), "name", None)


def construction_sites(module) -> dict:
    """Does:    indexes every CREATE in a module by the class it constructs.
    When:    refwalk.walk, for the root module and each dependency, before hop 4 runs.
    Expects: module: an IrModule, whose classes' INITs and methods are read.
    Returns: `{class name: [(owner class, args tuple, enclosing body)]}`, empty when the
             module has no CREATE.
    Mutates: nothing.
    Fails:   never; a CREATE whose class has no name is left out.
    Errors:  never.

    Keyed by the class being CONSTRUCTED; `owner` is the class whose body holds the
    site, which is what lets a field-read argument be resolved against the right
    class. The body travels with it so a LOCAL argument can be rooted to its binding
    — `CREATE DataValue(oc)` says nothing until `oc`'s own `:=` is read.
    """
    ir = _ir()
    out: dict = {}
    for cl in getattr(module, "classes", ()) or ():
        cn = getattr(getattr(cl, "id", None), "name", None)
        members = (
            [getattr(cl, "init", None)]
            + list(getattr(cl, "extra_inits", ()) or [])
            + list(getattr(cl, "methods", ()) or [])
        )
        for d in members:
            if d is None:
                continue
            for s in getattr(d, "body", ()) or ():
                for nd in _iter(s):
                    if isinstance(nd, ir.IrCreate):
                        nm = getattr(getattr(nd, "cls", None), "name", None)
                        if nm:
                            out.setdefault(nm, []).append(
                                (
                                    cn,
                                    tuple(getattr(nd, "args", ()) or ()),
                                    getattr(d, "body", ()) or (),
                                )
                            )
    return out


def _iter(node):
    """Does:    walks every IR node under a node, with ir_walker's iter_nodes.
    When:    field_impl_from_inits, field_impl_via_construction, _arg_impl and
             construction_sites.
    Expects: node: an IR statement or expression.
    Returns: the iterator iter_nodes yields.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.evir.ir_walker import iter_nodes

    return iter_nodes(node)
