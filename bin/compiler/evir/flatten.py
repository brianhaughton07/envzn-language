# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/flatten.py — the flat form of a class, read off the EvIR.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# LENS_LOWERING_DESIGN.md §2.4, Phase 3 step 3. A concrete class lowers to one
# struct holding its whole EXTENDS chain: every field, base-first, after the tag;
# every method of the chain, each resolved to its most-derived body; and its
# construction as a chain of INIT calls, root first, ending in its own INIT. A
# parent body an override replaces is dropped unless the override SUPER-calls it,
# when it is kept as a helper. These are decisions, so they live here, beside
# `lens.py`, for every backend to read; the emitter only renders them.
#
# A parent may live in another module: its IR comes from that module's sidecar
# (X22), so `classes` is the world the caller can see, keyed by class symbol.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from compiler.common.method_symbol import type_owner_symbol, type_symbol

from . import nodes as ir
from .ir_walker import iter_nodes


@dataclass(frozen=True)
class FlatMethod:
    """A method body of the flat class: the class that declares it, and it."""

    owner: str
    method: ir.IrMethod


@dataclass(frozen=True)
class InitLink:
    """One call of the INIT chain: the class whose INIT runs, and that INIT
    (None for a class that declares none). `implicit` marks the call an INIT
    with no written SUPER makes to its parent's no-argument INIT (I.K.v(b))."""

    owner: str
    init: ir.IrInit | None
    implicit: bool = False


def _symbol(c: ir.IrClass) -> str:
    """Does:    names a class by its symbol, the key `classes` is indexed by.
    When:    everywhere in this module a class is keyed: _parent, _target_init, FlatPlan.init_chain
             and flat_plan.
    Expects: c: an IR class.
    Returns: `c.symbol`, or the owner symbol of `c.id` when the class carries none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return c.symbol or type_owner_symbol(c.id)


def _key(m) -> tuple:
    """Does:    names a method's slot: its name and its parameters' type symbols.
    When:    flat_plan, to find which body wins each slot and which body a SUPER call binds to.
    Expects: m: an IR method.
    Returns: the tuple (name, parameter type symbols). An override fills its parent's slot; a
             covariant return does not change it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (m.name, tuple(type_symbol(p.type) for p in m.params))


def _parent(c: ir.IrClass, classes: Mapping[str, ir.IrClass]) -> ir.IrClass | None:
    """Does:    finds the class `c` EXTENDS.
    When:    flat_plan, climbing the chain from `cls` to its root.
    Expects: c: an IR class. classes: every class the chain can reach, keyed by symbol.
    Returns: the parent IrClass; None when `c` extends nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  KeyError when the parent's symbol is not in `classes`: the caller handed in a world
             missing part of the chain.
    """
    er = c.extends_resolved
    if not er:
        return None
    sym = type_symbol(er[0])
    parent = classes.get(sym)
    if parent is None:
        raise KeyError(f"{_symbol(c)}: parent {sym} is not in the world")
    return parent


def _super_init(init: ir.IrInit | None) -> ir.IrSuperInit | None:
    """Does:    finds the SUPER call in an INIT body.
    When:    FlatPlan.init_chain, at each link, to learn which parent INIT the current one calls.
    Expects: init: an IR INIT, or None.
    Returns: the first IrSuperInit among the body's top-level statements; None when there is none or
             `init` is None.
    Mutates: nothing.
    Fails:   None when no SUPER is written; _target_init reads that as the implicit SUPER().
    Errors:  never.
    """
    for st in init.body if init is not None else ():
        if isinstance(st, ir.IrSuperInit):
            return st
    return None


def _inits(c: ir.IrClass) -> list:
    """Does:    lists a class's INITs: the primary and the extra overloads.
    When:    _target_init.
    Expects: c: an IR class.
    Returns: the declared INITs, primary first; empty when the class declares none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [i for i in (c.init, *c.extra_inits) if i is not None]


def _target_init(parent: ir.IrClass, sup: ir.IrSuperInit | None) -> tuple:
    """Does:    picks the parent INIT a child INIT calls, and whether the call is implicit.
    When:    FlatPlan.init_chain, at each link of the chain.
    Expects: parent: the parent IR class. sup: the child INIT's SUPER call, or None.
    Returns: (the INIT, implicit). With no SUPER, an implicit one, or a SUPER with no arguments and
             no resolved target, it is the parent's zero-parameter INIT (None when it has none),
             implicit only when no SUPER was written or it is marked implicit. Otherwise it is the
             INIT whose parameter types match SUPER's resolved target, not implicit.
    Mutates: nothing.
    Fails:   None for the INIT when the parent has no zero-parameter INIT.
    Errors:  LookupError when no parent INIT matches SUPER's resolved target, or SUPER has arguments
             but no resolved target.
    """
    inits = _inits(parent)
    if sup is None or sup.implicit or (not sup.args and sup.target is None):
        zero = next((i for i in inits if not i.params), None)
        return zero, sup is None or sup.implicit
    if sup.target is not None:
        want = tuple(type_symbol(t) for t in sup.target.params)
        for i in inits:
            if tuple(type_symbol(p.type) for p in i.params) == want:
                return i, False
    raise LookupError(f"{_symbol(parent)}: no INIT matches SUPER's resolved target")


def has_free_functions(c) -> bool:
    """Does:    decides whether class `c` lowers its methods to free functions taking `_self`
             (§2.4).
    When:    the C++ emitter: decl_class.py, call_free.py and call_core.py.
    Expects: c: any value; an IR class is the meaningful case.
    Returns: True for an IrClass with no type parameters; False for a generic class not yet
             instantiated, whose body is a C++ template whose members instantiate where they are
             used, and for anything that is not an IrClass.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A decision about the class, so it lives here with the rest of its flat form;
    backends read it.
    """
    return isinstance(c, ir.IrClass) and not c.type_params


@dataclass(frozen=True)
class FlatPlan:
    cls: ir.IrClass
    chain: tuple[ir.IrClass, ...]  # root first, ending in `cls`
    fields: tuple[tuple[str, ir.IrField], ...]  # (owner, field), base-first
    methods: tuple[FlatMethod, ...]  # one per slot, most-derived body
    super_helpers: tuple[FlatMethod, ...]  # parent bodies an override SUPER-calls
    dropped: tuple[FlatMethod, ...]  # parent bodies replaced and not called

    def init_chain(self, init: ir.IrInit | None) -> tuple[InitLink, ...]:
        """Does:    lists the INIT calls a CREATE through `init` makes, root first: each class's
                 INIT names its parent's through SUPER (or the implicit SUPER()).
        When:    the C++ emitter's `emit_init_chain` (cxx_emit/emitter/decl_init.py). Also
                 tests/test_flatten_plan.py.
        Expects: init: the flat class's own INIT the CREATE calls, or None.
        Returns: one InitLink per class of the chain, root first, ending with `init` on the flat
                 class. A link's `init` is None for a class with no matching zero-parameter INIT.
        Mutates: nothing.
        Fails:   a None INIT in a link, as above.
        Errors:  LookupError from _target_init when a SUPER names no parent INIT.
        """
        links = [InitLink(_symbol(self.cls), init)]
        current = init
        for child, parent in zip(reversed(self.chain), reversed(self.chain[:-1])):
            nxt, implicit = _target_init(parent, _super_init(current))
            links.append(InitLink(_symbol(parent), nxt, implicit))
            current = nxt
        return tuple(reversed(links))


def flat_plan(cls: ir.IrClass, classes: Mapping[str, ir.IrClass]) -> FlatPlan:
    """Does:    builds the flat form of `cls` (§2.4): its chain, fields, one body per method slot,
             and the parent bodies kept as SUPER helpers or dropped.
    When:    the C++ emitter's decl_init.py (`_chain_index`, `emit_init_chain`, `cleanup_levels`)
             and call_core.py. Also tests/test_flatten_plan.py.
    Expects: cls: the IR class. classes: a class symbol mapped to its IR for every class `cls`'s
             chain can reach, its own module's and its dependencies'.
    Returns: a FlatPlan: the chain root first; the fields base-first, each with its owner; the
             most-derived body per slot; the replaced bodies some body SUPER-calls (helpers); and
             the replaced bodies none does (dropped).
    Mutates: nothing.
    Fails:   never.
    Errors:  KeyError from _parent when a class of the chain is not in `classes`.
    """
    chain = [cls]
    while (p := _parent(chain[-1], classes)) is not None:
        chain.append(p)
    chain.reverse()  # root first
    fields = tuple((_symbol(c), f) for c in chain for f in c.fields)

    # The most-derived body per slot: walk root first, a later class's method
    # replaces an earlier one's in the same slot.
    winner: dict = {}
    order: list = []
    replaced: list = []
    for c in chain:
        for m in c.methods:
            k = _key(m)
            if k in winner:
                replaced.append(winner[k])
            else:
                order.append(k)
            winner[k] = FlatMethod(_symbol(c), m)
    methods = tuple(winner[k] for k in order)

    # A replaced body is kept when a body of the flat class SUPER-calls it: a
    # SUPER call names the parent of the class whose body makes it, and binds to
    # the nearest body of that slot from there up.
    index = {_symbol(c): i for i, c in enumerate(chain)}
    kept: dict = {}
    bodies = [*methods, *replaced]
    seen = 0
    while seen < len(bodies):
        fm = bodies[seen]
        seen += 1
        for st in fm.method.body:
            for n in iter_nodes(st):
                if not (isinstance(n, ir.IrCall) and n.is_super):
                    continue
                key = (n.callee.name, tuple(type_symbol(t) for t in n.callee.params))
                for c in reversed(chain[: index[fm.owner]]):
                    hit = next((m for m in c.methods if _key(m) == key), None)
                    if hit is not None:
                        if (_symbol(c), key) not in kept:
                            kept[(_symbol(c), key)] = FlatMethod(_symbol(c), hit)
                            bodies.append(kept[(_symbol(c), key)])
                        break
    helper_ids = {(fm.owner, _key(fm.method)) for fm in kept.values()}
    super_helpers = tuple(fm for fm in replaced if (fm.owner, _key(fm.method)) in helper_ids)
    dropped = tuple(fm for fm in replaced if (fm.owner, _key(fm.method)) not in helper_ids)
    return FlatPlan(cls, tuple(chain), fields, methods, super_helpers, dropped)
