# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/dispatch_plan.py — an executable's lens dispatchers, decided.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.dispatch_plan
#
# Every module
# DECLARES the dispatchers it calls; the EXECUTABLE defines them, once, over its
# closed world — its own module and every module in its transitive sidecar
# closure. This decides what each one covers, so the backend only renders it:
#
#   * one dispatcher per interface (instance) method and per dispatched class
#     method (`evir/lens.is_dispatched`), each with one case per concrete class
#     the lens can hold — a value class included —
#     naming the class whose body that case calls (the nearest declarer in its
#     EXTENDS chain);
#   * a drop dispatcher with a case for every concrete object class (a value class
#     is never owned through a lens, E1133).
#
# Two checks guard it, at the one place that sees the whole world:
#
#   * E2177 — two classes in the world whose descriptor hashes collide. Their
#     `case` labels would be equal; the developer renames one.
#   * E9072 — completeness. Derived INDEPENDENTLY of the case sets,
#     from each class's own lens list and parent chain (what `ev_is` reads): a class
#     a lens can hold that some dispatcher of that lens does not cover, or a lens
#     whose dispatchers no module declares. Unreachable unless the catalog is wrong
#     — an internal error, so a `default` arm's `ev_panic_dispatch_miss` can only
#     fire if this check is itself wrong.
# ─────────────────────────────────────────────────────────────────────────────
"""An executable's lens dispatchers, decided over its closed world (E2177, E9072)."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.common.method_symbol import type_owner_symbol, type_symbol
from compiler.evir.lens import is_dispatched, is_object_class, is_tagged_class
from compiler.verify.closure import build_closure


@dataclass(frozen=True)
class Case:
    cls: str  # the concrete class's symbol (its tag selects this case)
    declarer: str  # the class whose body this case calls
    method: object  # that class's IrMethod


@dataclass(frozen=True)
class Dispatcher:
    owner: str  # the interface's or class's symbol
    method: object  # the IrMethod the dispatcher is declared from
    cases: tuple  # tuple[Case, ...]


@dataclass(frozen=True)
class DispatchPlan:
    classes: dict  # symbol -> IrClass, every tagged class in the world
    interfaces: dict  # symbol -> IrInterface
    dispatchers: tuple  # tuple[Dispatcher, ...]
    drop_cases: tuple  # symbols of every concrete object class
    collisions: tuple  # ((symbol, symbol, hash), ...) — E2177
    misses: tuple  # ((class symbol, lens symbol, why), ...) — E9072


def symbol_of(node) -> str:
    """Does:    names a class or interface by its symbol.
    When:    build_dispatch_plan, keying the world's classes and interfaces and mapping each
             class TypeId to its symbol.
    Expects: node: an IrClass or IrInterface, with `id` and optionally `symbol`.
    Returns: the node's own `symbol` when set, else the owner symbol derived from its `id`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from type_owner_symbol propagates.
    """
    return getattr(node, "symbol", None) or type_owner_symbol(node.id)


def _param_key(m) -> tuple:
    """Does:    builds a method's parameter-type key, for matching overloads by signature.
    When:    build_dispatch_plan.declarer, comparing a lens method with each class method;
             build_dispatch_plan.cases_for, naming a missing method in an E9072 reason.
    Expects: m: an IrMethod with `params`.
    Returns: a tuple of each parameter's type symbol, "?" for a parameter with no type; ()
             for no parameters.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from type_symbol propagates.
    """
    return tuple(type_symbol(p.type) if p.type is not None else "?" for p in m.params)


def build_dispatch_plan(world) -> DispatchPlan:
    """Does:    decides an executable's lens dispatchers: one per interface method and per
             dispatched class method, each with a case per concrete class the lens can
             hold, plus the drop cases, hash collisions and completeness misses.
    When:    plan_for_executable; tests/test_dispatch_synthesis.py.
    Expects: world: the IrModules of the executable's closed world, its own module first.
    Returns: a DispatchPlan. Dispatchers are ordered by interface symbol, then by class
             symbol; `misses` holds each `(class, lens, why)` once; `collisions` holds each
             `(first symbol, second symbol, hash)` pair.
    Mutates: nothing outside its own locals.
    Fails:   a class whose EXTENDS chain declares no matching method gets no case and is
             recorded as a miss instead. A FINAL class gets no class dispatchers. A generic
             interface declaration is left out.
    Errors:  none of its own (it only records E2177 and E9072 material, check_dispatch_plan
             fires them); ClosureIncomplete from build_closure propagates.
    """
    closure = build_closure(world, root_is_executable=True)
    classes: dict = {}
    interfaces: dict = {}
    for mod in world:
        for c in mod.classes:
            if is_tagged_class(c):
                classes.setdefault(symbol_of(c), c)
        for i in mod.interfaces:
            if not getattr(i, "type_params", None):
                interfaces.setdefault(symbol_of(i), i)
    concrete = sorted(s for s, c in classes.items() if not c.is_abstract)
    # Every module's TypeId of a class, to its symbol: an instance is lowered in each
    # module that uses it, and the catalog may answer with any one of its TypeIds.
    by_tid = {c.id: symbol_of(c) for mod in world for c in mod.classes if symbol_of(c) in classes}
    parent_of = {
        s: type_symbol(c.extends_resolved[0]) for s, c in classes.items() if c.extends_resolved
    }

    def chain(sym: str):
        """Does:    walks a class's EXTENDS chain, itself first.
        When:    build_dispatch_plan.declarer, finding the nearest declarer; the completeness
                 check, testing a class against its own and its parents' dispatchers.
        Expects: sym: a class symbol.
        Returns: a generator of class symbols, stopping at a parent outside the world's tagged
                 classes or after 65 steps; empty when `sym` itself is not one of them.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        cur: "str | None" = sym
        hops = 0
        while cur is not None and cur in classes and hops <= 64:
            yield cur
            cur, hops = parent_of.get(cur), hops + 1

    def declarer(sym: str, m) -> "tuple[str, object] | None":
        """Does:    finds the nearest class in a class's EXTENDS chain that declares a method with
                 the same name and parameter types.
        When:    build_dispatch_plan.cases_for, for each holder of a lens.
        Expects: sym: a concrete class symbol. m: the lens's IrMethod.
        Returns: `(declaring class symbol, its IrMethod)`, or None when no class in the chain
                 declares it.
        Mutates: nothing.
        Fails:   returns None when nothing in the chain matches.
        Errors:  never.
        """
        want = (m.name, _param_key(m))
        for cur in chain(sym):
            for cm in classes[cur].methods:
                if (cm.name, _param_key(cm)) == want:
                    return cur, cm
        return None

    misses: list = []

    def cases_for(owner: str, m, holders) -> tuple:
        """Does:    builds one dispatcher's cases: for each holder, the class whose body it calls.
        When:    build_dispatch_plan, for each interface method and each dispatched class method.
        Expects: owner: the interface or class symbol. m: the IrMethod dispatched. holders: the
                 sorted symbols of the concrete classes the lens can hold.
        Returns: a tuple of Case, in holder order; a holder with no declarer is left out.
        Mutates: the enclosing `misses` list: one `(holder, owner, reason)` per holder whose
                 EXTENDS chain declares no such method.
        Fails:   a holder with no declarer gets no case; it becomes a miss.
        Errors:  never.
        """
        out = []
        for csym in holders:
            found = declarer(csym, m)
            if found is None:
                misses.append(
                    (
                        csym,
                        owner,
                        f"declares no {m.name}({', '.join(_param_key(m))}) in its EXTENDS chain",
                    )
                )
                continue
            out.append(Case(csym, found[0], found[1]))
        return tuple(out)

    # The implementers of each interface, from the catalog, by SYMBOL: an instance
    # can be keyed in two modules (its TypeId carries the consuming module).
    impl: dict = {}
    for e in closure.instantiations():
        for tid in closure.implementers(e):
            if tid in by_tid:
                impl.setdefault(type_symbol(e), set()).add(by_tid[tid])
    dispatchers: list = []
    for isym, i in sorted(interfaces.items()):
        holders = sorted(s for s in impl.get(isym, ()) if s in concrete)
        for m in i.methods:
            dispatchers.append(Dispatcher(isym, m, cases_for(isym, m, holders)))
    for csym, c in sorted(classes.items()):
        if c.is_final:
            continue
        holders = sorted(
            by_tid[t] for t in closure.subclasses(csym) if t in by_tid and by_tid[t] in concrete
        )
        for m in c.methods:
            if is_dispatched(m, c):
                dispatchers.append(Dispatcher(csym, m, cases_for(csym, m, holders)))

    # E9072 — completeness, derived from the class side: what `ev_is` can answer.
    covered: dict = {}
    for d in dispatchers:
        covered.setdefault(d.owner, []).append({k.cls for k in d.cases})
    for csym in concrete:
        c = classes[csym]
        for e in c.lens_closure or ():
            lsym = type_symbol(e)
            if lsym not in interfaces:
                misses.append((csym, lsym, "the lens's interface is in no module of the world"))
                continue
            for cover in covered.get(lsym, ()):
                if csym not in cover:
                    misses.append((csym, lsym, "a dispatcher of this lens has no case for it"))
                    break
        for anc in chain(csym):  # itself first: its own dispatchers hold it too
            for cover in covered.get(anc, ()):
                if csym not in cover:
                    misses.append(
                        (csym, anc, "a dispatcher of this class or a parent has no case for it")
                    )
                    break

    # E2177 — two classes, one hash.
    seen: dict = {}
    collisions: list = []
    for csym in sorted(classes):
        h = classes[csym].type_hash
        if h in seen and seen[h] != csym:
            collisions.append((seen[h], csym, h))
        seen.setdefault(h, csym)

    return DispatchPlan(
        classes=classes,
        interfaces=interfaces,
        dispatchers=tuple(dispatchers),
        drop_cases=tuple(s for s in concrete if is_object_class(classes[s])),
        collisions=tuple(collisions),
        misses=tuple(dict.fromkeys(misses)),
    )


def check_dispatch_plan(plan: DispatchPlan) -> None:
    """Does:    fires E2177 for a type-hash collision and E9072 for a completeness miss, at the
             offending class's span.
    When:    plan_for_executable; tests/test_dispatch_synthesis.py.
    Expects: plan: a DispatchPlan from build_dispatch_plan.
    Returns: nothing, and only when the plan has no collision and no miss.
    Mutates: nothing.
    Fails:   never: a clean plan returns, a dirty one raises.
    Errors:  E2177 (two classes, one hash) or E9072 (a compiler defect: a class a lens can
             hold that one of its dispatchers does not cover), fatal, so the build fails and
             nothing is emitted for a world whose dispatchers would be wrong. Collisions are
             checked first; only the first finding is reported. ValueError naming the code
             when no CES session is active (the unit tests).
    """
    from compiler.common import ces

    def where(node) -> tuple:
        """Does:    reads a node's location for a diagnostic.
        When:    check_dispatch_plan, for the class each finding names.
        Expects: node: an IrClass, or None.
        Returns: `(file, line, col, span)`, with "", 0, 0 and None when the node or its span
                 lacks them.
        Mutates: nothing.
        Fails:   a missing span gives the empty location.
        Errors:  never.
        """
        span = getattr(node, "span", None)
        return (
            getattr(span, "file", "") or "",
            getattr(span, "line", 0) or 0,
            getattr(span, "col", 0) or 0,
            span,
        )

    for a, b, h in plan.collisions:
        detail = f"{a} and {b} have the same type hash 0x{h:016x}; rename one of them"
        file, line, col, span = where(plan.classes[b])
        if ces._ces:
            ces._ces.report_fatal(2177, file, line, col, detail=detail, at=span)
        raise ValueError(f"E2177: {detail}")
    for csym, lsym, why in plan.misses:
        detail = f"{csym} can be held through {lsym}, but {why} (a compiler defect)"
        file, line, col, span = where(plan.classes.get(csym))
        if ces._ces:
            ces._ces.report_fatal(9072, file, line, col, detail=detail, at=span)
        raise ValueError(f"E9072: {detail}")


def plan_for_executable(world) -> DispatchPlan:
    """Does:    builds the dispatch plan for an executable and checks it.
    When:    driver/pipeline, for an executable module build and for an executable single
             file, under lowering_guard; tests/test_evir_emitter.py.
    Expects: world: the IrModules of the executable's closed world, its own module first.
    Returns: the checked DispatchPlan.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; E2177 and E9072 from check_dispatch_plan, and
             ClosureIncomplete from build_closure, propagate.
    """
    plan = build_dispatch_plan(world)
    check_dispatch_plan(plan)
    return plan
