# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/closure.py — the closed-world catalog (Phase 5, dependent (b)).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.closure
#
# WHO IMPLEMENTS THIS INTERFACE — asked per INSTANTIATION, not per interface.
#
# `Dictionary[String, int32]`'s implementer set is not `Dictionary`'s, and that is a
# measured distinction rather than a fastidious one. Over the staged corpus, SIX
# interface base names carry instantiations whose implementer sets differ, and two
# are DISJOINT: `ValueIterator<binary>` is `ByteBufferIterator`, `ValueIterator
# <char32>` is `StringIterator`. Keyed on the base name a catalog answers both
# queries with both classes — a wrong answer, delivered confidently, to the question
# lens lowering will use to replace the vtable.
#
# TRANSITIVE (LENS_LOWERING_DESIGN.md F20/F21, Phase 2 step 1). A class implements
# every interface its EXTENDS ancestors implement, and every parent of each of
# those: `Queue` declares no IMPLEMENTS yet is a `Collection[String]` through
# `Stack` and `Array`. Keyed on each class's own edges, `Iterator` had 0
# implementers against 12 real ones, and a dispatcher synthesized from that would
# be an empty switch. The catalog reads `IrClass.lens_closure` — the same closure
# the EvType descriptor's lens list is built from (`build_ir/stamp_symbols`), so the
# dispatcher and `ev_is` can never disagree about who holds a lens.
#
# A TEMPLATE DECLARATION IS NOT IN THE WORLD (Brian, 2026-11-09, X13). `Array[T]`
# is never an object: since #76 every object is an instance, a class of its own
# (`template_id` set). A declaration's edges carry a type parameter, so counting it
# would leave the world uncertifiable for a class nobody can hold. The executable's
# transitive sidecar closure must therefore carry every instance itself.
#
# A PARENT CLASS IS A LENS TOO. `subclasses(sym)` answers who can be held through
# a class: the class itself and every class whose EXTENDS chain reaches it.
#
# THE KEY IS THE INTERFACE EDGE, NOT `implements`. The latter is the fused
# C++ spelling (`ValueIterator<binary>`), which cannot carry arguments as data —
# `TypeId` is `(name, namespace, module)` with no `args` — and which arrives with
# `module=None` on every parameterized edge (#220). It is a rendering chosen for
# `.headers` round-trip fidelity; a catalog keyed on it would be keyed on a
# rendering, and dense ids assigned over one would renumber if the rendering changed.
#
# A DECLARATION IS NOT AN INSTANTIATION. `Hasher<K>` names a type PARAMETER;
# `Hasher<String>` names a type. They are kept in separate tables because numbering
# them together would let a dense id stand for a world nobody built, and because
# `#76`'s monomorphization is what turns the first into instances of the second —
# until it runs, a declaration's implementer set is not a closed set at all.
#
# NOT COMPUTED IS REFUSED, NEVER SKIPPED. A class whose `implements_resolved` is
# `None` is one nobody analyzed. Skipping it would shrink the world quietly and make
# every "this set is complete" claim a lie with a hole in it — which under THE RULING
# is the one thing a memory-safety input may not be. That is 2d's absence-vs-
# emptiness rule applied where it actually bites.
# ─────────────────────────────────────────────────────────────────────────────
"""Implementer sets keyed per interface instantiation, with dense ids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from compiler.common.method_symbol import type_symbol
from compiler.common.resolved_type import ResolvedType, TypeId, TypeKind


class ClosureIncomplete(Exception):
    """A class reached the catalog without its IMPLEMENTS edges computed."""


def _key(edge: ResolvedType) -> tuple:
    """Does:    builds a hashable identity for one interface instantiation.
    When:    build_closure, keying each lens edge; Closure.implementers and id_of, keying a
             query; itself, for each type argument.
    Expects: edge: a ResolvedType interface edge with `decl` and `args`.
    Returns: `(decl, (key of each arg, ...))`, recursively; `(decl, ())` for an edge with no
             arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Built from `decl` and the args' `decl`s recursively — NOT from the rendered name, and
    not from the `ResolvedType` itself, whose other fields (`ref_shape`, `adjectives`, `dims`) are
    irrelevant here and would split one instantiation into several keys if any of them ever
    varied.
    """
    return (edge.decl, tuple(_key(a) for a in (edge.args or ())))


def _is_template_declaration(cl) -> bool:
    """Does:    tests whether a class is a generic class's own declaration, never an
             object (its instances are).
    When:    build_closure, to leave template declarations out of the world.
    Expects: cl: an IrClass.
    Returns: True when the class has `type_params` and no `template_id`; False for an
             instance or a non-generic class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(getattr(cl, "type_params", None)) and getattr(cl, "template_id", None) is None


def _is_declaration(edge: ResolvedType) -> bool:
    """Does:    tests whether an interface edge still carries an unsubstituted type PARAMETER.
    When:    build_closure, splitting edges into declarations and instantiations; itself,
             for each type argument.
    Expects: edge: a ResolvedType interface edge.
    Returns: True when any argument, at any depth, is a TYPE_PARAM; False otherwise,
             including for an edge with no arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return any(
        getattr(a, "kind", None) is TypeKind.TYPE_PARAM or _is_declaration(a)
        for a in (edge.args or ())
    )


@dataclass(frozen=True)
class Closure:
    """The catalog. Query with the same `ResolvedType` shape the IR carries."""

    _sets: Mapping[tuple, frozenset]
    _ids: Mapping[tuple, int]
    _decls: tuple
    _insts: tuple
    #: class symbol -> every class that can be held through it (itself included)
    _subclasses: Mapping[str, frozenset] = None  # type: ignore[assignment]
    #: Is this catalog a CLOSED WORLD? True only for an executable root.
    #:
    #: A `shared_library`'s world is open by construction — a consumer can implement
    #: its interfaces and pass anything to its parameters — so its implementer sets
    #: are what we COULD SEE, not what exists. Without this flag a consumer cannot
    #: tell a partial answer from a total one, which is 2d's absence-vs-emptiness
    #: rule at the level of a whole catalog rather than a field.
    is_closed: bool = False

    def implementers(self, edge: ResolvedType) -> frozenset:
        """Does:    answers every class implementing this exact interface instantiation.
        When:    dispatch_plan.build_dispatch_plan, for each instantiation the catalog holds;
                 tests/test_closure.py.
        Expects: edge: a ResolvedType of the same shape the IR carries.
        Returns: a frozenset of class TypeIds; an empty frozenset for an unknown key.
        Mutates: nothing.
        Fails:   an unknown key answers EMPTY: "nobody implements it" is a real answer and a
                 different fact from a malformed query, which is a caller defect and would show
                 up as a key that cannot be built at all.
        Errors:  never.
        """
        return self._sets.get(_key(edge), frozenset())

    def subclasses(self, class_symbol: str) -> frozenset:
        """Does:    answers every class that can be held through a class: itself and each
                 class whose EXTENDS chain reaches it.
        When:    dispatch_plan.build_dispatch_plan, finding the holders of a class's dispatched
                 methods; tests/test_closure.py.
        Expects: class_symbol: the class's symbol.
        Returns: a frozenset of class TypeIds, the class's own included; an empty frozenset for
                 an unknown symbol.
        Mutates: nothing.
        Fails:   an unknown symbol answers EMPTY.
        Errors:  never.
        """
        return (self._subclasses or {}).get(class_symbol, frozenset())

    def id_of(self, edge: ResolvedType) -> "int | None":
        """Does:    looks up the dense id of one interface instantiation.
        When:    no caller in the compiler or its tests; the dense-id half of the catalog.
        Expects: edge: a ResolvedType interface edge.
        Returns: the id, or None when the catalog has no such key.
        Mutates: nothing.
        Fails:   returns None for an unknown key.
        Errors:  never.
        """
        return self._ids.get(_key(edge))

    def ids(self) -> Mapping[tuple, int]:
        """Does:    hands back the whole key-to-dense-id map.
        When:    tests/test_closure.py, checking ids do not depend on declaration order; no
                 caller in the compiler.
        Expects: nothing.
        Returns: the `{key: id}` mapping, ids assigned over sorted keys.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._ids

    def instantiations(self) -> tuple:
        """Does:    lists the edges whose arguments are all concrete, a closed set today.
        When:    dispatch_plan.build_dispatch_plan, walking each interface's implementers.
        Expects: nothing.
        Returns: a tuple of ResolvedType edges in sorted-key order; () when there are none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._insts

    def certify(self) -> tuple:
        """Does:    decides whether the symbol world is CLOSED.
        When:    refwalk_shadow._certify_closed_world, for an executable build.
        Expects: nothing.
        Returns: `(True, "<n> instantiation(s), all bounded")` for a closed world; `(False,
                 reason)` when the root is not an executable, or when unsubstituted
                 declarations survive (the reason names up to three of them).
        Mutates: nothing.
        Fails:   answers False with its reason, never a bare False.
        Errors:  never.

        This is what an executable build runs the catalog FOR. An executable is the only context
        where nothing can add an implementer after the fact, so it is the only place the question
        has a yes.

        THE REASON IS NOT DECORATION. A bare `False` would make "this is a library" and "a
        declaration survived" the same observation to the caller — the same collapse that made
        `instantiations == ()` unreadable before 2d taught this codebase to separate "none" from
        "not computed".
        """
        if not self.is_closed:
            return (
                False,
                "the root is not an executable — a library's world is "
                "open by construction: a consumer may implement its "
                "interfaces and pass anything to its parameters",
            )
        if self._decls:
            names = ", ".join(
                sorted(
                    f"{e.decl.name}<{','.join(a.decl.name for a in e.args)}>" for e in self._decls
                )[:3]
            )
            return (
                False,
                f"{len(self._decls)} unsubstituted declaration(s) survive "
                f"({names}) — a type parameter has no bounded implementer "
                f"set until #76 substitutes it, so completeness cannot be "
                f"claimed over instantiations nobody has produced yet",
            )
        return (True, f"{len(self._insts)} instantiation(s), all bounded")

    def declarations(self) -> tuple:
        """Does:    lists the edges still carrying a type PARAMETER, closed only after #76 runs.
        When:    tests/test_closure.py; no caller in the compiler (certify reads the same table).
        Expects: nothing.
        Returns: a tuple of ResolvedType edges in sorted-key order; () when there are none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        KNOWN IMPRECISION, recorded rather than guessed at: declaration keys are
        SPELLING-SENSITIVE, so `Collection<T>` (Array's parameter) and `Collection<V>` (Set's)
        are two keys although they are alpha-equivalent — both mean "Collection of my own
        element type". Merging them needs normalization by the IMPLEMENTING CLASS's parameter
        position, not by first-occurrence within the edge: a class implementing `Foo<B, A>` means
        "Foo of my second parameter, then my first", and occurrence-order normalization would
        flatten that into `Foo<#0, #1>` and silently equate it with `Foo<A, B>`. The class's
        `type_params` are not on the edge, so the correct normalization is not available here.

        It costs nothing today because declarations are not a closed set — that is the whole
        reason they are kept out of `instantiations()`. Resolve it when #76 makes them
        meaningful, and not by inventing the cheap version first.
        """
        return self._decls


def build_closure(modules: Iterable, root_is_executable: bool = False) -> Closure:
    """Does:    builds the implementer catalog in one pass over every class in every module.
    When:    dispatch_plan.build_dispatch_plan and refwalk_shadow._certify_closed_world, both
             with root_is_executable=True; tests/test_closure.py.
    Expects: modules: IrModules, each with `classes`. root_is_executable: True only when
             the root is an executable, so the world is closed.
    Returns: a Closure: implementer sets and dense ids per interface edge, the declaration
             and instantiation tables, the subclass map, and `is_closed`.
    Mutates: nothing.
    Fails:   a template declaration is skipped: it is never an object. A parent chain is
             followed at most 65 hops.
    Errors:  ClosureIncomplete when a class's `lens_closure` is None (NOT COMPUTED): the
             catalog refuses a world with a hole in it rather than shrinking it quietly.

    Order-independent by construction. IDS ARE ASSIGNED OVER A SORTED KEY, not over encounter
    order. Two runs of the same world must agree, or a cached catalog and a fresh one
    disagree silently — and the sort is on the TypeId fields rather than on `repr`, because
    `repr(frozenset)` is not process-stable (measured: six seeds, five orderings).
    """
    sets: dict[tuple, set] = {}
    seen_edge: dict[tuple, ResolvedType] = {}

    parent_of: dict[str, str] = {}
    id_of_sym: dict[str, TypeId] = {}

    for mod in modules:
        for cl in getattr(mod, "classes", ()) or ():
            if _is_template_declaration(cl):
                continue
            edges = getattr(cl, "lens_closure", None)
            if edges is None:
                raise ClosureIncomplete(
                    f"{getattr(getattr(cl, 'id', None), 'name', '?')}: its lens "
                    f"closure is NOT COMPUTED. The catalog cannot report a complete "
                    f"implementer set over a world with a hole in it."
                )
            for e in edges:
                k = _key(e)
                sets.setdefault(k, set()).add(cl.id)
                seen_edge.setdefault(k, e)
            sym = getattr(cl, "symbol", None)
            if sym:
                id_of_sym[sym] = cl.id
                ext = getattr(cl, "extends_resolved", None) or ()
                if ext:
                    parent_of[sym] = type_symbol(ext[0])

    subclasses: dict[str, set] = {}
    for sym, tid in id_of_sym.items():
        cur: "str | None" = sym
        hops = 0
        while cur is not None and hops <= 64:  # single inheritance: a chain
            subclasses.setdefault(cur, set()).add(tid)
            cur = parent_of.get(cur)
            hops += 1

    def _sort_key(k: tuple):
        """Does:    builds the process-stable sort key for one catalog key.
        When:    build_closure, sorting the keys before it assigns dense ids.
        Expects: k: a `(TypeId, (arg keys, ...))` key from _key.
        Returns: `(name, module, arity, flattened args)`, with "" for a missing name or module.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        tid: TypeId = k[0]
        return (tid.name or "", tid.module or "", len(k[1]), tuple(_flat(a) for a in k[1]))

    ordered = sorted(sets, key=_sort_key)
    ids = {k: i for i, k in enumerate(ordered)}
    decls = tuple(seen_edge[k] for k in ordered if _is_declaration(seen_edge[k]))
    insts = tuple(seen_edge[k] for k in ordered if not _is_declaration(seen_edge[k]))
    return Closure(
        _sets={k: frozenset(v) for k, v in sets.items()},
        _ids=ids,
        _decls=decls,
        _insts=insts,
        _subclasses={k: frozenset(v) for k, v in subclasses.items()},
        is_closed=bool(root_is_executable),
    )


def _flat(k: tuple) -> tuple:
    """Does:    flattens a type-argument key into plain strings for sorting.
    When:    build_closure._sort_key, for each argument; itself, for nested arguments.
    Expects: k: a `(TypeId, (arg keys, ...))` key from _key.
    Returns: `(name, module, (flattened args, ...))`, with "" for a missing name or module.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    tid: TypeId = k[0]
    return (tid.name or "", tid.module or "", tuple(_flat(a) for a in k[1]))
