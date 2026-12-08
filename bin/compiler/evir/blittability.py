# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/blittability.py — the EvIR-side CONSUMER of the two-axis verdict.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.evir.blittability
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Translate a `ResolvedType` into a query against the analyzer's blittability
#   evaluator and stamp the answer onto the type node. This module owns NO rule:
#   the field walk, the verdict constants, and the SSO / handle / stand-in
#   decisions all live in `analyze/blittability_diagnostics.py`.
#
#   That split is deliberate and load-bearing. The ANALYZER ITSELF consults
#   blittability — `template_qualifier_diagnostics._type_satisfies_atom` enforces
#   the `IS BLITTABLE` template constraint against it, and
#   `common/identity_facts.compute_fields` reads it. If this module computed its
#   own answer, `TEMPLATE T IS BLITTABLE` could ACCEPT an instantiation that the
#   emitter then treated as non-blittable — two authorities disagreeing, with the
#   divergence surfacing far away as a `static_assert` failure or a silently
#   wrong array backing. One computation, consumed downstream.
#
# ── The two axes ─────────────────────────────────────────────────────────────
#     copyable    — a flat byte-copy yields a second, equally valid value; both
#                   are live afterwards and both get destroyed.
#     relocatable — a flat byte-copy MOVES the value; the source is abandoned
#                   with NO destructor run. Only one copy is ever live.
#
#   Relocatable is the weaker, more useful property: an owning handle is not
#   copyable (two owners double-free) but IS relocatable, which is why
#   `_ObjectArray` may memcpy its slots when it GROWS yet must clone() when it
#   is COPIED.
#
#   `None` on an axis = undecidable here (the type mentions an unbound type
#   parameter). NOT "false". `Array[T]` is undecidable — the TEMPLATE qualifier
#   names `T`, so there is nothing to instantiate and the compiler must not
#   guess; `Array[String]` is decidable. Stand-ins are recognized by KIND
#   (`TypeKind.TYPE_PARAM`, resolved by elimination in
#   `common/type_resolution.resolve_typeref`),
#   never by spelling, so `K`/`V`/`H`/`HASH`/`Payload` behave identically.
#
# ── Storage vs element ───────────────────────────────────────────────────────
#   `classify()` answers the STORAGE question — "may I byte-copy / byte-move
#   this field, param or local?". For an array that is decided by the array's
#   OWN layout (`EvArray<T>` owns a heap buffer, so never copyable, always
#   relocatable) INDEPENDENT of T. `Array[int32]` and `Array[String]` therefore
#   share a storage verdict, and that is correct.
#
#   `element_blit()` answers the BACKING question — `_ValueArray<T>` memcpy-able
#   slots vs `_ObjectArray<T>` clone-on-copy. THAT is the axis on which
#   `Array[T]` (undecidable) differs from `Array[MyClass]` (no/yes) and
#   `Array[int32]` (yes/yes). Conflating the two made an early draft report a
#   decided verdict for `Array[T]`.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass

from compiler.common.resolved_type import ResolvedType, TypeKind


@dataclass(frozen=True)
class Blit:
    """The two-axis verdict. `None` = undecidable here (mentions a stand-in)."""

    copyable: bool | None
    relocatable: bool | None

    @property
    def decided(self) -> bool:
        """Does:    tests whether both axes of the verdict are known.
        When:    a property for readers of a Blit; no caller in the compiler or its tests today.
        Expects: nothing.
        Returns: True when neither `copyable` nor `relocatable` is None; False when either is
                 undecidable here.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.copyable is not None and self.relocatable is not None

    def __str__(self) -> str:
        """Does:    renders the verdict as `copyable=<yes|no|?> relocatable=<yes|no|?>`.
        When:    str() or an f-string on a Blit, for debugging output; nothing in the compiler calls
                 it (`_dump_blit` in build_ir/driver.py formats the two axes itself).
        Expects: nothing.
        Returns: the rendered string; `?` stands for an undecidable (None) axis.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        m = {True: "yes", False: "no", None: "?"}
        return f"copyable={m[self.copyable]} relocatable={m[self.relocatable]}"


_TRIVIAL = Blit(True, True)
_OWNING = Blit(False, True)
_PINNED = Blit(False, False)
_UNKNOWN = Blit(None, None)


class BlitTable:
    """EvIR-side adapter over the analyzer's evaluator.

    `blit_named(name, arg_verdicts) -> (copyable, relocatable)` and
    `is_heap_class(name) -> bool` come from the analyzer via the TypeUniverse.
    With neither available (a pass-unit harness that never ran the analyzer
    pass), every named query answers UNKNOWN rather than guessing."""

    def __init__(self, blit_named=None, is_heap_class=None) -> None:
        """Does:    builds a table over the analyzer's blittability evaluator, with an empty memo.
        When:    BlitTable.from_universe, and stamp_module when no universe is given.
        Expects: blit_named: the analyzer's `(name, arg_verdicts) -> (copyable, relocatable)`
                 evaluator, or None. is_heap_class: the analyzer's heap-class test, or None.
        Returns: nothing.
        Mutates: the new table's fields. `is_heap_class` is stored but no method reads it today.
        Fails:   never; with no evaluator every named query answers UNKNOWN later.
        Errors:  never.
        """
        self._named = blit_named
        self._is_heap = is_heap_class
        self._memo: dict = {}

    @classmethod
    def from_universe(cls, u) -> "BlitTable":
        """Does:    builds a table from the evaluator the type universe carries.
        When:    stamp_module, when it is handed a universe.
        Expects: u: a TypeUniverse; `blit_named` and `blit_is_heap_class` are read if present.
        Returns: a new BlitTable.
        Mutates: nothing.
        Fails:   a universe without the two attributes gives a table that answers UNKNOWN for every
                 named type: a pass-unit harness that never ran the analyzer pass.
        Errors:  never.
        """
        return cls(getattr(u, "blit_named", None), getattr(u, "blit_is_heap_class", None))

    # ── the translation ──────────────────────────────────────────────────────
    def classify(self, t: ResolvedType | None) -> Blit:
        """Does:    answers the STORAGE verdict for a value of type `t` and stamps it onto the type
                 node.
        When:    stamp_module's walk, for every ResolvedType reachable from the module; recursively
                 by element_blit, _ask and _compute; and build_ir's `_dump_blit` (EV_DUMP_BLIT).
        Expects: t: a resolved type, or None.
        Returns: the memoized Blit for `t` (computed by _compute on first sight); UNKNOWN for None.
        Mutates: self._memo, and `t.blit`, written through the frozen wall. `blit` is compare=False
                 and transient, so the stamp never perturbs identity, hashing or the serialized
                 form.
        Fails:   a type object that refuses the stamp is left unstamped, silently; the verdict is
                 still returned.
        Errors:  none of its own; an exception from the analyzer's evaluator propagates.

        STORAGE answers "may I byte-copy / byte-move this field, param or local?" (see the
        module note on the storage-vs-element split).
        """
        if t is None:
            return _UNKNOWN
        hit = self._memo.get(t)
        if hit is None:
            hit = self._compute(t)
            self._memo[t] = hit
        # Stamp the canonical type object. `blit` is compare=False + transient,
        # so this never perturbs identity, hashing, or the serialized form.
        try:
            object.__setattr__(t, "blit", hit)
        except Exception:
            pass
        return hit

    def element_blit(self, t: ResolvedType | None) -> Blit:
        """Does:    answers the BACKING verdict for an array's ELEMENT type: the axis on which
                 `Array[T]` and `Array[MyClass]` differ.
        When:    no caller in the compiler or its tests today; it is the query a backend asks to
                 choose `_ValueArray<T>` or `_ObjectArray<T>`.
        Expects: t: a resolved type, or None.
        Returns: classify of the first type argument for an array kind (UNKNOWN when it has none); a
                 non-array `t`'s own storage verdict; UNKNOWN for None.
        Mutates: what classify mutates: the memo and the `blit` stamp.
        Fails:   UNKNOWN for None or an argument-less array.
        Errors:  none of its own; an exception from the analyzer's evaluator propagates.
        """
        if t is None:
            return _UNKNOWN
        if t.kind in _ARRAY_KINDS:
            return self.classify(t.args[0] if t.args else None)
        return self.classify(t)

    def _ask(self, t: ResolvedType) -> Blit:
        """Does:    queries the analyzer for a named type, binding this instantiation's arguments to
                 their own verdicts first.
        When:    _compute, for a declared primitive, enum, value class or struct.
        Expects: t: a resolved type.
        Returns: the analyzer's (copyable, relocatable) as a Blit; UNKNOWN when the table has no
                 evaluator or `t` has no declaration.
        Mutates: what classify mutates, for each type argument.
        Fails:   UNKNOWN when there is no evaluator or no declaration.
        Errors:  none of its own; an exception from the evaluator propagates.
        """
        if self._named is None or t.decl is None:
            return _UNKNOWN
        args = tuple((self.classify(a).copyable, self.classify(a).relocatable) for a in t.args)
        cop, rel = self._named(t.decl.name, args)
        return Blit(cop, rel)

    def _compute(self, t: ResolvedType) -> Blit:
        """Does:    computes the storage verdict for one type by its kind.
        When:    classify, on a memo miss.
        Expects: t: a resolved type.
        Returns: UNKNOWN for a type parameter (a stand-in: there is nothing to instantiate); the
                 analyzer's answer for a declared primitive, enum, value class or struct, TRIVIAL
                 for an undeclared one; OWNING for a class, interface, reference, heap array, group,
                 status or lambda; TRIVIAL for a foreign handle; PINNED for an SSO array; an
                 OPTIONAL's inner verdict (OWNING over a class); the conjunction of the members of a
                 PIPE_XOR or MULTI; UNKNOWN for any other kind.
        Mutates: what classify mutates, for nested types.
        Fails:   UNKNOWN for a stand-in or an unhandled kind.
        Errors:  none of its own; an exception from the evaluator propagates.
        """
        k = t.kind

        # A stand-in: the qualifier names it, so there is nothing to instantiate.
        if k is TypeKind.TYPE_PARAM:
            return _UNKNOWN

        if k in (
            TypeKind.PRIMITIVE,
            TypeKind.ENUM,
            TypeKind.VOID,
            TypeKind.CXX_RESERVED,
            TypeKind.VALUE_CLASS,
            TypeKind.STRUCT,
        ):
            return self._ask(t) if t.decl is not None else _TRIVIAL

        # A heap CLASS / INTERFACE field is an owning handle `_ev_unique<T>`
        # whatever T holds — copying the bits double-owns; moving them transfers
        # the sole owner. Do NOT look through to the pointee.
        if k in (TypeKind.CLASS, TypeKind.INTERFACE):
            return _OWNING
        if k is TypeKind.REFERENCE:
            # A borrow is a bare pointer: byte-copyable in the machine sense, but
            # copying DUPLICATES AN ALIAS, which the constitution's definition
            # excludes ("without aliasing", I.J.i(a)). Relocating is fine — still
            # exactly one alias afterwards.
            return _OWNING
        if k in (TypeKind.FOREIGN_OPAQUE, TypeKind.FOREIGN_CONCRETE):
            return _TRIVIAL  # a bound C handle: the C world copies freely

        # SSO `T[N+]` is the one self-referential shape — its backing aims
        # `data_` at its own inline buffer, so a byte-move dangles it into the
        # abandoned source (EV_value_array.hpp:62-63).
        if k is TypeKind.SSO_ARRAY:
            return _PINNED
        if k in _ARRAY_KINDS:
            return _OWNING  # heap-backed: owns a buffer, relocates clean

        if k is TypeKind.OPTIONAL:
            inner = t.args[0] if t.args else None
            if inner is not None and inner.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
                return _OWNING  # _ev_unique<T>, nullptr = NONE
            return self.classify(inner)  # std::optional<T> follows T

        if k in (TypeKind.PIPE_XOR, TypeKind.MULTI):
            return _conjoin(self.classify(a) for a in t.args)

        if k in (TypeKind.GROUP, TypeKind.STATUS, TypeKind.LAMBDA):
            return _OWNING
        return _UNKNOWN


_ARRAY_KINDS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    }
)


def _conjoin(parts) -> Blit:
    """Does:    combines several verdicts axis by axis: FALSE dominates, then UNKNOWN.
    When:    BlitTable._compute, for a PIPE_XOR or MULTI type's members. It mirrors the analyzer's
             `_conjoin`.
    Expects: parts: an iterable of Blit.
    Returns: a Blit whose axis is False if any part is False, else None if any part is None, else
             True. An empty iterable gives TRIVIAL (True, True).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    cop: bool | None = True
    rel: bool | None = True
    for p in parts:
        if p.copyable is False:
            cop = False
        elif p.copyable is None and cop is not False:
            cop = None
        if p.relocatable is False:
            rel = False
        elif p.relocatable is None and rel is not False:
            rel = None
    return Blit(cop, rel)


def stamp_module(root, deps=(), universe=None) -> BlitTable:
    """Does:    stamps every ResolvedType reachable from `root` and `deps` with the analyzer's
             verdict.
    When:    build_ir's driver (evir/build_ir/driver.py), after the contract cache is built; the
             returned table becomes `EvIR.blit`.
    Expects: root: the module's IR. deps: the dependency modules' IR. universe: the type universe,
             or None for a table that answers UNKNOWN for every named type.
    Returns: the BlitTable, kept so a consumer can query a type minted later (an instantiation the
             emitter forms on the fly).
    Mutates: the `blit` field of every reachable ResolvedType object.
    Fails:   a node deeper than 60 levels is not visited, and so not stamped.
    Errors:  none of its own; an exception from the evaluator propagates.

    Nodes are NOT rebuilt: the stamp is written through the frozen wall onto the
    type object each node already holds, so this is a read-walk with a side
    table. That matters because `ResolvedType` has VALUE equality but is not
    interned — two equal type objects are distinct instances, so a stamp on one
    is invisible on the other. Stamping every node's own object is what makes
    `.blit` reliably present for a reader holding a node.
    """
    table = BlitTable.from_universe(universe) if universe is not None else BlitTable()
    seen_ids: set[int] = set()

    def walk(obj, depth=0):
        """Does:    visits one object and everything reachable from it, classifying each
                 ResolvedType.
        When:    stamp_module, once per module, and recursively on itself.
        Expects: obj: any value in the IR (a node, a type, a container, a scalar). depth: the
                 recursion depth.
        Returns: nothing.
        Mutates: the shared `seen_ids` set, and the `blit` stamp of each type it classifies.
        Fails:   returns at once for None, a scalar, a non-dataclass object, an object already seen
                 by id, or a depth past 60.
        Errors:  none of its own; an exception from the evaluator propagates.
        """
        if obj is None or depth > 60:
            return
        oid = id(obj)
        if oid in seen_ids:
            return
        if isinstance(obj, ResolvedType):
            seen_ids.add(oid)
            table.classify(obj)
            for a in obj.args:
                walk(a, depth + 1)
            return
        if isinstance(obj, (str, bytes, int, float, bool)):
            return
        if isinstance(obj, (tuple, list, set, frozenset)):
            for it in obj:
                walk(it, depth + 1)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v, depth + 1)
            return
        if getattr(obj, "__dataclass_fields__", None) is None:
            return
        seen_ids.add(oid)
        for fname in obj.__dataclass_fields__:
            walk(getattr(obj, fname, None), depth + 1)

    for m in (root, *(deps or ())):
        walk(m)
    return table
