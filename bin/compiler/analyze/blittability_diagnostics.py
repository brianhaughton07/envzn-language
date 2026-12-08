# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/blittability_diagnostics.py — value-array blittability closure
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.blittability_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Compute the blittability closure per ENVZN_CONSTITUTION.md §10.1 and
#   the Appendix "Blittable types" catalog, and enforce the value-array
#   (`T[]` / `T[N]`) element-type rule (E2098). A type is *blittable*
#   when its value can be copied by a flat byte-copy without aliasing,
#   ownership transfer, or other lifetime concerns.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Two analyzer passes live here. `populate_blittable_types` is the
#   closure-builder: seed with the active primitives (excluding `opaque`)
#   and the String family, then fixed-point through every program STRUCT
#   and CLASS — a type joins the closure when every field is already in
#   it. Parametric type variables of the enclosing class are deferred to
#   instantiation time (handled by `type_lowering.lower_storage`).
#   Known-not-blittable containers (Array, Box, Dictionary, Set, …)
#   short-circuit the recursion. The final set lands on
#   `program.symbols.blittable_types`.
#
#   `validate_value_array_element_types` is the E2098 enforcement pass:
#   for every value-array TypeRef (`is_array=True`) it confirms the
#   element type is in the closure. The `opaque[]` shape is permitted as
#   a legacy carve-out for the format/variadic-arg machinery. Class-form
#   `Array[T]` (with `params=[T]`, `is_array=False`) is NOT subject to
#   the rule — only the storage-shorthand form is checked.
#
#   No diagnostic codes are raised by `populate_blittable_types`; the
#   E2098 fire goes through `ces._ces.report_fatal` when CES is live and
#   raises ValueError in the pass-unit harness, with a detail line
#   identifying which `<owner>.<field>` had the non-blittable element.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Closure-builder pass
#       populate_blittable_types(program, ctx)       — public entry; fixed-point
#
#   ─ E2098 element-type check
#       validate_value_array_element_types(program, ctx)  — public entry
#       _check_array_field(t, …)                     — per-field E2098 fire
#       _check_method_array_types(m, …)              — param + return-type walk
# ─────────────────────────────────────────────────────────────────────────────
"""Blittability analyzer pass — populates `program.symbols.blittable_types`.

Per ENVZN_CONSTITUTION.md §10.1 and the Appendix's "Blittable types"
catalog, a type T is *blittable* when its value can be copied by a
flat byte-copy without aliasing, ownership transfer, or other lifetime
concerns. The set is closed under seven rules:

  1. Every primitive (int*, uint*, float*, boolean, char, byte, binary,
     the V1 complex_* family) — blittable.
  2. NO String-family type is blittable (String, DynamicString,
     ByteBuffer, DynamicByteBuffer). This rule USED to say the opposite,
     and it was false — see the seed note below. It is rule 5's case: a
     `String` is STORED as `_ev_unique<String>`, an owning handle.
  3. A STRUCT whose every field is transitively blittable — blittable.
  4. A CLASS with only data fields, no parent class, no implemented
     interfaces, methods limited to INIT / CLEANUP, every field
     transitively blittable — blittable.
  5. A handle field, a REFERENCE field, or a field of a parametric
     handle-carrying type → not blittable.
  6. A Box[T], Array[T], Dictionary[K:V], Set[T], etc. → not blittable.
  7. A value-array (T[] or T[N]) field inside a STRUCT or CLASS is
     blittable when its element type is blittable; contributes
     transitively to the enclosing type's closure.

The closure is computed as a fixed-point walk: seed with the primitives,
then iterate STRUCTs and CLASSes, adding any whose fields are all in the
current closure. Repeat until no change.

The single function this module exposes is `populate_blittable_types`,
registered as a pipeline pass in `analyze/pipeline_definition.build_pipeline()`. A
second function — `_validate_value_array_element_types` — implements
the E2098 element-type check (Phase 4 of the value-array plan); it
reads the closure populated by the first function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import os as _os

from compiler.common import ces
from compiler.common import primitives
from compiler.common.supertype_edges import class_parent_ref, class_interface_refs

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, TypeRef


# NO String-family type is blittable — EMPTY BY DESIGN (2026-07-14).
#
# This set used to seed the closure with {String, DynamicString, ByteBuffer,
# DynamicByteBuffer}, on the claim that "the kernel guarantees their copy
# semantics are value-copy". That claim was FALSE, and it made the compiler emit
# a lie about itself:
#
#   STRUCT Pair { String key  String value }        // Envzn
#     ->  template<> struct ev_is_blittable<Pair> : std::true_type {};   // "blittable"
#         struct Pair {
#             _ev_unique<String> key;               // ...an OWNING HANDLE
#             Pair(const Pair& o) : key(o.key->clone()) ...   // user-provided copy ctor
#         };                                        // => NOT trivially copyable
#
# ...so `Pair` was routed to `_ValueArray`, whose `static_assert(is_trivially_
# copyable_v<T>)` then failed. A String-bearing STRUCT therefore worked in NO
# array, 1-D or N-D. Ground truth (kernel_probe/ndUnifyProbe/blit_check.cpp):
# `is_trivially_copyable` is FALSE for all four of String, _ev_unique<String>,
# DynamicString and ByteBuffer.
#
# It is rule 5's case, not rule 2's: a `String` is STORED as `_ev_unique<String>`,
# an owning handle, and the constitution's own definition says a blittable type
# "has no handles to other instances" (I.J.i(a)) — the two clauses contradicted
# each other and the handle clause is the true one.
#
# Kept as a named empty set rather than deleted, so the rule is explicit and this
# note survives: the String family is deliberately NOT seeded.
_STRING_FAMILY: frozenset[str] = frozenset()


# ── the container name list is GONE (2026-07-29) ─────────────────────────────
#
# It used to read:
#   _NEVER_BLITTABLE_CONTAINERS = {"Array", "Box", "Dictionary", "Set", "Queue",
#       "Stack", "Deque", "LinkedList", "SortedList", "PriorityQueue"}
#
# ...an explicit by-NAME veto. Two things were wrong with it. It was a SECOND
# AUTHORITY on a question the field walk already answers (every one of those types
# holds an array or handle field, so the walk reaches "not copyable" on its own,
# by computation rather than by fiat). And it FAILED SILENTLY on growth: add an
# 11th container and it is absent from the list, so the closure would call it
# blittable and route it through `_ValueArray`, whose `static_assert(
# is_trivially_copyable_v<T>)` fails — the same shape of bug as the String-family
# seed removed in 2026-07-14 (see the note above).
#
# The two-axis walk below subsumes it. Nothing is vetoed by name any more.


# ── the two-axis verdict ─────────────────────────────────────────────────────
#
# THE single authority on blittability for the whole compiler. Computed here, in
# the analyzer, because the analyzer itself consults the answer — the `IS
# BLITTABLE` template constraint (template_qualifier_diagnostics.py:513) and
# `identity_facts.py:183` both read it. A second, independently-computed authority
# downstream could ACCEPT `TEMPLATE T IS BLITTABLE` for a type the emitter then
# treats as non-blittable; the verdict is carried forward to the EvIR
# (`ResolvedType.blit`, stamped in build_ir) as a LOOKUP, never a recomputation.
#
# Two INDEPENDENT axes — conflating them is what the old single bit did:
#
#   copyable    — a flat byte-copy yields a second, equally valid value; both are
#                 live afterwards and both get destroyed.
#   relocatable — a flat byte-copy MOVES the value; the source is abandoned with
#                 NO destructor run. Only one copy is ever live.
#
# Relocatable is the WEAKER and more useful property. An owning handle is not
# copyable (two owners double-free) but IS relocatable (moving the bits transfers
# sole ownership) — which is exactly why `_ObjectArray` may memcpy its slots when
# it GROWS yet must clone() when it is COPIED.
#
# `None` on an axis = undecidable HERE: the type mentions an unbound type
# parameter. It is NOT "false". `Array[T]` is undecidable (the TEMPLATE qualifier
# names T — there is nothing to instantiate and the compiler must not guess);
# `Array[String]` is decidable. See evir/blittability.py for the per-instantiation
# lookup that consumes this.
#
# The ONE self-referential shape in the language is the SSO value-array `T[N+]`,
# whose backing aims `data_` at its own inline buffer (EV_value_array.hpp:62-63),
# so a byte-move dangles it into the abandoned source. That is why DynamicString
# (`char32[128+]`), DynamicByteBuffer (`char8[512+]`) and HashBucket
# (`CollisionNode[...][2+]`) are relocatable=False — legitimately so: each still
# delivers real value semantics via non-trivial copy/move constructors. Value
# semantics and memcpy-safety are different properties (see E1134).

_TRIVIAL = (True, True)  # primitives, enums: the bytes ARE the value
_OWNING = (False, True)  # a handle / heap buffer: moves, never copies
_PINNED = (False, False)  # self-referential (SSO) or address-registered
_UNKNOWN = (None, None)  # mentions an unbound type parameter

# Neither copyable nor relocatable: a mutex/condvar may be registered with the
# kernel BY ADDRESS, a thread handle owns an OS resource, and `opaque` is
# type-ERASED storage for which no copy semantics can be honoured.
# DEAD-CANDIDATE 2026-11-06 — `_cxxrawthread` retired (RawThread holds an UNSAFE.HANDLE to a
# C thread box; native-array-primitive-design §12.3, as built). Remove after a clean full run.
#     "_cxxmutex", "_cxxcondvar", "_cxxrawthread", "opaque",
_PINNED_NAMES: frozenset[str] = frozenset(
    {
        "_cxxmutex",
        "_cxxcondvar",
        "opaque",
    }
)


def _conjoin(parts) -> tuple:
    """Conjoin per-field verdicts. FALSE dominates (one bad field spoils the
    aggregate), then UNKNOWN (one undecidable field makes it undecidable)."""
    cop: bool | None = True
    rel: bool | None = True
    for c, r in parts:
        if c is False:
            cop = False
        elif c is None and cop is not False:
            cop = None
        if r is False:
            rel = False
        elif r is None and rel is not False:
            rel = None
    return (cop, rel)


def populate_blittable_types(program: "Program", ctx) -> None:
    """Pass entry point. Computes the blittability closure over the
    types declared in `program` (primitives + String family seed, plus
    the program's STRUCTs and CLASSes) and writes the result to
    `program.symbols.blittable_types`.

    Cross-module: the seed includes the String family by name and the
    primitive set from `primitives.all_active()`, so a downstream
    module that imports a kernel STRUCT can see it as blittable
    provided the dep's symbols are merged into `program` before this
    pass runs (the same model `populate_cloneable` follows).

    No-op when `program.symbols` is missing — the symbol-table
    construction pass must run first; ordering is enforced by the
    pipeline's `requires` / `produces` token check.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return

    # Seed: primitives + String family. `opaque` is excluded — it's
    # the type-erasure primitive (lowers to `_Opaque`, used as variadic
    # format-arg storage), not a "regular" value-array element. Keeping
    # it out of the closure preserves the existing `opaque[]` →
    # `std::vector<_Opaque>` lowering used by the format machinery.
    blittable: set[str] = set()
    for p in primitives.all_active():
        if p.name == "opaque":
            continue
        blittable.add(p.name)
    blittable.update(_STRING_FAMILY)

    # ENUMs are int32-shaped at the C++ level (`enum class Foo : int32_t`),
    # so they're definitively blittable — admit every enum name into the
    # seed up-front. Covers top-level ENUMs, class-nested PRIVATE ENUMs
    # (the 2026-05-25 feature), and any STRUCT-nested ENUM hoisted via
    # Bug #61. Names from dep programs are picked up because
    # `tables.enums` already includes them (bare + qualified).
    for e in getattr(program, "enums", []) or []:
        blittable.add(e.name)
    for e_name in (getattr(tables, "enums", {}) or {}).keys():
        # Tables include bare AND `ns::Name` qualified keys; admit both.
        blittable.add(e_name)
    for nested_map in (getattr(tables, "class_nested_enums", {}) or {}).values():
        for nested_name in nested_map.keys():
            blittable.add(nested_name)

    # The closure walk needs every STRUCT and every CLASS in scope.
    # Pull from `program.structs`, `program.classes`, and from any
    # dep-program symbols that were merged into `tables.classes` /
    # `tables.structs` upstream. Class-nested PRIVATE STRUCTs (the
    # 2026-05-25 feature) live on `class.nested_decls` rather than in
    # `program.structs`; include them so they participate in the
    # fixed-point walk.
    all_structs = (
        list(program.structs)
        + [s for s in getattr(tables, "structs", {}).values() if s not in program.structs]
        if hasattr(tables, "structs")
        else list(program.structs)
    )
    # Class-nested PRIVATE STRUCTs.
    from compiler.common.ast_nodes import StructDecl as _StructDecl

    seen_struct_ids = {id(s) for s in all_structs}
    for c in program.classes or []:
        for nd in getattr(c, "nested_decls", []) or []:
            if isinstance(nd, _StructDecl) and id(nd) not in seen_struct_ids:
                all_structs.append(nd)
                seen_struct_ids.add(id(nd))
    all_classes = (
        list(program.classes)
        + [c for c in getattr(tables, "classes", {}).values() if c not in program.classes]
        if hasattr(tables, "classes")
        else list(program.classes)
    )

    # ── the two-axis walk: THE computation ───────────────────────────────────
    # Verdicts for every named aggregate, keyed by name, with the enclosing
    # class's own type params left as STAND-INS (so a generic type's verdict is
    # honestly UNKNOWN rather than guessed). `_Ctx` carries the decl index.
    decls: dict = {}
    for s in all_structs:
        decls.setdefault(s.name, s)
    for c in all_classes:
        decls.setdefault(c.name, c)
    # UNIONs participate too — a UNION is kernel-internal POD storage (exactly one
    # typed arm live, no discriminant of its own), so it composes like a STRUCT.
    # Omitting them made `Number` (whose storage IS a `NumStore` UNION of
    # int64/uint64/float64) resolve to "unseen type" → UNKNOWN, when it is plainly
    # yes/yes. Also indexed from the merged dep tables so a downstream module
    # sees the kernel's unions.
    for un in getattr(program, "unions", None) or []:
        decls.setdefault(un.name, un)
    for un in (getattr(tables, "unions", None) or {}).values():
        decls.setdefault(getattr(un, "name", ""), un)
    # The QUALIFIED index beside the bare one (Phase 8c). `decls` is keyed by bare
    # name with the local declaration winning (#301), so `idDep::Badge` — a
    # dependency class — was "unseen" (UNKNOWN) from every consumer, and
    # `IDENTITY(idDep::Badge).relocatable` read false there while its home module
    # read true. The SymbolTables already index every dependency declaration
    # under `ns::Name`; a qualified reference resolves through those.
    # Keyed `(name, module)` from the tables' by-module index (Phase 8 of 11,
    # step 6b; it was every joined `ns::Name` table key).
    qdecls: dict = {}
    by_module = getattr(tables, "declarations_by_module", None) or {}
    for table in ("structs", "classes"):
        for (module, declared_name), d in (by_module.get(table) or {}).items():
            qdecls.setdefault((declared_name, module), d)
    enums = {n for n in blittable}  # seed currently = primitives + enums
    # Interface names: a field of interface type is an owning handle
    # (`_ev_unique<I>`), never "unseen". Without them it read UNKNOWN, UNKNOWN is
    # admitted to the legacy set, and a VALUE CLASS holding one emitted
    # `ev_is_blittable<…> : true_type` beside its deleted-copy member.
    interfaces = {i.name for i in (getattr(program, "interfaces", None) or [])}
    interfaces.update(getattr(tables, "interfaces", None) or {})
    cx = _Ctx(
        decls=decls, enums=enums, primitives=set(blittable), qdecls=qdecls, interfaces=interfaces
    )

    verdicts: dict[str, tuple] = {}
    for name, d in decls.items():
        verdicts[name] = _aggregate_blit(d, cx, subst={}, seen=frozenset())
    tables.blit_verdicts = verdicts

    # ── the evaluator handed DOWNSTREAM (build_ir / the emitter) ─────────────
    # `blit_named(name, arg_verdicts)` re-evaluates a named aggregate with its
    # type params BOUND to the given per-arg verdicts — i.e. the per-instantiation
    # answer for `CollisionNode[String,int64,uint64]`, computed by the SAME field
    # walk as everything above.
    #
    # This is the whole point of exporting a callable rather than a table: the
    # EvIR side (`evir/blittability.py`) must not own a second copy of the rule.
    # It translates a `ResolvedType` into a query and CONSUMES the answer. A
    # second, independently-implemented walk downstream is exactly how
    # `IS BLITTABLE` (checked here) could come to disagree with the backing the
    # emitter picks.
    _memo: dict = {}

    def blit_named(name: str, arg_verdicts: tuple = ()) -> tuple:
        key = (name, tuple(arg_verdicts))
        hit = _memo.get(key)
        if hit is not None:
            return hit
        d = _lookup_decl(name, None, cx)
        if d is None:
            v = _TRIVIAL if (name in cx.primitives or name in cx.enums) else _UNKNOWN
            if name in _PINNED_NAMES:
                v = _PINNED
        else:
            tp = list(getattr(d, "type_params", None) or [])
            subst = {p: arg_verdicts[i] for i, p in enumerate(tp) if i < len(arg_verdicts)}
            v = _aggregate_blit(d, cx, subst=subst, seen=frozenset())
        _memo[key] = v
        return v

    def is_heap_class(name: str) -> bool:
        """A heap CLASS field is stored as an owning handle whatever it contains —
        the EvIR side needs this to answer the STORAGE question without
        re-deriving the class/value-class split."""
        d = _lookup_decl(name, None, cx)
        return bool(
            d is not None
            and hasattr(d, "is_value_class")
            and not getattr(d, "is_value_class", False)
        )

    def blit_of_typeref(tref) -> tuple:
        """Evaluate ANY TypeRef — including a generic INSTANTIATION such as
        `CollisionNode[int32,int64,uint64]` — through the same field walk.

        Exported for consumers that hold a TypeRef and need the real answer for
        the instantiation in front of them rather than the declaration-level one.
        `identity_facts` is the caller that matters: the dev-visible
        `IDENTITY ... blittable` attribute was keyed on the BARE name, so every
        generic instantiation reported the declaration's UNKNOWN (rendered as
        false) no matter what it was instantiated with."""
        return _type_blit(tref, cx, tparams=set(), subst={}, seen=frozenset())

    tables.blit_named = blit_named
    tables.blit_is_heap_class = is_heap_class
    tables.blit_of_typeref = blit_of_typeref

    # ── the legacy single-bit set, now DERIVED from the walk ─────────────────
    # `blittable` == "T's own value is byte-copyable" (the `ev_is_blittable<T>`
    # trait question), so it reads the COPYABLE axis. Two mappings preserve the
    # historical semantics exactly:
    #   • UNKNOWN counts as eligible — the old walk treated a stand-in field as
    #     blittable and deferred the real check to instantiation
    #     (`lower_storage`). `cop is not False` reproduces that.
    #   • the plain-CLASS shape gate (§10.1 rule 4: no parent, no interfaces, no
    #     methods) is retained. It is not a copyability fact — methods do not
    #     affect C++ trivial-copyability — but relaxing it would ADMIT new types
    #     to the trait emission, a behaviour change this port does not make.
    for name, d in decls.items():
        cop, _rel = verdicts[name]
        if cop is False:
            continue
        if type(d).__name__ == "UnionDecl":
            # UNIONs are indexed for the WALK (so `Number`, whose storage is the
            # `NumStore` UNION, resolves) but are NOT admitted to the legacy set.
            # The pre-port code never indexed unions, so none was ever a member;
            # admitting them now would be an unrelated behaviour change riding
            # along with this port. A UNION is kernel-internal storage and is
            # never itself an array element type in Envzn source.
            continue
        if not _legacy_shape_eligible(d):
            continue
        blittable.add(name)

    tables.blittable_types = blittable
    if _os.environ.get("EV_DUMP_BLITSET"):
        print("EV_BLITSET " + " ".join(sorted(blittable)))
    if _os.environ.get("EV_DUMP_BLIT2"):
        _m: dict = {True: "yes", False: "no ", None: " ? "}
        for _n in sorted(verdicts):
            _c, _r = verdicts[_n]
            print(f"EV_BLIT2 {_n:<40} copyable={_m[_c]} relocatable={_m[_r]}")


class _Ctx:
    """Decl index for the walk (declared types + the primitive/enum seed). `decls`
    is keyed by bare name, `qdecls` by `(name, module)` for every declaration."""

    __slots__ = ("decls", "enums", "interfaces", "primitives", "qdecls")

    def __init__(self, decls, enums, primitives, qdecls=None, interfaces=None):
        self.decls, self.enums, self.primitives = decls, enums, primitives
        self.qdecls = qdecls or {}
        self.interfaces = interfaces or set()


def _lookup_decl(name, namespace, cx: "_Ctx"):
    """The declaration a type name resolves to. A QUALIFIED name (`ns::Name`, or a
    bare name carrying a namespace) resolves through the qualified index first, so
    it reaches the dependency's declaration and never a same-named local one; a
    bare name keeps the bare index."""
    if not name:
        return None
    if "::" in name:
        # A joined spelling still reaching here is read as its parts.
        q_namespace, _separator, q_name = name.rpartition("::")
        q = (q_name, q_namespace)
    elif namespace:
        q = (name, namespace)
    else:
        q = None
    if q is not None:
        d = cx.qdecls.get(q)
        if d is not None:
            return d
    return cx.decls.get(name)


def _legacy_shape_eligible(d) -> bool:
    """The §10.1 shape gate for admission to `blittable_types`, preserved
    verbatim from the pre-port rules so the derived set does not shift:
    never walk up a hierarchy; a VALUE CLASS may have methods + IMPLEMENTS
    ("a value that also behaves"); a plain heap CLASS may not."""
    if class_parent_ref(d) is not None:
        return False
    if getattr(d, "fields", None) is None:  # not an aggregate
        return True
    is_class = hasattr(d, "is_value_class")
    if not is_class:
        return True  # STRUCT — fields decide alone
    # A `PRIMITIVE Foo { … }` body-bearing block (number / complex / decimal128)
    # IS a copy-by-value value class — type_resolution already folds `is_primitive`
    # into ClassInfo.is_value_class for exactly this reason. Checking only
    # `is_value_class` on the AST decl sent `Complex` and `Decimal128` down the
    # plain-heap-CLASS path, where their methods disqualified them, so neither
    # reached `blittable_types` and neither got an `ev_is_blittable<T>`
    # specialization — even though both are plainly copyable=yes/relocatable=yes.
    # That is what left `_ev_borrow_t<Complex>` with no way to know it was
    # blittable (complexSmoke).
    if getattr(d, "is_value_class", False) or getattr(d, "is_primitive", False):
        return True  # VALUE CLASS — fields decide
    # Plain (heap) CLASS: the strict shape.
    if class_interface_refs(d):
        return False
    if getattr(d, "methods", None):
        return False
    return True


def _aggregate_blit(d, cx: "_Ctx", subst: dict, seen: frozenset) -> tuple:
    """The conjunction over a STRUCT / CLASS / VALUE CLASS's DATA FIELDS, with
    this instantiation's type args bound. Blittability is a property of the data
    members alone — methods and IMPLEMENTS do not affect C++ trivial-copyability."""
    name = getattr(d, "name", None)
    if name is not None and name in seen:
        return _UNKNOWN  # recursive value type: own error
    seen = seen | ({name} if name else set())
    tparams = set(getattr(d, "type_params", None) or [])
    parts = []
    for f in getattr(d, "fields", None) or []:
        if getattr(f, "is_constant", False):
            continue  # `static constexpr`, not storage
        _ft = getattr(f, "type", None)
        if _ft is None:
            parts.append(_UNKNOWN)  # a field with no resolved type: never guessed
            continue
        parts.append(_type_blit(_ft, cx, tparams, subst, seen))
    if not parts:
        return _TRIVIAL  # empty aggregate
    return _conjoin(parts)


def _type_blit(t: "TypeRef", cx: "_Ctx", tparams: set, subst: dict, seen: frozenset) -> tuple:
    """The two-axis verdict for one TypeRef in FIELD position — i.e. "may this
    field be byte-copied / byte-moved", which is the question the enclosing
    aggregate's verdict is built from."""
    if t is None:
        return _UNKNOWN
    name = getattr(t, "name", None)

    # A REFERENCE field is a bare pointer: byte-copyable in the machine sense,
    # but copying it DUPLICATES AN ALIAS, which the constitution's definition
    # rules out ("without aliasing", I.J.i(a)). Relocating is fine — still
    # exactly one alias afterwards.
    if getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False):
        return _OWNING

    # ── ARRAY SHAPE IS DECIDED FIRST, BEFORE the stand-in check ──────────────
    # `K[] keys` is an ARRAY of K, not a bare K: the array's own layout settles
    # the verdict whatever K turns out to be, so it is DECIDED even though K is a
    # stand-in. Testing the stand-in name first (as an earlier draft did) made
    # `IntKeyedDictionary[K,V]` — fields `K[] keys`, `V[] vals`, `int32 count` —
    # report UNDECIDABLE when the honest answer is no/yes. It escaped the
    # derived-set diff only because that class is shape-ineligible anyway (it has
    # methods), so the bug was invisible there.
    #
    # SSO `T[N+]` — the one self-referential shape (see the header note).
    if getattr(t, "is_sso", False):
        return _PINNED
    # Any other array shape (`T[]`, `T[N]`, N-D) is heap-backed: owns a buffer,
    # so never trivially copyable; the pointer+length struct relocates cleanly.
    if getattr(t, "is_array", False) or (getattr(t, "fixed_dims", None) or []):
        return _OWNING

    # An unbound type parameter of the enclosing class — a STAND-IN. Substitute
    # if this is an instantiation, else undecidable. Never guessed.
    if name in subst:
        return subst[name]
    if name in tparams:
        return _UNKNOWN

    if name in _PINNED_NAMES:
        return _PINNED
    if name in cx.primitives or name in cx.enums:
        return _TRIVIAL

    if name in cx.interfaces:
        return _OWNING  # an interface field is an owning handle
    d = _lookup_decl(name, getattr(t, "namespace", None), cx)
    if d is None:
        return _UNKNOWN  # unseen dep type: never guessed

    # A heap CLASS field is stored as an owning handle `_ev_unique<T>`, whatever
    # T contains — do NOT recurse into it. A VALUE CLASS / STRUCT field is stored
    # as the bare value, so its own fields decide.
    if hasattr(d, "is_value_class") and not getattr(d, "is_value_class", False):
        return _OWNING

    # Bind this instantiation's args positionally onto the callee's params.
    inner = dict(subst)
    callee_tp = list(getattr(d, "type_params", None) or [])
    args = list(getattr(t, "params", None) or [])
    for i, p in enumerate(callee_tp):
        if i < len(args):
            inner[p] = _type_blit(args[i], cx, tparams, subst, seen)
        else:
            inner.pop(p, None)
    return _aggregate_blit(d, cx, inner, seen)


# The pre-port single-bit walk (`_struct_is_blittable` / `_class_is_blittable` /
# `_type_is_blittable`) was DELETED here (2026-07-29). The two-axis walk above
# subsumes it and `blittable_types` is now DERIVED from the copyable axis, so
# the old functions were unreachable — and they still referenced the removed
# `_NEVER_BLITTABLE_CONTAINERS`, which mypy caught as an undefined name.

# ── E1134: a VALUE CLASS whose field cannot be copied at all ─────────────────
#
# Types that can be NEITHER copied nor cloned. A mutex/condvar may be registered
# with the kernel by address and a thread handle owns an OS resource; `opaque` is
# type-ERASED storage, so no copy semantics can be honoured for it.
# DEAD-CANDIDATE 2026-11-06 — `_cxxrawthread` retired (RawThread holds an UNSAFE.HANDLE to a
# C thread box; native-array-primitive-design §12.3, as built). Remove after a clean full run.
#     "_cxxmutex", "_cxxcondvar", "_cxxrawthread", "opaque",
_UNCOPYABLE_FIELD_TYPES: frozenset[str] = frozenset(
    {
        "_cxxmutex",
        "_cxxcondvar",
        "opaque",
    }
)


def validate_value_class_copyability(program: "Program", ctx) -> None:
    """E1134 — a declared VALUE CLASS must be able to keep its copy-by-value
    promise. Fires ONLY when a field's type can be neither copied nor cloned.

    Deliberately NARROW. It does NOT fire on mere non-blittability: a VALUE CLASS
    that is not memcpy-safe is legitimate, and the kernel has three intentional
    ones (`DynamicString`, `DynamicByteBuffer`, `HashBucket` — all SSO-backed, so
    not trivially copyable and not trivially relocatable) which nonetheless
    deliver true value semantics via non-trivial copy/move constructors. Value
    semantics and memcpy-safety are different properties; VALUE CLASS promises
    only the first.

    The compiler does not silently reclassify — the dev is told to retype."""
    for c in getattr(program, "classes", None) or []:
        if not getattr(c, "is_value_class", False):
            continue
        for f in getattr(c, "fields", None) or []:
            if getattr(f, "is_constant", False):
                continue
            t = getattr(f, "type", None)
            nm = getattr(t, "name", None) if t is not None else None
            if nm not in _UNCOPYABLE_FIELD_TYPES:
                continue
            line = getattr(f, "line", 0) or getattr(c, "line", 0)
            detail = (
                f"VALUE CLASS `{c.name}` field `{getattr(f, 'name', '?')}` "
                f"has type `{nm}`, which cannot be copied or cloned"
            )
            if ces._ces:
                ces._ces.report_fatal(
                    1134, getattr(c, "source_file", "") or "", line, 0, detail=detail
                )
            else:
                raise ValueError(f"E1134: {detail}")


# E2098 element-type enforcement RETIRED with the object-array migration
# (2026-06-08): a non-blittable `T[]` now lowers to `_ObjectArray<T>`
# (clone-on-copy), so `T[]` is universal for every T and is no longer an
# error. `populate_blittable_types` above stays — the emitter and the
# kernel-header `ev_is_blittable<S>` trait emission still read the closure.
# Code E2098 is reserved (see diagnostic_messages.py).
