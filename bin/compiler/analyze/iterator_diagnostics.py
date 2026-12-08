# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/iterator_diagnostics.py — Iterator-class structural rules
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.iterator_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Path-1A memory-model rules that keep iterators thin and scope-local.
#   The §Iterator mutation-lock + reverse-declaration destruction-order
#   safety story only holds when iterator instances stay temporary and
#   carry no owning class data. Rejects both directions: classes holding
#   iterators as fields, and iterator classes holding owning class fields.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Single class-level pass. First builds a registry of every class that
#   `IMPLEMENTS Iterator OF T` or `IMPLEMENTS BidirectionalIterator OF T`
#   (direct-only — transitive interface inheritance is rare in the kernel).
#   Then walks every class's fields, applying:
#
#     Rule A (E1112) — reject any field whose declared type resolves to an
#       iterator-implementing class or the interface name directly.
#     Rule B (E1113) — for every iterator-implementing class, reject any
#       owning class-typed field. REFERENCE fields, storage shorthand
#       (`T[]` / `{T}` / `{K: V}`), and FOREIGN_TYPE-shaped fields are
#       exempt — only true ownership is in scope.
#
#   Both rules apply uniformly to kernel + user code; interface-based
#   dispatch keeps the pass extensible without compiler-side class-name
#   hardcoding.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_iterators(program)                  — public entry; runs Rules A+B
#   _collect_iterator_implementors(program)      — class-name registry
#   _implements_iterator(cls, names)             — Rule B applicability
#   _is_iterator_typed(tref, names)              — Rule A type test
#   _is_owning_class_field(field, class_names)   — Rule B field test
# ─────────────────────────────────────────────────────────────────────────────
"""Iterator-class structural diagnostics (E1112 / E1113).

Two rules from the Path-1A memory model. Both keep iterators thin and
temporary — the §Iterator mutation-lock + reverse-declaration
destruction order is the entire safety story for iterator REFERENCE
fields, and that story only holds if iterators stay scope-local and
don't accrete state.

  Rule A (E1112) — Iterator-implementing class cannot be held as a
    data field. Any field whose declared type resolves to a class that
    `IMPLEMENTS Iterator OF T` or `IMPLEMENTS BidirectionalIterator
    OF T` (transitively) is rejected. Iterators live on the stack as
    locals or as method-return values; they are never long-lived
    state.

  Rule B (E1113) — Iterator-implementing classes cannot have class-
    typed data fields. The iterator class itself stays minimal —
    cursor state (primitives, STATUS, enum) and REFERENCE to source
    only. Owning class instances inside an iterator would extend the
    iterator's effective ownership graph and break the simplicity
    its safety model depends on.

Both rules apply uniformly across kernel + user code; the
interface-based dispatch makes them extensible without compiler-side
class-name hardcoding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import template_names
from compiler.common.supertype_edges import interface_names

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Derived from the kernel (2026-09-15): `Iterator` plus every INTERFACE that
# reaches it through EXTENDS/IMPLEMENTS. The hand-written list this replaces
# named `ReversibleIterator` and `RandomAccessIterator` — NEITHER IS DECLARED
# ANYWHERE IN THE KERNEL — and disagreed with its own sibling copy in
# `analyze/iterator_diagnostics.py`, which named only two. A list that can
# contain types that do not exist cannot be checked against anything.


def _iterator_interfaces() -> frozenset:
    from compiler.common.kernel_inventory import active_interfaces_under

    return active_interfaces_under("Iterator")


def diagnose_iterators(program: "Program", dep_programs=None) -> None:
    """Run Rules A and B against every class in the program."""
    # Build a registry of classes that implement an iterator interface — the
    # dependencies' too: a field may hold the kernel's ArrayIterator (gh #547).
    iterator_class_names = iterator_classes(program, dep_programs)
    # DEAD-CANDIDATE 2026-10-16 — only Rule B (withdrawn, below) read it:
    # class_names = {c.name for c in program.classes}
    source_file = getattr(program, "source_file", "")

    for c in program.classes:
        # Rule A — fields holding an iterator type.
        for f in c.fields or []:
            if _is_iterator_typed(f.type, iterator_class_names):
                line = getattr(f, "line", 0) or getattr(c, "line", 0)
                if ces._ces:
                    ces._ces.report_fatal(1112, source_file, line, 0)
                raise ValueError(
                    f"line {line}: class `{c.name}.{f.name}` is an "
                    f"iterator type — iterators cannot be held as data "
                    f"fields. See E1112."
                )
        # DEAD-CANDIDATE 2026-10-16 — Rule B (E1113) WITHDRAWN (Brian, 2026-10-16).
        # It never fired on a real iterator until #76 run 2 named the IMPLEMENTS
        # edge as an instance; then it rejected Regex `MatchIterator` and Data
        # `RowIterator`, which own the slot the kernel's ObjectIterator contract
        # REQUIRES (interfaces.ev:412 — "refreshes the iterator's owned slot").
        # The hazard it stood for is real but is not iterator-specific: a REFERENCE
        # returned by a method outlives a later MODIFY call on its receiver in ANY
        # class, because the reference provers record no loan for a source they
        # cannot trace. Tracked in gh #445; negatives/refFromMethod*.
        # if _implements_iterator(c, iterator_class_names):
        #     for f in (c.fields or []):
        #         if _is_owning_class_field(f, class_names):
        #             line = getattr(f, "line", 0) or getattr(c, "line", 0)
        #             if ces._ces:
        #                 ces._ces.report_fatal(1113, source_file, line, 0)
        #             raise ValueError(
        #                 f"line {line}: iterator class `{c.name}` declares "
        #                 f"class-typed field `{f.name}: {f.type.name}` — "
        #                 f"iterators must stay thin (REFERENCE + value-type "
        #                 f"fields only). See E1113."
        #             )
    _vouch_iterator_shape(program, iterator_class_names)  # every field judged


def _template_of(name: str) -> "str | None":
    """The template an instance symbol came from (`ENVZN:Iterator[int32]` →
    `Iterator`), or None for any other name — run 2 retargets every ground use."""
    return template_names.origin(name)[1] if template_names.is_instance_name(name) else None


def iterator_classes(program: "Program", dep_programs=None) -> set[str]:
    """Every iterator type visible to this build — each interface that reaches
    `Iterator`, and each class implementing one — the module's own and each
    dependency's (gh #547). The module's classes alone let a field hold the
    kernel's ArrayIterator; and the interface set read only the scanned kernel
    headers, which a build that scanned none answered with nothing, so no field
    was ever judged."""
    programs = [program, *(dep_programs or {}).values()]
    interfaces = set(_iterator_interfaces()) | _interfaces_under_iterator(programs)
    out = set(interfaces)
    for each in programs:
        out |= _collect_iterator_implementors(each, interfaces)
    return out


def _interfaces_under_iterator(programs) -> set[str]:
    """`Iterator` and every interface whose EXTENDS chain reaches it, from the
    interface declarations themselves."""
    from compiler.common.supertype_edges import interface_parent_refs, qualified_edge_name

    parents: dict[str, list[str]] = {}
    for each in programs:
        for i in getattr(each, "interfaces", None) or []:
            parents[i.name] = [
                _template_of(n) or n
                for n in (qualified_edge_name(e) for e in interface_parent_refs(i))
            ]
    found = {"Iterator"}
    changed = True
    while changed:
        changed = False
        for name, ups in parents.items():
            if name not in found and any(u in found for u in ups):
                found.add(name)
                changed = True
    return found


def _vouch_iterator_shape(program, iterator_class_names) -> None:
    """ITERATOR_SHAPE (Phase 9 of 11, step 4): Rule A (E1112, fatal) judged every
    field of every class and none holds an iterator."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import ITERATOR_SHAPE
    from compiler.analyze.acceptance.proof import vouch

    for c in program.classes:
        if (
            c.name in iterator_class_names
            and ledger.has_entry(c)
            and ITERATOR_SHAPE.name in ledger.entry_of(c).outstanding
        ):
            vouch(program, c, ITERATOR_SHAPE, "iterators")


def holds_iterator(tref, names: set[str]) -> bool:
    """Rule A's test: a field of this type would hold an iterator (E1112)."""
    return _is_iterator_typed(tref, names)


def _collect_iterator_implementors(program: "Program", interfaces=None) -> set[str]:
    """Names of classes whose `implements` list includes an iterator
    interface. Direct-only for the MVP — transitive interface inheritance
    is rare in the kernel; widen later if a user pattern surfaces."""
    out: set[str] = set()
    for c in getattr(program, "classes", None) or []:
        for iface in interface_names(c):
            # An instance (`ENVZN:Iterator[int32]`, run 2) is its template's kind.
            name = _template_of(iface) or iface
            if name in (interfaces if interfaces is not None else _iterator_interfaces()):
                out.add(c.name)
                break
    return out


def _implements_iterator(cls, iterator_class_names: set[str]) -> bool:
    """True iff cls itself implements an iterator interface."""
    return cls.name in iterator_class_names


def _is_iterator_typed(tref, iterator_class_names: set[str]) -> bool:
    """True iff `tref` resolves to a class that implements Iterator /
    BidirectionalIterator. Catches both the interface name directly
    (`Iterator OF T`) and concrete iterator class types (`MyIterator`)."""
    if tref is None:
        return False
    name = getattr(tref, "name", None)
    if not name:
        return False
    # An instance (`ENVZN:Iterator[int32]`, run 2) is checked as its template;
    # an implementor may be registered under either spelling.
    template = _template_of(name) or name
    # Interface declared directly as the field type.
    if template in _iterator_interfaces():
        return True
    # Concrete iterator class type — registered as an iterator implementor.
    return name in iterator_class_names or template in iterator_class_names


def _is_owning_class_field(field, class_names: set[str]) -> bool:
    """True iff `field` declares an owning class-typed field (Rule B
    rejects). REFERENCE fields are exempt. Storage shorthands
    (T[], {T}, {K: V}) are exempt — they're value-typed collections."""
    if getattr(field, "is_reference", False):
        return False
    t = field.type
    if t is None:
        return False
    # Storage shorthand isn't a class instance.
    if getattr(t, "is_array", False):
        return False
    # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
    # if getattr(t, "is_brace", False):
    #     return False
    # Foreign-typed (FOREIGN_TYPE) — opaque, allow.
    if getattr(field, "foreign_cpp_type", None):
        return False
    # The type's name must resolve to a class in this program. (Conservative
    # — interface field types are also class-shaped at runtime and forbidden
    # by Rule B's intent.)
    name = getattr(t, "name", None)
    if not name:
        return False
    return name in class_names
