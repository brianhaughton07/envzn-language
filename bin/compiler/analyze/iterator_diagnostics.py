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
#   carry no owning class data. Rejects classes holding iterators as fields.
#   The reverse rule (iterator classes holding owning class fields) is
#   withdrawn.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Single class-level pass. First builds a registry of every class that
#   `IMPLEMENTS Iterator OF T` or `IMPLEMENTS BidirectionalIterator OF T`
#   (direct-only — transitive interface inheritance is rare in the kernel).
#   The registry spans the dependencies' classes too. Then walks every
#   class's fields, applying:
#
#     Rule A (E1112) — reject any field whose declared type resolves to an
#       iterator-implementing class or the interface name directly.
#
#   Rule B (E1113) — reject an owning class-typed field on an iterator
#   class — is WITHDRAWN and E1113 is retired; the `diagnose_iterators`
#   docstring says why.
#
#   Rule A applies uniformly to kernel + user code; interface-based
#   dispatch keeps the pass extensible without compiler-side class-name
#   hardcoding.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_iterators(program, dep_programs)    — public entry; runs Rule A
#   iterator_classes(program, dep_programs)      — the registry, deps included
#   holds_iterator(tref, names)                  — public Rule A type test
#   _iterator_interfaces / _interfaces_under_iterator / _template_of — helpers
#   _vouch_iterator_shape(program, names)        — the positive verdict
#   _collect_iterator_implementors(program)      — class-name registry
#   _is_iterator_typed(tref, names)              — Rule A type test
# ─────────────────────────────────────────────────────────────────────────────
"""Iterator-class structural diagnostics (E1112; E1113 retired).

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

  Rule B (E1113, WITHDRAWN; the code is retired) — Iterator-implementing classes
    could not have class-typed data fields. The iterator class stayed minimal —
    cursor state (primitives, STATUS, enum) and REFERENCE to source
    only. Owning class instances inside an iterator would extend the
    iterator's effective ownership graph and break the simplicity
    its safety model depends on.

Only Rule A fires today. It applies uniformly across kernel + user code; the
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


# Derived from the kernel: `Iterator` plus every INTERFACE that
# reaches it through EXTENDS/IMPLEMENTS. The hand-written list this replaces
# named `ReversibleIterator` and `RandomAccessIterator` — NEITHER IS DECLARED
# ANYWHERE IN THE KERNEL — and disagreed with its own sibling copy in
# `analyze/iterator_diagnostics.py`, which named only two. A list that can
# contain types that do not exist cannot be checked against anything.


def _iterator_interfaces() -> frozenset:
    """Does:    lists the kernel's iterator interfaces: `Iterator` and every INTERFACE that
             reaches it through EXTENDS/IMPLEMENTS, read from the active kernel inventory.
    When:    iterator_classes, _collect_iterator_implementors and _is_iterator_typed.
    Expects: nothing.
    Returns: a frozenset of interface names; empty when no kernel inventory is active.
    Mutates: nothing.
    Fails:   answers empty when no inventory is active; iterator_classes adds the interfaces
             the programs themselves declare.
    Errors:  never.
    """
    from compiler.common.kernel_inventory import active_interfaces_under

    return active_interfaces_under("Iterator")


def diagnose_iterators(program: "Program", dep_programs=None) -> None:
    """Does:    rejects a class field that holds an iterator (Rule A, E1112), then vouches
             ITERATOR_SHAPE.
    When:    the analyzer pipeline's `iterators` pass (pipeline_definition).
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by name,
             or None.
    Returns: nothing.
    Mutates: the program's verdict ledger, through _vouch_iterator_shape.
    Fails:   does nothing when no field holds an iterator type.
    Errors:  E1112 at the first field that holds one, fatal, so the build fails; with no CES
             engine, a ValueError naming E1112.

    The registry spans the dependencies' classes too: a field may hold the kernel's
    ArrayIterator. Rule B (E1113) was WITHDRAWN: it rejected Regex `MatchIterator` and Data
    `RowIterator`, which own the slot the kernel's ObjectIterator contract requires. The
    hazard it stood for, a REFERENCE returned by a method outliving a later MODIFY call on its
    receiver, is not iterator-specific, and a check for it is not built yet.
    """
    # Build a registry of classes that implement an iterator interface — the
    # dependencies' too: a field may hold the kernel's ArrayIterator.
    iterator_class_names = iterator_classes(program, dep_programs)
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
    _vouch_iterator_shape(program, iterator_class_names)  # every field judged


def _template_of(name: str) -> "str | None":
    """Does:    names the template an instance symbol came from:
             `ENVZN:Iterator[int32]` -> `Iterator`.
    When:    _interfaces_under_iterator, _collect_iterator_implementors and
             _is_iterator_typed, since run 2 retargets every ground use to an instance.
    Expects: name: a type name.
    Returns: the template's name, or None for a name that is not an instance.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return template_names.origin(name)[1] if template_names.is_instance_name(name) else None


def iterator_classes(program: "Program", dep_programs=None) -> set[str]:
    """Does:    lists every iterator type visible to this build: each interface that reaches
             `Iterator`, and each class implementing one, the module's own and each
             dependency's.
    When:    diagnose_iterators; the proof passes in access_proofs, array_proofs and
             object_shape_proofs.
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by name,
             or None.
    Returns: a set of interface and class names; it always holds `Iterator`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The module's classes alone missed a field holding the kernel's ArrayIterator; and the
    interface set once read only the scanned kernel headers, which a build that scanned none
    answered with nothing, so no field was ever judged.
    """
    programs = [program, *(dep_programs or {}).values()]
    interfaces = set(_iterator_interfaces()) | _interfaces_under_iterator(programs)
    out = set(interfaces)
    for each in programs:
        out |= _collect_iterator_implementors(each, interfaces)
    return out


def _interfaces_under_iterator(programs) -> set[str]:
    """Does:    finds `Iterator` and every interface whose EXTENDS chain reaches it, from the
             interface declarations themselves.
    When:    iterator_classes.
    Expects: programs: the Programs to read interfaces from.
    Returns: a set of interface names, always including `Iterator`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    vouches ITERATOR_SHAPE for every iterator class that still owes it: Rule A
             (E1112, fatal) judged every field and none holds an iterator.
    When:    diagnose_iterators, after Rule A passes.
    Expects: program: the analyzed Program. iterator_class_names: iterator_classes' set.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing when no ledger is open.
    Errors:  never.
    """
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
    """Does:    states Rule A's test: a field of this type would hold an iterator (E1112).
    When:    access_proofs and array_proofs, judging whether a field's type is legal.
    Expects: tref: a TypeRef, or None. names: iterator_classes' set.
    Returns: _is_iterator_typed's answer.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _is_iterator_typed(tref, names)


def _collect_iterator_implementors(program: "Program", interfaces=None) -> set[str]:
    """Does:    names the classes whose IMPLEMENTS list names an iterator interface.
    When:    iterator_classes, once per program.
    Expects: program: a Program. interfaces: the iterator interface names, or None to use
             _iterator_interfaces.
    Returns: a set of class names; an instance interface (`ENVZN:Iterator[int32]`) counts as
             its template.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Direct only: a class counts when it names an iterator interface itself; a class that
    reaches one only through another class is not collected. The interface set it matches
    against is transitive.
    """
    out: set[str] = set()
    for c in getattr(program, "classes", None) or []:
        for iface in interface_names(c):
            # An instance (`ENVZN:Iterator[int32]`, run 2) is its template's kind.
            name = _template_of(iface) or iface
            if name in (interfaces if interfaces is not None else _iterator_interfaces()):
                out.add(c.name)
                break
    return out


# DEAD-CANDIDATE 2026-12-03 — no caller: its only use was Rule B (E1113), withdrawn and its
# catalog entry retired. Remove after a clean full run:
# def _implements_iterator(cls, iterator_class_names: set[str]) -> bool:
#     """Does:    tests whether a class is a registered iterator class.
#     When:    no caller: its only use was the withdrawn Rule B (E1113).
#     Expects: cls: a ClassDecl. iterator_class_names: iterator_classes' set.
#     Returns: True when the class's name is in the set.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     return cls.name in iterator_class_names


def _is_iterator_typed(tref, iterator_class_names: set[str]) -> bool:
    """Does:    tests whether a type is an iterator: an iterator interface named directly
             (`Iterator OF T`) or a registered iterator class (`MyIterator`).
    When:    diagnose_iterators (Rule A); holds_iterator; tests/test_instance_names_in_checks.py.
    Expects: tref: a TypeRef, or None. iterator_class_names: iterator_classes' set.
    Returns: True when it is; an instance is checked as its template, and an implementor
             matches under either spelling. False for None or a nameless type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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


# DEAD-CANDIDATE 2026-12-03 — no caller: its only use was Rule B (E1113), withdrawn and its
# catalog entry retired. Remove after a clean full run:
# def _is_owning_class_field(field, class_names: set[str]) -> bool:
#     """Does:    tests whether a field owns a class instance (Rule B's test).
#     When:    no caller: its only use was the withdrawn Rule B (E1113).
#     Expects: field: a FieldDecl. class_names: the program's class names.
#     Returns: True when the field's type names a class in class_names; False for a REFERENCE
#              field, an array, a FOREIGN_TYPE field, or a missing or nameless type.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#     """
#     if getattr(field, "is_reference", False):
#         return False
#     t = field.type
#     if t is None:
#         return False
#     # Storage shorthand isn't a class instance.
#     if getattr(t, "is_array", False):
#         return False
#     # Foreign-typed (FOREIGN_TYPE) — opaque, allow.
#     if getattr(field, "foreign_cpp_type", None):
#         return False
#     # The type's name must resolve to a class in this program. (Conservative
#     # — interface field types are also class-shaped at runtime and forbidden
#     # by Rule B's intent.)
#     name = getattr(t, "name", None)
#     if not name:
#         return False
#     return name in class_names
