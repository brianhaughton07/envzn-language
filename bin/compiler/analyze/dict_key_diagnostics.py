# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/dict_key_diagnostics.py — Dictionary key-type interface check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.dict_key_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   For every `Dictionary[K, V]` declaration site, when K is a class
#   type, require K to declare `IMPLEMENTS Hashable, Equatable`. Reject
#   with E2037 otherwise. Primitive and String keys are accepted
#   unchanged — the kernel's default `std::unordered_map<K, V>`
#   instantiation uses `std::hash<K>` and `K::operator==`, both of
#   which the kernel header provides for those types.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `diagnose_dict_keys(program, dep_programs)` is the single public
#   entry. It reads the class catalog from `program.symbols.classes`,
#   then reads every TypeRef off the shared node index. For each
#   TypeRef whose name is `Dictionary`
#   and whose first param resolves to a known class K, the class's
#   `implements` list (with template tails stripped — `Hashable<T>` →
#   `Hashable`) is expanded along interface-parent chains (e.g.
#   `Comparable EXTENDS Equatable` from `interfaces.ev`) and the
#   transitive closure is checked against the required pair. Missing
#   entries fire E2037 fatal via `ces._ces.report_fatal`; the pass-
#   unit harness sees the ValueError. Parent metadata is sourced from
#   `program.interfaces` (kernel build) and every `dep_programs[*]
#   .interfaces` (consumer build — ENVZN.headers carries each
#   INTERFACE's EXTENDS clause verbatim).
#
#   Class-element machinery (the eventual `_EvHash<K>` / `_EvEqual<K>`
#   specialised functor templates) is not built yet. This pass delivers
#   only the analyzer-side rejection — the emit path for accepted class K is identical to the
#   primitive K path until that work happens.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _REQUIRED_IFACES                       — ("Hashable", "Equatable")
#
#   ─ Public entry
#       diagnose_dict_keys(program, dep_programs=None)
#
#   ─ Helpers
#       _dictionary_key(tr)                    — the key TypeRef of a Dictionary
#       _implemented_heads(cls)                — a class's IMPLEMENTS heads
#       _vouch_keys_hashable(program)          — the positive verdict
#       _strip_type_args(name)                 — `Foo<T>` / `Foo[T]` → `Foo`
#       _build_interface_parent_map(program, dep_programs)
#       _transitive_interface_closure(declared, parents)
# ─────────────────────────────────────────────────────────────────────────────
"""Dictionary key-type diagnostics.

At every
`Dictionary[K, V]` TypeRef declaration site, classify K. When K is a
class type, require it to declare `IMPLEMENTS Hashable` AND
`IMPLEMENTS Equatable`; reject with E2037 otherwise.

Primitive and String keys are accepted unchanged — the kernel's
default `std::unordered_map<K, V>` instantiation uses `std::hash<K>`
and `K::operator==`, both of which the kernel header provides for
those types.

Class-element machinery (the eventual `_EvHash<K>` / `_EvEqual<K>`
specialised functor templates) is not built yet. This pass delivers
only the analyzer-side rejection; the emit path for accepted class K is identical to the
primitive K path until that work happens.

Closes L-11.
"""

from __future__ import annotations

from compiler.analyze.control_flow_scope import index_for
from compiler.common import template_names

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.supertype_edges import (
    class_interface_refs,
    interface_parent_refs,
    qualified_edge_name,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

# Required interfaces a class K must declare to qualify as a
# Dictionary key. Both checked against the class's `implements`
# list (template-stripped to the bare name — e.g. `Hashable<T>`
# becomes `Hashable`).
_REQUIRED_IFACES: tuple[str, ...] = ("Hashable", "Equatable")


def _dictionary_key(tr):
    """Does:    reads the key TypeRef of a `Dictionary[K, ...]` use.
    When:    diagnose_dict_keys, for every TypeRef in the program; also test_templates_m2.
    Expects: tr: a TypeRef. A use RETARGET pointed at an instance carries an `origin`
             (name, params) and is read through it.
    Returns: the first type parameter; None when the type is not Dictionary or has no
             parameters.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    origin = getattr(tr, "origin", None)
    name, params = (
        (origin[0], origin[1])
        if origin is not None
        else (getattr(tr, "name", None), getattr(tr, "params", None))
    )
    if name != "Dictionary" or not params:
        return None
    return params[0]


def _implemented_heads(cls) -> set:
    """Does:    lists the interfaces a class names in IMPLEMENTS, by template head.
    When:    diagnose_dict_keys, for a class used as a Dictionary key; also
             test_templates_m2.
    Expects: cls: a ClassDecl.
    Returns: the set of interface names: an edge RETARGET renamed to an instance answers by
             its template's name (M2), any other edge by qualified_edge_name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    M1 keeps an instance name whole in `_strip_type_args`, which is right for a key and wrong
    for this question, which asks by name.
    """
    out = set()
    for i in class_interface_refs(cls):
        out.add(
            template_names.origin(i.name)[1]
            if template_names.is_instance_name(i.name)
            else qualified_edge_name(i)
        )
    return out


def diagnose_dict_keys(
    program: "Program", dep_programs: "dict[str, Program] | None" = None, index=None
) -> None:
    """Does:    rejects a class-typed Dictionary key that does not implement both Hashable and
             Equatable, directly or through an interface's EXTENDS chain, and vouches the
             positive branch.
    When:    the analyzer pipeline's `dict_keys` pass (pipeline_definition); also
             test_passes.
    Expects: program: the analyzed Program with its `symbols` tables. dep_programs: the
             dependencies' Programs by name, or None; their interfaces supply the kernel's
             EXTENDS chains. index: the node index, or None to build one.
    Returns: nothing.
    Mutates: the verdict ledger, through _vouch_keys_hashable, once no key is refused.
    Fails:   does nothing when the program has no symbol tables. A key that is a primitive,
             String, a type parameter or any name the tables do not hold as a class is not
             judged: the kernel's std::hash specialisations cover the first two.
    Errors:  E2037, fatal, so the build fails, attributed to the key class's own declaration
             (the Dictionary TypeRef carries no location), with situation missing_hashable,
             missing_equatable or missing_both. With no CES engine, a ValueError.

    `IMPLEMENTS Comparable[K]` satisfies Equatable transitively (the kernel's
    `INTERFACE Comparable[T] EXTENDS Equatable[T]`). Every TypeRef is read once, off the
    shared node index.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    class_names = set(tables.classes.keys())
    classes_by_name = tables.classes

    parents = _build_interface_parent_map(program, dep_programs)

    # Every TypeRef once, off the shared node index.
    for tr in (
        e.node
        for e in index_for(program, index, getattr(program, "source_file", "") or "").nodes_of_kind(
            "TypeRef"
        )
    ):
        k = _dictionary_key(tr)
        if k is None:
            continue
        k_name = getattr(k, "name", None)
        if not k_name or k_name == "?":
            continue
        # Only enforce for class types — primitives and String fall
        # through to the kernel's std::hash specialisations.
        if k_name not in class_names:
            continue
        cls = classes_by_name.get(k_name)
        if cls is None:
            continue
        # Strip template tails on parametric IMPLEMENTS entries, then
        # walk each declared interface's EXTENDS chain to collect the
        # transitive closure (so Comparable satisfies Equatable).
        implements_bare = _implemented_heads(cls)
        transitive = _transitive_interface_closure(implements_bare, parents)
        missing = [iface for iface in _REQUIRED_IFACES if iface not in transitive]
        if missing:
            mset = set(missing)
            if mset == {"Hashable"}:
                situation = "missing_hashable"
            elif mset == {"Equatable"}:
                situation = "missing_equatable"
            else:
                situation = "missing_both"
            if ces._ces:
                # The actionable site is the key class itself (it must add
                # `IMPLEMENTS Hashable, Equatable`); attribute there. The
                # Dictionary TypeRef usage carries no source location.
                ces._ces.report_fatal(
                    2037,
                    getattr(cls, "source_file", "") or "",
                    getattr(cls, "line", 0) or 0,
                    0,
                    situation=situation,
                )
            raise ValueError(
                f"Dictionary key type `{k_name}` is a class but does "
                f"not declare `IMPLEMENTS {' AND '.join(missing)}`. "
                f"Class-typed Dictionary keys must declare "
                f"`IMPLEMENTS Hashable, Equatable` (and provide hash() "
                f"and isEqualTo() implementations). Alternatively, use "
                f"a primitive or String key. "
                f"See ENVZN_CONSTITUTION.md §Memory Model > Dictionary."
            )
    _vouch_keys_hashable(program)


def _vouch_keys_hashable(program) -> None:
    """Does:    vouches DICTIONARY_KEY_HASHABLE on every class of this program that owes it: the
             positive branch of E2037.
    When:    diagnose_dict_keys, after its walk refused no key.
    Expects: program: the Program, possibly carrying a verdict_ledger.
    Returns: nothing.
    Mutates: the verdict ledger, recording the claim with source "dict_keys".
    Fails:   does nothing when there is no ledger.
    Errors:  none of its own; an error from vouch propagates.

    The walk refused no key, so every class this module uses as a Dictionary key implements
    Hashable and Equatable; a key use elsewhere — a template's K, another module's — is held
    by Dictionary's own qualifier (K IS ... Hashable AND Equatable[K]).
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    for cls in getattr(program, "classes", None) or []:
        if ledger.has_entry(cls) and ledger.entry_of(cls).owes(owed.DICTIONARY_KEY_HASHABLE.name):
            vouch(program, cls, owed.DICTIONARY_KEY_HASHABLE, "dict_keys")


# ── Interface-parent helpers ──────────────────────────────────────────────


def _strip_type_args(name: str) -> str:
    """Does:    strips a `<T>` / `[T]` template tail: `Comparable<DateTime>` and
             `Comparable[DateTime]` both become `Comparable`.
    When:    no caller in the compiler since the node-index walk replaced the local TypeRef
             walker; test_templates_m1 still checks it.
    Expects: name: a type name as written.
    Returns: the bare name, stripped of whitespace; a template instance's generated name
             unchanged, since an instance keeps its whole name
             (declaration_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(name):
        return name  # an instance keeps its whole name — declaration_key
    return name.split("<", 1)[0].split("[", 1)[0].strip()


def _build_interface_parent_map(program, dep_programs):
    """Does:    maps every interface visible to this build to its EXTENDS parents.
    When:    diagnose_dict_keys, before its walk.
    Expects: program: the Program. dep_programs: the dependencies' Programs by name, or None.
    Returns: {interface name: [parent names]}, each parent by qualified_edge_name; an interface
             with no EXTENDS maps to an empty list. A dependency's entry replaces a same-named
             one from the program.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    ENVZN.headers preserves each `INTERFACE ... EXTENDS ...` clause, so consumer builds pick
    up the kernel chain (Comparable -> Equatable, ReferenceIterator -> Iterator, etc.) without
    any hardcoded table here.
    """
    parents: dict[str, list] = {}

    def _absorb(ifaces) -> None:
        """Does:    records each interface's parent list in the enclosing `parents` map.
        When:    _build_interface_parent_map, once for the program and once per dependency.
        Expects: ifaces: a list of InterfaceDecls, or None.
        Returns: nothing.
        Mutates: parents: one entry per interface, overwriting an earlier one of the same name.
        Fails:   does nothing for None or an empty list.
        Errors:  never.
        """
        for i in ifaces or []:
            parents[i.name] = [qualified_edge_name(e) for e in interface_parent_refs(i)]

    _absorb(getattr(program, "interfaces", None))
    for dp in (dep_programs or {}).values():
        _absorb(getattr(dp, "interfaces", None))
    return parents


def _transitive_interface_closure(declared: set, parents: dict) -> set:
    """Does:    expands a set of interface names across the parent DAG.
    When:    diagnose_dict_keys, on a key class's implemented interfaces.
    Expects: declared: interface names. parents: the map from _build_interface_parent_map.
    Returns: every declared name plus each ancestor reachable through `parents`; a name
             `parents` does not hold is kept with no ancestors.
    Mutates: nothing.
    Fails:   never; a cycle in malformed input is cut by the `seen` guard.
    Errors:  never.

    `parents` maps each interface to a LIST of parents (I.K.ii(a)), so this
    walks a DAG rather than a chain, and `seen` also stops a diamond from walking the same
    ancestor twice.
    """
    closure: set = set()
    for name in declared:
        # `parents` maps each interface to a LIST of parents (I.K.ii(a)), so
        # this walks a DAG rather than a chain. `seen` guards against malformed
        # input and also stops a diamond reaching the same ancestor twice.
        seen: set = set()
        stack = [name]
        while stack:
            cur = stack.pop()
            if cur is None or cur in seen:
                continue
            seen.add(cur)
            closure.add(cur)
            stack.extend(parents.get(cur) or [])
    return closure


# ── TypeRef walker ────────────────────────────────────────────────────────
