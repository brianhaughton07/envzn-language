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
#   Phase 7 of the analyzer-pass implementation plan.
#   `diagnose_dict_keys(program, dep_programs)` is the single public
#   entry. It reads the class catalog from `program.symbols.classes`,
#   then walks every TypeRef anywhere in the AST (via the local
#   `_iter_type_refs`). For each TypeRef whose name is `Dictionary`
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
#   specialised functor templates from Bug #28's spec) lands separately
#   with L-15.1 / L-15.3. Phase 7 only delivers the analyzer-side
#   rejection — the emit path for accepted class K is identical to the
#   primitive K path until that work happens.
#
#   The local `_iter_type_refs` mirrors `analyzer_support`'s helper of the
#   same name; it was duplicated here to avoid a circular import (the
#   module driver, where that helper used to live, imported this module).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Module constants
#       _REQUIRED_IFACES                       — ("Hashable", "Equatable")
#
#   ─ Public entry
#       diagnose_dict_keys(program, dep_programs=None)
#
#   ─ Helpers
#       _strip_type_args(name)                 — `Foo<T>` / `Foo[T]` → `Foo`
#       _iter_type_refs(obj)                   — local TypeRef walker
# ─────────────────────────────────────────────────────────────────────────────
"""Dictionary key-type diagnostics.

Phase 7 of the analyzer-pass implementation plan: at every
`Dictionary[K, V]` TypeRef declaration site, classify K. When K is a
class type, require it to declare `IMPLEMENTS Hashable` AND
`IMPLEMENTS Equatable`; reject with E2037 otherwise.

Primitive and String keys are accepted unchanged — the kernel's
default `std::unordered_map<K, V>` instantiation uses `std::hash<K>`
and `K::operator==`, both of which the kernel header provides for
those types.

Class-element machinery (the eventual `_EvHash<K>` / `_EvEqual<K>`
specialised functor templates from Bug #28's spec) lands separately
with L-15.1 / L-15.3. Phase 7 only delivers the analyzer-side
rejection; the emit path for accepted class K is identical to the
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
# DEAD-CANDIDATE 2026-10-07 — used only by the retired walker below:
# from compiler.common.ast_nodes import TypeRef

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

# Required interfaces a class K must declare to qualify as a
# Dictionary key. Both checked against the class's `implements`
# list (template-stripped to the bare name — e.g. `Hashable<T>`
# becomes `Hashable`).
_REQUIRED_IFACES: tuple[str, ...] = ("Hashable", "Equatable")


def _dictionary_key(tr):
    """The key TypeRef of a `Dictionary[K, …]` use, or None. A use RETARGET
    pointed at an instance is read through its ORIGIN (M2, #76 §6.3.1)."""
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
    """The interfaces a class names in IMPLEMENTS, by template head. An edge
    RETARGET renamed to an instance answers by its template (M2): M1 keeps the
    instance name whole in `_strip_type_args`, which is right for a key and wrong
    for this question, which asks by name."""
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
    """Walk every TypeRef in the program; for each `Dictionary[K, V]`
    where K is a class type, verify K declares IMPLEMENTS Hashable
    and IMPLEMENTS Equatable. Interface-parent chains are walked, so
    `IMPLEMENTS Comparable[K]` satisfies Equatable transitively (the
    kernel's `INTERFACE Comparable[T] EXTENDS Equatable[T]`). Reject
    with E2037 otherwise."""
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    class_names = set(tables.classes.keys())
    classes_by_name = tables.classes

    parents = _build_interface_parent_map(program, dep_programs)

    # Every TypeRef once, off the shared node index (Phase 7 step 7) — the
    # module-local reflective `_iter_type_refs` it replaces reached the same set.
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
    """The positive branch of E2037 (Phase 9 of 11, step 4): the walk refused no
    key, so every class this module uses as a Dictionary key implements Hashable
    and Equatable; a key use elsewhere — a template's K, another module's — is
    held by Dictionary's own qualifier (K IS … Hashable AND Equatable[K])."""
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
    """Strip `<T>` / `[T]` template tails. `Comparable<DateTime>` /
    `Comparable[DateTime]` both → `Comparable`."""
    if template_names.is_instance_name(name):
        return name  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    return name.split("<", 1)[0].split("[", 1)[0].strip()


def _build_interface_parent_map(program, dep_programs):
    """Build {interface_bare_name: parent_bare_name | None} from every
    InterfaceDecl visible to this build — current program +
    dep_programs values. ENVZN.headers preserves each `INTERFACE …
    EXTENDS …` clause, so consumer builds pick up the kernel chain
    (Comparable → Equatable, ReferenceIterator → Iterator, etc.)
    without any hardcoded table here."""
    parents: dict[str, list] = {}

    def _absorb(ifaces) -> None:
        for i in ifaces or []:
            parents[i.name] = [qualified_edge_name(e) for e in interface_parent_refs(i)]

    _absorb(getattr(program, "interfaces", None))
    for dp in (dep_programs or {}).values():
        _absorb(getattr(dp, "interfaces", None))
    return parents


def _transitive_interface_closure(declared: set, parents: dict) -> set:
    """Expand a set of declared interface bare names across the parent
    DAG. Cycle-safe (parent chains can't cycle in well-formed
    source, but `seen` guards against malformed input regardless)."""
    closure: set = set()
    for name in declared:
        # `parents` maps each interface to a LIST of parents since 2026-09-14
        # (I.K.ii(a)), so this walks a DAG rather than a chain. `seen` was
        # already here as a malformed-input guard and now carries a second,
        # ordinary job: a diamond reaches the same ancestor twice.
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


# ── DEAD-CANDIDATE 2026-10-07 — the local TypeRef walker E2037 used before the node index
# (Phase 7 step 7); remove after a clean full-suite run.
# def _iter_type_refs(obj):
#     """Recursively yield every TypeRef anywhere in the AST. Mirrors
#     the `_iter_type_refs` helper in analyzer_support.py — duplicated
#     here when it lived in module_driver.py, to avoid a circular import
#     (module_driver imported this module, not vice versa)."""
#     from dataclasses import fields as dc_fields, is_dataclass
#     if isinstance(obj, TypeRef):
#         yield obj
#     if isinstance(obj, (str, int, float, bool)) or obj is None:
#         return
#     if isinstance(obj, (list, tuple)):
#         for item in obj:
#             yield from _iter_type_refs(item)
#     elif is_dataclass(obj):
#         for f in dc_fields(obj):
#             yield from _iter_type_refs(getattr(obj, f.name))
