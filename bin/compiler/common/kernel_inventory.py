# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/kernel_inventory.py — the kernel type inventory
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.kernel_inventory
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   WHICH TYPES DOES THE KERNEL DECLARE, AND WHICH OF THEM ARE PARAMETRIC —
#   answered from the one parse of `ENVZN.headers` (`inventory_from_program`),
#   before the analyzer's passes run.
#
#   It replaces a hand-written `frozenset` of ten names that every module build
#   consulted to decide whether `Array[T]` was a generic instantiation or a
#   fixed-array bound. The kernel declares 51 parametric types. The list named
#   10, had never included `Array`, and drifted silently every time a parametric
#   type was added — because nothing could tell it had.
#
#   NOT A TOKEN SCAN. The inventory is derived from the
#   ONE parse of `ENVZN.headers` (`inventory_from_program`, below), the same
#   function the kernel's own build uses on its sources. The reason below no
#   longer holds: a headers parse that fails is E9024 and stops the build,
#   it is not swallowed, so there is no "lose every type at once"
#   case left to degrade from. Kept as the record of why the scan existed.
#
#   WHY A TOKEN SCAN AND NOT A PARSE. `ENVZN.headers` was already being parsed
#   in full, into a Program, to populate the same information. That parse is
#   ALL-OR-NOTHING: one construct the headers grammar cannot yet read throws,
#   the caller swallows it (`except Exception: pass`, a documented tolerance for
#   headers-parser gaps), and the compiler loses EVERY kernel type at once
#   rather than the one it tripped on. That is not hypothetical — it is what
#   made `Array[HttpHeader]` report "fixed-array bound: int literal or
#   CONSTANT".
#
#   A declaration header is a fixed, tiny shape:
#
#       [modifiers] CLASS|INTERFACE|STRUCT|ENUM|GROUP  Name  [ '[' params ']' | 'OF' p ]
#
#   Reading it off the TOKEN STREAM needs no grammar beyond that, so a construct
#   this scanner does not understand costs exactly the declaration it sits in
#   and nothing else. Degradation is per-type instead of total.
# ─────────────────────────────────────────────────────────────────────────────
"""The kernel type inventory, built from the parsed `ENVZN.headers`. See module banner."""

# PLACEMENT: the SHARED ROOT, not `analyze/`.
#
# This is a SEAM module — the inventory is built before the analyzer runs, and
# its answers are consumed by `analyze/`, `evir/`, `cxx_emit/` AND `primitives`
# (11 import sites across every phase). Living under `analyze/` made the EMITTER
# import `compiler.analyze` to read a scanned FACT, which `run_emitter_purity.sh`
# correctly flags as a layering violation: "the emitter must not import
# compiler.analyze (consume stamped facts, not passes)".
#
# The gate was right and the fix is the placement, not an exemption. A GROUP
# membership list is shared infrastructure of the same kind as `primitives.py`
# and `conversions.py`, which sit here for exactly this reason — every phase
# needs them and none owns them. Nothing here runs an analyzer pass.
from __future__ import annotations


# The TOKEN SCAN that builds an inventory from `ENVZN.headers` (tests only) lives
# in `parse/kernel_scan.py`, because it runs the lexer. This module keeps the
# inventory itself and the per-build active copy, and imports no phase: every
# phase reads it, so it belongs in `common/`.


class KernelInventory:
    """`{name: [type_param, ...]}` for every type the kernel declares, plus
    `{group: [member, ...]}` for every GROUP it declares.

    `parametric` is the subset with a non-empty parameter list — the question
    the fixed-array reclassifier and `expr_typing` ask. `groups` answers the
    other hand-copied question: which classes are the kernel's collections.
    `GROUP Collectors` was mirrored by hand into four separate compiler
    frozensets, three of which had drifted from it.
    """

    __slots__ = ("types", "parametric", "groups", "supers", "kinds", "source")

    def __init__(
        self,
        types: dict,
        source: str = "",
        groups: "dict | None" = None,
        supers: "dict | None" = None,
        kinds: "dict | None" = None,
    ) -> None:
        """Does:    builds an inventory from each type's parameter list and, when given, the
                 groups, supertypes and kinds.
        When:    inventory_from_program; parse/kernel_scan.scan, the token scan tests still
                 compare against.
        Expects: types: type name -> its type parameters, empty for a non-parametric type.
                 source: where the inventory was read from, or "". groups: GROUP name -> members
                 as written, or None. supers: type name -> supertype names, or None. kinds: type
                 name -> "CLASS", "NAMESPACE", "INTERFACE", "STRUCT", "ENUM" or "GROUP", or None.
        Returns: nothing.
        Mutates: self: sets types, parametric (the entries of `types` with a non-empty list),
                 groups, supers, kinds and source. `types` is held, not copied.
        Fails:   never.
        Errors:  never.
        """
        self.types: dict = types
        self.parametric: dict = {
            type_name: type_params for type_name, type_params in types.items() if type_params
        }
        self.groups: dict = groups or {}
        self.supers: dict = supers or {}
        self.kinds: dict = kinds or {}
        self.source = source

    def descendants_of(self, root: str) -> frozenset:
        """Does:    collects `root` plus every declared type that reaches it through
                 EXTENDS/IMPLEMENTS, transitively.
        When:    interfaces_under; active_descendants_of, for evir/shape_queries.
        Expects: root: a type name, spelled as `supers` spells its entries.
        Returns: the names, as a frozenset that always holds `root`, declared or not.
        Mutates: nothing.
        Fails:   answers `{root}` alone when nothing reaches it, `supers` empty included.
        Errors:  never.

        Answers "which interfaces ARE iterators" without a list of names: the hand-written one
        named two types the kernel does not declare (`RandomAccessIterator`,
        `ReversibleIterator`) and its sibling copy in another phase disagreed with it.
        """
        descendants = {root}
        changed = True
        # A fixed point: each pass can add types whose supertype joined on the last one.
        while changed:
            changed = False
            for type_name, supertype_names in self.supers.items():
                # A new descendant is one not yet counted that names a counted type as a supertype.
                if type_name not in descendants and any(
                    supertype_name in descendants for supertype_name in supertype_names
                ):
                    descendants.add(type_name)
                    changed = True
        return frozenset(descendants)

    def interfaces_under(self, root: str) -> frozenset:
        """Does:    picks the INTERFACES out of `descendants_of(root)`, `root` itself included when
                 it is one; concrete implementers are excluded.
        When:    active_interfaces_under, for the two _iterator_interfaces readers
                 (common/type_resolution, analyze/iterator_diagnostics).
        Expects: root: a type name.
        Returns: the interface names, as a frozenset.
        Mutates: nothing.
        Fails:   answers empty when `kinds` records no interface among them.
        Errors:  never.
        """
        return frozenset(
            type_name
            for type_name in self.descendants_of(root)
            if self.kinds.get(type_name) == "INTERFACE"
        )

    def group(self, name: str) -> frozenset:
        """Does:    lists the members of kernel `GROUP name`. NOT transitive: the caller composes,
                 as `group_members` does for local groups.
        When:    no caller in the compiler today; a pass reads the active build's groups through
                 active_group.
        Expects: name: a GROUP name.
        Returns: the members as written, as a frozenset.
        Mutates: nothing.
        Fails:   answers empty for a group the kernel does not declare.
        Errors:  never.
        """
        return frozenset(self.groups.get(name, ()))

    def __contains__(self, name: str) -> bool:
        """Does:    tests whether the kernel declares a type named `name`.
        When:    `name in inventory`; no caller in the compiler asks it today.
        Expects: name: a bare type name.
        Returns: True when `name` is a key of `types`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return name in self.types

    def is_parametric(self, name: str) -> bool:
        """Does:    tests whether the kernel declares `name` with type parameters.
        When:    no caller in the compiler today: analyze/driver.analyze_program copies
                 `parametric` into the symbol tables, and passes ask those.
        Expects: name: a bare type name.
        Returns: True when `name` has a non-empty parameter list.
        Mutates: nothing.
        Fails:   answers False for a name the kernel does not declare.
        Errors:  never.
        """
        return bool(self.parametric.get(name))


def inventory_from_program(program, source: str = "") -> KernelInventory:
    """Does:    derives the kernel inventory from a parsed kernel `Program`.
    When:    driver/kernel_paths.staged_kernel, from the staged `ENVZN.headers` for a module
             build; driver/module_build.compile_module, from the kernel's own sources for the
             kernel's build.
    Expects: program: a parsed Program, its declaration lists read through getattr. source:
             where it came from, kept on the inventory.
    Returns: the KernelInventory: every class, namespace, interface, struct, enum and group by
             name with its type parameters, supertypes and kind, and each group's members as
             written.
    Mutates: nothing.
    Fails:   leaves out a declaration backed by a PRIMITIVE (`NativeArray`, `Opaque`), as the
             token scan this replaces did; a later declaration of a recorded name is ignored.
    Errors:  none of its own; class_parent_ref's or supertype_interface_refs's
             CompilerInvariantError propagates when a string edge has no matching ref.

    One derivation for both build kinds, so the two cannot answer a hierarchy question
    differently (when they did, the kernel build recorded each supertype as
    `Iterator<T>`, so `interfaces_under("Iterator")` found 1 of the kernel's 5 iterator
    interfaces while it compiled them).

    Each supertype is recorded as `qualified_edge_name` spells it, `ns::Name` when the edge
    was written qualified, never with type arguments: the analyzer hierarchy's own spelling.
    """
    from compiler.common.supertype_edges import (
        class_parent_ref,
        qualified_edge_name,
        supertype_interface_refs,
    )

    type_parameters_by_name: dict = {}
    supertypes_by_name: dict = {}
    kinds_by_name: dict = {}

    def record(declaration, kind: str, edges: list) -> None:
        # The first declaration of a name wins, as it did in the scan.
        """Does:    records one declaration's type parameters, supertype names and kind under
                 its name.
        When:    inventory_from_program, for each class, namespace, interface, struct, enum and
                 group.
        Expects: declaration: a declaration with a `name`. kind: its kind word. edges: its
                 supertype refs.
        Returns: nothing.
        Mutates: the enclosing type_parameters_by_name, supertypes_by_name and kinds_by_name.
        Fails:   does nothing when the name is already recorded: the first declaration wins, as it
                 did in the scan.
        Errors:  never.
        """
        if declaration.name in type_parameters_by_name:
            return
        type_parameters_by_name[declaration.name] = list(
            getattr(declaration, "type_params", None) or []
        )
        supertypes_by_name[declaration.name] = [qualified_edge_name(edge) for edge in edges]
        kinds_by_name[declaration.name] = kind

    for class_declaration in getattr(program, "classes", None) or []:
        # A primitive-backed declaration is the substrate's, not a kernel type.
        if getattr(class_declaration, "is_primitive", False):
            continue
        parent_ref = class_parent_ref(class_declaration)
        record(
            class_declaration,
            "NAMESPACE" if getattr(class_declaration, "is_namespace", False) else "CLASS",
            ([parent_ref] if parent_ref is not None else [])
            + list(supertype_interface_refs(class_declaration)),
        )
    for interface_declaration in getattr(program, "interfaces", None) or []:
        record(
            interface_declaration,
            "INTERFACE",
            list(supertype_interface_refs(interface_declaration)),
        )
    for list_name, kind in (("structs", "STRUCT"), ("enums", "ENUM"), ("groups", "GROUP")):
        for declaration in getattr(program, list_name, None) or []:
            record(declaration, kind, [])
    members_by_group = {
        group.name: list(group.qualified_members)  # as written
        for group in (getattr(program, "groups", None) or [])
    }
    return KernelInventory(
        type_parameters_by_name, source, members_by_group, supertypes_by_name, kinds_by_name
    )


# ── the active inventory ─────────────────────────────────────────────────────
# Set once per build by `analyze/driver` (analyze_program, analyze_single_file), read
# by the passes that need to know what the KERNEL declares but do not carry
# `tables` — four of them asked
# "is this one of the kernel's collections", and each answered from its own
# hand-copied frozenset. Process-global for the same reason `ces._ces` is:
# threading one read-only fact through four unrelated call chains is a wider
# change than the fact deserves.
_active: "KernelInventory | None" = None


def set_active(inv: "KernelInventory | None") -> None:
    """Does:    publishes the inventory for this build.
    When:    analyze/driver: analyze_program and analyze_single_file, once per build.
    Expects: inv: the build's inventory, or None for none.
    Returns: nothing.
    Mutates: the module-global `_active`, read by every active_* reader here.
    Fails:   never.
    Errors:  never.
    """
    global _active
    _active = inv


def active_group(name: str) -> frozenset:
    """Does:    lists the members of kernel `GROUP name` for THIS build.
    When:    the passes asking "is this one of the kernel's collections" without `tables`:
             primitives (always_present_type_names, borrow_param_class_names),
             cxx_emit/blittable_traits, cxx_emit/emitter/call_core, clone_diagnostics and
             expr_diagnostics.
    Expects: name: a GROUP name.
    Returns: the members as written, as a frozenset.
    Mutates: nothing.
    Fails:   answers empty when no inventory is active or the group is not declared.
    Errors:  never.

    Empty means the question cannot be answered (no headers were scanned), and a caller must
    fall back to its own knowledge rather than conclude the group has no members. Callers
    that treat empty as "not a member" would silently change behaviour on a kernel build;
    each one guards.
    """
    return frozenset((_active.groups.get(name) if _active is not None else None) or ())


def active_interfaces_under(root: str) -> frozenset:
    """Does:    lists the interfaces under `root` for THIS build.
    When:    the two _iterator_interfaces readers, in common/type_resolution and
             analyze/iterator_diagnostics.
    Expects: root: a type name.
    Returns: `interfaces_under(root)` of the active inventory.
    Mutates: nothing.
    Fails:   answers empty when no inventory is active. Empty means "cannot answer": callers
             guard rather than conclude the set is genuinely empty.
    Errors:  never.
    """
    return _active.interfaces_under(root) if _active is not None else frozenset()


# ── THE ARRAY SUBSTRATE SURFACE ──────────────────────────────────────────────
#
# What a developer may legally call on a STORAGE SHORTHAND receiver (`T[]`, `T[N]`,
# `T[N+]`, and the N-D forms), per substrate class. An array's surface is read from its
# NativeArray[T] / NativeNdArray[T] declaration (analyze/native_array_surface.py); this
# copy answers only the fallback taken when no such declaration is found. Empty means
# "cannot answer", never "the array has no methods".


_active_array: dict = {}


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/, evc or tests, so `_active_array` stays
# empty and `active_array_methods` always answers the empty set. Remove after a clean full run:
# def set_active_array_substrate(surface: dict) -> None:
#     """Does:    publishes the array substrate surface for this build.
#     When:    no live caller in compiler/ or evc, so the surface stays empty.
#     Expects: surface: substrate class -> its method names, or empty.
#     Returns: nothing.
#     Mutates: the module-global `_active_array`, set to `surface` or {}.
#     Fails:   never.
#     Errors:  never.
#     """
#     global _active_array
#     _active_array = surface or {}


def active_array_methods() -> frozenset:
    """Does:    lists every method callable on ANY array substrate.
    When:    analyze/callsite_conformance._array_methods, in the fallback taken only when no
             NativeArray declaration is found.
    Expects: nothing.
    Returns: the union of every substrate's methods, as a frozenset.
    Mutates: nothing.
    Fails:   answers empty when nothing was scanned, which today is every build.
    Errors:  never.

    The UNION today. Per-class precision (rejecting `appendRange` on an object-backed array,
    which `_ObjectArray` genuinely lacks) needs the element type at the call site; the union
    already rejects an invented name, which is the property this was built for, and
    narrowing later is a change of argument to one function.
    """
    all_methods: set = set()
    for method_names in _active_array.values():
        all_methods |= set(method_names)
    return frozenset(all_methods)


def active_array_surface() -> dict:
    """Does:    hands out the per-class substrate map, for a caller that can tell value from
             object storage.
    When:    no caller in the compiler today.
    Expects: nothing.
    Returns: a copy of the map, substrate class -> its method names.
    Mutates: nothing.
    Fails:   answers empty when nothing was scanned, which today is every build.
    Errors:  never.
    """
    return dict(_active_array)


def active_descendants_of(root: str) -> frozenset:
    """Does:    lists the transitive EXTENDS/IMPLEMENTS descendants of `root` for THIS build.
    When:    evir/shape_queries._is_array_wrapper_class.
    Expects: root: a type name.
    Returns: `descendants_of(root)` of the active inventory, `root` included.
    Mutates: nothing.
    Fails:   answers empty when no inventory is active. Empty means "cannot answer": callers
             guard rather than conclude the type has no subclasses.
    Errors:  never.
    """
    return _active.descendants_of(root) if _active is not None else frozenset()
