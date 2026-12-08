# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/type_hierarchy.py — L1 of the compiler-owned type-identity
# model (DESIGN_QUEUE #12; design docs/specifications-implemented/
# type-hierarchy-l1-design.md). The single owned is-a / implements hierarchy that
# replaces the ~24 ad-hoc walkers each re-deriving these relations by hand.
#
# HOME: attached as `SymbolTables.hierarchy` right after `build_symbol_tables`
# + `populate_cloneable` (analyze/driver.py), so the analyzer pipeline's walkers can
# reach it. It derives everything from the immediate declared edges
# (`ClassDecl.extends_ref`/`.implements_refs`, `InterfaceDecl.extends_refs`) of the
# declarations SymbolTables indexes — it stores no new source of truth, only a
# memoized view.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Semantics that are LOAD-BEARING (a migration off the old walkers must preserve
# them exactly, or run_golden.sh moves):
#   • cycle-safe — every transitive walk carries a seen-set;
#   • cross-module PARTIAL resolution — an unresolved dep/forward-decl parent
#     STOPS the walk silently (returns what it has), never raises;
#   • identity — a type is keyed `(name, module)` (Phase 8 of 11, step 6b): an
#     edge's key comes from its ref by the universe's edge rule, a bare name is
#     its local-first declaration, and a joined `ns::Name` spelling is refused;
#   • direct vs transitive is a REAL distinction — kept as separate methods, never
#     silently transitive-ized;
#   • interface-EXTENDS ≠ class-EXTENDS — separate queries.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

from typing import TYPE_CHECKING
from compiler.common import template_names
from compiler.common.ces import CompilerInvariantError
from compiler.common.supertype_edges import (
    TypeKey,
    class_parent_ref,
    class_interface_refs,
    interface_parent_refs,
    display_key,
    edge_table_key,
)

if TYPE_CHECKING:
    from compiler.analyze.symbols import SymbolTables
    from compiler.common.ast_nodes import ClassDecl


# DEAD-CANDIDATE 2026-10-27 (Phase 8 step 6b) — unreferenced: the hierarchy keys a
# type by `(name, module)` and reads edges from refs, so nothing bare-normalises a
# string any more.
# def _bare(name: str) -> str:
#     """Strip template-arg brackets (`[...]` Envzn / `<...>` C++) and a trailing
#     ` OF <T>` suffix, leaving the bare type name. Intentionally does NOT strip a
#     `ns::` qualifier — dep symbols are indexed under `ns::Name`, so keeping it is
#     what lets the walk resolve them. Byte-identical to
#     template_qualifier_diagnostics._bare_type_name."""
#     if template_names.is_instance_name(name):
#         return name   # M1 (§6.3.1): an instance keeps its whole name — declaration_key
#     s = name.split(" OF ", 1)[0]
#     s = s.split("<", 1)[0]
#     s = s.split("[", 1)[0]
#     return s.strip()


def _is_named(name: str, target: str) -> bool:
    """Does the declaration `name` answer a query for `target`? By equality — and
    an INSTANCE answers a query for its template's name (M2, #76 §6.3.1): run 1
    read `IMPLEMENTS Equatable OF BinaryWord` as `Equatable`; after RETARGET the
    edge names `ENVZN:Equatable[ENVZN:BinaryWord]`, and a qualifier asking for
    `Equatable` must get the answer it got for the generic. A query for one
    instance is still matched exactly."""
    if name == target:
        return True
    return (
        template_names.is_instance_name(name)
        and not template_names.is_instance_name(target)
        and template_names.origin(name)[1] == target
    )


class TypeHierarchy:
    """Memoized view over the declared class/interface edges in a SymbolTables.

    Built once (derived-only); the tables are stable for the view's lifetime, so
    the memo caches never go stale. Every method is a pure query — the class
    holds no legality opinion (that stays in the diagnostic passes) and produces
    no source of truth of its own.
    """

    def __init__(self, tables: "SymbolTables") -> None:
        self._t = tables
        self._impl_memo: dict[tuple[TypeKey, "str | TypeKey"], bool] = {}

    # ── identity (Phase 8 of 11, step 6b) ───────────────────────────────────
    def key(self, name_or_key: "str | TypeKey") -> TypeKey:
        """The hierarchy key for a bare name or a key. A bare name is the
        local-first declaration of that name (Bug #301), so its module is the one
        `declared_in` records; a key is returned as it is. A joined `ns::Name`
        spelling is not an identity any more — a caller holding one is a defect."""
        if isinstance(name_or_key, tuple):
            return name_or_key
        if "::" in name_or_key:
            raise CompilerInvariantError(
                f"TypeHierarchy: joined name {name_or_key!r} — pass the (name, module) "
                f"key, or the bare name for the local-first declaration"
            )
        declared_in = getattr(self._t, "declared_in", None) or {}
        return (name_or_key, declared_in.get(name_or_key))

    def declaration_of(self, name_or_key: "str | TypeKey", kind_table: str):
        """The declaration a key names in the `kind_table` table ("classes",
        "interfaces", …), or None. The bare table answers when the key's module is
        the local-first one; otherwise the module's own declaration
        (`SymbolTables.declaration`) — a dependency's type a local one shadows."""
        name, module = self.key(name_or_key)
        declared_in = getattr(self._t, "declared_in", None) or {}
        if module is None or declared_in.get(name) == module:
            return getattr(self._t, kind_table).get(name)
        return self._t.declaration(kind_table, name, module)

    def display_name(self, name_or_key: "str | TypeKey") -> str:
        """How a message spells a key (`display_key`): the bare name, or
        `module::name` when the key names a declaration the bare name would not
        reach. The spelling the retired joined keys carried, so diagnostic text is
        unchanged."""
        return display_key(self.key(name_or_key), self._t)

    def _edge_key(self, declaration, reference) -> TypeKey:
        """The key an edge ref names — `edge_table_key`, the one definition of the
        rule, read from the ref and the declaring module, never from a string."""
        return edge_table_key(declaration, reference, self._t)

    def _class_parent_key(self, declaration) -> TypeKey | None:
        """The key of a class's EXTENDS parent, or None."""
        reference = class_parent_ref(declaration)
        return self._edge_key(declaration, reference) if reference is not None else None

    def _class_interface_keys(self, declaration) -> list[TypeKey]:
        """The keys of a class's IMPLEMENTS interfaces, in declaration order."""
        return [
            self._edge_key(declaration, reference)
            for reference in class_interface_refs(declaration)
        ]

    def _class(self, name_or_key: "str | TypeKey"):
        """The ClassDecl a key names, or None."""
        return self.declaration_of(name_or_key, "classes")

    def _interface(self, name_or_key: "str | TypeKey"):
        """The InterfaceDecl a key names, or None."""
        return self.declaration_of(name_or_key, "interfaces")

    # ── direct edges ────────────────────────────────────────────────────────
    def parent_class(self, class_name: "str | TypeKey") -> TypeKey | None:
        """The key of the immediate EXTENDS parent of `class_name`, or None.
        Direct only."""
        c = self._class(class_name)
        if c is None:
            return None
        return self._class_parent_key(c)

    def direct_implements(self, class_name: "str | TypeKey") -> list[TypeKey]:
        """The keys of the interfaces `class_name` names directly in its IMPLEMENTS
        clause. Direct only — does not include ancestors' interfaces."""
        c = self._class(class_name)
        if c is None:
            return []
        return self._class_interface_keys(c)

    def parent_class_decl(self, class_name: "str | TypeKey") -> "ClassDecl | None":
        """The immediate EXTENDS parent's ClassDecl, or None. The shape the
        direct-parent diagnostics want (they read `parent.is_final` etc.)."""
        parent = self.parent_class(class_name)
        return self._class(parent) if parent is not None else None

    def parent_interfaces(self, iface_name: "str | TypeKey") -> list[TypeKey]:
        """The keys of the immediate EXTENDS parents of `iface_name`.

        A LIST since 2026-09-14 — I.K.ii(a) admits one or more parents. The
        three queries below therefore walk a DAG rather than a chain: an
        interface reachable by two paths (the diamond `Dictionary EXTENDS
        Cloneable, Comparable` where `Comparable` also extends `Cloneable`)
        must be visited once, which is what `seen` is for. Order is
        declaration order, breadth-first, so "nearest first" still means what
        it did.
        """
        i = self._interface(iface_name)
        if i is None:
            return []
        return [self._edge_key(i, reference) for reference in interface_parent_refs(i)]

    def parent_interface(self, iface_name: "str | TypeKey") -> TypeKey | None:
        """DEPRECATED single-parent view — the FIRST parent, or None.

        Kept so a caller written against the pre-list shape cannot silently
        read a list where it expected a string. Every in-tree caller moved to
        `parent_interfaces`; this exists for out-of-tree/probe code and should
        not gain new users.
        """
        parents = self.parent_interfaces(iface_name)
        return parents[0] if parents else None

    def first_ancestor_with_method(self, class_name: "str | TypeKey", method_name: str):
        """The first `MethodDecl` named `method_name` declared on an EXTENDS
        ancestor of `class_name` (excludes the class itself), nearest ancestor
        first, or None. Cycle-safe. Mirrors the several ad-hoc chain-walks that
        resolve an ancestor method decl (method_sig `_find_ancestor_method`,
        param_mutation `_method_is_modify`) — an unresolved ancestor contributes
        nothing and stops the walk, exactly as those did."""
        for _ancestor, cls in self.class_ancestor_declarations(class_name):
            for m in getattr(cls, "methods", []) or []:
                if getattr(m, "name", None) == method_name:
                    return m
        return None

    def resolve_method(self, class_name: "str | TypeKey", method_name: str):
        """The first `MethodDecl` named `method_name` on `class_name` ITSELF or
        an EXTENDS ancestor (self-INCLUSIVE), nearest first, or None. Stops (→
        None) at an unresolved link. Mirrors param_mutation `_method_is_modify`'s
        self-inclusive resolution."""
        own = self.key(class_name)
        for c in [own] + self.class_ancestors(own):
            cls = self._class(c)
            if cls is None:
                break
            for m in getattr(cls, "methods", []) or []:
                if getattr(m, "name", None) == method_name:
                    return m
        return None

    # ── transitive is-a (exact replicas of the walkers they consolidate) ─────
    def class_is_or_extends(
        self, class_name: "str | TypeKey", target_name: "str | TypeKey"
    ) -> bool:
        """True if `class_name` is `target_name`, or extends it transitively.
        Replaces template_qualifier_diagnostics._class_is_or_extends — matches
        by the declaration's own name (and module, when the target carries one),
        walks the single-parent EXTENDS chain."""
        current = self.key(class_name)
        cls = self._class(current)
        while cls is not None:
            if self._answers(current, target_name):
                return True
            parent = self._class_parent_key(cls)
            if parent is None:
                return False
            current = parent
            cls = self._class(parent)
        return False

    def interface_is_or_extends(
        self, iface_name: "str | TypeKey", target_name: "str | TypeKey"
    ) -> bool:
        """True if interface `iface_name` IS `target_name` or extends it
        transitively. Replaces template_qualifier_diagnostics
        ._interface_is_or_extends — cycle- and diamond-safe multi-parent walk."""
        seen: set[TypeKey] = set()
        queue: list[TypeKey] = [self.key(iface_name)]
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue  # already reached by another path (diamond)
            if self._answers(current, target_name):
                return True
            seen.add(current)
            queue.extend(self.parent_interfaces(current))
        return False

    def class_implements_interface(
        self, class_name: "str | TypeKey", iface_name: "str | TypeKey"
    ) -> bool:
        """True if `class_name` names `iface_name` in its IMPLEMENTS clause
        directly, or via an ancestor in its EXTENDS chain. Replaces
        template_qualifier_diagnostics._class_implements_interface — the check is
        on the IMPLEMENTS entry's name; it deliberately does NOT chase
        interface-EXTENDS (that is a distinct, richer query kept separate so this
        migration stays byte-identical)."""
        memo_key = (self.key(class_name), iface_name)
        hit = self._impl_memo.get(memo_key)
        if hit is not None:
            return hit
        result = False
        cls = self._class(memo_key[0])
        while cls is not None:
            if any(
                self._answers(interface, iface_name)
                for interface in self._class_interface_keys(cls)
            ):
                result = True
                break
            if self._edge_names_instance(cls, self.key(iface_name)[0]):
                result = True
                break
            parent = self._class_parent_key(cls)
            if parent is None:
                break
            cls = self._class(parent)
        self._impl_memo[memo_key] = result
        return result

    def class_reaches_interface(
        self, class_name: "str | TypeKey", iface_name: "str | TypeKey"
    ) -> bool:
        """True if `class_name` implements `iface_name` directly, through an ancestor,
        or through an interface it implements that EXTENDS it — `CLASS Circle
        IMPLEMENTS Shape` with `INTERFACE Shape EXTENDS Cloneable` reaches
        `Cloneable` (gh #497). The richer query `class_implements_interface` keeps
        separate."""
        if self.class_implements_interface(class_name, iface_name):
            return True
        own = self.key(class_name)
        for cls in [own, *self.class_ancestors(own)]:
            if any(
                self.interface_is_or_extends(i, iface_name) for i in self.direct_implements(cls)
            ):
                return True
        return False

    def _answers(self, candidate: TypeKey, target: "str | TypeKey") -> bool:
        """Does the declaration keyed `candidate` answer a query for `target`? The
        same declaration — same name, and the same module when both are known (a
        bare `target` means its local-first declaration, as the joined keys did) —
        or an INSTANCE answering for its template's name (`_is_named`, M2)."""
        target_key = self.key(target)
        if candidate[0] == target_key[0]:
            return candidate[1] is None or target_key[1] is None or candidate[1] == target_key[1]
        return _is_named(candidate[0], target_key[0])

    def _edge_names_instance(self, cls, iface_name: str) -> bool:
        """The other direction of `_is_named`: a declaration RETARGET never touched —
        a dependency's class, read from its `.headers` — names `ValueIterator OF
        binary`, and the query is for the instance `ENVZN:ValueIterator[binary]`.
        The edge's arguments must name THAT instance (an `OF int32` edge does not
        answer for `[binary]`), so its §9 symbol is computed the way SUBSTITUTE
        names the instance and compared exactly (B2, monoInterfacesSmoke)."""
        if not template_names.is_instance_name(iface_name):
            return False
        declared_in = getattr(self._t, "declared_in", None) or {}
        for ref in getattr(cls, "implements_refs", None) or ():
            params = list(getattr(ref, "params", None) or ())
            home = declared_in.get(getattr(ref, "name", ""))
            if not params or not home:
                continue
            try:
                symbol = template_names.mangled_name(home, ref.name, params, declared_in)
            except ValueError:
                continue
            if symbol == iface_name:
                return True
        return False

    # ── chains / inventory ───────────────────────────────────────────────────
    def class_ancestors(self, class_name: "str | TypeKey") -> list[TypeKey]:
        """The keys of the EXTENDS chain above `class_name`, nearest first
        (excludes self). Cycle-safe."""
        out: list[TypeKey] = []
        own = self.key(class_name)
        seen: set[TypeKey] = {own}
        current = self.parent_class(own)
        while current is not None and current not in seen:
            out.append(current)
            seen.add(current)
            current = self.parent_class(current)
        return out

    def class_ancestor_declarations(self, class_name: "str | TypeKey") -> list:
        """`(key, ClassDecl)` for each EXTENDS ancestor of `class_name` the tables
        hold, nearest first — the walk most callers want, with no second lookup by
        name. An ancestor the tables do not hold (a forward or unresolved parent)
        is skipped, as the callers' own lookups skipped it."""
        out: list = []
        for ancestor in self.class_ancestors(class_name):
            declaration = self._class(ancestor)
            if declaration is not None:
                out.append((ancestor, declaration))
        return out

    def interface_ancestors(self, iface_name: "str | TypeKey") -> list[TypeKey]:
        """The keys of the interface-EXTENDS chain above `iface_name`, nearest
        first (excludes self). Cycle-safe."""
        out: list[TypeKey] = []
        own = self.key(iface_name)
        seen: set[TypeKey] = {own}
        queue: list[TypeKey] = list(self.parent_interfaces(own))
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue  # diamond — one contract, listed once
            out.append(current)
            seen.add(current)
            queue.extend(self.parent_interfaces(current))
        return out

    def visible_methods(self, type_name: "str | TypeKey") -> set[str]:
        """The set of method NAMES callable through a handle of static type
        `type_name` — the LENS surface (a Conveyance handle sees only
        Conveyance's contract, even if it holds an Aircraft). For an interface:
        its own methods plus every extended interface's. For a class: its own
        methods plus every EXTENDS ancestor's. Names only — signature-level
        resolution stays with the resolver; this is the membership view L1 owns."""
        names: set[str] = set()
        own = self.key(type_name)
        if self._interface(own) is not None:
            for i in [own] + self.interface_ancestors(own):
                iface = self._interface(i)
                if iface is None:
                    continue
                for m in getattr(iface, "methods", []) or []:
                    method_name = getattr(m, "name", None)
                    if method_name:
                        names.add(method_name)
        elif self._class(own) is not None:
            for c in [own] + self.class_ancestors(own):
                cls = self._class(c)
                if cls is None:
                    continue
                for m in getattr(cls, "methods", []) or []:
                    method_name = getattr(m, "name", None)
                    if method_name:
                        names.add(method_name)
        return names

    def inherited_fields(self, class_name: "str | TypeKey") -> list:
        """Every FieldDecl reachable on `class_name` — the class's own fields
        plus every EXTENDS ancestor's, ancestors first. This is what codec
        synthesis walks (serialization sees the CONCRETE type's full field set,
        not the lens surface). Cycle-safe."""
        out: list = []
        own = self.key(class_name)
        chain = list(reversed(self.class_ancestors(own))) + [own]
        for c in chain:
            cls = self._class(c)
            if cls is None:
                continue
            out.extend(getattr(cls, "fields", []) or [])
        return out


def build_type_hierarchy(tables: "SymbolTables") -> TypeHierarchy:
    """Construct the hierarchy view for a fully-built SymbolTables. Called from
    analyze/driver.py right after `populate_cloneable`. Pure/derived — attaching it
    changes no diagnostic and no emit (run_golden.sh stays byte-identical)."""
    return TypeHierarchy(tables)
