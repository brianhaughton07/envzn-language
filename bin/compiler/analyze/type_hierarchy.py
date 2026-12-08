# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/type_hierarchy.py — the compiler-owned type-identity model.
# The single owned is-a / implements hierarchy, so no pass re-derives these
# relations by hand.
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
#   • identity — a type is keyed `(name, module)`: an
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


def _is_named(name: str, target: str) -> bool:
    """Does:    tests whether the declaration `name` answers a query for `target`: by equality, or
             an INSTANCE answering for its template's name.
    When:    TypeHierarchy._answers.
    Expects: name: a declaration's name, possibly an instance name. target: the queried name.
    Returns: True when equal, or when `name` is an instance of the template `target` names; a query
             for one instance is still matched exactly.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Run 1 read `IMPLEMENTS Equatable OF BinaryWord` as `Equatable`; after RETARGET the edge
    names `ENVZN:Equatable[ENVZN:BinaryWord]`, and a qualifier asking for `Equatable` must
    get the answer it got for the generic.
    """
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
        """Does:    binds the view to a fully built SymbolTables, with an empty implements memo.
        When:    build_type_hierarchy.
        Expects: tables: the SymbolTables, stable for the view's lifetime, so the memo never goes
                 stale.
        Returns: nothing.
        Mutates: self: `_t` and `_impl_memo`.
        Fails:   never.
        Errors:  never.
        """
        self._t = tables
        self._impl_memo: dict[tuple[TypeKey, "str | TypeKey"], bool] = {}

    # ── identity ────────────────────────────────────────────────────────────
    def key(self, name_or_key: "str | TypeKey") -> TypeKey:
        """Does:    turns a bare name or a key into the hierarchy key.
        When:    every query here; support.py, for the supertype closure.
        Expects: name_or_key: a bare name (its local-first declaration) or a (name, module) key.
        Returns: a key unchanged; for a bare name, (name, the module `declared_in` records, or None)
                 — the local-first declaration.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined `ns::Name` spelling: it is not an identity any
                 more, and a caller holding one is a defect.
        """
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
        """Does:    finds the declaration a key names in one of the SymbolTables' kind tables.
        When:    _class and _interface; immutable_class_diagnostics;
                 tests/test_qualified_name_storage_6b.py.
        Expects: name_or_key: a bare name (its local-first declaration) or a (name, module) key.
                 kind_table: the table's name ("classes", "interfaces", ...).
        Returns: the declaration: from the bare table when the key's module is unknown or the
                 local-first one, otherwise the module's own (`SymbolTables.declaration`), as for a
                 dependency's type a local one shadows; None when neither holds it.
        Mutates: nothing.
        Fails:   returns None for an unknown name.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        name, module = self.key(name_or_key)
        declared_in = getattr(self._t, "declared_in", None) or {}
        if module is None or declared_in.get(name) == module:
            return getattr(self._t, kind_table).get(name)
        return self._t.declaration(kind_table, name, module)

    def display_name(self, name_or_key: "str | TypeKey") -> str:
        """Does:    spells a key for a message (`display_key`): the bare name, or `module::name`
                 when the bare name would reach another declaration.
        When:    oop_diagnostics and recovery_diagnostics, in diagnostic text.
        Expects: name_or_key: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the spelling the retired joined keys carried, so diagnostic text is unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        return display_key(self.key(name_or_key), self._t)

    def _edge_key(self, declaration, reference) -> TypeKey:
        """Does:    computes the key an edge ref names: `edge_table_key`, the one definition of the
                 rule, read from the ref and the declaring module, never from a string.
        When:    _class_parent_key, _class_interface_keys and parent_interfaces.
        Expects: declaration: the declaring class or interface. reference: one of its supertype
                 refs.
        Returns: the (name, module) key.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; edge_table_key's propagate.
        """
        return edge_table_key(declaration, reference, self._t)

    def _class_parent_key(self, declaration) -> TypeKey | None:
        """Does:    computes the key of a class's EXTENDS parent.
        When:    parent_class, class_is_or_extends and class_implements_interface.
        Expects: declaration: a ClassDecl.
        Returns: the parent's key, or None for a class with no EXTENDS.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        reference = class_parent_ref(declaration)
        return self._edge_key(declaration, reference) if reference is not None else None

    def _class_interface_keys(self, declaration) -> list[TypeKey]:
        """Does:    computes the keys of a class's IMPLEMENTS interfaces, in declaration order.
        When:    direct_implements and class_implements_interface.
        Expects: declaration: a ClassDecl.
        Returns: the keys; empty for a class implementing none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [
            self._edge_key(declaration, reference)
            for reference in class_interface_refs(declaration)
        ]

    def _class(self, name_or_key: "str | TypeKey"):
        """Does:    finds the ClassDecl a key names.
        When:    the class queries here.
        Expects: name_or_key: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the ClassDecl, or None when the tables hold no such class.
        Mutates: nothing.
        Fails:   returns None for an unknown or unresolved name.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        return self.declaration_of(name_or_key, "classes")

    def _interface(self, name_or_key: "str | TypeKey"):
        """Does:    finds the InterfaceDecl a key names.
        When:    the interface queries here.
        Expects: name_or_key: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the InterfaceDecl, or None when the tables hold no such interface.
        Mutates: nothing.
        Fails:   returns None for an unknown or unresolved name.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        return self.declaration_of(name_or_key, "interfaces")

    # ── direct edges ────────────────────────────────────────────────────────
    def parent_class(self, class_name: "str | TypeKey") -> TypeKey | None:
        """Does:    names the immediate EXTENDS parent of a class. Direct only.
        When:    class_ancestors and parent_class_decl; support.py, immutable_class_diagnostics;
                 tests/test_type_hierarchy.py and others.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the parent's key, or None for a root class or a class the tables do not hold.
        Mutates: nothing.
        Fails:   returns None for an unknown class.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        c = self._class(class_name)
        if c is None:
            return None
        return self._class_parent_key(c)

    def direct_implements(self, class_name: "str | TypeKey") -> list[TypeKey]:
        """Does:    lists the interfaces a class names directly in its IMPLEMENTS clause. Direct
                 only: ancestors' interfaces are not included.
        When:    class_reaches_interface; support.py, templates/substitute;
                 tests/test_type_hierarchy.py and others.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the interfaces' keys, in declaration order; empty for an unknown class.
        Mutates: nothing.
        Fails:   returns [] for an unknown class.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        c = self._class(class_name)
        if c is None:
            return []
        return self._class_interface_keys(c)

    def parent_class_decl(self, class_name: "str | TypeKey") -> "ClassDecl | None":
        """Does:    finds the immediate EXTENDS parent's ClassDecl, the shape the direct-parent
                 diagnostics want (they read `parent.is_final` etc.).
        When:    oop_diagnostics; tests/test_type_hierarchy.py and others.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the parent's ClassDecl, or None for a root class or a parent the tables do not
                 hold.
        Mutates: nothing.
        Fails:   returns None for an unknown class or parent.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        parent = self.parent_class(class_name)
        return self._class(parent) if parent is not None else None

    def parent_interfaces(self, iface_name: "str | TypeKey") -> list[TypeKey]:
        """Does:    lists the immediate EXTENDS parents of an interface.
        When:    interface_is_or_extends, interface_ancestors and parent_interface; support.py;
                 tests/test_supertype_edges.py.
        Expects: iface_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the parents' keys, in declaration order; empty for a root or unknown interface.
        Mutates: nothing.
        Fails:   returns [] for an unknown interface.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.

        A LIST — I.K.ii(a) admits one or more parents. The
        queries that walk it therefore walk a DAG rather than a chain: an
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
        """Does:    gives the DEPRECATED single-parent view of an interface: its FIRST parent.
        When:    no caller in the compiler or its tests: every in-tree caller moved to
                 `parent_interfaces`; it exists for out-of-tree/probe code and should not gain new
                 users.
        Expects: iface_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the first parent's key, or None.
        Mutates: nothing.
        Fails:   returns None for a root or unknown interface.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.

        Kept so a caller written against the pre-list shape cannot silently read a list where it
        expected a string.
        """
        parents = self.parent_interfaces(iface_name)
        return parents[0] if parents else None

    def first_ancestor_with_method(self, class_name: "str | TypeKey", method_name: str):
        """Does:    finds the first method of a name declared on an EXTENDS ancestor of a class,
                 excluding the class itself, nearest ancestor first. Cycle-safe.
        When:    method_sig_diagnostics; tests/test_type_hierarchy.py.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
                 method_name: the method's name.
        Returns: the MethodDecl, or None.
        Mutates: nothing.
        Fails:   returns None when no ancestor declares it; an ancestor the tables do not hold
                 contributes nothing.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.

        Mirrors the ad-hoc chain-walks it replaced (method_sig `_find_ancestor_method`,
        param_mutation `_method_is_modify`).
        """
        for _ancestor, cls in self.class_ancestor_declarations(class_name):
            for m in getattr(cls, "methods", []) or []:
                if getattr(m, "name", None) == method_name:
                    return m
        return None

    def resolve_method(self, class_name: "str | TypeKey", method_name: str):
        """Does:    finds the first method of a name on a class ITSELF or an EXTENDS ancestor
                 (self-inclusive), nearest first. Mirrors param_mutation `_method_is_modify`'s
                 resolution.
        When:    param_mutation_diagnostics.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
                 method_name: the method's name.
        Returns: the MethodDecl, or None.
        Mutates: nothing.
        Fails:   returns None at the first link the tables do not hold: the walk stops there.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    tests whether a class is the target, or extends it transitively along the
                 single-parent EXTENDS chain. Replaces
                 template_qualifier_diagnostics._class_is_or_extends.
        When:    method_sig, recovery and template_qualifier diagnostics, support.py,
                 templates/substitute; tests.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
                 target_name: the class asked about, likewise; an instance answers for its
                 template's name.
        Returns: True when a link of the chain answers for the target (same name, and same module
                 when both are known).
        Mutates: nothing.
        Fails:   answers False when the chain reaches a parent the tables do not hold.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    tests whether an interface IS the target or extends it transitively: a cycle-
                 and diamond-safe multi-parent walk. Replaces
                 template_qualifier_diagnostics._interface_is_or_extends.
        When:    class_reaches_interface; method_sig, recovery and template_qualifier diagnostics,
                 format_calls, support.py, templates/substitute; tests.
        Expects: iface_name: a bare name (its local-first declaration) or a (name, module) key.
                 target_name: the interface asked about, likewise.
        Returns: True when any interface reached answers for the target; False otherwise.
        Mutates: nothing.
        Fails:   answers False when the walk runs out; an interface the tables do not hold
                 contributes no parents.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    tests whether a class names an interface in its IMPLEMENTS clause, directly or
                 through an ancestor in its EXTENDS chain. Replaces
                 template_qualifier_diagnostics._class_implements_interface.
        When:    class_reaches_interface; method_sig and recovery diagnostics, format_calls,
                 support.py; tests.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
                 iface_name: the interface asked about, likewise, or an instance name.
        Returns: True when an IMPLEMENTS entry answers for the interface, or an untouched edge's
                 arguments name that very instance (_edge_names_instance); False otherwise.
        Mutates: self: the answer is memoized per (class key, interface).
        Fails:   answers False when the chain reaches a class the tables do not hold.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.

        It deliberately does NOT chase interface-EXTENDS: that is the distinct, richer query
        `class_reaches_interface`, kept separate so this migration stayed byte-identical.
        """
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
        """Does:    tests whether a class implements an interface directly, through an ancestor, or
                 through an interface it implements that EXTENDS it: `CLASS Circle IMPLEMENTS Shape`
                 with `INTERFACE Shape EXTENDS Cloneable` reaches `Cloneable`.
        When:    template_qualifier_diagnostics.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
                 iface_name: the interface asked about, likewise.
        Returns: True in any of those cases; False otherwise.
        Mutates: self: the implements memo, through class_implements_interface.
        Fails:   never.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    tests whether the declaration keyed `candidate` answers a query for `target`:
                 the same declaration (same name, and the same module when both are known; a bare
                 target means its local-first declaration), or an INSTANCE answering for its
                 template's name (`_is_named`).
        When:    class_is_or_extends, interface_is_or_extends and class_implements_interface.
        Expects: candidate: a key. target: a bare name or a key.
        Returns: True when it answers; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        target_key = self.key(target)
        if candidate[0] == target_key[0]:
            return candidate[1] is None or target_key[1] is None or candidate[1] == target_key[1]
        return _is_named(candidate[0], target_key[0])

    def _edge_names_instance(self, cls, iface_name: str) -> bool:
        """Does:    tests the other direction of `_is_named`: whether a declaration RETARGET never
                 touched (a dependency's class, read from its `.headers`, naming `ValueIterator OF
                 binary`) answers a query for the instance `ENVZN:ValueIterator[binary]`.
        When:    class_implements_interface, for each class on the chain.
        Expects: cls: a ClassDecl. iface_name: the queried name.
        Returns: True when an IMPLEMENTS ref with arguments mangles, the way SUBSTITUTE names the
                 instance, to exactly `iface_name` (B2, monoInterfacesSmoke); an `OF int32` edge
                 does not answer for `[binary]`.
        Mutates: nothing.
        Fails:   answers False for a non-instance query, and skips a ref with no arguments, no known
                 home, or a name that cannot be mangled.
        Errors:  never; mangled_name's ValueError is caught.
        """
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
        """Does:    lists the EXTENDS chain above a class, nearest first, excluding the class.
                 Cycle-safe.
        When:    resolve_method, class_ancestor_declarations, class_reaches_interface,
                 visible_methods and inherited_fields; call_resolutions, oop, style and receiver
                 diagnostics, support.py, templates/substitute; tests.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the ancestors' keys; empty for a root or unknown class. A parent the tables do not
                 hold is listed, and the walk stops after it.
        Mutates: nothing.
        Fails:   stops at a repeated key, so a cycle ends the list.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    pairs each EXTENDS ancestor the tables hold with its ClassDecl, nearest first:
                 the walk most callers want, with no second lookup by name.
        When:    first_ancestor_with_method; oop_diagnostics.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: (key, ClassDecl) pairs; an ancestor the tables do not hold (a forward or unresolved
                 parent) is skipped, as the callers' own lookups skipped it.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
        out: list = []
        for ancestor in self.class_ancestors(class_name):
            declaration = self._class(ancestor)
            if declaration is not None:
                out.append((ancestor, declaration))
        return out

    def interface_ancestors(self, iface_name: "str | TypeKey") -> list[TypeKey]:
        """Does:    lists the interface-EXTENDS DAG above an interface, nearest first
                 (breadth-first), excluding the interface. Cycle- and diamond-safe.
        When:    visible_methods; clone_diagnostics; tests/test_type_hierarchy.py.
        Expects: iface_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the ancestors' keys, each listed once; empty for a root or unknown interface.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    collects the method NAMES callable through a handle of a static type: the LENS
                 surface (a Conveyance handle sees only Conveyance's contract, even if it holds an
                 Aircraft).
        When:    expr_diagnostics; tests/test_type_hierarchy.py.
        Expects: type_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: for an interface, its own methods plus every extended interface's; for a class, its
                 own plus every EXTENDS ancestor's; empty for an unknown type. Names only:
                 signature-level resolution stays with the resolver.
        Mutates: nothing.
        Fails:   returns an empty set for a type the tables do not hold.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.
        """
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
        """Does:    lists every FieldDecl reachable on a class: its own fields plus every EXTENDS
                 ancestor's, ancestors first. Cycle-safe.
        When:    method_sig_diagnostics; tests/test_type_hierarchy.py.
        Expects: class_name: a bare name (its local-first declaration) or a (name, module) key.
        Returns: the FieldDecls; an ancestor the tables do not hold contributes none.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError, from key, for a joined `ns::Name` spelling: a compiler bug.

        Codec synthesis walks this: serialization sees the CONCRETE type's full field set, not
        the lens surface.
        """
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
    """Does:    constructs the hierarchy view for a fully built SymbolTables.
    When:    analyze/driver (analyze_program and analyze_single_file), right after
             `populate_cloneable`, attaching it as `SymbolTables.hierarchy`; symbols.py and the
             passes that need a view of their own tables; tests.
    Expects: tables: the fully built SymbolTables.
    Returns: the TypeHierarchy.
    Mutates: nothing; pure and derived, so attaching it changes no diagnostic and no emit
             (run_golden.sh stays byte-identical).
    Fails:   never.
    Errors:  never.
    """
    return TypeHierarchy(tables)
