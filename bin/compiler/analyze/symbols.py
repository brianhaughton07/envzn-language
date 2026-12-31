# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/symbols.py — SymbolTables snapshot + builder
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.symbols
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   The first stage of the analyzer pipeline — the one home of the type
#   lookups. Subsequent analyzer passes (expression typing, receiver-
#   class resolution, branch-aware move tracking) consume the snapshot
#   built here instead of re-walking program declarations each time.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `SymbolTables` is a dataclass aggregating every declaration kind a
#   compile-time consumer might need to look up: classes, interfaces,
#   structs, enums, groups, parametric-type-param lists, the transitively-
#   Cloneable closure, the blittability closure (I.J.i.b value-array element
#   eligibility), per-symbol provenance, and class-scope CONSTANT fields.
#
#   `build_symbol_tables(program, dep_programs, current_module)` builds the
#   snapshot. Every declaration is indexed by bare name (the local one
#   winning) and by `(module, name)` in `declarations_by_module`. Nested
#   GROUP / ENUM declarations inside a STRUCT body are hoisted into the
#   flat tables so bare-name resolution finds them.
#
#   `populate_cloneable(tables, builtin_cloneables)` is invoked after
#   `build_symbol_tables` once `_CLONEABLE_BUILTINS` has been resolved
#   (the constant lives in `analyze/clone_diagnostics.py`). The fixed-point
#   iteration closes EXTENDS chains so cycles cannot cause infinite loops.
#
#   This module has no behavioural responsibility — diagnostics live in
#   the consumers. The snapshot is read-only after construction; passes
#   that want to extend it (e.g. populating `blittable_types`) mutate the
#   existing instance during their pipeline slot.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   SymbolTables                      — dataclass; per-name lookups +
#                                       parametric / cloneable / blittable
#                                       closures + class_constants index
#     .class_names()                  — set of all class names visible
#     .interface_names()              — set of all interface names
#     .struct_names()                 — set of all struct names
#     .enum_names()                   — set of all enum names
#     .group_names()                  — set of all group names
#     .union_names()                  — set of all UNION names
#     .all_declared_names()           — union across all six kinds
#     .is_class(name)                 — class-name predicate
#     .is_interface(name)             — interface-name predicate
#     .is_struct(name)                — struct-name predicate
#     .is_enum(name)                  — enum-name predicate
#     .is_group(name)                 — group-name predicate
#     .is_parametric(name)            — has type parameters
#     .lookup_class(name)             — name → ClassDecl | None
#     .lookup_interface(name)         — name → InterfaceDecl | None
#     .lookup_class_constant(c, k)    — class+const name → FieldDecl
#     .declaration(kind, name, module) — `(module, name)` → declaration
#     .constants_of(class, module)    — a class's CONSTANT fields
#
#   BareNameTable / _bare_name_table   — bare-name dict that refuses `ns::Name`
#
#   Builders / mutators
#     build_symbol_tables(program, dep_programs, current_module)
#                                     — snapshot the type universe
#     _index_class_constants(tables, class_key, cls)
#                                     — helper: hoist CONSTANT fields into
#                                       `tables.class_constants[class_key]`
#     _index_class_constants_by_module(tables, module, cls)
#     populate_cloneable(tables, builtin_cloneables)
#                                     — fixed-point Cloneable closure
# ─────────────────────────────────────────────────────────────────────────────
"""Symbol tables for the canonical Envzn compiler.

The first stage of the analyzer pipeline: the one home of the
type lookups. Subsequent analyzer passes (expression typing,
receiver-class resolution, branch-aware move tracking) consume the
tables built here.

Design choice: this module has no behavioural responsibility. It builds
a snapshot of the program's type universe — what classes/interfaces/
structs/enums/groups exist, which are parametric, which classes
satisfy Cloneable transitively, which symbols come from ENVZN vs
the current module vs a named dep — and exposes it to other passes.
Diagnostics live in the consumers, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from compiler.common.ces import CompilerInvariantError
from compiler.common.type_resolution import _declaring_modules
from compiler.common.supertype_edges import (
    parent_refs,
    class_interface_refs,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import (
        Program,
        ClassDecl,
        InterfaceDecl,
        StructDecl,
        UnionDecl,
        EnumDecl,
        GroupDecl,
        FieldDecl,
        TypeRef,
    )
    from compiler.analyze.type_hierarchy import TypeHierarchy
    from compiler.common.supertype_edges import TypeKey


# The declaration kinds a SymbolTables indexes by name, each a `BareNameTable` field
# and each answered by module through `SymbolTables.declaration`.
DECLARATION_KINDS = ("classes", "interfaces", "structs", "enums", "groups")


class BareNameTable(dict):
    """A symbol table keyed by BARE name only.

    A dependency's declaration is never indexed a second time under a joined
    `ns::Name` key: every qualifier is stored apart, so a reader that knows the
    module asks `SymbolTables.declaration(kind, name, module)`. A joined key reaching
    this table is therefore a reader that was not migrated, and it is refused loudly
    instead of missing silently.

    `table_name` names the table in the refusal. The class attribute is its
    default because a copy (`copy.copy`, `deepcopy`, pickling) rebuilds the dict's
    entries before it restores the instance's own attributes."""

    table_name: str = ""
    # The SymbolTables this table belongs to — set by SymbolTables.__post_init__, so
    # a reader holding only the table can still ask by module (`declared_by`).
    owner: "SymbolTables | None" = None

    def __init__(self, table_name: str = "") -> None:
        """Does:    makes an empty bare-name table that names itself `table_name` in
                 its refusals.
        When:    the default factory _bare_name_table builds, once per kind table and
                 `class_constants` of every SymbolTables.
        Expects: table_name: the SymbolTables field it backs, e.g. "classes", or "".
        Returns: nothing.
        Mutates: self.table_name.
        Fails:   never.
        Errors:  never.
        """
        super().__init__()
        self.table_name = table_name

    def declared_by(self, name: str, module: "str | None"):
        """Does:    finds `module`'s declaration of `name` in this table's kind: the
                 by-module lookup for a reader handed the table, not the SymbolTables.
        When:    common/supertype_edges.parent_declaration; oop_diagnostics
                 (_check_subclass_super and others); template_qualifier_diagnostics;
                 expr_diagnostics; templates/archetypes.
        Expects: name: a bare name. module: the declaring module, or None.
        Returns: with module None, or no owning SymbolTables, the bare local-first entry
                 (read without the joined-key refusal); otherwise
                 SymbolTables.declaration(table_name, name, module). None when absent.
        Mutates: nothing.
        Fails:   None when the name is not declared there.
        Errors:  CompilerInvariantError from SymbolTables.declaration when a module is
                 given and this table is not a declaration kind (`class_constants`).
        """
        if module is None or self.owner is None:
            return super().get(name)
        return self.owner.declaration(self.table_name, name, module)

    def _refuse_joined(self, key: object) -> None:
        """Does:    refuses a key this table never holds: a joined `ns::Name` string,
                 the retired spelling, or a hierarchy `(name, module)` tuple.
        When:    every BareNameTable read and write (__getitem__, get, __contains__,
                 __setitem__, setdefault, and update through __setitem__).
        Expects: key: any dict key.
        Returns: nothing.
        Mutates: nothing.
        Fails:   never; any other key passes.
        Errors:  CompilerInvariantError for a tuple key (it is read through
                 TypeHierarchy.declaration_of or SymbolTables.declaration) and for a string
                 holding `::`; the message names the remedy:
                 SymbolTables.constants_of for `class_constants`, otherwise
                 SymbolTables.declaration.
        """
        if isinstance(key, tuple):
            raise CompilerInvariantError(
                f"key {key!r} reached SymbolTables.{self.table_name or 'a symbol table'}: "
                f"a (name, module) key is read through TypeHierarchy.declaration_of or "
                f"SymbolTables.declaration, never as a table key"
            )
        if isinstance(key, str) and "::" in key:
            table_name = self.table_name or "a symbol table"
            if table_name == "class_constants":
                remedy = "use SymbolTables.constants_of(class_name, module)"
            else:
                remedy = f'use SymbolTables.declaration("{table_name}", name, module)'
            raise CompilerInvariantError(
                f"joined key {key!r} reached SymbolTables.{table_name}: the tables are "
                f"keyed by bare name only (Phase 8 step 6b) — {remedy}"
            )

    def __getitem__(self, key):
        """Does:    returns the entry for a bare `key`.
        When:    any `table[key]` read.
        Expects: key: a bare name.
        Returns: the stored entry.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined or tuple key (_refuse_joined);
                 KeyError when the key is absent.
        """
        self._refuse_joined(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        """Does:    returns the entry for a bare `key`, or `default`.
        When:    the SymbolTables lookups (lookup_class, lookup_interface,
                 lookup_class_constant, declaration, constants_of) and many passes.
        Expects: key: a bare name. default: the value for a missing key.
        Returns: the stored entry, or `default` when absent.
        Mutates: nothing.
        Fails:   `default` when the key is absent.
        Errors:  CompilerInvariantError for a joined or tuple key (_refuse_joined).
        """
        self._refuse_joined(key)
        return super().get(key, default)

    def __contains__(self, key) -> bool:
        """Does:    tests whether a bare `key` is indexed.
        When:    any `key in table`, e.g. SymbolTables.is_class and its siblings.
        Expects: key: a bare name.
        Returns: True when indexed.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined or tuple key (_refuse_joined).
        """
        self._refuse_joined(key)
        return super().__contains__(key)

    def __setitem__(self, key, value) -> None:
        """Does:    indexes `value` under a bare `key`.
        When:    build_symbol_tables, writing each local declaration; update.
        Expects: key: a bare name. value: the declaration or constants bucket.
        Returns: nothing.
        Mutates: self.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined or tuple key (_refuse_joined).
        """
        self._refuse_joined(key)
        super().__setitem__(key, value)

    def setdefault(self, key, default=None):
        """Does:    indexes `default` under a bare `key` unless it is already indexed.
        When:    build_symbol_tables, so a dependency never overwrites a same-named local
                 declaration; _index_class_constants, opening a bucket.
        Expects: key: a bare name. default: the value to store when absent.
        Returns: the entry now under `key`.
        Mutates: self, when the key was absent.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined or tuple key (_refuse_joined).
        """
        self._refuse_joined(key)
        return super().setdefault(key, default)

    def update(self, *mappings, **entries) -> None:
        """Does:    indexes every entry of `mappings` and `entries` through __setitem__, so a
                 joined key is refused here too (`dict.update` would bypass it).
        When:    any `table.update(...)` call.
        Expects: mappings: mappings, or iterables of (key, value) pairs. entries: keyword
                 entries.
        Returns: nothing.
        Mutates: self.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined or tuple key; entries before it stay
                 written.
        """
        for mapping in mappings:
            pairs = mapping.items() if hasattr(mapping, "items") else mapping
            for key, value in pairs:
                self[key] = value
        for key, value in entries.items():
            self[key] = value


def _bare_name_table(table_name: str):
    """Does:    makes a dataclass default factory for the BareNameTable named
             `table_name`.
    When:    the SymbolTables field declarations: classes, interfaces, structs, enums,
             groups and class_constants.
    Expects: table_name: the field's name.
    Returns: a zero-argument callable that builds an empty BareNameTable.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return lambda: BareNameTable(table_name)


@dataclass
class SymbolTables:
    """Snapshot of a Program's type universe.

    The five declaration kinds (class / interface / struct / enum / group) are
    indexed by BARE name, the local declaration winning, in tables that
    refuse a joined `ns::Name` key (`BareNameTable`). Every declaration is also
    indexed by `(module, name)` in `declarations_by_module`, which is how a reader
    that holds a module reaches that module's declaration —
    `declaration(kind, name, module)`.

    `parametric` covers both classes and interfaces — emit needs the
    template-arg list at every use site regardless of declaration kind.

    `cloneable_classes` is closed under inheritance plus the ENVZN
    `_CLONEABLE_BUILTINS` set; populated lazily via `populate_cloneable`
    once dep_programs have been merged.
    """

    classes: dict[str, "ClassDecl"] = field(default_factory=_bare_name_table("classes"))
    interfaces: dict[str, "InterfaceDecl"] = field(default_factory=_bare_name_table("interfaces"))
    structs: dict[str, "StructDecl"] = field(default_factory=_bare_name_table("structs"))
    unions: dict[str, "UnionDecl"] = field(
        default_factory=dict
    )  # Stage 0: kernel-internal UNION storage decls
    enums: dict[str, "EnumDecl"] = field(default_factory=_bare_name_table("enums"))
    groups: dict[str, "GroupDecl"] = field(default_factory=_bare_name_table("groups"))
    # Kernel GROUP membership, scanned from ENVZN.headers by the
    # kernel-inventory step. Separate from `groups`, which holds
    # GroupDecl NODES for locally-declared groups; this is name -> [member]
    # for the groups the kernel declares, which a module build never parses.
    kernel_groups: dict[str, list] = field(default_factory=dict)

    # V1 Part E (FOREIGN_TYPE BIND): readable-field tables for typed C-struct
    # handles. Bare handle name → {envzn field name (== C member) → TypeRef}.
    # Populated from `program.foreign_type_binds` (parser-captured) so a
    # `handle.field` read can be type-resolved. Mirrors first-gen's
    # `_foreign_type_handle_fields`; consumed by
    # `expr_typing._resolve_field_type`.
    foreign_types: dict[str, dict[str, "TypeRef"]] = field(default_factory=dict)

    # Every FOREIGN_TYPE BIND handle name, a bodyless one included
    # (`FOREIGN_TYPE BIND (struct sockaddr *) SockAddr`). `foreign_types` above
    # is a FIELD table and holds only the handles that declare fields, so it
    # cannot answer "is this a type name" — a local of a bodyless handle type
    # was reported as an undefined type (E2103). Read by `name_resolves`.
    foreign_type_names: set[str] = field(default_factory=set)

    # Type-parameter lists for parametric classes/interfaces. Indexed by
    # bare name (template args follow the same name regardless of dep
    # qualification — `Iterator<T>` is `Iterator<T>` whether emitted in
    # this module or rendered from a dep).
    parametric: dict[str, list[str]] = field(default_factory=dict)

    # Cloneable closure: every class in this set either declares
    # `IMPLEMENTS Cloneable` directly, inherits from one that does, or
    # is a baked Cloneable built-in (per `_CLONEABLE_BUILTINS` in
    # analyze/clone_diagnostics.py). Populated by `populate_cloneable` after
    # merging dep programs.
    cloneable_classes: set[str] = field(default_factory=set)
    # The Cloneable closure as `(name, module)` keys (`populate_cloneable`);
    # `cloneable_classes` is its bare-name view.
    cloneable_keys: "set[TypeKey]" = field(default_factory=set)

    # Blittability closure (ENVZN_CONSTITUTION.md I.J.i.b + Appendix "Blittable types"):
    # every type name in this set is admissible as the element type
    # of a value-array (`T[]` / `T[N]`). The closure seeds with every
    # primitive (no String-family type: each is an owning handle), then walks
    # STRUCTs and data-only CLASSes whose fields are transitively blittable.
    # Populated by `blittability_diagnostics.populate_blittable_types`
    # as a pipeline pass; downstream consumers (the emitter's
    # `lower_storage` value-array branch, the kernel-header trait) read
    # this set to discriminate `_ValueArray<T>` vs `Array[T]` lowering.
    blittable_types: set[str] = field(default_factory=set)

    # GROUP membership closure: group name → the set of type names that
    # ARE members, transitively. A group may name another group, so `String` is
    # a member of `Collectable` via `Text` — a fact no single `.members` list
    # holds. Populated by `group_diagnostics.populate_group_closure` as a
    # pipeline pass, keyed by every name the group is known by (bare + `ns::`).
    #
    # It RETAINS the written members as well as the reachable ones — the closure
    # is a query, not a rewrite — so `Text ∈ Collectable` and
    # `String ∈ Collectable` are both true. Read it through
    # `group_diagnostics.group_members`, which falls back to the written members
    # when the pass has not run.
    group_closure: dict[str, frozenset[str]] = field(default_factory=dict)

    # The type-identity hierarchy: the owned is-a / implements
    # view over the declared class/interface edges, in place of ad-hoc
    # walkers. Attached by `type_hierarchy.build_type_hierarchy` right after
    # `populate_cloneable` in analyze/driver.py (None until then; consumers guard).
    # Derived-only — attaching it changes no diagnostic and no emit.
    hierarchy: "TypeHierarchy | None" = None

    # Module identity — which module these symbols belong to. Drives
    # cross-module visibility checks (e.g. INTERNAL access in L-7) and
    # qualified-name rendering.
    current_module: str = ""

    # `{module_name: SidecarIndex}` for every dependency whose `.evir` verified
    # (the same map `program.dep_sidecars` carries). Held opaque: the analyzer
    # imports no `evir/`, it only asks an index `declared_class(name)` — which is
    # how IDENTITY(dep::T) lists a dependency type's members of every access level
    # (`.headers` publishes no PRIVATE method). Empty for the kernel build.
    dep_sidecars: dict = field(default_factory=dict)

    # Per-symbol provenance: bare name → module name. Lets diagnostics
    # tell users where a class originated ("class 'Token' is declared
    # in module 'Tokenizer', not in your dep list").
    declared_in: dict[str, str] = field(default_factory=dict)

    # THE DECLARING MODULE of every declaration: which
    # module declares it, by `nid`, and which names each module declares — the two
    # halves `common.type_resolution._declaring_modules` returns, built from the same
    # programs. `declared_in` answers local-first by bare name; these let the
    # hierarchy resolve a name written INSIDE a dependency's declaration in that
    # dependency's module first, as the universe does.
    module_of_declaration: dict[int, str] = field(default_factory=dict)
    names_declared_by_module: dict[str, set[str]] = field(default_factory=dict)

    # Class-scope CONSTANT fields, indexed by (class name, const name) →
    # FieldDecl. The FieldDecl's `constant_value` is the parsed literal
    # node (IntLit / FloatLit / StringLit / CharLit / BoolLit), and its
    # `type` is the declared CONSTANT type. Consumers (parse-time
    # validators, expr_typing, fixed-array bound resolution, diagnostics,
    # emit) read literal values straight off `constant_value.value`.
    #
    # Indexed by BARE class name, as `classes` itself is (a joined key is refused);
    # a reader that holds the class's module asks `constants_of(class_name, module)`,
    # which reads `constants_by_module`.
    class_constants: dict[str, dict[str, "FieldDecl"]] = field(
        default_factory=_bare_name_table("class_constants")
    )

    # EVERY DECLARATION BY ITS MODULE: kind table name →
    # `(module, name)` → declaration, for the local module and every dependency,
    # written in the same order as the bare tables. It replaces the joined
    # `ns::Name` keys: a dependency's declaration shadowed in the bare slot by a
    # same-named local one, and a dependency STRUCT's nested GROUP / ENUM (never
    # hoisted bare), are reachable here and only here. Read through `declaration`.
    declarations_by_module: dict[str, dict[tuple[str, str], object]] = field(
        default_factory=lambda: {kind: {} for kind in DECLARATION_KINDS}
    )
    # Class-scope CONSTANT fields by `(module, class name)`; read through `constants_of`.
    constants_by_module: dict[tuple[str, str], dict[str, "FieldDecl"]] = field(default_factory=dict)

    # PRIVATE nested type declarations inside a CLASS body. Indexed by
    # owning class name → nested type name → decl. NOT hoisted into the
    # flat `enums` / `structs` tables — that absence is what keeps PRIVATE
    # nested types invisible to external code. Diverges intentionally from
    # the STRUCT-hoisting pattern above.
    #
    # Populated only from the LOCAL program (not from dep_programs). A
    # consumer of module M cannot resolve `M::SomeClass::SomeEnum` — that
    # is the privacy boundary.
    class_nested_enums: dict[str, dict[str, "EnumDecl"]] = field(default_factory=dict)
    class_nested_structs: dict[str, dict[str, "StructDecl"]] = field(default_factory=dict)

    # VarRef nodes that resolved to no in-scope binding during
    # expression typing (not a local/param/field and not a class name).
    # Populated by `expr_typing._compute_type`'s VarRef branch; drained and
    # reported (E2051) by `expr_diagnostics.diagnose_expr_types` after the full
    # known-name universe — enum members, CONSTANTs, FOREIGN constants, type
    # params — is available to filter false positives.
    unresolved_varrefs: list = field(default_factory=list)
    # The assignment targets expr_typing DID bind — statement
    # nid -> the binding's declared TypeRef (`_resolve_assign_target`'s positive
    # branch). expr_typing runs before the verdict ledger opens, so it records the
    # fact and `expression_type_proofs` vouches from it.
    bound_assign_targets: dict = field(default_factory=dict)
    # The nids of the IDENTITY subjects expr_typing accepted
    # — a value in scope, a typed value path, a known type or type parameter (the
    # complement of `identity_bad_subjects`, which records a name and no node).
    identity_good_subjects: set = field(default_factory=set)
    # The nids of the lambda literals whose results the
    # typer judged and admitted (the positive branch of E7027 / E7028 / E7032).
    lambda_results_accepted: set = field(default_factory=set)
    # Each lambda literal's signature, read from the LAMBDA parameter it is passed to
    # (lambda nid -> (param TypeRefs, return TypeRef)): from the receiving method's body
    # or the signature a dependency exported, never the element-type fallback, which is
    # E7030. build_ir states it on IrLambda (`param_types`, `return_type`).
    lambda_signatures: dict = field(default_factory=dict)
    # Each dependency's PUBLISHED template, whole (bare name -> the declaration with
    # every body), from `Program.published_templates`. The declaration in `classes` is
    # cut to its signatures; this is where a consumer reads a generic method's body,
    # to infer a lambda's signature from how that body invokes it (I.F.v).
    published_templates: dict = field(default_factory=dict)
    # The module's FOREIGN BIND declarations by bound name,
    # and its FOREIGN BIND CONSTANTs by name -> declared type, so the typer types a
    # `FOREIGN::name(...)` call's result and a constant read as the bind declares.
    foreign_binds: dict = field(default_factory=dict)
    foreign_constants: dict = field(default_factory=dict)
    # A CHAINED assignment target's type (`base.f.g = v`,
    # `.f.g = v`), statement nid -> the last field's TypeRef. Read by the proofs
    # only; no rule reads it, so the rules that skip a chained target still do.
    chained_target_types: dict = field(default_factory=dict)
    # Nids of VarRef nodes that expr_typing resolved as a bare CLASS
    # NAME (no in-scope binding, but the name is a class). Read by
    # receiver_diagnostics to fire E6093 when such a name is used as a value.
    type_name_varrefs: set = field(default_factory=set)
    # IDENTITY(subject) subjects whose bare name resolves to neither a value nor
    # a known type/type-param — recorded by expr_typing, drained + fired (E2141)
    # by identity_diagnostics. Each is (name, source_file, line).
    identity_bad_subjects: list = field(default_factory=list)
    # §D: LAMBDA signature-inference findings recorded during Phase-1
    # typing, drained + fired by expr_diagnostics._report_lambda_findings. Each
    # entry is (code:int, source_file:str, line:int).
    lambda_findings: list = field(default_factory=list)

    # ──────────────────────────────────────────────────────────────────
    # Convenience name-set views.
    # ──────────────────────────────────────────────────────────────────

    def class_names(self) -> set[str]:
        """Does:    lists every class name in the bare `classes` table.
        When:    template_qualifier_diagnostics.validate_qualifier_definitions;
                 all_declared_names.
        Expects: nothing.
        Returns: a new set of bare names, local and dependency classes alike (the local
                 one wins a shared name). Joined `ns::Name` keys are retired, so none
                 appear.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return set(self.classes.keys())

    def interface_names(self) -> set[str]:
        """Does:    lists every interface name in the bare `interfaces` table.
        When:    template_qualifier_diagnostics.validate_qualifier_definitions;
                 all_declared_names.
        Expects: nothing.
        Returns: a new set of bare names, local and dependency interfaces alike.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return set(self.interfaces.keys())

    def struct_names(self) -> set[str]:
        """Does:    lists every struct name in the bare `structs` table.
        When:    all_declared_names.
        Expects: nothing.
        Returns: a new set of bare names, local and dependency structs alike.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return set(self.structs.keys())

    def enum_names(self) -> set[str]:
        """Does:    lists every enum name in the bare `enums` table.
        When:    all_declared_names.
        Expects: nothing.
        Returns: a new set of bare names: local and dependency enums, and the ENUMs nested
                 in a local STRUCT (hoisted).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return set(self.enums.keys())

    def group_names(self) -> set[str]:
        """Does:    lists every group name in the bare `groups` table.
        When:    all_declared_names.
        Expects: nothing.
        Returns: a new set of bare names: local and dependency groups, and the GROUPs
                 nested in a local STRUCT (hoisted).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return set(self.groups.keys())

    def union_names(self) -> set[str]:
        """Does:    lists every UNION name in the `unions` table.
        When:    all_declared_names.
        Expects: nothing.
        Returns: a new set of the local and dependency UNION names.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        UNION declarations are kernel-internal (E6062), but a kernel value-class (e.g.
        Number) names a UNION as a field type, so the bare-name resolver must treat it as a
        declared type. build_symbol_tables also indexes a dependency's UNIONs, the storage
        of a PRIMITIVE whose generic members are instantiated in the consuming module.
        """
        return set(self.unions.keys())

    def all_declared_names(self) -> set[str]:
        """Does:    lists every type name of every kind: class, interface, struct, enum,
                 group and UNION.
        When:    the I.N.d name checks: undefined_type_diagnostics.name_resolves,
                 expr_diagnostics._known_name_universe, and
                 kernel_surface_names._declared_type_names.
        Expects: nothing.
        Returns: a new set, the union of the six name views.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            self.class_names()
            | self.interface_names()
            | self.struct_names()
            | self.enum_names()
            | self.group_names()
            | self.union_names()
        )

    def is_class(self, name: "str | TypeKey") -> bool:
        """Does:    tests whether a name resolves to a known class.
        When:    recovery_diagnostics, arg_ownership_diagnostics, build_ir's lower_stmt,
                 common/type_resolution and other passes.
        Expects: name: a bare name (resolved local-first) or a `(name, module)` key.
        Returns: True when the bare table holds it, or that module declares a class of
                 that name.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("classes", name[0], name[1]) is not None
        return name in self.classes

    def is_interface(self, name: "str | TypeKey") -> bool:
        """Does:    tests whether a name resolves to a known interface.
        When:    recovery_diagnostics, expr_diagnostics, arg_ownership_diagnostics,
                 move_rhs_diagnostics, auto_codec, build_ir's builder and others.
        Expects: name: a bare name (resolved local-first) or a `(name, module)` key.
        Returns: True when the bare table holds it, or that module declares an interface
                 of that name.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("interfaces", name[0], name[1]) is not None
        return name in self.interfaces

    def is_struct(self, name: "str | TypeKey") -> bool:
        """Does:    tests whether a name resolves to a known struct.
        When:    expr_diagnostics, param_modes, group_diagnostics, move_rhs_diagnostics,
                 auto_codec, common/type_resolution and others.
        Expects: name: a bare name (resolved local-first) or a `(name, module)` key.
        Returns: True when the bare table holds it, or that module declares a struct of
                 that name.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("structs", name[0], name[1]) is not None
        return name in self.structs

    def is_enum(self, name: "str | TypeKey") -> bool:
        """Does:    tests whether a name resolves to a known enum.
        When:    expr_diagnostics, auto_codec, serde_diagnostics, group_diagnostics,
                 cross_module_diagnostics, move_rhs_diagnostics and others.
        Expects: name: a bare name (resolved local-first) or a `(name, module)` key.
        Returns: True when the bare table holds it, or that module declares an enum of
                 that name, a dependency STRUCT's nested ENUM included.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("enums", name[0], name[1]) is not None
        return name in self.enums

    def is_group(self, name: "str | TypeKey") -> bool:
        """Does:    tests whether a name resolves to a known group.
        When:    param_modes, group_diagnostics, auto_codec, build_ir's lower_stmt,
                 common/type_resolution and others.
        Expects: name: a bare name (resolved local-first) or a `(name, module)` key.
        Returns: True when the bare table holds it, or that module declares a group of
                 that name, a dependency STRUCT's nested GROUP included.
        Mutates: nothing.
        Fails:   never.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("groups", name[0], name[1]) is not None
        return name in self.groups

    def is_parametric(self, name: "str | TypeKey") -> bool:
        """Does:    tests whether a class, interface or struct has type parameters.
        When:    param_modes.param_kind.
        Expects: name: a bare name or a `(name, module)` key.
        Returns: for a bare name, True when `parametric` holds it; for a key, True when
                 that module's class, interface or struct (first found, in that order)
                 declares type parameters. False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never for a bare name; for a key, CompilerInvariantError only if the name
                 is a joined `ns::Name`.
        """
        if isinstance(name, tuple):
            declaration = (
                self.declaration("classes", name[0], name[1])
                or self.declaration("interfaces", name[0], name[1])
                or self.declaration("structs", name[0], name[1])
            )
            return bool(getattr(declaration, "type_params", None))
        return name in self.parametric

    def lookup_class(self, name: "str | TypeKey") -> "ClassDecl | None":
        """Does:    resolves a name to its ClassDecl.
        When:    the most-read lookup in the analyzer: receiver_diagnostics, expr_typing,
                 arg_ownership_diagnostics, access_proofs and many more.
        Expects: name: a bare name (the local-first class) or a `(name, module)`
                 key (that module's class).
        Returns: the ClassDecl, or None.
        Mutates: nothing.
        Fails:   None when no such class is declared.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("classes", name[0], name[1])
        return self.classes.get(name)

    def lookup_interface(self, name: "str | TypeKey") -> "InterfaceDecl | None":
        """Does:    resolves a name to its InterfaceDecl.
        When:    expr_typing, receiver_diagnostics, multi_return_diagnostics,
                 pipe_caller_diagnostics, format_calls and others.
        Expects: name: a bare name (the local-first interface) or a `(name, module)` key
                 (that module's interface).
        Returns: the InterfaceDecl, or None.
        Mutates: nothing.
        Fails:   None when no such interface is declared.
        Errors:  CompilerInvariantError for a joined `ns::Name` string: the table refuses
                 it.
        """
        if isinstance(name, tuple):
            return self.declaration("interfaces", name[0], name[1])
        return self.interfaces.get(name)

    def lookup_class_constant(self, class_name: str, const_name: str) -> "FieldDecl | None":
        """Does:    resolves `class_name::const_name` to the CONSTANT's FieldDecl.
        When:    fixed_array_diagnostics (_constant_value and the bound checks).
        Expects: class_name: a bare class name; a reader that holds the class's module
                 reads constants_of(class_name, module) instead. const_name: the CONSTANT.
        Returns: the FieldDecl, or None.
        Mutates: nothing.
        Fails:   None when the class is unknown or has no CONSTANT field by that name.
        Errors:  CompilerInvariantError for a joined `ns::Name` class name.
        """
        return self.class_constants.get(class_name, {}).get(const_name)

    def __post_init__(self) -> None:
        """Does:    binds each bare-name table to these tables, so
                 BareNameTable.declared_by can answer by module.
        When:    the dataclass constructor, on every SymbolTables.
        Expects: nothing.
        Returns: nothing.
        Mutates: the `owner` of each declaration-kind table and of `class_constants`.
        Fails:   a field that is not a BareNameTable is left alone.
        Errors:  never.
        """
        for kind_table in DECLARATION_KINDS + ("class_constants",):
            table = getattr(self, kind_table, None)
            if isinstance(table, BareNameTable):
                table.owner = self

    def declaration(self, kind_table: str, name: str, module: "str | None"):
        """Does:    finds the declaration of kind `kind_table` named `name`, as `module`
                 declares it: the lookup the retired joined `ns::Name` keys stood for.
        When:    is_class and its siblings, lookup_class, lookup_interface,
                 BareNameTable.declared_by; immutable_class_diagnostics, ownership_proofs,
                 access_proofs, receiver_diagnostics and other passes.
        Expects: kind_table: one of DECLARATION_KINDS ("classes", "interfaces", "structs",
                 "enums", "groups"). name: a bare name. module: a module name, or None.
        Returns: with module None, or the module that holds the bare slot, the bare
                 local-first entry; otherwise that module's own declaration,
                 a dependency STRUCT's nested GROUP / ENUM included.
        Mutates: nothing.
        Fails:   None when that module declares no such name.
        Errors:  CompilerInvariantError for an unknown kind_table, or for a joined name
                 read from the bare table.
        """
        if kind_table not in DECLARATION_KINDS:
            raise CompilerInvariantError(
                f"SymbolTables.declaration: unknown kind table {kind_table!r} — "
                f"expected one of {', '.join(DECLARATION_KINDS)}"
            )
        if module is None or module == self.declared_in.get(name):
            # The bare table's entry IS the local-first declaration of `name`.
            return getattr(self, kind_table).get(name)
        return self.declarations_by_module[kind_table].get((module, name))

    def constants_of(self, class_name: str, module: "str | None") -> "dict[str, FieldDecl]":
        """Does:    returns the class-scope CONSTANT fields of `class_name`.
        When:    receiver_diagnostics._class_constant_names;
                 tests/test_symbol_table_module_lookup.py.
        Expects: class_name: a bare class name. module: the class's module, or None.
        Returns: const name -> FieldDecl: the stored bucket itself, not a copy. With module
                 None, or the module that holds the bare slot, the bare local-first answer
                 (`class_constants`); otherwise that module's class (`constants_by_module`).
        Mutates: nothing.
        Fails:   an empty dict when the class is unknown or declares no CONSTANT.
        Errors:  CompilerInvariantError for a joined `ns::Name` class name on the bare path.
        """
        if module is None or module == self.declared_in.get(class_name):
            # The bare table's entry IS the local-first class's constants.
            return self.class_constants.get(class_name, {})
        return self.constants_by_module.get((module, class_name), {})


def build_symbol_tables(
    program: "Program", dep_programs: "dict[str, Program] | None" = None, current_module: str = ""
) -> SymbolTables:
    """Does:    builds the SymbolTables snapshot of `program` plus its dependency
             modules: every declaration by bare name and by `(module, name)`.
    When:    analyze/driver.analyze_program and analyze_single_file, before the
             pipeline; templates/shadow._own_symbol_tables;
             kernel_surface_names._declared_type_names; many tests.
    Expects: program: the merged Program. dep_programs: the dependencies' Programs by
             module name, or None. current_module: this module's name, or "".
    Returns: a new SymbolTables. `cloneable_classes` is left empty: populate_cloneable
             fills it after the merge, so EXTENDS chains spanning module boundaries
             close.
    Mutates: nothing; `program` and the dependencies are only read.
    Fails:   never.
    Errors:  none of its own.

    Each declaration is indexed under its bare name (`Token`), the local one winning:
    local declarations go in first and every dependency entry is a
    setdefault. It is also indexed under `(module, name)` in `declarations_by_module`
    (`("Tokenizer", "Token")`), which `declaration(kind, name, module)` reads, and that
    entry is always written. The joined `Tokenizer::Token` keys are retired. A local
    STRUCT's nested GROUP / ENUM is hoisted into the bare tables; a dependency STRUCT's is
    indexed by module only, never bare. A local class's PRIVATE nested ENUM / STRUCT goes only
    into `class_nested_enums` / `class_nested_structs`. UNIONs are indexed by bare name only.
    The FOREIGN binds, FOREIGN constants and FOREIGN_TYPE handles come from the local program alone.
    """
    tables = SymbolTables(current_module=current_module)
    by_module = tables.declarations_by_module

    # Local declarations.
    for c in program.classes:
        tables.classes[c.name] = c
        by_module["classes"][(current_module, c.name)] = c
        tables.declared_in[c.name] = current_module
        if getattr(c, "type_params", None):
            tables.parametric[c.name] = list(c.type_params)
        _index_class_constants(tables, c.name, c)
        _index_class_constants_by_module(tables, current_module, c)
        # PRIVATE nested ENUM / STRUCT declarations inside this class body.
        # Class-scoped, never hoisted into `tables.enums` / `tables.structs`.
        for nd in getattr(c, "nested_decls", []) or []:
            from compiler.common.ast_nodes import EnumDecl, StructDecl

            if isinstance(nd, EnumDecl):
                tables.class_nested_enums.setdefault(c.name, {})[nd.name] = nd
            elif isinstance(nd, StructDecl):
                tables.class_nested_structs.setdefault(c.name, {})[nd.name] = nd
    for i in program.interfaces:
        tables.interfaces[i.name] = i
        by_module["interfaces"][(current_module, i.name)] = i
        tables.declared_in[i.name] = current_module
        if getattr(i, "type_params", None):
            tables.parametric[i.name] = list(i.type_params)
    for u in getattr(program, "unions", []) or []:
        tables.unions[u.name] = u
        tables.declared_in[u.name] = current_module
    for s in program.structs:
        tables.structs[s.name] = s
        by_module["structs"][(current_module, s.name)] = s
        tables.declared_in[s.name] = current_module
        # Parametric STRUCT registration (mirrors the parametric-
        # CLASS path above). `parametric` is consulted by fixed-array
        # diagnostics (E2042) to distinguish `Foo[X]` parametric
        # instantiation from a fixed-array bound.
        if getattr(s, "type_params", None):
            tables.parametric[s.name] = list(s.type_params)
        # Nested GROUP / ENUM declarations inside a STRUCT body
        # (e.g. `STRUCT STATUS { GROUP Kind { ... } ; Kind kind }`).
        # The parser preserves them on `StructDecl.nested_decls` but did
        # not previously surface them to the symbol table — bare-name
        # resolution (`Kind kind`) failed because Kind wasn't enumerated
        # at top level. Hoist into the corresponding flat tables (groups
        # / enums) so the bare-name resolver finds them. Qualified
        # access (`STATUS::Kind`) is a future hardening pass.
        for nd in getattr(s, "nested_decls", []) or []:
            from compiler.common.ast_nodes import GroupDecl, EnumDecl

            if isinstance(nd, GroupDecl):
                tables.groups[nd.name] = nd
                by_module["groups"][(current_module, nd.name)] = nd
                tables.declared_in.setdefault(nd.name, current_module)
            elif isinstance(nd, EnumDecl):
                tables.enums[nd.name] = nd
                by_module["enums"][(current_module, nd.name)] = nd
                tables.declared_in.setdefault(nd.name, current_module)
    for e in program.enums:
        tables.enums[e.name] = e
        by_module["enums"][(current_module, e.name)] = e
        tables.declared_in[e.name] = current_module
    for g in program.groups:
        tables.groups[g.name] = g
        by_module["groups"][(current_module, g.name)] = g
        tables.declared_in[g.name] = current_module
    # V1 Part E typed handles — field tables for `FOREIGN_TYPE BIND (struct X)
    # Name { fields }`. The Envzn field name IS the C member; its declared type
    # comes off the bind's field-list. Confined to their declaring
    # module (UNSAFE-block locals — see unsafe_access_diagnostics confinement),
    # so only the local program's binds are indexed.
    for fd in getattr(program, "foreigns", []) or []:
        if getattr(fd, "name", None):
            tables.foreign_binds[fd.name] = fd
    for fc in getattr(program, "foreign_constants", []) or []:
        if getattr(fc, "name", None) and getattr(fc, "type", None) is not None:
            tables.foreign_constants[fc.name] = fc.type
    for tb in getattr(program, "foreign_type_binds", []) or []:
        tables.foreign_type_names.add(tb.name)
        if getattr(tb, "fields", None):
            tables.foreign_types[tb.name] = {f.name: f.type for f in tb.fields}

    # Dep declarations — indexed under the bare key and under `(ns, name)` in
    # `declarations_by_module`. (A joined `ns::Name` key in the bare tables
    # themselves is retired, and the tables refuse such a key.)
    #
    # The LOCAL declaration WINS the bare slot. Local decls are indexed
    # first (above), so every bare dep entry here is a `setdefault`: a dependency
    # never overwrites a same-named local class in `tables.classes[bareName]`. That
    # is the whole local-shadow rule — the `_build_type_universe` ClassInfo for a bare name
    # is then built from the LOCAL decl (a module's own `TextColumn`, not the
    # dependency's `mda::TextColumn`), so an unqualified `CREATE TextColumn(...)`
    # constructs the local class. The `(ns, name)` entry is always written (never
    # setdefault) so `mda::TextColumn` still reaches the dependency, through
    # `declaration("classes", "TextColumn", "mda")`.
    #
    # The bare dep entry is KEPT (not dropped) because it is the resolution target
    # for a QUALIFIED reference that a later pass strips to its bare name (e.g. the
    # template-qualifier check reads `Array[Logger::Field]`'s arg as bare `Field`);
    # dropping it breaks those lookups. The rule "a bare name never reaches a
    # dependency" is enforced where it belongs — at the SOURCE level, in
    # `_is_legal_bare` (analyze/cross_module_diagnostics.py), which rejects a bare *source* reference to
    # a dep class regardless of this table. So the bare dep entry is a resolution
    # convenience for already-qualified references, not a bare-lookup surface.
    for ns, dp in (dep_programs or {}).items():
        for t in getattr(dp, "published_templates", None) or ():
            tables.published_templates.setdefault(t.name, t)
        # A dependency's UNIONs — the storage of a PRIMITIVE whose generic members
        # are instantiated here (the `.headers` writer exports them).
        for u in getattr(dp, "unions", []) or []:
            tables.unions.setdefault(u.name, u)
            tables.declared_in.setdefault(u.name, ns)
        for c in getattr(dp, "classes", []):
            tables.classes.setdefault(c.name, c)  # local wins the bare slot
            by_module["classes"][(ns, c.name)] = c
            tables.declared_in.setdefault(c.name, ns)
            if getattr(c, "type_params", None):
                tables.parametric.setdefault(c.name, list(c.type_params))
            _index_class_constants(tables, c.name, c)
            _index_class_constants_by_module(tables, ns, c)
        for i in getattr(dp, "interfaces", []) or []:
            tables.interfaces.setdefault(i.name, i)
            by_module["interfaces"][(ns, i.name)] = i
            tables.declared_in.setdefault(i.name, ns)
            if getattr(i, "type_params", None):
                tables.parametric.setdefault(i.name, list(i.type_params))
        for s in getattr(dp, "structs", []) or []:
            tables.structs.setdefault(s.name, s)
            by_module["structs"][(ns, s.name)] = s
            tables.declared_in.setdefault(s.name, ns)
            if getattr(s, "type_params", None):
                tables.parametric.setdefault(s.name, list(s.type_params))
            # A nested GROUP / ENUM in a dep STRUCT — e.g. a
            # consumer module references `ENVZN::STATUS::Kind`. Indexed by
            # `(ns, name)` only, reached through `declaration(kind, name, ns)`.
            for nd in getattr(s, "nested_decls", []) or []:
                from compiler.common.ast_nodes import GroupDecl, EnumDecl

                # A DEP struct's nested GROUP/ENUM is indexed ONLY under its
                # module — `(ns, name)` — NEVER bare. The bare form polluted the
                # consuming module's flat tables and collided with a same-named
                # local decl: the kernel's `STRUCT STATUS { GROUP Kind ... }`
                # hoisted bare `Kind` into every ENVZN-dependent module, clashing
                # with a module's own `ENUM Kind` (autoCloneFinal). A consumer that
                # needs the kernel's nested decl writes the qualified `ENVZN::
                # STATUS::Kind`; the declaring module resolves its own bare `Kind`
                # via the local-decl path above.
                if isinstance(nd, GroupDecl):
                    by_module["groups"][(ns, nd.name)] = nd
                elif isinstance(nd, EnumDecl):
                    by_module["enums"][(ns, nd.name)] = nd
        for e in getattr(dp, "enums", []) or []:
            tables.enums.setdefault(e.name, e)
            by_module["enums"][(ns, e.name)] = e
            tables.declared_in.setdefault(e.name, ns)
        for g in getattr(dp, "groups", []) or []:
            tables.groups.setdefault(g.name, g)
            by_module["groups"][(ns, g.name)] = g
            tables.declared_in.setdefault(g.name, ns)

    # Which module declares each declaration — the universe's own map, reused so the
    # hierarchy and the universe cannot disagree about a declaration's module.
    tables.module_of_declaration, tables.names_declared_by_module = _declaring_modules(
        program, dep_programs, current_module
    )
    return tables


def _index_class_constants(tables: SymbolTables, class_key: str, cls: "ClassDecl") -> None:
    """Does:    registers every CONSTANT field of `cls` under
             `tables.class_constants[class_key]`.
    When:    build_symbol_tables, for each local and each dependency class.
    Expects: tables: the SymbolTables being built. class_key: the class's bare name.
             cls: the ClassDecl.
    Returns: nothing.
    Mutates: tables.class_constants: opens the bucket when absent and adds each
             CONSTANT by field name.
    Fails:   never.
    Errors:  CompilerInvariantError for a joined `ns::Name` class_key.

    Idempotent: a dependency class re-indexing a bare key a local class already holds
    adds its constants to the same bucket, as it always has.
    """
    bucket = tables.class_constants.setdefault(class_key, {})
    for f in getattr(cls, "fields", []) or []:
        if getattr(f, "is_constant", False):
            bucket[f.name] = f


def _index_class_constants_by_module(tables: SymbolTables, module: str, cls: "ClassDecl") -> None:
    """Does:    registers `cls`'s CONSTANT fields under
             `tables.constants_by_module[(module, cls.name)]`, the module-qualified
             index constants_of reads.
    When:    build_symbol_tables, for each local and each dependency class.
    Expects: tables: the SymbolTables being built. module: the declaring module.
             cls: the ClassDecl.
    Returns: nothing.
    Mutates: tables.constants_by_module: opens the bucket when absent and adds each
             CONSTANT by field name.
    Fails:   never.
    Errors:  never.

    It stands in for a joined `ns::Name` key in `class_constants`, which is retired.
    """
    bucket = tables.constants_by_module.setdefault((module, cls.name), {})
    for f in getattr(cls, "fields", []) or []:
        if getattr(f, "is_constant", False):
            bucket[f.name] = f


def populate_cloneable(tables: SymbolTables, builtin_cloneables: set[str]) -> None:
    """Does:    computes the Cloneable closure: every class transitively Cloneable,
             plus every interface that (transitively) EXTENDS Cloneable.
    When:    analyze/driver.analyze_program and analyze_single_file, right after
             build_symbol_tables; templates/shadow._own_symbol_tables;
             tests/test_qualified_name_storage_6b.py.
    Expects: tables: a built SymbolTables. builtin_cloneables: the built-in Cloneable
             names (`_CLONEABLE_BUILTINS`, which lives in analyze/clone_diagnostics.py).
    Returns: nothing.
    Mutates: replaces tables.cloneable_keys and tables.cloneable_classes.
    Fails:   never; the walks run to a fixed point, so an EXTENDS cycle cannot loop.
    Errors:  none of its own; an error resolving a supertype edge propagates.

    Two views:
      - `tables.cloneable_keys` is the closure itself, as `(name, module)` keys, so a
        dependency's Cloneable class is told apart from a same-named local one;
      - `tables.cloneable_classes` is the BARE-name view for readers that hold a bare
        name: a name is in it when its local-first declaration is Cloneable,
        and every built-in name is in it. It holds no joined `ns::Name` spellings, and a
        local class never takes the bare name of a same-named Cloneable dependency class.
    A class is Cloneable when it IMPLEMENTS Cloneable, IMPLEMENTS an interface that
    extends it (`Circle IMPLEMENTS Shape`, `Shape EXTENDS Cloneable`, without
    a Cloneable diamond), or EXTENDS a Cloneable class. The parent is read as a key from
    its ref, so a GENERIC parent (`Foo[T] EXTENDS Bar[T]`) never reaches a comparison
    in its templated form (E6058 on a correct `->clone()`). The Cloneable
    interfaces join the closure too, so the emitter gives each a covariant
    `Iface* clone()` override.
    """
    # Imported here: type_resolution imports analyze-free modules only, but this
    # module is imported by its callers' callers at load time.
    from compiler.common.type_resolution import _symbol_table_declarations
    from compiler.common.supertype_edges import edge_table_key, parent_key

    declared_in = tables.declared_in

    def own_key(declaration) -> TypeKey:
        """Does:    returns the `(name, module)` key of a declaration the tables hold.
        When:    populate_cloneable, keying each interface and class it closes over.
        Expects: declaration: an AST declaration; every one carries an nid.
        Returns: (name, module): the module from tables.module_of_declaration by nid, else
                 declared_in by bare name, else None.
        Mutates: nothing.
        Fails:   a None module when neither table knows the declaration.
        Errors:  never.
        """
        node_id: int = declaration.nid  # every AST declaration has one
        module = tables.module_of_declaration.get(node_id)
        return (
            declaration.name,
            module if module is not None else declared_in.get(declaration.name),
        )

    def names_cloneable(key: TypeKey) -> bool:
        """Does:    tests whether an edge key names the kernel's Cloneable itself.
        When:    populate_cloneable, over each interface's parents and each class's
                 IMPLEMENTS edges.
        Expects: key: a `(name, module)` edge key.
        Returns: True when the name is `Cloneable`, whatever the module.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return key[0] == "Cloneable"

    cloneable: set[TypeKey] = {(name, declared_in.get(name)) for name in builtin_cloneables}

    # Cloneable INTERFACES: an interface that (transitively) EXTENDS Cloneable.
    # A class IMPLEMENTS-ing such an interface is itself Cloneable — it must
    # supply clone() to satisfy the contract — even without a direct
    # `IMPLEMENTS Cloneable`. Without this, `Circle IMPLEMENTS Shape` (where
    # `Shape EXTENDS Cloneable`) missed the closure, so an AUTO clone() forced a
    # direct `IMPLEMENTS Cloneable, Shape` — a Cloneable diamond.
    # An interface may extend several parents (I.K.ii(a)), so Cloneable can
    # arrive through any of them.
    interfaces = _symbol_table_declarations(tables, "interfaces")
    cloneable_interfaces: set[TypeKey] = set()
    changed = True
    while changed:  # close interface EXTENDS chains
        changed = False
        for interface in interfaces:
            key = own_key(interface)
            if key in cloneable_interfaces:
                continue
            parents = [
                edge_table_key(interface, parent, tables) for parent in parent_refs(interface)
            ]
            if any(names_cloneable(parent) or parent in cloneable_interfaces for parent in parents):
                cloneable_interfaces.add(key)
                changed = True

    # Direct IMPLEMENTS Cloneable, or IMPLEMENTS a Cloneable interface.
    classes = _symbol_table_declarations(tables, "classes")
    for declaration in classes:
        implemented = [
            edge_table_key(declaration, reference, tables)
            for reference in class_interface_refs(declaration)
        ]
        if any(names_cloneable(key) or key in cloneable_interfaces for key in implemented):
            cloneable.add(own_key(declaration))
    # Inherit through EXTENDS chains (fixed-point iteration). The parent is read
    # as a key from its ref, so a GENERIC parent (`Foo[T] EXTENDS Bar[T]`) never
    # reaches a comparison in its templated form (E6058 on a correct
    # `->clone()`).
    changed = True
    while changed:
        changed = False
        for declaration in classes:
            key = own_key(declaration)
            if key in cloneable:
                continue
            parent = parent_key(declaration, tables)
            if parent is not None and parent in cloneable:
                cloneable.add(key)
                changed = True
    # Cloneable INTERFACES join the closure too, so `is_cloneable(iface_id)`
    # answers true — the emitter reads it to give each such interface a
    # covariant `Iface* clone()` override, matching the
    # `_ev_adopt_clone<_ev_unique<Iface>>` the collection clone path calls.
    cloneable |= cloneable_interfaces
    tables.cloneable_keys = cloneable
    # The bare-name view: a name whose local-first declaration is Cloneable; a
    # built-in name stays as given (the kernel's own, never shadowed in practice).
    tables.cloneable_classes = {
        name for name, module in cloneable if module is None or declared_in.get(name) == module
    } | set(builtin_cloneables)
