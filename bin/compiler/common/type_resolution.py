# ────────────────────────────────────────────────────────────────────────────
# compiler/common/type_resolution.py — TypeRef -> ResolvedType resolution + TypeUniverse construction (the keystone flag-soup fold, IR_DESIGN §3).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Moved here from compiler/evir/build_ir/type_resolution.py in Phase 8 of 11 of the
# compiler stage restructure (step 1). The analyzer resolves every type before any
# rule reads it, and the analyzer may import nothing from a later stage, so the
# resolver lives in `common/`, which every stage may read. It depends on nothing but
# `common/`: the two name helpers it used to borrow from `build_ir/support.py` moved
# with it, and `support.py` now reads them from here.
#
from __future__ import annotations

from compiler.common import primitives
from compiler.common.supertype_edges import (
    class_parent_ref,
    class_interface_refs,
    interface_parent_refs,
    interface_names,
)

from compiler.common.resolved_type import (
    ResolvedType,
    TypeId,
    TypeKind,
    RefShape,
    Adjective,
    Dim,
    ndarray_of,
    FOREIGN_MODULE,
    LANGUAGE_MODULE,
    TEMPLATE_MODULE,
    is_declared,
)
from compiler.common.type_universe import (
    TypeUniverse,
    ClassInfo,
    NamespaceInfo,
    InterfaceInfo,
    StructInfo,
    EnumInfo,
    GroupInfo,
    ForeignTypeInfo,
    language_module_of,
)

# The analyzer's placeholders: `?` for a type no rule determined, and the receiver
# of a dispatch over an opaque value (analyze/expr_typing.py writes both).
UNKNOWN_TYPE_NAME = "?"
OPAQUE_DISPATCH_NAME = "__opaque_dispatch__"


# ── name helpers (moved with the resolver from evir/build_ir/support.py) ──────────


def _bare_type_name(s):
    """Does:    strips the type arguments, array brackets and namespace off an EXTENDS target
             so it can key a decl-by-name table: `mod::Parent<T>` → `Parent`.
    When:    no caller in the compiler. build_ir/support.py re-exports it and
             tests/test_type_resolution_home.py checks the re-export;
             analyze/receiver_diagnostics.py defines its own function of the same name.
    Expects: s: one type name; a multiple-inheritance list (`Countable, Walkable`) is split
             by the caller first.
    Returns: the bare name.
    Mutates: nothing.
    Fails:   returns None for a None or empty name, or one that strips to nothing.
    Errors:  never.
    """
    if not s:
        return None
    s = s.split("<", 1)[0].split("[", 1)[0].strip()
    if "::" in s:
        s = s.rsplit("::", 1)[1]
    return s or None


def _instance_parents(decl) -> set:
    """Does:    collects the EXTENDS targets RETARGET pointed at a template instance
             (#76 §6.4).
    When:    no caller in the compiler. build_ir/support.py re-exports it and
             tests/test_type_resolution_home.py checks the re-export.
    Expects: decl: a declaration carrying `extends_refs` and/or `extends_ref`.
    Returns: the names of the refs that carry an `origin`, verbatim; an empty set when none
             does.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The edge ref carries an `origin`, and its name — `ENVZN:Array[ENVZN:DataValue]`
    — is the instance's own key. Bare-normalising it would strip the arguments
    and land on the template, so these names are kept verbatim.
    """
    refs = list(getattr(decl, "extends_refs", None) or ())
    one = getattr(decl, "extends_ref", None)
    if one is not None:
        refs.append(one)
    return {r.name for r in refs if getattr(r, "origin", None) is not None}


# A class is a value-class (emits as a bare stack value, not `_ev_unique<T>`) when
# it is declared `VALUE CLASS` (the parser sets `class_kind = VALUE_CLASS`, surfaced
# as `decl.is_value_class`), when it IMPLEMENTS the `ValueClass` marker, or when it
# is a value-class-backed PRIMITIVE (number/complex). No hardcoded name list — the
# former DynamicString/DynamicByteBuffer carve-out is now their `VALUE CLASS`
# declaration (2026-06-24).


# The void family + the bare `_cxx*` reserved names that classify as CXX_RESERVED.
_VOID_NAMES = frozenset({"void", "Void", "VOID"})


_CXX_PARAMETRIC = frozenset({"_cxxsetiter", "_cxxmapiter"})


# Derived from the kernel (2026-09-15): `Iterator` plus every INTERFACE that
# reaches it through EXTENDS/IMPLEMENTS. The hand-written list this replaces
# named `ReversibleIterator` and `RandomAccessIterator` — NEITHER IS DECLARED
# ANYWHERE IN THE KERNEL — and disagreed with its own sibling copy in
# `analyze/iterator_diagnostics.py`, which named only two. A list that can
# contain types that do not exist cannot be checked against anything.


def _iterator_interfaces() -> frozenset:
    """Does:    names the iterator interfaces of this build: `Iterator` and every interface
             that reaches it through EXTENDS / IMPLEMENTS.
    When:    _build_type_universe, setting each ClassInfo's `is_iterator`.
             analyze/iterator_diagnostics.py defines its own function of the same name.
    Expects: nothing; it reads the active kernel inventory.
    Returns: the interface names kernel_inventory finds under `Iterator`.
    Mutates: nothing.
    Fails:   returns an empty set when no headers were scanned, which means "cannot answer";
             _build_type_universe then marks no class an iterator.
    Errors:  never.
    """
    from compiler.common.kernel_inventory import active_interfaces_under

    return active_interfaces_under("Iterator")


# ─────────────────────────────────────────────────────────────────────────────
# resolve_typeref — THE keystone relocation (IR_DESIGN §3): the dual-purpose,
# flag-laden `ast_nodes.TypeRef` folded ONCE into a frozen, structural
# `ResolvedType` wrapper tree. Pure structural + a kind-classifier that delegates
# to `primitives` + the `TypeUniverse` (never re-derives the analyzer's universe).
#
# Precedence mirrors emit/type_lowering.py:lower_storage + lower_reference:
#   REFERENCE  (is_reference / is_mutable_reference — lower_reference, outermost)
#     └─ SSO_ARRAY (is_sso+fixed_dims) | FIXED_ARRAY (fixed_dims) | ARRAY (is_array)
#        | OPTIONAL (is_optional)        — container wrappers, mutually exclusive
#           └─ nominal/primitive head    — the bare name + params + namespace
# ─────────────────────────────────────────────────────────────────────────────
_ADJECTIVE_MAP = {
    "UNSAFE": Adjective.UNSAFE,
    "DIRTY": Adjective.DIRTY,
    "SECRET": Adjective.SECRET,
    "ENCRYPTED": Adjective.ENCRYPTED,
}


# UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR — primitive newtypes over
# their C++ lowering (`void*` for HANDLE, `_UnsafeHandle<T>` for the typed two). Mirrors type_lowering._UNSAFE_PRIM_CPP (the lowering side);
# keep the two in sync.
_UNSAFE_PRIM_NAMES = frozenset({"HANDLE", "MUTEX", "CONDVAR"})


def _declaring_modules(program, dep_programs, local_module: str) -> tuple[dict, dict]:
    """Does:    maps each declaration to the module that declares it, and each module to the
             names it declares.
    When:    _build_type_universe; build_ir's driver (build_ir), for the IR's supertype
             edges; analyze/symbols.build_symbol_tables, so the hierarchy and the universe
             agree on a declaration's module.
    Expects: program: the local Program. dep_programs: the dependency Programs, as a
             `{module: Program}` dict or a list, or None. local_module: the local module's
             name.
    Returns: `(module by declaration nid, names by module)`, over the classes, interfaces,
             structs, enums, groups and unions. The local program's declarations belong
             to `local_module`; a dependency's to its own name — its key in
             `dep_programs`, or the program's `module_name` when they arrive as a list.
    Mutates: nothing.
    Fails:   never. When two programs list one declaration, the first (the local one) owns
             it.
    Errors:  never.

    Keyed by `nid`, which every declaration carries, so one declaration listed under two
    names (bare and `ns::Name` in the symbol tables) is one declaration here.
    """
    if isinstance(dep_programs, dict):
        declaring_programs = [(local_module, program), *dep_programs.items()]
    else:
        declaring_programs = [(local_module, program)] + [
            (dependency.module_name or "", dependency) for dependency in (dep_programs or ())
        ]
    module_of_declaration: dict[int, str] = {}
    names_declared_by_module: dict[str, set[str]] = {}
    for module_name, declaring_program in declaring_programs:
        for table in ("classes", "interfaces", "structs", "enums", "groups", "unions"):
            for declaration in getattr(declaring_program, table, None) or []:
                # The first program to list a declaration owns it: the local one.
                module_of_declaration.setdefault(declaration.nid, module_name)
                names_declared_by_module.setdefault(module_name, set()).add(declaration.name)
    return module_of_declaration, names_declared_by_module


def declared_name_id(name: str, declared_in) -> TypeId:
    """Does:    mints the id of a declared type asked for by its bare name.
    When:    reference_id, as its local-first answer, and supertype_edge_id, for a ref
             pointed at a template instance.
    Expects: name: a bare type name. declared_in: the bare-name → module map
             (SymbolTables.declared_in), which answers local first.
    Returns: a TypeId whose module is the one `declared_in` answers, or the language marker
             when the language defines the name.
    Mutates: nothing.
    Fails:   a name nothing declares gets module None, which matches no universe key.
    Errors:  never.
    """
    return TypeId(name, None, declared_in.get(name) or language_module_of(name))


def reference_id(name: str, declaring_module, declared_in, names_declared_by_module) -> TypeId:
    """Does:    mints the id a name written INSIDE a declaration refers to (Phase 8 of 11,
             step 2).
    When:    supertype_edge_id, for an unqualified edge ref, and _build_type_universe, for
             each GROUP member.
    Expects: name: a bare type name. declaring_module: the module that declares the
             enclosing declaration, or None / "". declared_in: the bare-name → module map.
             names_declared_by_module: the second half of `_declaring_modules`.
    Returns: the declaring module's own type of that name, when that module declares one and
             the local-first answer names a different module; declared_name_id otherwise.
    Mutates: nothing.
    Fails:   never; with no declaring module it is the local-first answer.
    Errors:  never.
    """
    if (
        declaring_module
        and name in names_declared_by_module.get(declaring_module, ())
        and declared_in.get(name) not in (None, "", declaring_module)
    ):
        return TypeId(name, None, declaring_module)
    return declared_name_id(name, declared_in)


def supertype_edge_id(reference, declaring_module, declared_in, names_declared_by_module) -> TypeId:
    """Does:    mints the id an EXTENDS / IMPLEMENTS ref names: THE edge rule (Phase 8 of 11,
             step 5), for the universe and the IR alike.
    When:    _build_type_universe (its _edge_id), build_ir's _Builder._edge_id, and
             supertype_edges.edge_table_key.
    Expects: reference: a supertype ref with `name`, and optionally `namespace` and
             `origin`. declaring_module: the module of the declaration the ref is written
             in. declared_in, names_declared_by_module: as for reference_id.
    Returns: the TypeId, by the three cases below.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    - a ref RETARGET pointed at a template instance (`origin` set) names the instance
      by its own key, which is never bare-normalised;
    - a qualified ref names the module its namespace names, as
      `TypeUniverse.type_id(name, namespace)` mints it (Bug #315);
    - an unqualified ref resolves in its declaring module first (`reference_id`).

    The ref's type arguments stay off the edge: a TypeId has no slot for them."""
    if getattr(reference, "origin", None) is not None:
        return declared_name_id(reference.name, declared_in)
    namespace = getattr(reference, "namespace", None)
    if namespace:
        # The namespace stays in the C++-qualifier slot, as `type_id` keeps it; it is
        # not part of a TypeId's identity.
        return TypeId(reference.name, namespace, namespace)
    return reference_id(reference.name, declaring_module, declared_in, names_declared_by_module)


def _symbol_table_declarations(sym, kind_table: str) -> list:
    """Does:    lists every declaration of one kind the symbol tables hold, each once, in the
             order the tables first indexed it.
    When:    _build_type_universe, for the classes, interfaces, structs, enums and groups;
             analyze/symbols.populate_cloneable, for the classes and interfaces.
    Expects: sym: the SymbolTables. kind_table: the table's name (`"classes"`, ...).
    Returns: the `declarations_by_module` entries of that kind, then the bare table's, with
             duplicates (by object identity) dropped; empty when neither table exists.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The bare table holds a dependency's declaration only when no local one of the
    same name shadows it (Bug #301), and never a dependency STRUCT's nested GROUP /
    ENUM. Until Phase 8 step 6b a joined `ns::Name` key held those too; the
    `(module, name)` index (`declarations_by_module`) holds them now, written in the
    same order, so it is read first and the bare table supplies only what it alone
    holds."""
    seen: set[int] = set()
    out: list = []
    by_module = (getattr(sym, "declarations_by_module", None) or {}).get(kind_table) or {}
    for declaration in [*by_module.values(), *(getattr(sym, kind_table, None) or {}).values()]:
        if id(declaration) not in seen:
            seen.add(id(declaration))
            out.append(declaration)
    return out


def _build_type_universe(program, dep_programs) -> TypeUniverse:
    """Does:    promotes `program.symbols` (analyze/symbols.py SymbolTables) and the resolved
             cloneable / blittable / shared-eligible closures into a frozen TypeUniverse.
    When:    build_ir's driver (build_ir), as its first step; analyze/resolve_names
             (build_run_type_universe, run_universe, resolve_declared_types,
             resolve_expression_types); expr_typing._typer_resolved, as a fallback.
    Expects: program: an analyzed Program whose `symbols` is set. dep_programs: the
             dependency Programs, as a `{module: Program}` dict or a list, or None.
    Returns: the TypeUniverse: one *Info record per class, namespace, interface, struct
             (unions and class-nested structs included), enum and GROUP, the foreign
             handles, the nested-group ids, the closures, the blittability verdicts and
             the root module's own classes and interfaces.
    Mutates: nothing it was given (`declared` is a copy of `declared_in`). Prints one line
             to stdout when EV_OVERLAY_DEBUG is set and sidecar-only classes were added.
    Fails:   never. A name already in a table keeps its first record; a dependency
             sidecar only fills names nothing else declared.
    Errors:  none of its own; an error reading a declaration propagates.

    Each record is keyed by a TypeId minted from its declaration's own module (every
    declaration is read once, `_symbol_table_declarations`). Structural flags that the
    emitter re-derives in its __init__ today (singleton/abstract/value-class/iterator/…)
    are resolved here, ONCE, onto the *Info records.

    46a scope: kind tables + flags + the three closures. `constants` is left
    empty — resolve_typeref records a fixed-array `Dim(const_name=…)` verbatim and
    the const→value resolution happens at LOWERING (step 49), so the universe does
    not need it yet. `foreign_types` IS populated (Bug #204) from
    `program.foreign_type_binds` so a FOREIGN_TYPE handle classifies
    FOREIGN_CONCRETE/FOREIGN_OPAQUE and lowers to its `cpp_pointee *`."""
    sym = program.symbols
    parametric = getattr(sym, "parametric", {}) or {}

    # PROVENANCE. `SymbolTables.declared_in` has always recorded which module declared
    # each type (symbols.py:309) — build_ir simply never threaded it into TypeId, so
    # every TypeId carried `module=None` and TypeId's own promise ("two same-named
    # types from different modules never collide") was FALSE. `_tid` is now the ONE
    # place a declared type's id is minted, so a key and a node reference cannot
    # disagree. Primitives / void / STATUS / TYPE_PARAM are NOT declared types: they
    # carry a MARKER instead (`language_module_of`, and `<template>` in
    # `_resolve_head`) — never a blank.
    declared = dict(getattr(sym, "declared_in", None) or {})
    # A CLASS-NESTED enum (`PRIVATE ENUM State { … }` inside UTFCodec) is deliberately
    # not hoisted into `declared_in` — the analyzer keeps it class-scoped — so its
    # TypeId was minted `module=None` on the declaration and on every ENUM_CASE
    # reference to it (625 of the kernel's 744). `None` means "not a declared type",
    # which is false: it is declared by its enclosing class's module. Provenance is
    # taken from that class here, in the copy build_ir mints from, so the analyzer's
    # table and its scoping are untouched. `setdefault`: a module-level type of the
    # same name keeps the entry it already has.
    # A class-nested STRUCT is kept class-scoped the same way and was minted
    # `module=None` the same way; its enclosing class's module is its module.
    for _table in ("class_nested_enums", "class_nested_structs"):
        for _cls, _nested in (getattr(sym, _table, {}) or {}).items():
            for _ename in _nested or {}:
                declared.setdefault(_ename, declared.get(_cls) or "")
    # A FOREIGN_TYPE BIND handle is declared by no Envzn module: it names a C/C++
    # type, and its module is the FOREIGN marker — on the declaration, in the
    # universe's foreign table, and at every use.
    for _prog in [
        program,
        *(
            (dep_programs or {}).values()
            if isinstance(dep_programs, dict)
            else (dep_programs or ())
        ),
    ]:
        for _ftb in getattr(_prog, "foreign_type_binds", None) or []:
            declared.setdefault(_ftb.name, FOREIGN_MODULE)

    def _tid(n, ns=None) -> TypeId:
        """Does:    mints a TypeId by the bare-name, local-first answer: the ONE place a
                 declared type's id is minted from `declared`.
        When:    _declaration_id's fallback, the class-nested structs and enums, the
                 foreign handles, _closure and the root-class set.
        Expects: n: a bare type name. ns: a namespace qualifier, or None.
        Returns: a TypeId whose module is `declared`'s answer, else the language marker.
        Mutates: nothing.
        Fails:   a name nothing declares gets module None (`''` counts as not declared).
        Errors:  never.
        """
        return TypeId(n, ns, declared.get(n) or language_module_of(n))  # '' ⇒ not declared

    def _tparams(name, decl):
        """Does:    reads a declaration's type parameters.
        When:    building each class, interface, struct and union record.
        Expects: name: the declaration's bare name. decl: the declaration.
        Returns: the tuple from `sym.parametric[name]`, else `decl.type_params`, else ().
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return tuple(parametric.get(name) or getattr(decl, "type_params", None) or ())

    # THE DECLARING MODULE (Phase 8 of 11, step 2). `declared` answers one module per
    # bare name, local first, so minting every id from it gave a dependency's
    # same-named type the LOCAL module, and the duplicate check below then dropped it
    # (`mda::IColumn` beside Data's own `IColumn`; experiment W4-4). Each declaration's
    # id now carries the module of the program that declares it. `declared` itself is
    # untouched, so a bare lookup still answers local-first.
    module_of_declaration, names_declared_by_module = _declaring_modules(
        program, dep_programs, getattr(sym, "current_module", "") or ""
    )

    def _declaration_id(declaration) -> TypeId:
        """Does:    mints the id of a declaration: its own name, in the module that declares it.
        When:    building every class, namespace, interface, struct, union, enum and GROUP
                 record.
        Expects: declaration: a declaration carrying `name` and `nid`.
        Returns: TypeId(name, None, declaring module).
        Mutates: nothing.
        Fails:   a declaration no program lists falls back to the bare-name answer (_tid).
        Errors:  never.
        """
        declaring_module = module_of_declaration.get(declaration.nid)
        # A declaration no program lists (a dependency struct's nested GROUP or ENUM,
        # indexed only by the symbol table) keeps the bare-name answer.
        if not declaring_module:
            return _tid(declaration.name)
        return TypeId(declaration.name, None, declaring_module)

    def _reference_id(name, declaring_module) -> TypeId:
        """Does:    mints the id a name written INSIDE a declaration refers to: the
                 declaring module's own type of that name first, the local-first answer
                 otherwise.
        When:    building each GROUP record, for its members.
        Expects: name: the name as written. declaring_module: the GROUP's module, or None.
        Returns: reference_id over this universe's maps.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return reference_id(name, declaring_module, declared, names_declared_by_module)

    def _edge_id(reference, declaring_module) -> TypeId:
        """Does:    mints the id a supertype edge's ref names (`supertype_edge_id`, the one
                 rule).
        When:    building each class's `extends` / `implements` and each interface's
                 `extends`.
        Expects: reference: the edge ref. declaring_module: the declaring module, or None.
        Returns: supertype_edge_id over this universe's maps.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return supertype_edge_id(reference, declaring_module, declared, names_declared_by_module)

    classes: dict[TypeId, ClassInfo] = {}
    namespaces: dict[TypeId, NamespaceInfo] = {}
    for decl in _symbol_table_declarations(sym, "classes"):
        tid = _declaration_id(decl)
        declaring_module = module_of_declaration.get(decl.nid)
        # A NAMESPACE is its own kind — never a ClassInfo. Build a NamespaceInfo
        # into the separate registry and skip the class machinery entirely.
        if getattr(decl, "is_namespace", False):
            if tid not in namespaces:
                namespaces[tid] = NamespaceInfo(id=tid)
            continue
        if tid in classes:
            continue
        implements = interface_names(decl)  # bare names, read from the edge refs
        # A body-bearing PRIMITIVE block (approach a2 — number/complex/decimal128)
        # is a copy-by-value value-class: construction yields a bare value, never
        # an owning handle. Register it as one so IrCreate emits `Number(args)` and
        # method returns aren't owning-handle-wrapped. The `is_primitive` flag
        # carries this in the KERNEL build; in a downstream MODULE build the class
        # arrives as a kernel DEPENDENCY (is_primitive may not survive), so also
        # key on the backing-class name from the primitives table.
        is_value = (
            getattr(decl, "is_value_class", False)
            or ("ValueClass" in implements)
            or getattr(decl, "is_primitive", False)
            or decl.name in primitives.value_class_backing_names()
        )
        _ii = _iterator_interfaces()
        is_iter = bool(_ii) and any(i in _ii for i in implements)
        _op_index_m = next(
            (
                m
                for m in getattr(decl, "methods", []) or []
                if getattr(m, "name", None) == "__op_index__"
            ),
            None,
        )
        has_op_index = _op_index_m is not None
        # Bug #300: does __op_index__ RETURN a reference (a mirror accessor)? Captured
        # here because a generic instantiation strips the REFERENCE wrapper off the
        # call-site IrIndex type, so the emitter must key value-context deref off the
        # class, not the subscript's resolved type.
        _rt = getattr(_op_index_m, "return_type", None) if _op_index_m is not None else None
        op_index_ref = bool(
            _rt is not None
            and (getattr(_rt, "is_reference", False) or getattr(_rt, "is_mutable_reference", False))
        )
        classes[tid] = ClassInfo(
            id=tid,
            type_params=_tparams(decl.name, decl),
            # BARE-NORMALISE the parent. The parser records a GENERIC parent in
            # its TEMPLATED form (`Foo[T] EXTENDS Bar[T]` is stored as `Bar<T>`),
            # and every consumer of `ClassInfo.extends` looks the name up in the
            # class universe, which is keyed on BARE names. Storing the templated
            # string made `class_of()` miss, so the ancestor walk stopped at the
            # first generic hop: an inherited FIELD two classes up was
            # unresolvable, and the failure surfaced at IR build as an
            # unlowerable construct rather than as anything nameable.
            # (2026-09-15 — `Channel.buffer.length` through `Queue -> Stack ->
            # Array`.) Structural: it normalises whatever the parent is called.
            # An edge RETARGET pointed at an instance keeps its full name — that
            # name is the instance's universe key. Since Phase 8 step 5 the edges are
            # read from the structured refs, which carry the bare name, the namespace
            # and the instance origin apart, so no string is normalised here.
            extends=(
                _edge_id(parent, declaring_module)
                if (parent := class_parent_ref(decl)) is not None
                else None
            ),
            implements=tuple(
                _edge_id(interface, declaring_module) for interface in class_interface_refs(decl)
            ),
            is_abstract=getattr(decl, "is_abstract", False),
            is_singleton=getattr(decl, "is_singleton", False),
            is_hidden=getattr(decl, "is_hidden", False),
            is_shared=getattr(decl, "is_shared", False),
            is_value_class=is_value,
            is_iterator=is_iter,
            is_forward_decl=getattr(decl, "is_forward_decl", False),
            has_op_index=has_op_index,
            op_index_ref=op_index_ref,
        )

    interfaces: dict[TypeId, InterfaceInfo] = {}
    for decl in _symbol_table_declarations(sym, "interfaces"):
        tid = _declaration_id(decl)
        if tid not in interfaces:
            interfaces[tid] = InterfaceInfo(
                id=tid,
                type_params=_tparams(decl.name, decl),
                extends=tuple(
                    _edge_id(parent, module_of_declaration.get(decl.nid))
                    for parent in interface_parent_refs(decl)
                ),
            )

    structs: dict[TypeId, StructInfo] = {}
    for decl in _symbol_table_declarations(sym, "structs"):
        tid = _declaration_id(decl)
        if tid not in structs:
            structs[tid] = StructInfo(
                id=tid,
                type_params=_tparams(decl.name, decl),
                is_boundary_pod=getattr(decl, "is_boundary_pod", False),
            )
    # Class-nested structs (`PRIVATE STRUCT Frame { … }`) live in
    # class_nested_structs, NOT sym.structs — fold them in by bare name so a
    # local typed `Frame` resolves STRUCT-kind (value access `.`, not `->`).
    for _cls, _nested in (getattr(sym, "class_nested_structs", {}) or {}).items():
        for _sname, _sdecl in (_nested or {}).items():
            tid = _tid(_sname)
            if tid not in structs:
                structs[tid] = StructInfo(
                    id=tid,
                    type_params=_tparams(_sname, _sdecl),
                    is_boundary_pod=getattr(_sdecl, "is_boundary_pod", False),
                )

    # UNIONs (kernel-internal storage; separate construct from STRUCT) register
    # alongside structs: a union TYPE is a bare value (dot access, value copy,
    # blittable) exactly like a struct, so it resolves STRUCT-kind. The construct
    # stays distinct — its DECL is an IrUnion emitted as a C++ `union {…}`; only
    # the type-system treatment is shared. A kernel value-class (Number) names a
    # union as a field type, so this registration is what lets `NumStore` resolve.
    for _name, decl in (getattr(sym, "unions", {}) or {}).items():
        tid = _declaration_id(decl)
        if tid not in structs:
            structs[tid] = StructInfo(
                id=tid,
                type_params=_tparams(decl.name, decl),
                is_boundary_pod=getattr(decl, "is_boundary_pod", False),
            )

    def _enum_values(decl, cases: tuple) -> tuple:
        """Does:    reads the per-case ordinals of an enum.
        When:    building each enum record, module-level and class-nested.
        Expects: decl: the enum declaration. cases: its case names, in order.
        Returns: each case's value from the decl's `raw_values` (explicit, dev-assignable,
                 possibly non-sequential), in case order.
        Mutates: nothing.
        Fails:   falls back to 1..n when any case has no value, e.g. a dep enum from a
                 header that carries none.
        Errors:  never.

        The fallback mirrors the emitter's `emit_enum` and builder `lower_enum`, so the
        reflection table matches the C++ `CASE = N` the cast reads back.
        """
        raw = getattr(decl, "raw_values", {}) or {}
        if raw and all(c in raw for c in cases):
            return tuple(raw[c] for c in cases)
        return tuple(range(1, len(cases) + 1))

    enums: dict[TypeId, EnumInfo] = {}
    for decl in _symbol_table_declarations(sym, "enums"):
        tid = _declaration_id(decl)
        if tid not in enums:
            cases = tuple(getattr(decl, "cases", []) or [])
            enums[tid] = EnumInfo(id=tid, cases=cases, values=_enum_values(decl, cases))
    # Class-nested enums (`PRIVATE ENUM State { … }` inside UTFCodec) live in
    # class_nested_enums, NOT sym.enums — fold them in by bare name so a
    # `State.BEGIN` case reference resolves. The qualified `Class::State::CASE`
    # emission is a step-49 concern; here we only need the case set for typing.
    for _cls, _nested in (getattr(sym, "class_nested_enums", {}) or {}).items():
        for _ename, _edecl in (_nested or {}).items():
            tid = _tid(_ename)
            if tid not in enums:
                _cases = tuple(getattr(_edecl, "cases", []) or [])
                enums[tid] = EnumInfo(id=tid, cases=_cases, values=_enum_values(_edecl, _cases))

    # Nested GROUPs (declared inside a STRUCT/CLASS body, Bug #61) are hoisted
    # into sym.groups, but bin's `_group_names` is built from top-level
    # `program.groups` ONLY — so bin treats a nested-group field reference as an
    # unknown name and emits it BARE (`Kind kind;`, not `EvGroup_Kind`). Mirror
    # that by excluding nested-group names from the universe's group set; the
    # field then falls through resolve_typeref to the bare TYPE_PARAM form.
    nested_group_names: set[str] = set()
    for _host in list(getattr(program, "structs", []) or []) + list(
        getattr(program, "classes", []) or []
    ):
        for _nd in getattr(_host, "nested_decls", []) or []:
            if type(_nd).__name__ == "GroupDecl":
                nested_group_names.add(_nd.name)
    groups: dict[TypeId, GroupInfo] = {}
    nested_groups: set[TypeId] = set()
    for decl in _symbol_table_declarations(sym, "groups"):
        tid = _declaration_id(decl)
        if decl.name in nested_group_names:
            nested_groups.add(tid)
            continue
        if tid not in groups:
            # Each member by its joined `mod::X` spelling, which `_reference_id`
            # resolves (retires with step 3's (module, name) keys).
            members = tuple(
                _reference_id(m, module_of_declaration.get(decl.nid))
                for m in decl.qualified_members
            )
            groups[tid] = GroupInfo(id=tid, members=members)

    # FOREIGN_TYPE BIND typed handles (Bug #204): `FOREIGN_TYPE BIND (struct X)
    # Name { fields }` → a `cpp_type *` pointer handle. resolve_typeref reads this
    # to classify the head FOREIGN_CONCRETE/FOREIGN_OPAQUE; type_lowering reads
    # `cpp_pointee` to render `cpp_type *`. Keyed by bare TypeId (module-local —
    # foreign handles are confined to their declaring module's UNSAFE blocks).
    foreign_types: dict[TypeId, ForeignTypeInfo] = {}
    for ftb in getattr(program, "foreign_type_binds", []) or []:
        tid = _tid(ftb.name)
        if tid in foreign_types:
            continue
        _cpp = getattr(ftb, "cpp_type", None)
        # bind-spec §4.1 option 2: a trailing `*` in the bound C type marks a
        # POINTER handle; an opaque bind (void*) is always a pointer.
        _is_ptr = (_cpp is not None and _cpp.rstrip().endswith("*")) or getattr(
            ftb, "kind", None
        ) != "concrete"
        # When the C catalog classified it, the catalog decides: a typedef hiding a pointer
        # (`sqlite3_destructor_type`) is one, whatever its spelling (foreign-scalar-type-design §3).
        _category = getattr(ftb, "category", None)
        if _category in ("scalar", "aggregate", "pointer"):
            _is_ptr = _category == "pointer"
        foreign_types[tid] = ForeignTypeInfo(
            id=tid,
            concrete=(getattr(ftb, "kind", None) == "concrete"),
            cpp_pointee=_cpp,
            readable_fields={f.name: f.name for f in (getattr(ftb, "fields", []) or [])},
            is_pointer=_is_ptr,
            category=_category,
        )

    def _closure(names) -> frozenset:
        """Does:    turns an analyzer name set into a set of TypeIds.
        When:    building the cloneable, blittable and shared-eligible closures.
        Expects: names: bare or joined type names, or None.
        Returns: the TypeId of each name; empty for None.
        Mutates: nothing.
        Fails:   a joined `ns::Name` entry is skipped.
        Errors:  never.
        """
        return frozenset(_tid(n) for n in (names or ()) if "::" not in n)

    # The ROOT module's OWN classes + interfaces (bin's `implementing_classes`):
    # `program.classes/interfaces` are the locally-authored decls; dep/kernel
    # decls arrive via dep_programs and are merged into `classes` above but are
    # NOT root. is_heap_class keys on this set.
    root_classes = frozenset(
        [_tid(c.name) for c in (getattr(program, "classes", []) or [])]
        + [_tid(i.name) for i in (getattr(program, "interfaces", []) or [])]
    )

    # Phase 5 — the dep-sidecar internal types. ADDITIVE ONLY: `setdefault` means a
    # name the root or a `.headers` dep already declared WINS, so this can never
    # displace a resolution that exists today. It only fills names nothing declared,
    # which is precisely the 10 kernel-internal classes `.headers` cannot publish.
    _added = 0
    for _tid_k, _ci in sidecar_class_infos(getattr(program, "dep_sidecars", None)).items():
        if _tid_k not in classes:
            _added += 1
        classes.setdefault(_tid_k, _ci)
    if _added and __import__("os").environ.get("EV_OVERLAY_DEBUG"):
        print(f"overlay: registered {_added} sidecar-only type(s) into the universe", flush=True)

    return TypeUniverse(
        nested_groups=frozenset(nested_groups),
        declared_in=declared,
        classes=classes,
        namespaces=namespaces,
        interfaces=interfaces,
        structs=structs,
        enums=enums,
        groups=groups,
        foreign_types=foreign_types,
        cloneable_closure=_closure(getattr(sym, "cloneable_classes", set())),
        blittable=_closure(getattr(sym, "blittable_types", set())),
        # The two-axis verdict + its evaluator, computed by the analyzer's
        # blittability pass. Carried forward, never recomputed (see the
        # TypeUniverse field note).
        blit_named=getattr(sym, "blit_named", None),
        blit_is_heap_class=getattr(sym, "blit_is_heap_class", None),
        blit_verdicts=dict(getattr(sym, "blit_verdicts", {}) or {}),
        shared_eligible=_closure(getattr(program, "shared_eligible_types", frozenset())),
        root_classes=root_classes,
    )


def _resolve_adjectives(tref) -> frozenset:
    """Does:    collects the runtime adjectives written on a type (UNSAFE, DIRTY, SECRET,
             ENCRYPTED).
    When:    _resolve_head, for every head it resolves.
    Expects: tref: a TypeRef; its `runtime_adjectives` is read by getattr.
    Returns: the Adjective of each; empty when there are none.
    Mutates: nothing.
    Fails:   an adjective name outside the four is skipped.
    Errors:  never.
    """
    return frozenset(
        _ADJECTIVE_MAP[a]
        for a in getattr(tref, "runtime_adjectives", []) or ()
        if a in _ADJECTIVE_MAP
    )


def _resolve_dim(d, const_owner=None) -> Dim:
    """Does:    converts one fixed-array dimension, IntDim(value) | ConstDim(name), into a Dim.
    When:    _resolve_container, for N-D, SSO and fixed-array dimensions.
    Expects: d: an IntDim or a ConstDim. const_owner: the class the type is written in,
             which declares the constant, or None.
    Returns: Dim(const_name, owner) for a ConstDim, recorded verbatim; it resolves to a
             value at lowering (step 49), not here. Dim(value) otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(d, "name", None) is not None:
        return Dim(const_name=d.name, owner=const_owner)
    return Dim(value=getattr(d, "value", None))


class TypeResolutionRefused(Exception):
    """Strict resolution could not resolve a type name, and will not guess.

    `name` is the name as written; `cause` says why, in words a located diagnostic
    can carry ("unbound name", "type arguments on a namespace"). Raised only in strict
    mode (Phase 8 of 11, step 3): the analyzer turns it into a located error, so a
    name nothing declares fails the build instead of passing as a type parameter."""

    def __init__(self, name: str, cause: str):
        """Does:    records the name strict resolution refused and why.
        When:    _resolve_head, for a qualified name its module does not declare, and
                 _resolve_unclassified_strictly.
        Expects: name: the name as written. cause: the reason, in words.
        Returns: nothing.
        Mutates: self: sets `name`, `cause` and the message
                 `cannot resolve type `<name>`: <cause>`.
        Fails:   never.
        Errors:  never.
        """
        super().__init__(f"cannot resolve type `{name}`: {cause}")
        self.name = name
        self.cause = cause


def resolve_typeref(
    tref, universe: TypeUniverse, *, type_params: tuple = (), const_owner=None, strict: bool = False
) -> ResolvedType:
    """Does:    folds an `ast_nodes.TypeRef` into a frozen `ResolvedType`.
    When:    build_ir throughout (builder, lower_expr, lower_stmt, type_inference,
             codec_synthesis, indexers); the analyzer in strict mode (resolve_names,
             acceptance/proof); and other analyzer passes (expr_typing, operator_plans).
    Expects: tref: a TypeRef, or None. universe: the TypeUniverse. type_params: the type
             parameter names in scope. const_owner: the class that declares a fixed-array
             dimension's constant, or None. strict: the analyzer's mode.
    Returns: VOID for None; a MUTABLE or IMMUT REFERENCE around the container layer for a
             reference; the container layer (_resolve_container) otherwise.
    Mutates: nothing.
    Fails:   outside strict mode, a name no table classifies resolves as TYPE_PARAM.
    Errors:  TypeResolutionRefused, in strict mode only, for a name it will not guess at.

    Total for post-analysis input: build_ir runs AFTER the 64-pass pipeline, so every
    name reaching here is a known type, a primitive, or an in-scope type parameter —
    a name in none of those is an unbound type-param by elimination (the analyzer
    already rejected genuine unknowns), classified TYPE_PARAM (emits as the bare name).

    `strict=True` is the analyzer's mode (Phase 8 of 11, step 3): a type parameter
    must be in `type_params`, a NAMESPACE, the `?` placeholder and the
    opaque-dispatch receiver get kinds of their own, and any other unclassified
    name raises `TypeResolutionRefused`. The default stays as it was for build_ir."""
    if tref is None:
        return ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
    if getattr(tref, "is_mutable_reference", False):
        inner = _resolve_container(tref, universe, type_params, const_owner, strict)
        return ResolvedType(TypeKind.REFERENCE, args=(inner,), ref_shape=RefShape.MUTABLE)
    if getattr(tref, "is_reference", False):
        inner = _resolve_container(tref, universe, type_params, const_owner, strict)
        return ResolvedType(TypeKind.REFERENCE, args=(inner,), ref_shape=RefShape.IMMUT)
    return _resolve_container(tref, universe, type_params, const_owner, strict)


def _resolve_container(tref, universe, type_params, const_owner, strict=False) -> ResolvedType:
    """Does:    resolves the container-wrapper layer, below REFERENCE.
    When:    resolve_typeref.
    Expects: tref: a TypeRef. universe, type_params, const_owner, strict: as for
             resolve_typeref.
    Returns: in this order: an N-D array (ndarray_of) for `is_ndarray`, with its literal
             `nd_dims` or one Dim(None) per `nd_rank` axis; SSO_ARRAY for `is_sso` with
             `start_dims`; FIXED_ARRAY for `fixed_dims`; ARRAY of a whole element type
             (#435) or of the head; OPTIONAL; else the head itself.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; TypeResolutionRefused propagates from _resolve_head.

    The wrapper forms are mutually exclusive, in lower_storage precedence: SSO > FIXED >
    ARRAY > OPTIONAL. The element/inner is the nominal head (the wrapper flags peeled).
    An array-of-arrays element is resolved through resolve_typeref without `strict`.
    """
    # #31 dense N-D array — checked before the 1-D array/fixed-dim forms; the
    # comma-in-brackets parse already split ND off, so this is the only arm that
    # consumes `is_ndarray`. The fixed form `T[3,4]` carries literal `nd_dims`;
    # the type spine `T[,]` carries only `nd_rank` (one Dim(None) per axis).
    if getattr(tref, "is_ndarray", False):
        head = _resolve_head(tref, universe, type_params, strict)
        nd_dims = getattr(tref, "nd_dims", None) or []
        if nd_dims:
            dims = tuple(_resolve_dim(d, const_owner) for d in nd_dims)
        else:
            dims = tuple(Dim(value=None) for _ in range(getattr(tref, "nd_rank", 0)))
        return ndarray_of(head, dims)
    fixed = getattr(tref, "fixed_dims", None)
    # `T[N+]` carries its starting size in `start_dims`, not `fixed_dims` — a
    # growable array must not be reachable through a fixed-array field. The IR
    # kind is unchanged; only where the size is read from moved.
    start = getattr(tref, "start_dims", None)
    if getattr(tref, "is_sso", False) and start:
        return ResolvedType(
            TypeKind.SSO_ARRAY,
            args=(_resolve_head(tref, universe, type_params, strict),),
            dims=tuple(_resolve_dim(d, const_owner) for d in start),
        )
    if fixed:
        return ResolvedType(
            TypeKind.FIXED_ARRAY,
            args=(_resolve_head(tref, universe, type_params, strict),),
            dims=tuple(_resolve_dim(d, const_owner) for d in fixed),
        )
    if getattr(tref, "is_array", False) and getattr(tref, "element", None) is not None:
        # An array of arrays (#435): the element is a whole type, shape and all.
        return ResolvedType(
            TypeKind.ARRAY,
            args=(
                resolve_typeref(
                    tref.element, universe, type_params=type_params, const_owner=const_owner
                ),
            ),
        )
    if getattr(tref, "is_array", False):
        return ResolvedType(
            TypeKind.ARRAY, args=(_resolve_head(tref, universe, type_params, strict),)
        )
    if getattr(tref, "is_optional", False):
        return ResolvedType(
            TypeKind.OPTIONAL, args=(_resolve_head(tref, universe, type_params, strict),)
        )
    return _resolve_head(tref, universe, type_params, strict)


def _resolve_head(tref, universe, type_params, strict=False) -> ResolvedType:
    """Does:    resolves the nominal/primitive head — name + params + namespace, wrapper
             flags ignored. The kind is delegated to primitives and the universe.
    When:    _resolve_container, for every head.
    Expects: tref: a TypeRef. universe, type_params, strict: as for resolve_typeref.
    Returns: in this order: UNKNOWN for `?` and OPAQUE_DISPATCH for the dispatch receiver
             (strict only); VOID; STATUS; LAMBDA; CXX_RESERVED (the `_cxx*` iterator pair
             with its arguments, then the other reserved names); PRIMITIVE for
             HANDLE / MUTEX / CONDVAR and every primitive; TYPE_PARAM for a name in
             `type_params`; then by the universe, ENUM before GROUP, STRUCT, INTERFACE,
             CLASS or VALUE_CLASS, FOREIGN_CONCRETE or FOREIGN_OPAQUE.
    Mutates: nothing.
    Fails:   outside strict mode, a name nothing classified is a TYPE_PARAM: with the
             universe's module when one declares it, `<template>` for any other
             identifier, and no module for a non-name, left for E9061 to report.
    Errors:  TypeResolutionRefused, in strict mode, for a qualified name its module does
             not declare (the analyzer reports it as E2103), and from
             _resolve_unclassified_strictly.
    """
    name = tref.name
    adj = _resolve_adjectives(tref)
    # Strict mode names the two placeholders the analyzer writes itself.
    if strict and name == UNKNOWN_TYPE_NAME:
        return ResolvedType(TypeKind.UNKNOWN, None, adjectives=adj)
    if strict and name == OPAQUE_DISPATCH_NAME:
        candidates = tuple(
            resolve_typeref(p, universe, type_params=type_params, strict=True)
            for p in getattr(tref, "params", []) or []
        )
        return ResolvedType(TypeKind.OPAQUE_DISPATCH, None, args=candidates, adjectives=adj)
    if name in _VOID_NAMES:
        return ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE), adjectives=adj)
    if name == "STATUS":
        return ResolvedType(
            TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE), adjectives=adj
        )
    if name == "LAMBDA":
        # Bug #59 / I.F.v — the higher-order-function pseudo-type. Without this
        # arm the unknown-head catch-all (bottom) coerces LAMBDA → TYPE_PARAM, so a
        # LAMBDA param would lower as a bare-name type rather than the C++20 `auto`.
        # Keeping the kind lets cxx_emit/type_lowering.lower_param emit `auto func`.
        return ResolvedType(
            TypeKind.LAMBDA, TypeId("LAMBDA", None, LANGUAGE_MODULE), adjectives=adj
        )
    if name in _CXX_PARAMETRIC:
        args = tuple(
            resolve_typeref(p, universe, type_params=type_params, strict=strict)
            for p in getattr(tref, "params", []) or []
        )
        return ResolvedType(
            TypeKind.CXX_RESERVED, TypeId(name, None, LANGUAGE_MODULE), args=args, adjectives=adj
        )
    if name in primitives.CXX_RESERVED_TYPES:
        return ResolvedType(
            TypeKind.CXX_RESERVED, TypeId(name, None, LANGUAGE_MODULE), adjectives=adj
        )
    if name in _UNSAFE_PRIM_NAMES:
        # UNSAFE handle primitives: classify PRIMITIVE (NOT the unknown-name
        # TYPE_PARAM fallback) so lower_storage's PRIMITIVE+UNSAFE branch emits the
        # _UnsafeHandle<...> wrapper. The UNSAFE adjective is already in `adj`.
        return ResolvedType(TypeKind.PRIMITIVE, TypeId(name, None, LANGUAGE_MODULE), adjectives=adj)
    canon = primitives.canonical(name)
    if canon is not None:
        return ResolvedType(
            TypeKind.PRIMITIVE, TypeId(canon, None, LANGUAGE_MODULE), adjectives=adj
        )
    if name in type_params:
        return ResolvedType(
            TypeKind.TYPE_PARAM, TypeId(name, None, TEMPLATE_MODULE), adjectives=adj
        )
    # nominal — classify against the universe (bare-name identity), carry the
    # namespace on the node's decl for emit fidelity.
    bare = universe.type_id(name)
    decl = universe.type_id(name, getattr(tref, "namespace", None))
    # A QUALIFIED name resolves only in the module it names (I.N (d.iii)): no
    # fallback to a local or kernel type of the same bare name. Classification
    # below is by bare name, so `mda::Widget` was answered by a local `Widget` and
    # reached clang as a type mda never declared (2026-11-30). Strict mode refuses
    # it here; the analyzer reports the refusal as E2103.
    _ns = getattr(tref, "namespace", None)
    if (
        strict
        and _ns
        and getattr(bare, "module", None) != _ns
        and not _universe_declares(universe, decl)
    ):
        raise TypeResolutionRefused(name, f"module {_ns!r} declares no type {name!r}")
    args = tuple(
        resolve_typeref(p, universe, type_params=type_params, strict=strict)
        for p in getattr(tref, "params", []) or []
    )
    # ENUM before GROUP: the universe's `groups` (from sym.groups) is polluted
    # with enum names, so an ENUM-declared type (e.g. `Kind`) is in BOTH tables.
    # bin classifies it as the enum (its _group_names is built from actual GROUP
    # decls, not sym.groups), so a type that is both resolves to ENUM here too.
    if universe.is_enum(bare):
        return ResolvedType(TypeKind.ENUM, decl, adjectives=adj)
    if universe.is_group(bare):
        return ResolvedType(TypeKind.GROUP, decl, args=args, adjectives=adj)
    if universe.is_struct(bare):
        return ResolvedType(TypeKind.STRUCT, decl, args=args, adjectives=adj)
    if universe.is_interface(bare):
        return ResolvedType(TypeKind.INTERFACE, decl, args=args, adjectives=adj)
    if universe.is_class(bare):
        kind = TypeKind.VALUE_CLASS if universe.is_value_class(bare) else TypeKind.CLASS
        return ResolvedType(kind, decl, args=args, adjectives=adj)
    fi = universe.foreign_types.get(bare)
    if fi is not None:
        kind = TypeKind.FOREIGN_CONCRETE if fi.concrete else TypeKind.FOREIGN_OPAQUE
        return ResolvedType(kind, decl, adjectives=adj)
    # Unbound type-parameter by elimination (see resolve_typeref docstring).
    # A name some module DOES declare can still land here — a namespace, or a
    # dependency's INTERNAL class the consumer's universe holds no kind for. It
    # keeps the module the universe knows (its kind is a separate defect). A name
    # nothing declares is a type parameter whose `GIVEN` is not in scope here (a
    # dependency template's, seen in a callee signature): `<template>`. Anything
    # that is not a name at all — the parser's `?` placeholder — gets NO module,
    # so the final check (verify/type_id_modules, E9061) reports it by node rather
    # than this arm quietly calling it a type parameter.
    # Strict mode does not guess: a namespace is named as one, and any other name
    # nothing classified is refused rather than called a type parameter.
    if strict:
        return _resolve_unclassified_strictly(name, decl, bare, args, universe, adj)
    if is_declared(bare):
        return ResolvedType(TypeKind.TYPE_PARAM, bare, adjectives=adj)
    return ResolvedType(
        TypeKind.TYPE_PARAM,
        TypeId(name, None, TEMPLATE_MODULE if name.isidentifier() else None),
        adjectives=adj,
    )


def _universe_declares(universe, tid) -> bool:
    """Does:    tests whether the universe declares `tid` itself, by identity (name and
             module), not by bare name.
    When:    _resolve_head, in strict mode, before it accepts a qualified name.
    Expects: universe: the TypeUniverse. tid: a TypeId.
    Returns: True when an enum, group, struct, interface, class, namespace, foreign or
             nested-group table holds it; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        universe.is_enum(tid)
        or universe.is_group(tid)
        or universe.is_struct(tid)
        or universe.is_interface(tid)
        or universe.is_class(tid)
        or universe.is_namespace(tid)
        or tid in universe.foreign_types
        or tid in universe.nested_groups
    )


def _resolve_unclassified_strictly(name, decl, bare, args, universe, adjectives) -> ResolvedType:
    """Does:    gives strict mode's answer for a name no kind table classified.
    When:    _resolve_head, last, in strict mode only. A type parameter never reaches
             here — it was answered from the scope.
    Expects: name: the name as written. decl: its TypeId with the namespace applied. bare:
             its bare-name TypeId. args: its resolved type arguments. universe: the
             TypeUniverse. adjectives: the head's adjectives.
    Returns: GROUP for a GROUP declared inside a STRUCT or CLASS body; NAMESPACE (the
             qualified id when the universe declares it, else the bare one).
    Mutates: nothing.
    Fails:   never.
    Errors:  TypeResolutionRefused: "type arguments on a namespace" for a parameterised
             namespace, "unbound name" for anything else.
    """
    # A GROUP declared inside a STRUCT or CLASS body: real, and a GROUP, but kept
    # out of the group table so build_ir emits it bare.
    if bare in universe.nested_groups or decl in universe.nested_groups:
        return ResolvedType(TypeKind.GROUP, decl, args=args, adjectives=adjectives)
    if universe.is_namespace(decl) or universe.is_namespace(bare):
        # A namespace is a scope, never a parameterised type.
        if args:
            raise TypeResolutionRefused(name, "type arguments on a namespace")
        return ResolvedType(
            TypeKind.NAMESPACE, decl if universe.is_namespace(decl) else bare, adjectives=adjectives
        )
    raise TypeResolutionRefused(name, "unbound name")


def sidecar_class_infos(sidecars) -> dict:
    """Does:    builds a ClassInfo for every class a dependency declares in its `.evir`.
    When:    _build_type_universe, filling only the names nothing else declared.
    Expects: sidecars: the dependency sidecar indexes by module (SidecarIndex), or None.
    Returns: `{TypeId: ClassInfo}`; empty when there are no sidecars.
    Mutates: nothing.
    Fails:   a value that is not a SidecarIndex is skipped quietly; an id with no module is
             dropped.
    Errors:  never.

    THE GAP THIS FILLS, MEASURED. `.headers` publishes a module's PUBLIC surface, so
    an INTERNAL class is not on it. Ten kernel classes are declared only in
    `ENVZN.evir` — `LinkedListNode`, `RBNode`, `OwnedListNode`, `ThreadCondition`,
    `Xoshiro256`, `WorkerJobNode`, `DataValueFrame`, `StringIterator`, `RawThread`,
    `WorkerBody` — and kernel bodies reference them **1,789 times**. That was
    harmless while nothing read a kernel body; since Phase 3B/5 the walk reads 1,053
    dep CFGs, so it meets a type its universe does not hold, constantly.

    WHY A MISSING TYPE IS WORSE THAN IT LOOKS. `value_shape` answers `VALUE_REF` for
    a type it cannot discriminate, and that is the CORRECT answer for a `REFERENCE K`
    type-param whose form is undecided until instantiation (gh #151) — `VALUE_REF`
    accepts every producer shape. An UNRESOLVED type reaches the same stamp. So
    "unknown because generic" and "unknown because we failed to resolve it" become one
    answer, and the shape-match invariant accepts everything at those sites instead of
    reporting that it could not decide. Registering the declarations is what keeps the
    two unknowns apart.

    MODULE-QUALIFIED, ALWAYS. `type_universe.py` states the hazard in its own words:
    an unqualified `LinkedListNode` from the kernel would be the SAME dict key as a
    consumer's own `LinkedListNode` — "silent mis-resolution, in the very structure
    the memory-safety walk reasons over". An entry whose `TypeId` carries no module is
    DROPPED rather than registered bare.

    DECLARATIONS ONLY — `SidecarIndex.class_ids` reads the raw positional tree and
    materializes no body. This runs for every build that has a dep sidecar, so
    decoding here would undo 3B on the hottest path there is.
    """
    from compiler.common.type_universe import ClassInfo

    out: dict = {}
    for _name, idx in (sidecars or {}).items():
        try:
            ids = idx.class_ids()
        except AttributeError:  # not a SidecarIndex — ignore quietly
            continue
        for tid in ids:
            if not getattr(tid, "module", None):
                # Bare name: would collide with a consumer's own class. Dropping is
                # the conservative answer — the walk keeps its honest "unknown"
                # rather than gaining a possibly-wrong resolution.
                continue
            out.setdefault(tid, ClassInfo(id=tid))
    return out
