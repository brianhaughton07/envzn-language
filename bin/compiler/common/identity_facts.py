# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/identity_facts.py — the `Identity` fields of an `IDENTITY(subject)`
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""identity_facts — compute the `Identity` fields for an `IDENTITY(subject)`
intrinsic from the analyzer's static type + binding knowledge, including the
subject's data fields and methods (`IdentityField` / `IdentityMethod` /
`IdentityParameter`, kernel/src/structs.ev).

The analyzer is the only phase that owns the full fact set — the type kind, the
declaring module (`declared_in`), the ancestor hierarchy (`hierarchy`), blittability,
and (via lexical scope) the subject binding's modifier. So the facts are computed
here, during expr-typing (which alone carries both `scope` and `SymbolTables`), and
recorded in a side-table keyed by the IdentityExpr node id. `build_ir` reads the
side-table and synthesizes the literal `IrCreate(Identity, …)` — it never re-resolves.

The `kind` and `modifier` vocabularies are closed. `type` (and `fullname`) is the
fully qualified spelling: primitives bare, everything else `module::Name[args]`.
`lenses` and `currentLens` use the same spelling, and every fact is looked up by the
subject's SymbolTables key `(bare name, module)` — the module set for a dependency
type, whose bare slot may hold a same-named local type, and read through
`SymbolTables.declaration`.

A DEPENDENCY type's members come from that dependency's `.evir` sidecar
(`tables.dep_sidecars[module].declared_class(name)`), because `.headers` publishes
neither a PRIVATE method nor a CLEANUP; this build's own types come from their AST.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from compiler.common import primitives
from compiler.common.supertype_edges import class_parent_ref

# The SymbolTables kind tables a type may be declared in (the order every lookup
# below tries them in); `SymbolTables.declaration` answers each by module.
_DECLARATION_KINDS = ("classes", "interfaces", "structs", "enums", "groups")


ACCESS_PUBLIC = "PUBLIC_ACCESS"
ACCESS_PROTECTED = "PROTECTED_ACCESS"
ACCESS_INTERNAL = "INTERNAL_ACCESS"
ACCESS_PRIVATE = "PRIVATE_ACCESS"


@dataclass
class ParamFact:
    """One `IdentityParameter`, in STRUCT declaration order."""

    name: str = ""  # "" for an unnamed return slot
    type: str = ""  # fully qualified unless primitive
    kind: str = ""  # the kind vocabulary; "" for an unbound type parameter
    modifier: str = ""  # "", "REFERENCE", "MUTABLE REFERENCE"
    position: int = 0


@dataclass
class FieldFact:
    """One `IdentityField`, in STRUCT declaration order."""

    name: str = ""
    type: str = ""
    kind: str = ""
    access: str = ACCESS_PUBLIC
    modifier: str = ""  # "", "CONSTANT", "REFERENCE", "SHARED MUTABLE REFERENCE", ...
    declaration_index: int = 0
    derived: bool = False
    inherited: bool = False
    declared_in: str = ""


@dataclass
class MethodFact:
    """One `IdentityMethod`, in STRUCT declaration order."""

    name: str = ""
    descriptors: list = field(default_factory=list)  # list[str], source order
    type_parameters: str = ""  # "[T]" or ""
    access: str = ACCESS_PUBLIC
    in_params: list = field(default_factory=list)  # list[ParamFact]
    out_params: list = field(default_factory=list)  # list[ParamFact]
    pipe: bool = False
    inherited: bool = False
    declared_in: str = ""
    overrides: str = ""
    fills: list = field(default_factory=list)  # list[str]


@dataclass
class IdentityFields:
    """The compile-time `Identity` field values, in STRUCT declaration order."""

    name: str = ""  # bare head — "Person", "Array", "int32"
    home: str = ""  # declaring module; primitives -> "ENVZN"
    fullname: str = ""  # qualified, parameterized — "ENVZN::Array[surface::Person]"
    type: str = ""  # the qualified spelling (== fullname); primitives bare
    modifier: str = ""  # binding qualifier; blank for a type subject
    kind: str = ""  # the type kind (the closed vocabulary)
    generic: bool = False  # has type-parameters
    internal: bool = False  # declared INTERNAL (module-private)
    current_lens: str = ""  # the qualified static type, when viewed through an ancestor lens
    # A VALUE subject held through an object-CLASS lens: the object may be a subclass,
    # so name / fullname / currentLens are read from its tag at run time
    # (an object held through an interface lens is read the same way).
    runtime_lens: bool = False
    lenses: list = field(default_factory=list)  # qualified ancestors in order (list[str])
    blittable: bool = False  # trivially COPYABLE — byte-copy duplicates
    relocatable: bool = False  # trivially RELOCATABLE — byte-copy moves
    cases: list = field(default_factory=list)  # ENUM subject: [(name, value)] per case
    data_fields: list = field(default_factory=list)  # list[FieldFact]
    methods: list = field(default_factory=list)  # list[MethodFact]


# The kinds whose value is an object that a subclass may be standing in for.
OBJECT_CLASS_KINDS = frozenset({"Class", "Abstract Class", "Shared Class", "Hidden Class"})
# The lenses whose holds reach the object's tag: every object-class lens, and an
# interface too, whose hold is the object's
# own address with its tag at offset 0.
RUNTIME_LENS_KINDS = OBJECT_CLASS_KINDS | {"Interface"}


# nid -> IdentityFields. nids are monotonic per process (ast_nodes._next_nid), so a
# single global keyed by nid is collision-free across every module in one run, the
# same contract as ast_nodes.type_by_nid.
IDENTITY_FACTS: dict[int, IdentityFields] = {}


# (module, class name) -> the class's own IdentityFields, as `IDENTITY(<Class>)`
# reports it: what a descriptor points at, so `IDENTITY(x)` on a lens-held object
# returns its concrete class's record.
CLASS_IDENTITY: dict[tuple, IdentityFields] = {}


def class_key(module, name: str) -> tuple:
    """Does:    builds the CLASS_IDENTITY key, the ONE spelling both the analyzer (writer) and
             build_ir (reader) use.
    When:    analyze/identity_diagnostics.record_class_identities, recording each object class;
             build_ir's lower_class (evir/build_ir/builder.py), reading it back.
    Expects: module: the class's home module, or None. name: the class name, or a template
             instance's full symbol.
    Returns: `(None, name)` for a template instance (its name holds a `:`), else
             `(module, name)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A template instance is named by its full symbol (`ENVZN:Array[core:CoreItem]`), unique
    alone: the module it is analyzed under (its template's home) and the module lowering it
    (the one that instanced it) differ.
    """
    return (None, name) if ":" in name else (module, name)


def record_class(key: tuple, fields: IdentityFields) -> None:
    """Does:    stores a class's own Identity facts, as `IDENTITY(<Class>)` reports them.
    When:    analyze/identity_diagnostics.record_class_identities, once per object class.
    Expects: key: a class_key tuple. fields: that class's IdentityFields.
    Returns: nothing.
    Mutates: CLASS_IDENTITY, the process-wide table; a second record under the same key
             replaces the first.
    Fails:   never.
    Errors:  never.
    """
    CLASS_IDENTITY[key] = fields


def get_class(key: tuple) -> "IdentityFields | None":
    """Does:    looks up a class's own Identity facts.
    When:    build_ir's lower_class (evir/build_ir/builder.py), deciding whether an object class
             declares `_ev_identity_of`.
    Expects: key: a class_key tuple.
    Returns: the IdentityFields recorded under `key`.
    Mutates: nothing.
    Fails:   returns None when nothing was recorded under `key` (a value class, a template's
             uninstantiated declaration).
    Errors:  never.
    """
    return CLASS_IDENTITY.get(key)


def record(nid: int, fields: IdentityFields) -> None:
    """Does:    stores the Identity facts the analyzer computed for one `IDENTITY(…)` expression.
    When:    analyze/expr_typing._compute_type, typing an IdentityExpr.
    Expects: nid: the IdentityExpr's node id. fields: its IdentityFields.
    Returns: nothing.
    Mutates: IDENTITY_FACTS, the process-wide side-table keyed by nid (nids are monotonic per
             process, so one global is collision-free across every module in a run).
    Fails:   never.
    Errors:  never.
    """
    IDENTITY_FACTS[nid] = fields


def get(nid: int) -> "IdentityFields | None":
    """Does:    looks up the Identity facts recorded for one `IDENTITY(…)` expression.
    When:    build_ir's _lower_IdentityExpr (evir/build_ir/lower_expr.py), building the
             Identity literal.
    Expects: nid: the IdentityExpr's node id.
    Returns: the IdentityFields recorded for `nid`.
    Mutates: nothing.
    Fails:   returns None when the analyzer recorded nothing for `nid`; the caller then uses
             an empty IdentityFields.
    Errors:  never.
    """
    return IDENTITY_FACTS.get(nid)


def static_key(fields: IdentityFields) -> str:
    """Does:    names the ONE static instance an `IDENTITY(…)` of this value reads:
             `identity_` + 16 hex digits of a SHA-1 over the facts.
    When:    build_ir's _identity_static (evir/build_ir/lower_expr.py), for an `IDENTITY(…)`
             expression and for a class's own record.
    Expects: fields: an IdentityFields.
    Returns: the key, `identity_` followed by 16 lowercase hex digits.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; json.dumps raises TypeError should a fact not be serializable.

    Only the facts go in — a fact set carries no span, nid or file — so equal values get
    equal keys wherever they are written, in this module or another. The facts are rendered
    canonically (`asdict`, keys sorted, tuples and lists alike), so the key does not depend
    on how a list was built.
    """
    import dataclasses
    import hashlib
    import json

    text = json.dumps(dataclasses.asdict(fields), sort_keys=True, separators=(",", ":"))
    return "identity_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# ── field derivation ──────────────────────────────────────────────────────────


def _bare(name: str) -> str:
    """Does:    strips a `Module::` namespace prefix, leaving the bare head name.
    When:    wherever this file matches a spelled name against SymbolTables: render_typeref,
             render_resolved, compute_fields, _resolve_module, _class_chain, the interface
             walks and _decl_spelling.
    Expects: name: a type name, qualified or not.
    Returns: the text after the last `::`, or `name` unchanged when it has none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if "::" in name:
        return name.rpartition("::")[2]
    return name


def _head(name: str) -> str:
    """Does:    cuts a supertype spelling down to its head: `Array<T>` / `Array[T]` -> `Array`.
    When:    _resolve_module, _class_chain, _iface_lenses, _iface_closure and render_resolved,
             before a name is looked up.
    Expects: name: a type spelling.
    Returns: the text before the first `<` or `[`, with surrounding whitespace stripped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for sep in ("<", "["):
        if sep in name:
            name = name.partition(sep)[0]
    return name.strip()


def modifier_of(t) -> str:
    """Does:    reports the binding qualifier a subject TypeRef carries.
    When:    analyze/expr_typing._compute_type, typing an IdentityExpr: on the subject's
             TypeRef, or on the bound variable's.
    Expects: t: a TypeRef; its flags are read with getattr, so any object will do.
    Returns: "mutable reference" or "reference" when a reference flag is set (they override);
             otherwise "mutable", the owned form a plain owned value binding has by default.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Slice-A best-effort: `constant` and `shared mutable reference` need binding-decl flags
    not carried on the scope TypeRef, so they are not yet distinguished — a plain owned
    binding reports `mutable`.
    """
    if getattr(t, "is_mutable_reference", False):
        return "mutable reference"
    if getattr(t, "is_reference", False):
        return "reference"
    return "mutable"


def _module_of(name: str, namespace, tables) -> str:
    """Does:    finds the module that declares the type spelled `name` (bare or `mod::Name`).
    When:    render_typeref, render_resolved and compute_fields; and as the fallback of
             _resolve_module and _key_module.
    Expects: name: the type's spelling. namespace: the TypeRef's explicit namespace, or None.
             tables: the SymbolTables, whose `declared_in` map is read.
    Returns: `namespace` when given; else the part before the last `::`; else the bare name's
             `declared_in` entry.
    Mutates: nothing.
    Fails:   returns "" for a name nothing declares (an unbound type parameter).
    Errors:  never.
    """
    if namespace:
        return namespace
    if "::" in name:
        return name.rpartition("::")[0]
    return (getattr(tables, "declared_in", None) or {}).get(name, "") or ""


def _resolve_module(name: str, namespace, owner_module: str, tables) -> str:
    """Does:    finds the module of a type NAMED INSIDE `owner_module`'s declaration.
    When:    _class_chain (an EXTENDS), _iface_lenses and _iface_closure (an IMPLEMENTS, or an
             interface's EXTENDS).
    Expects: name: the spelling as written there. namespace: its explicit namespace, or None.
             owner_module: the module whose declaration names it. tables: the SymbolTables.
    Returns: `owner_module` when the name is bare, the owner is not the module being built,
             and the owner declares a type of that name; otherwise what _module_of answers.
    Mutates: nothing.
    Fails:   returns "" when nothing declares the name.
    Errors:  never.

    A bare name there means the owner's own type when the owner declares one: a
    dependency's `IMPLEMENTS Shape` is that dependency's `Shape`, even when this build's
    module has a `Shape` of its own and so holds the bare `declared_in` slot.
    """
    if (
        not namespace
        and "::" not in name
        and owner_module
        and owner_module != getattr(tables, "current_module", "")
    ):
        bare = _bare(_head(name))
        for table in _DECLARATION_KINDS:
            if tables.declaration(table, bare, owner_module) is not None:
                return owner_module
    return _module_of(name, namespace, tables)


def _instance_ref(name: str, tables) -> "tuple[tuple[str, str | None], str] | None":
    """Does:    keys a supertype named by a template instance's symbol.
    When:    _class_chain, _iface_lenses and _iface_closure, before they cut a name to its head.
    Expects: name: an EXTENDS or IMPLEMENTS name as the declaration now carries it. tables: the
             SymbolTables.
    Returns: `(key, home)` when `name` is an instance symbol (`ENVZN:Equatable[ENVZN:String]`,
             the form monomorphization leaves on a module's own declarations): the table holds
             the instance under its whole symbol, so the key keeps it. None for any other name.
    Mutates: nothing.
    Fails:   returns None for a name that is not an instance symbol.
    Errors:  never.
    """
    from compiler.common.instance_names import instance_template, looks_like_instance

    if not looks_like_instance(name):
        return None
    parts = instance_template(name)
    home = parts[0] if parts is not None else ""
    return _key(name, home, tables), home


def _key(bare: str, module: str, tables) -> "tuple[str, str | None]":
    """Does:    builds the SymbolTables key for a type, `(bare name, module)`.
    When:    render_typeref, render_resolved, compute_fields, _class_chain and the interface
             walks, before any table lookup.
    Expects: bare: the bare type name. module: its declaring module, or "". tables: the
             SymbolTables.
    Returns: `(bare, module)` when `module` is a dependency that declares `bare`; otherwise
             `(bare, None)`, the bare, local-first slot that this module's own types use.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A dependency's bare slot may hold a same-named LOCAL type (`surface::Square` beside
    `linkpeer::Square`), so its key carries its module. Read a key through `_lookup`.
    """
    if module and module != getattr(tables, "current_module", ""):
        for table in _DECLARATION_KINDS:
            if tables.declaration(table, bare, module) is not None:
                return (bare, module)
    return (bare, None)


def _lookup(table: str, key: "tuple[str, str | None]", tables):
    """Does:    looks up the declaration of kind `table` that a SymbolTables `key` names.
    When:    every fact lookup in this file: _kind_of, _internal_of, _decl_of, _cases_of,
             _lenses_of, the chain and interface walks, _members_of and _scope_methods.
    Expects: table: one of `_DECLARATION_KINDS`. key: a `_key` tuple. tables: the
             SymbolTables.
    Returns: the declaration.
    Mutates: nothing.
    Fails:   returns None when nothing of that kind is declared under `key`.
    Errors:  none of its own; SymbolTables.declaration raises CompilerInvariantError for a
             table outside `_DECLARATION_KINDS`: a compiler bug, never a user error.
    """
    name, module = key
    return tables.declaration(table, name, module)


def _key_module(key: "tuple[str, str | None]", tables) -> str:
    """Does:    names the module that declares the type a SymbolTables `key` names.
    When:    _class_chain, _members_of and _scope_methods.
    Expects: key: a `_key` tuple. tables: the SymbolTables.
    Returns: the key's own module for a dependency's type, else the bare name's declaring
             module.
    Mutates: nothing.
    Fails:   returns "" when nothing declares the bare name.
    Errors:  never.
    """
    name, module = key
    return module or _module_of(name, None, tables)


def _kind_of(bare: str, tables, key: "tuple[str, str | None] | None" = None) -> str:
    """Does:    maps a type to the closed kind vocabulary.
    When:    render_typeref, render_resolved and compute_fields.
    Expects: bare: the bare type name. tables: the SymbolTables. key: its SymbolTables key
             (`_key`, the module set for a dependency type); defaults to `(bare, None)`.
    Returns: "Primitive"; "Enum" for STATUS or an enum; "Group"; "Struct"; "Interface"; for a
             class, the first that applies of "Conversions" (a CONVERSIONS block, which parses
             to a NAMESPACE class carrying operators), "Namespace", "Abstract Class",
             "Hidden Class", "Shared Class", "Value Class", else "Class".
    Mutates: nothing.
    Fails:   answers "Class" for a name no table declares, and for a View Class, which has no
             decl flag yet (slice-A).
    Errors:  never.

    A CONVERSIONS block and a NAMESPACE are labels on the members they scope, not types.
    """
    key = key or (bare, None)
    if primitives.is_primitive(bare):
        return "Primitive"
    if key == (_STATUS, None):
        return "Enum"
    if _lookup("enums", key, tables) is not None:
        return "Enum"
    if _lookup("groups", key, tables) is not None:
        return "Group"
    if _lookup("structs", key, tables) is not None:
        return "Struct"
    if _lookup("interfaces", key, tables) is not None:
        return "Interface"
    cls = _lookup("classes", key, tables)
    if cls is not None:
        # A CONVERSIONS block parses to a NAMESPACE class carrying its operators;
        # both are labels on the members they scope, not types.
        if getattr(cls, "operators", None):
            return "Conversions"
        if getattr(cls, "is_namespace", False):
            return "Namespace"
        if getattr(cls, "is_abstract", False):
            return "Abstract Class"
        if getattr(cls, "is_hidden", False):
            return "Hidden Class"
        if getattr(cls, "is_shared", False):
            return "Shared Class"
        if getattr(cls, "is_value_class", False):
            return "Value Class"
        # View Class has no decl flag yet (slice-A) -> "Class".
        return "Class"
    return "Class"


def _internal_of(key: "tuple[str, str | None]", tables) -> bool:
    """Does:    tests whether the class / struct / enum / interface `key` names is INTERNAL.
    When:    compute_fields, for `internal`.
    Expects: key: a `_key` tuple. tables: the SymbolTables.
    Returns: the `is_internal` flag of the first declaration found, tried as a class, a
             struct, an enum, then an interface.
    Mutates: nothing.
    Fails:   returns False when none of those tables declares `key` (a group, a primitive).
    Errors:  never.
    """
    for decl in (
        _lookup("classes", key, tables),
        _lookup("structs", key, tables),
        _lookup("enums", key, tables),
        _lookup("interfaces", key, tables),
    ):
        if decl is not None:
            return bool(getattr(decl, "is_internal", False))
    return False


def _lenses_of(key: "tuple[str, str | None]", concrete, tables) -> list:
    """Does:    lists a class's ancestors in order, each fully qualified (`surface::Shape`,
             `ENVZN::Comparable[ENVZN::String]`).
    When:    compute_fields, for `lenses`.
    Expects: key: the subject's SymbolTables key. concrete: the subject TypeRef, whose
             `params` bind the class's type parameters. tables: the SymbolTables.
    Returns: the EXTENDS chain, nearest first (the subject itself left out), then the
             interfaces the class and each ancestor IMPLEMENT, each followed by the interfaces
             it EXTENDS (breadth-first); each spelling once, in first-seen order.
    Mutates: nothing.
    Fails:   returns [] for anything that is not a class.
    Errors:  never.

    Walked from the subject's SymbolTables `key` — its module set for a dependency type —
    through the same chain the member lists use (`_class_chain`, `_resolve_module`), so
    `linkpeer::Square` reports linkpeer's ancestors even beside a local `Square`, and a
    generic ancestor carries its type arguments.
    """
    cdecl = _lookup("classes", key, tables)
    if cdecl is None:
        return []
    subst = _subst_for(cdecl, list(getattr(concrete, "params", None) or []), tables, {})
    nearest = list(reversed(_class_chain(key, cdecl, tables, subst)))
    out = [link[3] for link in nearest[1:]]
    seen = set(out)
    for _ckey, cur, module, _sp, csub in nearest:
        for ref in getattr(cur, "implements_refs", None) or []:
            for sp in _iface_lenses(ref, module, tables, csub):
                if sp not in seen:
                    seen.add(sp)
                    out.append(sp)
    return out


def _iface_lenses(ref, owner_module: str, tables, subst) -> list:
    """Does:    spells the interface `ref` names, then every interface it EXTENDS, breadth-first
             and each once, as qualified spellings.
    When:    _lenses_of, once per IMPLEMENTS of the subject and of each ancestor.
    Expects: ref: an IMPLEMENTS TypeRef. owner_module: the module whose declaration wrote it.
             tables: the SymbolTables. subst: the type-parameter substitution in force there.
    Returns: the spellings, type arguments substituted.
    Mutates: nothing.
    Fails:   skips a name no interface table declares; returns [] when `ref` itself names no
             interface.
    Errors:  never.
    """
    out: list = []
    seen: set = set()
    queue = [(ref, owner_module, subst)]
    while queue:
        r, owner, sub = queue.pop(0)
        name = getattr(r, "name", "") or ""
        inst = _instance_ref(name, tables)
        if inst is not None:
            key, module = inst
            bare = name
        else:
            module = _resolve_module(name, getattr(r, "namespace", None), owner, tables)
            bare = _bare(_head(name))
            key = _key(bare, module, tables)
        idecl = _lookup("interfaces", key, tables)
        if idecl is None or key in seen:
            continue
        seen.add(key)
        isub = _subst_for(idecl, getattr(r, "params", None) or [], tables, sub)
        out.append(_decl_spelling(bare, module, idecl, isub))
        queue.extend((p, module, isub) for p in getattr(idecl, "extends_refs", None) or [])
    return out


def _decl_of(key: "tuple[str, str | None]", tables):
    """Does:    finds the declaration a SymbolTables key names, of any kind.
    When:    compute_fields, for `generic` and to check that a value-class-backed primitive's
             backing class is declared.
    Expects: key: a `_key` tuple. tables: the SymbolTables.
    Returns: the first declaration found, trying `_DECLARATION_KINDS` in order.
    Mutates: nothing.
    Fails:   returns None if none does.
    Errors:  never.
    """
    for table in _DECLARATION_KINDS:
        d = _lookup(table, key, tables)
        if d is not None:
            return d
    return None


def _cases_of(key: "tuple[str, str | None]", tables) -> list:
    """Does:    lists an ENUM type's cases as (name, value) pairs.
    When:    compute_fields, for `cases`.
    Expects: key: a `_key` tuple. tables: the SymbolTables.
    Returns: each case with its ACTUAL ordinal, the decl's `raw_values` (dev-assignable and
             OPTIONAL, so not necessarily sequential: `LOW = 5, MEDIUM = 15, …`), which is the
             value `static_cast<int32_t>(case)` yields; 1-indexed positions instead unless
             every case carries a value.
    Mutates: nothing.
    Fails:   returns [] for every non-enum, and when `tables` has no `enums` table.
    Errors:  never.
    """
    ed = _lookup("enums", key, tables) if getattr(tables, "enums", None) else None
    if ed is None:
        return []
    cases = list(getattr(ed, "cases", None) or [])
    raw = getattr(ed, "raw_values", {}) or {}
    if raw and all(c in raw for c in cases):
        return [(name, raw[name]) for name in cases]
    return [(name, idx + 1) for idx, name in enumerate(cases)]


# ── type spellings ────────────────────────────────────────────────────────────
#
# Two vocabularies, one per member: `type` is the fully qualified source spelling
# (primitives bare — `int32`, `ENVZN::String`, `ENVZN::Array[surface::Person]`)
# and `kind` is the closed kind vocabulary above. A member's declared type arrives
# either as an AST `TypeRef` (a type this build or a `.headers` declares) or as an
# EvIR `ResolvedType` (a dependency type read from its `.evir`); both render here,
# against a substitution `{type-param: (spelling, kind)}` for a generic subject.

_NO_TYPE = ("", "void", "Void", "VOID")

# STATUS is a BUILT-IN type (primitives.BUILTIN_TYPE_NAMES; kernel/src/structs.ev
# says so): no module declares it, so — like a primitive — it is spelled bare. Its
# kind is "Enum": the constitution calls it "the built-in instance of the enum
# form" (I.H.v.a), the closed set MATCH takes apart.
_STATUS = "STATUS"


def _dims_suffix(dims, sso: bool = False) -> str:
    """Does:    renders a fixed array's extents as a suffix: `[3]`, `[2, 4]`, `[8+]` for an SSO
             array.
    When:    render_typeref (a TypeRef's `fixed_dims`) and render_resolved (a FIXED_ARRAY's
             `dims`).
    Expects: dims: the extents, each an int, a str, or a node whose `value` is one (else whose
             nested `value` or `name` is read), or None. sso: True for an SSO array.
    Returns: `[`, the extents joined by ", ", `+` when sso, then `]`; `[]` for no extents.
    Mutates: nothing.
    Fails:   renders `?` for an extent it cannot read.
    Errors:  never.
    """
    parts = []
    for d in dims or []:
        v = getattr(d, "value", d)
        if not isinstance(v, (int, str)):
            v = getattr(v, "value", None) or getattr(v, "name", None) or "?"
        parts.append(str(v))
    return "[" + ", ".join(parts) + ("+" if sso else "") + "]"


def _nd_dims_suffix(dims) -> str:
    """Does:    renders a fixed N-D array's extents as written, `[2,3]` / `[3,5,7,9]`: the
             literal, or the CONSTANT that names it.
    When:    render_typeref and render_resolved, for a fixed N-D array.
    Expects: dims: the extents, each with a `value` (None when a CONSTANT names it) and a
             `const_name` or `name`; or None.
    Returns: `[`, the extents joined by "," with no space, then `]`.
    Mutates: nothing.
    Fails:   renders `?` for an extent with neither a value nor a name.
    Errors:  never.
    """
    parts = []
    for d in dims or []:
        v = getattr(d, "value", d)
        if v is None:
            v = getattr(d, "const_name", None) or getattr(d, "name", None) or "?"
        parts.append(str(v))
    return "[" + ",".join(parts) + "]"


def _instance_symbol(name: str, bare: str) -> "str | None":
    """Does:    recovers the type symbol of a template instance named either way monomorphization
             names it: its symbol (`idp:Cell[ENVZN:NdArray2[float64]]`) or the `_EV_I…`
             identifier that encodes it.
    When:    render_typeref, render_resolved, _decl_spelling and compute_fields, before a name
             is treated as an ordinary declared type.
    Expects: name: the type's name as written. bare: the same, any `Module::` prefix removed.
    Returns: `name` when it already looks like an instance symbol; the decoded symbol when
             `bare` starts `_EV_I` (but not `_EV_IN`).
    Mutates: nothing.
    Fails:   returns None for a name that is not a template instance.
    Errors:  none of its own; symbol_of_identifier raises ValueError or IndexError on a
             malformed `_EV_I` identifier.
    """
    from compiler.common.instance_names import looks_like_instance, symbol_of_identifier

    if looks_like_instance(name):
        return name
    if bare.startswith("_EV_I") and not bare.startswith("_EV_IN"):
        return symbol_of_identifier(bare)
    return None


def render_typeref(t, tables, subst: "dict | None" = None, qualified: bool = True) -> tuple:
    """Does:    renders an AST TypeRef as `(spelling, kind)`: the fully qualified spelling
             (`fullname`, `type`), or with `qualified=False` the short form (`name`), the same
             type with its module qualifiers dropped.
    When:    compute_fields (the subject, its short name, its static lens); _ast_param,
             _ast_outs and _ast_field (a member's type); _subst_for (a type argument); and
             itself, for type arguments.
    Expects: t: a TypeRef, or None. tables: the SymbolTables. subst: `{type-param: (spelling,
             kind)}` for a generic subject, or None. qualified: False for the short form.
    Returns: a template instance as written, from its symbol and never as its identifier, with
             its template's kind; a bound type parameter as its substitution; a primitive bare
             as "Primitive"; STATUS bare as "Enum"; anything else as `module::Name` (bare when
             unqualified or undeclared) plus `[args]`. An array suffix follows: the fixed
             extents, a fixed N-D shape, `[,]` with one comma per runtime N-D rank past
             the first, or `[]`.
    Mutates: nothing.
    Fails:   returns ("", "") for None or a void spelling; kind "" for a name no module
             declares (an unbound type parameter).
    Errors:  none of its own; _instance_symbol's ValueError or IndexError propagates.
    """
    if t is None or (getattr(t, "name", "") or "") in _NO_TYPE:
        return ("", "")
    subst = subst or {}
    name = getattr(t, "name", "") or ""
    bare = _bare(name)
    params = list(getattr(t, "params", None) or [])
    _sym = _instance_symbol(name, bare)
    if _sym is not None:
        # A template instance, at any depth, under the name monomorphization gave its
        # class: report it as written, from its symbol, never as the identifier.
        from compiler.common.instance_names import written_type

        spelling, kind = written_type(_sym, qualified), ""
        _home, _, _tmpl = _sym.partition("[")[0].rpartition(":")
        kind = _kind_of(_tmpl, tables, _key(_tmpl, _home, tables))
    elif bare in subst and not params and "::" not in name:
        spelling, kind = subst[bare]
    elif primitives.is_primitive(bare) and "::" not in name:
        spelling, kind = bare, "Primitive"
    elif bare == _STATUS and not getattr(t, "namespace", None):
        spelling, kind = _STATUS, "Enum"
    else:
        module = _module_of(name, getattr(t, "namespace", None), tables)
        spelling = f"{module}::{bare}" if (module and qualified) else bare
        if params:
            spelling += (
                "["
                + ", ".join(render_typeref(p, tables, subst, qualified)[0] for p in params)
                + "]"
            )
        kind = _kind_of(bare, tables, _key(bare, module, tables)) if module else ""
    if getattr(t, "fixed_dims", None):
        spelling += _dims_suffix(t.fixed_dims, bool(getattr(t, "is_sso", False)))
    elif getattr(t, "is_ndarray", False) and getattr(t, "nd_dims", None):
        spelling += _nd_dims_suffix(t.nd_dims)  # fixed: `float64[2,3]`
    elif getattr(t, "is_ndarray", False):
        spelling += "[" + "," * max(0, (getattr(t, "nd_rank", 0) or 1) - 1) + "]"
    elif getattr(t, "is_array", False):
        spelling += "[]"
    return (spelling, kind)


def render_resolved(rt, tables, subst: "dict | None" = None) -> tuple:
    """Does:    renders an EvIR ResolvedType as `(spelling, kind)`, in render_typeref's vocabulary.
    When:    _ir_param, _ir_method and _ir_own, reading a dependency class's members from its
             `.evir` sidecar; and itself, for inner and argument types.
    Expects: rt: a ResolvedType, or None, read duck-typed (`kind.name`, `decl.name`,
             `decl.module`, `args`, `dims`). tables: the SymbolTables. subst: as render_typeref.
    Returns: a REFERENCE or OPTIONAL as its inner type; an array as its element's spelling plus
             the array suffix, with the element's kind; STATUS as ("STATUS", "Enum"); a
             template instance from its symbol; a type parameter as its substitution, else its
             bare name with kind ""; a primitive bare; anything else as `module::Name[args]`,
             the module looked up when the decl's is missing or synthetic (`<…>`).
    Mutates: nothing.
    Fails:   returns ("", "") for None, VOID, or a type with no decl.
    Errors:  none of its own; _instance_symbol's ValueError or IndexError propagates.

    A template instance is rendered from its symbol, never through `decl.module`: for an
    instance that is the module that LOWERED it, so the same instance once read
    `Networking::…` emitted by Networking and `templates::…` emitted by a smoke, and the one
    class carried two IDENTITY records (an ODR violation across images).
    """
    if rt is None:
        return ("", "")
    subst = subst or {}
    k = getattr(getattr(rt, "kind", None), "name", "")
    args = tuple(getattr(rt, "args", ()) or ())
    decl = getattr(rt, "decl", None)
    if k in ("REFERENCE", "OPTIONAL") and args:
        return render_resolved(args[0], tables, subst)
    if k in ("ARRAY", "SSO_ARRAY", "FIXED_ARRAY", "NDARRAY", "FIXED_NDARRAY") and args:
        es, ek = render_resolved(args[0], tables, subst)
        if k == "FIXED_ARRAY":
            return (es + _dims_suffix(getattr(rt, "dims", ())), ek)
        if k == "FIXED_NDARRAY":
            return (es + _nd_dims_suffix(getattr(rt, "dims", ())), ek)  # `float64[2,3]`
        if k == "NDARRAY":
            return (es + "[" + "," * max(0, len(getattr(rt, "dims", ()) or ()) - 1) + "]", ek)
        return (es + "[]", ek)
    if k == "STATUS":
        return (_STATUS, "Enum")
    if k == "VOID" or decl is None:
        return ("", "")
    nm = getattr(decl, "name", "") or ""
    _sym = _instance_symbol(nm, _bare(nm))
    if _sym is not None:
        # A template instance, as render_typeref reports it: from its symbol, never
        # through `decl.module` — for an instance that is the module that LOWERED it,
        # so the same instance read `Networking::…` emitted by Networking and
        # `templates::…` emitted by a smoke, and the one class carried two IDENTITY
        # records (an ODR violation across images).
        from compiler.common.instance_names import written_type

        _home, _, _tmpl = _sym.partition("[")[0].rpartition(":")
        return (written_type(_sym, True), _kind_of(_tmpl, tables, _key(_tmpl, _home, tables)))
    bare = _head(_bare(nm))
    if k == "TYPE_PARAM":
        return subst.get(bare, (bare, ""))
    if k == "PRIMITIVE" or primitives.is_primitive(bare):
        return (bare, "Primitive")
    module = getattr(decl, "module", "") or ""
    if module.startswith("<") or not module:
        module = _module_of(bare, None, tables)
    spelling = f"{module}::{bare}" if module else bare
    if args:
        spelling += "[" + ", ".join(render_resolved(a, tables, subst)[0] for a in args) + "]"
    return (spelling, _kind_of(bare, tables, _key(bare, module, tables)))


def _ref_mode(is_ref: bool, is_mut_ref: bool) -> str:
    """Does:    names an AST member's reference mode.
    When:    _ast_param, _ast_outs and _ast_field.
    Expects: is_ref: the REFERENCE flag. is_mut_ref: the MUTABLE REFERENCE flag.
    Returns: "MUTABLE REFERENCE" when is_mut_ref is set (it wins), "REFERENCE" when is_ref is,
             else "".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if is_mut_ref:
        return "MUTABLE REFERENCE"
    if is_ref:
        return "REFERENCE"
    return ""


def _ir_ref_mode(shape) -> str:
    """Does:    names an EvIR member's reference mode from its RefShape.
    When:    _ir_param, _ir_method (a return slot) and _ir_own (a field).
    Expects: shape: a RefShape, or None; read by its `name`.
    Returns: "SHARED MUTABLE REFERENCE" for SHARED, "MUTABLE REFERENCE" for MUTABLE,
             "REFERENCE" for IMMUT or WEAK, and "" for anything else, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    n = getattr(shape, "name", "") or ""
    if n == "SHARED":
        return "SHARED MUTABLE REFERENCE"
    if n == "MUTABLE":
        return "MUTABLE REFERENCE"
    if n in ("IMMUT", "WEAK"):
        return "REFERENCE"
    return ""


def _flag_descriptors(m) -> list:
    """Does:    rebuilds a method's descriptors from its flags, in the grammar's usual order
             (PRIVATE, PROTECTED, INTERNAL, ABSTRACT, OVERRIDE, FINAL, AUTO, MODIFY).
    When:    _ast_method and _ir_method, only for a method that carries no source-ordered
             `descriptors` list (an interface signature, or one the compiler built).
    Expects: m: a method declaration, AST or IR.
    Returns: the words whose flags are set; [] when none is.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    for flag, word in (
        ("is_private", "PRIVATE"),
        ("is_protected", "PROTECTED"),
        ("is_internal", "INTERNAL"),
        ("is_abstract", "ABSTRACT"),
        ("is_override", "OVERRIDE"),
        ("is_final", "FINAL"),
        ("is_auto", "AUTO"),
        ("is_modify", "MODIFY"),
    ):
        if getattr(m, flag, False):
            out.append(word)
    return out


def _access(private: bool, protected: bool, internal: bool) -> str:
    """Does:    maps a member's access flags to its one IdentityAccess value.
    When:    _ast_method, _ast_field, _ir_method and _ir_own.
    Expects: private, protected, internal: the member's access flags.
    Returns: ACCESS_PRIVATE, ACCESS_PROTECTED or ACCESS_INTERNAL for the first flag set, in
             that order; ACCESS_PUBLIC when none is.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if private:
        return ACCESS_PRIVATE
    if protected:
        return ACCESS_PROTECTED
    if internal:
        return ACCESS_INTERNAL
    return ACCESS_PUBLIC


# ── one type's OWN members (no inheritance) ───────────────────────────────────


def _ast_param(p, pos: int, tables, subst) -> ParamFact:
    """Does:    builds the ParamFact for one AST parameter.
    When:    _ast_method and _ast_init (in-parameters), _ast_outs (extra return slots) and
             _operator_fact (the FROM parameter).
    Expects: p: a parameter node (`name`, `type`, the reference flags). pos: its position.
             tables: the SymbolTables. subst: the type-parameter substitution.
    Returns: a ParamFact, its type rendered by render_typeref and its mode by _ref_mode.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    sp, kd = render_typeref(getattr(p, "type", None), tables, subst)
    return ParamFact(
        name=getattr(p, "name", "") or "",
        type=sp,
        kind=kd,
        modifier=_ref_mode(
            getattr(p, "is_reference", False), getattr(p, "is_mutable_reference", False)
        ),
        position=pos,
    )


def _ast_outs(m, tables, subst) -> list:
    """Does:    builds the out-parameter ParamFacts of an AST method or CONVERSIONS operator.
    When:    _ast_method and _operator_fact.
    Expects: m: a method or operator node (`return_type`, `return_name`, the returns
             reference flags, `extra_returns`). tables: the SymbolTables. subst: the
             type-parameter substitution.
    Returns: the primary return slot at position 0, then each extra return at 1, 2, ….
    Mutates: nothing.
    Fails:   returns [] when there is no return type or it is void.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    rt = getattr(m, "return_type", None)
    if rt is None or (getattr(rt, "name", "") or "") in _NO_TYPE:
        return []
    sp, kd = render_typeref(rt, tables, subst)
    outs = [
        ParamFact(
            name=getattr(m, "return_name", "") or "",
            type=sp,
            kind=kd,
            modifier=_ref_mode(
                getattr(m, "returns_is_reference", False),
                getattr(m, "returns_is_mutable_reference", False),
            ),
            position=0,
        )
    ]
    for i, p in enumerate(getattr(m, "extra_returns", None) or []):
        outs.append(_ast_param(p, i + 1, tables, subst))
    return outs


def _ast_method(m, tables, subst) -> MethodFact:
    """Does:    builds the MethodFact for one AST method declaration or interface signature.
    When:    _ast_own, _interface_methods and _scope_methods.
    Expects: m: a method node. tables: the SymbolTables. subst: the type-parameter
             substitution.
    Returns: a MethodFact carrying the name, the descriptors (its source-ordered list, else
             _flag_descriptors), `[T, U]` or "" for type parameters, access, in- and
             out-parameters and the pipe flag. `inherited`, `declared_in`, `overrides` and
             `fills` stay at their defaults for the caller to set.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    tps = list(getattr(m, "type_params", None) or [])
    return MethodFact(
        name=m.name,
        descriptors=list(getattr(m, "descriptors", None) or _flag_descriptors(m)),
        type_parameters=("[" + ", ".join(tps) + "]") if tps else "",
        access=_access(
            getattr(m, "is_private", False),
            getattr(m, "is_protected", False),
            getattr(m, "is_internal", False),
        ),
        in_params=[
            _ast_param(p, i, tables, subst) for i, p in enumerate(getattr(m, "params", None) or [])
        ],
        out_params=_ast_outs(m, tables, subst),
        pipe=bool(getattr(m, "return_is_pipe", False)),
    )


def _ast_init(ii, tables, subst) -> MethodFact:
    """Does:    builds the MethodFact for one INIT.
    When:    _ast_own, for the declared INIT and each extra one.
    Expects: ii: an INIT node with `params`. tables: the SymbolTables. subst: the
             type-parameter substitution.
    Returns: a MethodFact named "INIT" that carries only its in-parameters.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    return MethodFact(
        name="INIT",
        in_params=[_ast_param(p, i, tables, subst) for i, p in enumerate(ii.params or [])],
    )


def _ast_field(f, tables, subst) -> FieldFact:
    """Does:    builds the FieldFact for one AST field.
    When:    _ast_own (a class's fields) and _members_of (a struct's fields).
    Expects: f: a field node; its reference flags are read from it or from its type. tables:
             the SymbolTables. subst: the type-parameter substitution.
    Returns: a FieldFact with type and kind; access (PRIVATE / PROTECTED from `modifiers`,
             INTERNAL from its flag); the modifier words joined by spaces (CONSTANT, SHARED,
             then the reference mode); `derived` for a DERIVED field. `declaration_index`,
             `inherited` and `declared_in` are left for the caller.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    mods = list(getattr(f, "modifiers", None) or [])
    t = getattr(f, "type", None)
    is_ref = bool(getattr(f, "is_reference", False) or getattr(t, "is_reference", False))
    is_mut = bool(
        getattr(f, "is_mutable_reference", False) or getattr(t, "is_mutable_reference", False)
    )
    words = []
    if getattr(f, "is_constant", False):
        words.append("CONSTANT")
    if "SHARED" in mods:
        words.append("SHARED")
    ref = _ref_mode(is_ref, is_mut)
    if ref:
        words.append(ref)
    sp, kd = render_typeref(t, tables, subst)
    return FieldFact(
        name=f.name,
        type=sp,
        kind=kd,
        access=_access(
            "PRIVATE" in mods, "PROTECTED" in mods, bool(getattr(f, "is_internal", False))
        ),
        modifier=" ".join(words),
        derived="DERIVED" in mods,
    )


def _ast_own(decl, tables, subst) -> tuple:
    """Does:    collects the members an AST class or struct declaration declares itself, with no
             inheritance.
    When:    _own_members, for this build's types, and for a dependency's when no sidecar
             answers.
    Expects: decl: a class or struct declaration. tables: the SymbolTables. subst: the
             type-parameter substitution.
    Returns: `(fields, lifecycle, methods)`: its fields; its INIT, each extra INIT and a bare
             "CLEANUP" fact when it has a CLEANUP; its methods, less any codec method the serde
             pass injected (marked `__serde_synth__`).
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.

    A codec method the serde pass INJECTED (`serialize` / `toJson`) is not declared by the
    type: it is offered before typing and pruned after unless a call uses it.
    """
    fields = [_ast_field(f, tables, subst) for f in (getattr(decl, "fields", None) or [])]
    life = []
    if getattr(decl, "init", None) is not None:
        life.append(_ast_init(decl.init, tables, subst))
    for ei in getattr(decl, "extra_inits", None) or []:
        life.append(_ast_init(ei, tables, subst))
    if getattr(decl, "cleanup", None):
        life.append(MethodFact(name="CLEANUP"))
    # A codec method the serde pass INJECTED (`serialize` / `toJson`) is not
    # declared by the type: it is offered before typing and pruned after unless a
    # call uses it. The marker is `analyze/support.SERDE_SYNTH` (spelled here
    # because common/ imports no stage).
    methods = [
        _ast_method(m, tables, subst)
        for m in (getattr(decl, "methods", None) or [])
        if not getattr(m, "__serde_synth__", False)
    ]
    return fields, life, methods


def _ir_param(p, pos: int, tables, subst) -> ParamFact:
    """Does:    builds the ParamFact for one EvIR parameter read from a sidecar.
    When:    _ir_method (in-parameters and extra return slots) and _ir_own (INIT parameters).
    Expects: p: an IR parameter (`name`, `type`, `ref_shape`). pos: its position. tables: the
             SymbolTables. subst: the type-parameter substitution.
    Returns: a ParamFact rendered by render_resolved; its mode is the parameter's own
             ref_shape, or its type's when the parameter's is NONE or missing.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_resolved's errors propagate.
    """
    sp, kd = render_resolved(getattr(p, "type", None), tables, subst)
    shape = getattr(p, "ref_shape", None)
    if getattr(shape, "name", "NONE") == "NONE":
        shape = getattr(getattr(p, "type", None), "ref_shape", None)
    return ParamFact(
        name=getattr(p, "name", "") or "",
        type=sp,
        kind=kd,
        modifier=_ir_ref_mode(shape),
        position=pos,
    )


def _ir_method(m, tables, subst) -> MethodFact:
    """Does:    builds the MethodFact for one EvIR method read from a sidecar.
    When:    _ir_own, once per method.
    Expects: m: an IrMethod. tables: the SymbolTables. subst: the type-parameter substitution.
    Returns: a MethodFact shaped as _ast_method builds one: its out-parameters are the return
             slot (when it renders non-empty) and each extra return; the pipe flag comes from
             `is_pipe_return`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_resolved's errors propagate.
    """
    tps = list(getattr(m, "type_params", None) or [])
    outs = []
    rt = getattr(m, "return_type", None)
    sp, kd = render_resolved(rt, tables, subst)
    if sp:
        outs.append(
            ParamFact(
                name=getattr(m, "return_name", "") or "",
                type=sp,
                kind=kd,
                modifier=_ir_ref_mode(getattr(rt, "ref_shape", None)),
                position=0,
            )
        )
        for i, p in enumerate(getattr(m, "extra_returns", None) or ()):
            outs.append(_ir_param(p, i + 1, tables, subst))
    return MethodFact(
        name=m.name,
        descriptors=list(getattr(m, "descriptors", None) or _flag_descriptors(m)),
        type_parameters=("[" + ", ".join(tps) + "]") if tps else "",
        access=_access(
            getattr(m, "is_private", False),
            getattr(m, "is_protected", False),
            getattr(m, "is_internal", False),
        ),
        in_params=[
            _ir_param(p, i, tables, subst) for i, p in enumerate(getattr(m, "params", None) or ())
        ],
        out_params=outs,
        pipe=bool(getattr(m, "is_pipe_return", False)),
    )


def _ir_own(cls, tables, subst) -> tuple:
    """Does:    collects the members of an EvIR `IrClass` read from a dependency's sidecar, with
             no inheritance.
    When:    _own_members, for a dependency's class that its sidecar declares.
    Expects: cls: an IrClass. tables: the SymbolTables. subst: the type-parameter substitution.
    Returns: `(fields, lifecycle, methods)`: its fields, with modifier words (CONSTANT, then the
             reference mode, SHARED MUTABLE REFERENCE for a strong SMR field); its INIT, each
             extra INIT and CLEANUP; its methods in SOURCE order, sorted by declaration line.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_resolved's errors propagate.

    build_ir does not keep source order (a PRIVATE method is lowered after the public ones),
    but every method carries its declaration span; the sort is stable, so a method without a
    line keeps its place among its equals.
    """
    fields = []
    for f in getattr(cls, "fields", None) or ():
        mode = (
            "SHARED MUTABLE REFERENCE"
            if getattr(f, "is_strong_smr", False)
            else _ir_ref_mode(getattr(f, "ref_shape", None))
        )
        words = (["CONSTANT"] if getattr(f, "is_constant", False) else []) + (
            [mode] if mode else []
        )
        sp, kd = render_resolved(getattr(f, "type", None), tables, subst)
        fields.append(
            FieldFact(
                name=f.name,
                type=sp,
                kind=kd,
                access=_access(
                    getattr(f, "is_private", False),
                    getattr(f, "is_protected", False),
                    getattr(f, "is_internal", False),
                ),
                modifier=" ".join(words),
                derived=bool(getattr(f, "is_derived", False)),
            )
        )
    life = []
    for ii in ([cls.init] if getattr(cls, "init", None) is not None else []) + list(
        getattr(cls, "extra_inits", None) or ()
    ):
        life.append(
            MethodFact(
                name="INIT",
                in_params=[_ir_param(p, i, tables, subst) for i, p in enumerate(ii.params or ())],
            )
        )
    if getattr(cls, "cleanup", None):
        life.append(MethodFact(name="CLEANUP"))
    # SOURCE order. build_ir does not keep it (a PRIVATE method is lowered after
    # the public ones), but every method carries its declaration span; the sort is
    # stable, so a method without a line keeps its place among its equals.
    ordered = sorted(
        getattr(cls, "methods", None) or (),
        key=lambda m: getattr(getattr(m, "span", None), "line", 0) or 0,
    )
    methods = [_ir_method(m, tables, subst) for m in ordered]
    return fields, life, methods


def _own_members(decl, key: "tuple[str, str | None]", module: str, tables, subst) -> tuple:
    """Does:    collects a class's own members from the source that knows all of them.
    When:    _class_members, once per link of the EXTENDS chain.
    Expects: decl: the class's AST or `.headers` declaration. key: its SymbolTables key.
             module: its declaring module. tables: the SymbolTables. subst: its substitution.
    Returns: `(fields, lifecycle, methods)`: for a DEPENDENCY's class, read from that
             dependency's `.evir` (`SidecarIndex.declared_class`) through _ir_own; otherwise,
             or when no sidecar answers, from `decl` through _ast_own.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a renderer's errors propagate.

    `.headers` publishes neither a PRIVATE method nor a CLEANUP, and IDENTITY lists members of
    every access level, so the sidecar comes first and `.headers` is the fallback.
    """
    if module and module != getattr(tables, "current_module", ""):
        sc = (getattr(tables, "dep_sidecars", None) or {}).get(module)
        reader = getattr(sc, "declared_class", None)
        if reader is not None:
            ir_cls = reader(key[0])
            if ir_cls is not None:
                return _ir_own(ir_cls, tables, subst)
    return _ast_own(decl, tables, subst)


# ── the effective member lists ────────────────────────────────────────────────


def _subst_for(decl, arg_refs, tables, outer) -> dict:
    """Does:    binds `decl`'s type parameters to the TypeRef arguments it is used with.
    When:    _lenses_of, _iface_lenses, _class_chain, _iface_closure, _members_of and
             _scope_methods, at each generic declaration they enter.
    Expects: decl: a declaration (its `type_params` are read). arg_refs: the argument
             TypeRefs, or None. tables: the SymbolTables. outer: the enclosing substitution
             the arguments are rendered under.
    Returns: `{type-param: (spelling, kind)}`; a parameter with no argument is left out, and a
             non-generic decl gets {}.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    tps = list(getattr(decl, "type_params", None) or [])
    out = {}
    for tp, a in zip(tps, arg_refs or []):
        out[tp] = render_typeref(a, tables, outer)
    return out


def _decl_spelling(name: str, module: str, decl, subst) -> str:
    """Does:    spells a declaration as a fact names it: `module::Name[args]`.
    When:    _class_chain, _iface_lenses, _iface_closure, _interface_methods, _members_of and
             _scope_methods, for `declared_in` and lens spellings.
    Expects: name: the declaration's name. module: the module analyzing it. decl: the
             declaration. subst: its type-parameter substitution.
    Returns: a template instance as written, from its symbol; otherwise `module::name` (bare
             when `module` is ""), with `[args]` only when every type parameter is bound in
             `subst`.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _instance_symbol's ValueError or IndexError propagates.

    An instance's name is its symbol, which carries its home and its arguments; `module` is
    the module that instanced it, which must not reach a fact (as in render_resolved).
    """
    _sym = _instance_symbol(name, _bare(name))
    if _sym is not None:
        # An instance's name is its symbol, which carries its home and its
        # arguments; `module` is the module analyzing it (the one that instanced
        # it), which must not reach a fact — as in render_resolved.
        from compiler.common.instance_names import written_type

        return written_type(_sym, True)
    sp = f"{module}::{name}" if module else name
    tps = list(getattr(decl, "type_params", None) or [])
    if tps and all(tp in subst for tp in tps):
        sp += "[" + ", ".join(subst[tp][0] for tp in tps) + "]"
    return sp


def _class_chain(key: "tuple[str, str | None]", decl, tables, subst) -> list:
    """Does:    walks a class's EXTENDS chain, substituting each link's type arguments.
    When:    _lenses_of and _class_members.
    Expects: key: the subject's SymbolTables key. decl: its class declaration. tables: the
             SymbolTables. subst: the subject's substitution.
    Returns: `[(key, decl, module, spelling, subst)]` from the root ancestor down to the
             subject. A bare parent name that resolves to no module is taken to be in its
             child's module.
    Mutates: nothing.
    Fails:   stops at a parent no class table declares, and at a key already walked (an
             EXTENDS cycle); the chain is then rooted at the last class found.
    Errors:  none of its own; a renderer's errors propagate.
    """
    chain = []
    seen = set()
    cur_key, cur, cur_subst = key, decl, subst
    while cur is not None and cur_key not in seen:
        seen.add(cur_key)
        module = _key_module(cur_key, tables)
        chain.append(
            (cur_key, cur, module, _decl_spelling(cur_key[0], module, cur, cur_subst), cur_subst)
        )
        ref = class_parent_ref(cur)
        if ref is None:
            break
        inst = _instance_ref(ref.name, tables)
        if inst is not None:
            pkey = inst[0]
        else:
            pname = _head(ref.name)
            pmodule = _resolve_module(pname, getattr(ref, "namespace", None), module, tables)
            if not pmodule and module and "::" not in pname:
                pmodule = module
            pkey = _key(_bare(pname), pmodule, tables)
        pdecl = _lookup("classes", pkey, tables)
        if pdecl is None:
            break
        cur_subst = _subst_for(pdecl, getattr(ref, "params", None) or [], tables, cur_subst)
        cur_key, cur = pkey, pdecl
    chain.reverse()
    return chain


def _iface_closure(refs, owner_module: str, tables, subst, out: list, seen: set) -> None:
    """Does:    collects every interface reachable from `refs`, each followed by the interfaces it
             EXTENDS (depth-first), each once.
    When:    _class_members (each chain link's IMPLEMENTS) and _interface_methods (an
             interface's EXTENDS); and itself, for each EXTENDS.
    Expects: refs: TypeRefs naming interfaces, or None. owner_module: the module whose
             declaration wrote them. tables: the SymbolTables. subst: the substitution in force
             there. out: the list to append to. seen: the keys already visited.
    Returns: nothing.
    Mutates: appends `(spelling, InterfaceDecl, subst, module)` to `out` and each visited key to
             `seen`.
    Fails:   skips a ref no interface table declares, and one already in `seen`.
    Errors:  none of its own; a renderer's errors propagate.
    """
    for r in refs or []:
        name = getattr(r, "name", "") or ""
        inst = _instance_ref(name, tables)
        if inst is not None:
            key, module = inst
            bare = name
        else:
            module = (
                _resolve_module(name, getattr(r, "namespace", None), owner_module, tables)
                or owner_module
            )
            bare = _bare(_head(name))
            key = _key(bare, module, tables)
        idecl = _lookup("interfaces", key, tables)
        if idecl is None or key in seen:
            continue
        seen.add(key)
        isub = _subst_for(idecl, getattr(r, "params", None) or [], tables, subst)
        out.append((_decl_spelling(bare, module, idecl, isub), idecl, isub, module))
        _iface_closure(getattr(idecl, "extends_refs", None) or [], module, tables, isub, out, seen)


def _sig_key(m) -> tuple:
    """Does:    keys a MethodFact by name and in-parameter count, the identity an override and an
             interface slot are matched on.
    When:    _interface_methods and _class_members.
    Expects: m: a MethodFact.
    Returns: `(name, number of in-parameters)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (m.name, len(m.in_params))


def _interface_methods(key: "tuple[str, str | None]", decl, module: str, tables, subst) -> list:
    """Does:    lists an interface's methods, its parents' first (inherited).
    When:    _members_of, for an Interface subject.
    Expects: key: its SymbolTables key. decl: its InterfaceDecl. module: its module. tables:
             the SymbolTables. subst: its substitution.
    Returns: MethodFacts with `declared_in` and `inherited` set, the farthest parent's first; a
             signature declared again lower down (same name and arity) takes the earlier one's
             slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; a renderer's errors propagate.
    """
    own_sp = _decl_spelling(key[0], module, decl, subst)
    parents: list = []
    _iface_closure(getattr(decl, "extends_refs", None) or [], module, tables, subst, parents, {key})
    out: list = []
    index: dict = {}
    for sp, idecl, isub, _m in list(reversed(parents)) + [(own_sp, decl, subst, module)]:
        for sig in getattr(idecl, "methods", None) or []:
            mf = _ast_method(sig, tables, isub)
            mf.declared_in = sp
            mf.inherited = sp != own_sp
            k = _sig_key(mf)
            if k in index:
                out[index[k]] = mf
            else:
                index[k] = len(out)
                out.append(mf)
    return out


def _class_members(key: "tuple[str, str | None]", decl, tables, subst) -> tuple:
    """Does:    lists the data fields and methods of a class or value class, inherited members
             first.
    When:    _members_of, for every class kind.
    Expects: key: the subject's SymbolTables key. decl: its class declaration. tables: the
             SymbolTables. subst: the subject's substitution.
    Returns: `(dataFields, methods)`. Fields: every link's, root first, with
             `declaration_index`, `inherited` and `declared_in` set. Methods: the subject's own
             INIT / CLEANUP among them (constructors and CLEANUP are not inherited); an
             overridden ancestor method listed once, in its ancestor's slot, as the override,
             with `overrides` naming that ancestor; and each method except INIT / CLEANUP with
             `fills` naming the interfaces whose slot it fills.
    Mutates: nothing outside the facts it builds.
    Fails:   never.
    Errors:  none of its own; a renderer's errors propagate.
    """
    chain = _class_chain(key, decl, tables, subst)
    fields: list = []
    methods: list = []
    index: dict = {}
    ifaces: list = []
    seen_ifaces: set = set()
    last = len(chain) - 1
    for pos, (ckey, cdecl, module, spelling, csub) in enumerate(chain):
        own_fields, life, own_methods = _own_members(cdecl, ckey, module, tables, csub)
        inherited = pos != last
        for f in own_fields:
            f.inherited, f.declared_in = inherited, spelling
            f.declaration_index = len(fields)
            fields.append(f)
        if not inherited:
            # Constructors and CLEANUP are not inherited: only the subject's.
            for lm in life:
                lm.declared_in = spelling
                methods.append(lm)
        for m in own_methods:
            m.inherited, m.declared_in = inherited, spelling
            k = _sig_key(m)
            if k in index:
                m.overrides = methods[index[k]].declared_in
                methods[index[k]] = m
            else:
                index[k] = len(methods)
                methods.append(m)
        _iface_closure(
            getattr(cdecl, "implements_refs", None) or [], module, tables, csub, ifaces, seen_ifaces
        )
    slots = []
    for sp, idecl, _isub, _m in ifaces:
        names = {
            (sig.name, len(getattr(sig, "params", None) or []))
            for sig in getattr(idecl, "methods", None) or []
        }
        slots.append((sp, names))
    for m in methods:
        if m.name in ("INIT", "CLEANUP"):
            continue
        m.fills = [sp for sp, names in slots if _sig_key(m) in names]
    return fields, methods


def _operator_fact(op, tables, subst) -> MethodFact:
    """Does:    builds a CONVERSIONS `OPERATOR AS|INTO (FROM s) RETURNS t` as an IdentityMethod:
             named by its keyword, the FROM parameter in, the RETURNS slot (and a pipe's
             STATUS) out.
    When:    _scope_methods, once per operator of a CONVERSIONS block.
    Expects: op: an operator node (`kind`, `from_param`, the return fields, `return_is_pipe`).
             tables: the SymbolTables. subst: the type-parameter substitution.
    Returns: the MethodFact; it has no in-parameter when the operator has no FROM.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; render_typeref's errors propagate.
    """
    src = getattr(op, "from_param", None)
    return MethodFact(
        name=getattr(op, "kind", "") or "",
        in_params=[_ast_param(src, 0, tables, subst)] if src is not None else [],
        out_params=_ast_outs(op, tables, subst),
        pipe=bool(getattr(op, "return_is_pipe", False)),
    )


def _scope_methods(key: "tuple[str, str | None]", tables, args) -> list:
    """Does:    lists a NAMESPACE's or CONVERSIONS block's methods in source order: its METHODs (a
             CONVERSIONS block's PRIVATE helpers) and, for CONVERSIONS, its OPERATORs.
    When:    _members_of, for a Namespace or Conversions subject.
    Expects: key: its SymbolTables key. tables: the SymbolTables. args: the subject's
             type-argument TypeRefs.
    Returns: MethodFacts sorted by declaration line, each `declared_in` the block; a method the
             serde pass injected is left out.
    Mutates: nothing.
    Fails:   returns [] when no class table declares `key`.
    Errors:  none of its own; render_typeref's errors propagate.

    No data fields: the name is a label on the members it scopes, and a CONSTANT is not data.
    """
    decl = _lookup("classes", key, tables)
    if decl is None:
        return []
    subst = _subst_for(decl, args, tables, {})
    module = _key_module(key, tables)
    spelling = _decl_spelling(key[0], module, decl, subst)
    members = [
        (getattr(m, "line", 0) or 0, _ast_method(m, tables, subst))
        for m in (getattr(decl, "methods", None) or [])
        if not getattr(m, "__serde_synth__", False)
    ]
    members += [
        (getattr(op, "line", 0) or 0, _operator_fact(op, tables, subst))
        for op in (getattr(decl, "operators", None) or [])
    ]
    members.sort(key=lambda lm: lm[0])
    out = []
    for _line, m in members:
        m.declared_in = spelling
        out.append(m)
    return out


def _members_of(bare: str, key: "tuple[str, str | None]", kind: str, concrete, tables) -> tuple:
    """Does:    lists the subject's data fields and methods, per the kind rules.
    When:    compute_fields, for the subject, and for a value-class-backed primitive's backing
             class.
    Expects: bare: the bare name. key: its SymbolTables key. kind: its _kind_of answer.
             concrete: the subject TypeRef, whose `params` are the type arguments. tables: the
             SymbolTables.
    Returns: `(dataFields, methods)`: none for a primitive / enum / group; fields only for a
             struct, in declaration order; methods only for a namespace, CONVERSIONS block or
             interface; both for a class.
    Mutates: nothing.
    Fails:   returns ([], []) when the declaration the kind implies is not found.
    Errors:  none of its own; a renderer's errors propagate.
    """
    if kind in ("Primitive", "Enum", "Group"):
        return [], []
    args = list(getattr(concrete, "params", None) or [])
    if kind == "Struct":
        sdecl = _lookup("structs", key, tables)
        if sdecl is None:
            return [], []
        subst = _subst_for(sdecl, args, tables, {})
        module = _key_module(key, tables)
        spelling = _decl_spelling(bare, module, sdecl, subst)
        fields = []
        for i, f in enumerate(getattr(sdecl, "fields", None) or []):
            ff = _ast_field(f, tables, subst)
            ff.declaration_index, ff.declared_in = i, spelling
            fields.append(ff)
        return fields, []
    if kind in ("Namespace", "Conversions"):
        return [], _scope_methods(key, tables, args)
    if kind == "Interface":
        idecl = _lookup("interfaces", key, tables)
        if idecl is None:
            return [], []
        subst = _subst_for(idecl, args, tables, {})
        return [], _interface_methods(key, idecl, _key_module(key, tables), tables, subst)
    cdecl = _lookup("classes", key, tables)
    if cdecl is None:
        return [], []
    return _class_members(key, cdecl, tables, _subst_for(cdecl, args, tables, {}))


def compute_fields(concrete, static, modifier: str, tables) -> IdentityFields:
    """Does:    computes the Identity fields of an `IDENTITY(subject)` from the resolved subject
             types.
    When:    analyze/expr_typing._compute_type, typing an IdentityExpr (the result goes to
             `record`); analyze/identity_diagnostics.record_class_identities, for each object
             class's own record (`record_class`).
    Expects: concrete: the TypeRef of the most-derived visible type. static: the declared type
             at the use site, a TypeRef or None. modifier: the binding qualifier
             (modifier_of), "" for a type subject. tables: the SymbolTables, after the
             blittability pass has set `blit_of_typeref`.
    Returns: a filled IdentityFields: `name` the short form (`int32[]`, `float64[3,2]`,
             `Array[int32]`: module qualifiers dropped, the shape kept),
             `fullname` and `type` the qualified spelling, `home` the declaring module ("ENVZN"
             for a primitive, a template instance's home read from its symbol), `current_lens`
             the static type's spelling when it differs, and the kind, generic, internal,
             lenses, blittable / relocatable, cases and member facts.
    Mutates: nothing.
    Fails:   a name no table declares still yields a record: kind "Class", no members, home "".
    Errors:  none of its own; _instance_symbol's ValueError or IndexError propagates.

    Both callers pass the same type for `concrete` and `static` today, so `current_lens` is
    blank in practice.

    A template instance's subject is reported as written, from its symbol, never as the
    `_EV_I…` identifier; its members and kind still come from the instance's declaration.

    `blittable` / `relocatable` are the COPYABLE and RELOCATABLE axes of the analyzer's
    two-axis walk (blittability_diagnostics.py, the single authority), evaluated on the
    CONCRETE TypeRef: `CollisionNode[int32,int64,uint64]` is blittable while
    `CollisionNode[String,…]` is not. In the pass-unit harness, where that pass never ran,
    both read membership of the bare name in `tables.blittable_types`.

    A value-class-backed primitive (`number`, `complex`, `decimal128`) carries its backing
    class's data fields and methods (`complex` -> `real`, `imag`), each declared in the
    primitive, not in a class the developer cannot name.
    """
    cname = getattr(concrete, "name", "") or ""
    bare = _bare(cname)
    is_prim = primitives.is_primitive(bare) and "::" not in cname
    home = "" if is_prim else _module_of(cname, getattr(concrete, "namespace", None), tables)
    if not home and is_prim:
        home = "ENVZN"
    key = (bare, None) if is_prim else _key(bare, home, tables)
    # `generic` reads the subject's OWN declaration, found by its module-qualified
    # key — the bare `parametric` slot may belong to a same-named local type.
    decl = None if is_prim else _decl_of(key, tables)
    if decl is not None:
        generic = bool(getattr(decl, "type_params", None))
    else:
        # `parametric` is keyed by bare name: a dependency's key never matched it.
        generic = key[1] is None and key[0] in (getattr(tables, "parametric", None) or {})
    generic = generic or bool(getattr(concrete, "params", None))
    spelling = render_typeref(concrete, tables)[0] or bare
    # A template instance's subject arrives under the name monomorphization gave its
    # class: its symbol (`idp:Cell[ENVZN:NdArray2[float64]]`) or the `_EV_I…`
    # identifier that encodes it. IDENTITY reports the type as written, from that
    # symbol (`written_type`, the renderer `names.display` uses too): never the
    # identifier. Its members and kind still come from the instance's declaration.
    # `name` is the short form of the same type: `int32[]`, `float64[3,2]`,
    # `Array[int32]` — the module qualifiers dropped, the shape kept; `fullname` is
    # the fully qualified one.
    shown_name, shown_home = render_typeref(concrete, tables, qualified=False)[0] or bare, home
    _sym = _instance_symbol(cname, bare)
    if _sym is not None:
        shown_home = _sym.partition("[")[0].rpartition(":")[0]
    # `currentLens`: the static (declared) type the subject is viewed through, when
    # that is an ancestor rather than the subject itself — qualified, like `type`.
    current_lens = ""
    if static is not None and static is not concrete:
        static_spelling = render_typeref(static, tables)[0]
        if static_spelling and static_spelling != spelling:
            current_lens = static_spelling
    # `blittable` comes from the analyzer's two-axis walk
    # (blittability_diagnostics.py) — the single authority. Evaluate the CONCRETE
    # TypeRef, not the bare name: `CollisionNode[int32,int64,uint64]` is blittable
    # while `CollisionNode[String,…]` is not, and keying on the bare name reported
    # the declaration's UNKNOWN for every instantiation regardless of its args.
    # The COPYABLE axis is what this dev-visible attribute has always meant
    # ("can a flat byte-copy duplicate this value"); the relocatable axis is not
    # yet surfaced through IDENTITY.
    _blit_of = getattr(tables, "blit_of_typeref", None)
    if _blit_of is not None:
        _cop, _rel = _blit_of(concrete)
        blittable, relocatable = _cop is True, _rel is True
    else:  # pass-unit harness: blittability pass never ran
        blittable = bare in (getattr(tables, "blittable_types", None) or set())
        relocatable = blittable
    kind = _kind_of(bare, tables, key)
    data_fields, methods = _members_of(bare, key, kind, concrete, tables)
    # A value-class-backed primitive (`number`, `complex`, `decimal128`) is reached only
    # by its own name, so its identity reflects the backing class's data fields and
    # methods (`complex` -> `real`, `imag`) while naming the primitive. Without them
    # `IDENTITY(Complex)` would be the only way to read a `complex` back out of a
    # DataValue.
    if is_prim and primitives.is_value_class_backed(bare):
        backing = primitives.backing_class(bare) or ""
        bkey = _key(backing, "ENVZN", tables)
        if _decl_of(bkey, tables) is not None:
            from compiler.common.ast_nodes import TypeRef as _TypeRef

            data_fields, methods = _members_of(
                backing,
                bkey,
                _kind_of(backing, tables, bkey),
                _TypeRef(backing, namespace="ENVZN"),
                tables,
            )
            # ...and each member is declared in the primitive, not in a class the
            # developer cannot name
            import dataclasses as _dc

            data_fields = [_dc.replace(f, declared_in=bare) for f in data_fields]
            methods = [_dc.replace(m, declared_in=bare) for m in methods]
    return IdentityFields(
        name=shown_name,
        home=shown_home,
        fullname=spelling,
        type=spelling,
        modifier=modifier,
        kind=kind,
        generic=generic,
        internal=_internal_of(key, tables),
        current_lens=current_lens,
        lenses=_lenses_of(key, concrete, tables),
        blittable=blittable,
        relocatable=relocatable,
        cases=_cases_of(key, tables),
        data_fields=data_fields,
        methods=methods,
    )
