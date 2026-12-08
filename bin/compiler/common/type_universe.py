# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/type_universe.py — the frozen, promoted SymbolTables.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# common/type_resolution builds it;
# the analyzer, build_ir and cxx_emit query it.
#
# `program.symbols` (analyze/symbols.SymbolTables) is a designed, mostly-snapshot
# type universe, but it is a *mutable accumulator* during the pipeline
# (blittable_types / cloneable_classes / unresolved_varrefs are populated AFTER
# construction). `TypeUniverse` is its frozen promotion: every closure resolved,
# nothing mutated after build_ir hands the EvIR over.
#
# The maps are keyed by `TypeId` (not name strings) so a dep `animals::Dog` and a
# local `Dog` never collide (symbols.py double-indexes by bare AND "ns::Name" —
# a workaround this keying removes).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from compiler.common import primitives as _primitives
from compiler.common.resolved_type import LANGUAGE_MODULE, ResolvedType, TypeId


# ── per-decl records (frozen projections of the AST decls) ───────────────────
# These hold ONLY what type resolution + lowering need. The full IrClass/
# IrInterface/etc. declaration nodes (with method bodies) live in nodes.py and
# are reachable from IrModule; TypeUniverse is the fast type-query index.


# The names the LANGUAGE defines rather than any module: the heads `resolve_typeref`
# classifies by name before it consults the universe (void in its three spellings,
# STATUS, LAMBDA, the categories a `WHEN … IS` tests, the UNSAFE handle primitives,
# the parametric C++ iterators), plus every primitive and CXX_RESERVED name.
# `type_id` must mint these with the same `<language>` module `resolve_typeref`
# gives them — identity is `(name, module)`, so a lookup minting `module=None`
# would miss the id the IR carries.
# `tests/test_type_id_module.py` holds the two in agreement.
# The CATEGORIES a compile-time `WHEN T IS <X>` tests (I.K.iii(b)): kinds and shapes
# of type, never a type themselves, so inside the arm T stays T.
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
WHEN_CATEGORIES = frozenset({"PRIMITIVE",       # the category `WHEN T IS PRIMITIVE` tests
                             "ARRAY", "FOREIGN_TYPE",   # the shape categories beside it
                             "VALUE CLASS",     # the kind category
                             "CLASS"})          # `WHEN T IS CLASS` tests it
# fmt: on
_LANGUAGE_HEADS = WHEN_CATEGORIES | frozenset(
    {
        "void",
        "Void",
        "VOID",
        "STATUS",
        "LAMBDA",
        "HANDLE",
        "MUTEX",
        "CONDVAR",
        "_cxxsetiter",
        "_cxxmapiter",
    }
)


def language_module_of(name: str) -> "str | None":
    """Does:    names the `<language>` module when the language itself defines `name`.
    When:    TypeUniverse.type_id, and type_resolution's declared_name_id and
             _build_type_universe, as the last fallback after `declared_in`.
    Expects: name: a bare type name.
    Returns: LANGUAGE_MODULE for a language head (_LANGUAGE_HEADS, which includes
             WHEN_CATEGORIES), a CXX_RESERVED type or a primitive; None otherwise.
    Mutates: nothing.
    Fails:   never; a name the language does not define answers None.
    Errors:  never.
    """
    if (
        name in _LANGUAGE_HEADS
        or name in _primitives.CXX_RESERVED_TYPES
        or _primitives.canonical(name) is not None
    ):
        return LANGUAGE_MODULE
    return None


@dataclass(frozen=True)
class ClassInfo:
    id: TypeId
    type_params: tuple[str, ...] = ()
    extends: TypeId | None = None
    implements: tuple[TypeId, ...] = ()
    # structural flags — first-class, queried not re-derived:
    is_abstract: bool = False
    is_singleton: bool = False
    is_hidden: bool = False
    is_shared: bool = False  # SHARED CLASS (monitor)
    is_value_class: bool = False  # DynamicString / DynamicByteBuffer / IMPLEMENTS ValueClass
    is_iterator: bool = False  # IMPLEMENTS Iterator / BidirectionalIterator / …
    is_forward_decl: bool = False  # came from a .headers file (dep) — never inline
    has_op_index: bool = False  # declares __op_index__  (was _classes_with_op_index)
    op_index_ref: bool = False  # …and its __op_index__ RETURNS a reference (mirror
    #                                accessor). A generic instantiation loses
    #                                the REFERENCE wrapper from the call-site IrIndex
    #                                type, so consumption keys off this class-level flag.
    # field name → CONSTANT literal type (for fixed-array Dim const resolution +
    # CONSTANT expression typing). Was SymbolTables.class_constants[cls].
    constants: Mapping[str, ResolvedType] = field(default_factory=dict)


@dataclass(frozen=True)
class NamespaceInfo:
    """A NAMESPACE in the type universe — its own kind, NOT a ClassInfo. A
    namespace has no instance, no inheritance, no fields-as-state: only free
    functions (resolved via the symbol tables, as for any method) and CONSTANT
    data. Held in `TypeUniverse.namespaces`, never in `classes`."""

    id: TypeId
    # field name → CONSTANT literal type (namespace constants: Math.PI, prime
    # tables, …) — the namespace analogue of ClassInfo.constants.
    constants: Mapping[str, ResolvedType] = field(default_factory=dict)


@dataclass(frozen=True)
class InterfaceInfo:
    id: TypeId
    type_params: tuple[str, ...] = ()
    # Parent interfaces — a tuple (I.K.ii(a)). Frozen node,
    # so tuple rather than list. Nothing reads this field today; it is kept
    # truthful so the universe does not quietly describe a one-parent world.
    extends: tuple[TypeId, ...] = ()


@dataclass(frozen=True)
class StructInfo:
    id: TypeId
    type_params: tuple[str, ...] = ()
    is_boundary_pod: bool = False  # used in a FOREIGN BIND signature → aggregate-init


@dataclass(frozen=True)
class EnumInfo:
    id: TypeId
    cases: tuple[str, ...] = ()
    # Per-case int ordinal, aligned with `cases`. Dev-assignable and NOT
    # necessarily sequential (`LOW = 5, MEDIUM = 15, …`) — this is the value
    # `static_cast<int32_t>(case)` yields, so reflection must carry it verbatim.
    values: tuple[int, ...] = ()


@dataclass(frozen=True)
class GroupInfo:
    id: TypeId
    members: tuple[TypeId, ...] = ()


@dataclass(frozen=True)
class ForeignTypeInfo:
    """FOREIGN_TYPE BIND opaque/concrete handle (V1 Part E)."""

    id: TypeId
    concrete: bool
    cpp_pointee: str | None = None  # verbatim C++ text of the bound type (incl. any trailing `*`)
    readable_fields: Mapping[str, str] = field(default_factory=dict)  # envzn name → C member
    # True when the bound C type is a POINTER (cpp text
    # ends with `*`, e.g. `struct addrinfo *`) — fields via `->`, `LOAD` → `T**`.
    # False for a VALUE struct (`struct stat`) — fields via `.`, `LOAD` → `T*`.
    is_pointer: bool = True
    # "scalar" | "aggregate" | "pointer" | "unknown" from the C catalog (the declaration's
    # `category`); None for opaque or with no catalog. When set to one of the first three,
    # it decides `is_pointer`.
    category: str | None = None


# ── the universe ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class TypeUniverse:
    """Frozen type universe. All closures (cloneable / blittable / shared-
    eligible) resolved; queried via the predicate methods below.

    Source → field mapping (from analyze/symbols.py and the emitter's
    __init__ re-derivations):
      classes/interfaces/structs/enums/groups  ← SymbolTables.{classes,…}
      cloneable_closure   ← SymbolTables.cloneable_classes (populate_cloneable)
      blittable           ← SymbolTables.blittable_types (blittability pass)
      shared_eligible     ← program.shared_eligible_types (shared_eligibility pass)
    """

    classes: Mapping[TypeId, ClassInfo] = field(default_factory=dict)
    namespaces: Mapping[TypeId, NamespaceInfo] = field(default_factory=dict)
    interfaces: Mapping[TypeId, InterfaceInfo] = field(default_factory=dict)
    structs: Mapping[TypeId, StructInfo] = field(default_factory=dict)
    enums: Mapping[TypeId, EnumInfo] = field(default_factory=dict)
    groups: Mapping[TypeId, GroupInfo] = field(default_factory=dict)
    foreign_types: Mapping[TypeId, ForeignTypeInfo] = field(default_factory=dict)
    # GROUPs declared inside a STRUCT or CLASS body. Kept OUT of `groups` on purpose —
    # build_ir emits such a field's type bare — and read only by strict resolution,
    # so the analyzer resolves the name instead of refusing it.
    nested_groups: frozenset[TypeId] = frozenset()

    # resolved closures (frozensets of TypeId)
    cloneable_closure: frozenset[TypeId] = frozenset()
    blittable: frozenset[TypeId] = frozenset()
    shared_eligible: frozenset[TypeId] = frozenset()

    # ── two-axis blittability, COMPUTED IN THE ANALYZER ──────────────────────
    # `blit_named(name, arg_verdicts) -> (copyable, relocatable)` re-evaluates a
    # named aggregate with its type params bound — the per-instantiation answer,
    # produced by the analyzer's field walk (analyze/blittability_diagnostics.py).
    # Carried as a CALLABLE so the EvIR side never owns a second copy of the rule:
    # the analyzer itself consults blittability (the `IS BLITTABLE` template
    # constraint, identity facts), so an independently-computed downstream answer
    # could disagree with the one that gated the constraint.
    # `blit_verdicts` is the declaration-level table (type params left as
    # stand-ins → UNKNOWN); `blit_is_heap_class` answers the storage-shape split.
    blit_named: object | None = None
    blit_is_heap_class: object | None = None
    blit_verdicts: Mapping[str, tuple] = field(default_factory=dict)
    # the ROOT module's own class + interface ids (bin's `implementing_classes`)
    # — distinct from dep/kernel classes merged into `classes`. Drives is_heap_class.
    root_classes: frozenset[TypeId] = frozenset()

    # ── PROVENANCE: bare name → the module that DECLARED it ───────────────────
    # `TypeId` has always had a `module` field and its docstring has always promised
    # "two same-named types from different modules never collide" — but NOTHING ever
    # populated it, so every TypeId was `module=None` and the promise was false. This
    # map (from SymbolTables.declared_in) is what makes it true.
    #
    # It matters the moment the `.evir` reader overlays a dependency: the kernel's
    # bodies reference 17 internal types `.headers` never DECLARES (LinkedListNode,
    # RBNode, RawThread, Xoshiro256, …), so they must be registered into the consumer's
    # universe — and an unqualified `LinkedListNode` from the kernel would be the SAME
    # dict key as a consumer's own `LinkedListNode`. Silent mis-resolution, in the very
    # structure the memory-safety walk reasons over.
    declared_in: Mapping[str, str] = field(default_factory=dict)

    # ── the module this universe's code is emitted INTO ──────────────────────
    # Set when the universe is constructed and never changed: the compiled module's
    # name, or for a template instance unit the instance's home (a copy built with
    # `dataclasses.replace`). The C++ qualifier of a type is derived from its
    # `module` against this: a type of another module is written `module::Name`, a
    # type of this one and a kernel type are written bare. TRANSIENT: an emit-time
    # setting of the compile that built this universe, so it never reaches a `.evir`
    # (the schema and its hash are unchanged, and a sidecar read back carries "").
    home_module: str = field(default="", metadata={"transient": True})

    # ── TypeId minting + name lookups — the ONLY sanctioned way ──────────────
    def type_id(self, name: str, namespace: str | None = None) -> TypeId:
        """Does:    mints the TypeId for a DECLARED type, provenance attached.
        When:    every TypeId lookup by name: build_ir (builder, type_inference, lower_expr,
                 lower_stmt, ...), cxx_emit (call_core, decl_conversions),
                 analyze (resolve_names, call_resolutions), and the *_of lookups below.
        Expects: name: a type name: bare, a fused `Mod::Host`, or a fused edge name
                 `Holds<Elem>`. namespace: an explicit module qualifier, or None.
        Returns: a TypeId. An explicit `namespace` (a module qualifier) is its module; a
                 `::` in `name` splits into the qualifying module and the bare name; either
                 way the namespace stays None, as on the declaration. Otherwise the module
                 is `declared_in` of the name, then of its head before `<`, then
                 language_module_of.
        Mutates: nothing.
        Fails:   a name no table declares gets module None, so the id matches no key and
                 a lookup with it misses.
        Errors:  never.

        Every TypeId that keys this universe is minted here. A hand-built
        `TypeId(name)` carries `module=None` and therefore does NOT match the key —
        `TypeId("Foo", None, None) != TypeId("Foo", None, "ENVZN")` — so it would MISS,
        silently. That is why callers must never construct a TypeId to look one up;
        they ask by NAME (below) and let the universe attach provenance."""
        # `or None` normalizes an EMPTY module name to "no provenance". A snippet with
        # no MODULE declaration records `declared_in[x] = ""`, and `module=""` would be
        # a DIFFERENT identity from `module=None` — a silent lookup miss.
        #
        # An EXPLICIT namespace qualifier (`dep::Type`) names the DECLARING module
        # directly, so it must win over `declared_in`'s local-first default. Identity
        # is `(name, module)` with `namespace` compare=False, so without this a
        # qualified `dep::Type` mints `module = <local>` (declared_in resolves the
        # bare name to a same-named module-local shadow) and COLLIDES
        # with the local — the `dep::` qualifier is silently dropped. When the
        # qualifier is the current module, or no shadow exists, `namespace` already
        # equals `declared_in.get(name)`, so this is a no-op there.
        if namespace:
            # `namespace` is never a copy of the module: it names a declared NAMESPACE
            # or CONVERSIONS host only, and a module qualifier names neither. The id is
            # the declaration's own.
            return TypeId(name, None, namespace)
        # A FUSED `Mod::Host` NAME carries its own qualifier — split it rather than
        # dropping it. Measured before this: 72 call sites reached the sidecar with
        # `owner.name = "AdvancedMath::SpecialFunctions"` and `module=None`, because
        # `declared_in` is keyed by BARE name and a fused string misses it, falling
        # through to "no provenance". A consumer then cannot route the callee to its
        # module, which is the whole point of TypeId's identity.
        #
        # `::` is unambiguous here: it is the MODULE qualifier by construction
        # (§I.N.d), and a NAMESPACE member is reached with `.` — reaching one with
        # `::` is E1109. So a `::` in a type NAME is always a qualifier, never part
        # of the name.
        if "::" in name:
            qual, bare = name.rsplit("::", 1)
            return TypeId(bare, None, qual)
        # A FUSED edge name (`Holds<Elem>`, the spelling an IMPLEMENTS / EXTENDS
        # edge keeps beside its resolved tree) is declared by its HEAD's
        # module: `declared_in` is keyed by bare name, so the whole string misses.
        head = name.partition("<")[0]
        return TypeId(
            name,
            namespace,
            self.declared_in.get(name) or self.declared_in.get(head) or language_module_of(name),
        )

    def class_of(self, name: str) -> "ClassInfo | None":
        """Does:    looks up a class declaration by name.
        When:    cxx_emit (expr_index_create), shape_queries and build_ir (support,
                 type_inference).
        Expects: name: a type name, in any spelling type_id accepts.
        Returns: the ClassInfo, or None when no class of that name is declared.
        Mutates: nothing.
        Fails:   answers None for an unknown name or one declared as another kind.
        Errors:  never.
        """
        return self.classes.get(self.type_id(name))

    def interface_of(self, name: str) -> "InterfaceInfo | None":
        """Does:    looks up an interface declaration by name.
        When:    nothing in the compiler today; kept beside its siblings.
        Expects: name: a type name, in any spelling type_id accepts.
        Returns: the InterfaceInfo, or None when no interface of that name is declared.
        Mutates: nothing.
        Fails:   answers None for an unknown name or one declared as another kind.
        Errors:  never.
        """
        return self.interfaces.get(self.type_id(name))

    def struct_of(self, name: str) -> "StructInfo | None":
        """Does:    looks up a struct declaration by name.
        When:    nothing in the compiler today; kept beside its siblings.
        Expects: name: a type name, in any spelling type_id accepts.
        Returns: the StructInfo, or None when no struct of that name is declared.
        Mutates: nothing.
        Fails:   answers None for an unknown name or one declared as another kind.
        Errors:  never.
        """
        return self.structs.get(self.type_id(name))

    def enum_of(self, name: str) -> "EnumInfo | None":
        """Does:    looks up an enum declaration by name.
        When:    build_ir (lower_expr), reading an enum's cases.
        Expects: name: a type name, in any spelling type_id accepts.
        Returns: the EnumInfo, or None when no enum of that name is declared.
        Mutates: nothing.
        Fails:   answers None for an unknown name or one declared as another kind.
        Errors:  never.
        """
        return self.enums.get(self.type_id(name))

    def group_of(self, name: str) -> "GroupInfo | None":
        """Does:    looks up a group declaration by name.
        When:    cxx_emit (when), reading a GROUP's members.
        Expects: name: a type name, in any spelling type_id accepts.
        Returns: the GroupInfo, or None when no group of that name is declared.
        Mutates: nothing.
        Fails:   answers None for an unknown name or one declared as another kind.
        Errors:  never.
        """
        return self.groups.get(self.type_id(name))

    # ── kind predicates (replace SymbolTables.is_class etc.) ─────────────────
    def is_class(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names a class (a value class included).
        When:    type_resolution (_resolve_head, _universe_declares) and
                 build_ir lower_stmt (_when_class_lens, _when_resolution).
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` keys `classes`; False otherwise.
        Mutates: nothing.
        Fails:   a hand-built TypeId with the wrong module misses and answers False.
        Errors:  never.
        """
        return tid in self.classes

    def is_interface(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names an interface.
        When:    type_resolution (_resolve_head, _universe_declares).
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` keys `interfaces`; False otherwise.
        Mutates: nothing.
        Fails:   a hand-built TypeId with the wrong module misses and answers False.
        Errors:  never.
        """
        return tid in self.interfaces

    def is_struct(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names a STRUCT.
        When:    type_resolution (_resolve_head, _universe_declares) and build_ir
                 normalize_arg_ops (stamp_call).
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` keys `structs`; False otherwise.
        Mutates: nothing.
        Fails:   a hand-built TypeId with the wrong module misses and answers False.
        Errors:  never.
        """
        return tid in self.structs

    def is_enum(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names an enum.
        When:    type_resolution (_resolve_head, _universe_declares) and build_ir
                 type_inference (_resolve_varref).
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` keys `enums`; False otherwise.
        Mutates: nothing.
        Fails:   a hand-built TypeId with the wrong module misses and answers False.
        Errors:  never.
        """
        return tid in self.enums

    def is_group(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names a GROUP.
        When:    type_resolution (_resolve_head, _universe_declares), build_ir
                 lower_stmt (_when_resolution) and the emitter shell (_group_is_slot_legal).
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` keys `groups`; False otherwise.
        Mutates: nothing.
        Fails:   a hand-built TypeId with the wrong module misses and answers False.
        Errors:  never.
        """
        return tid in self.groups

    # ── property predicates (drive lowering & receiver-shape decisions) ──────
    def is_value_class(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names a VALUE CLASS (stack-resident).
        When:    type_resolution (_resolve_head), cxx_emit (call_core, expr_index_create),
                 build_ir lower_stmt (_when_class_lens) and is_heap_class.
        Expects: tid: a TypeId minted by type_id.
        Returns: the class's is_value_class flag; False when `tid` is not a class.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        c = self.classes.get(tid)
        return bool(c and c.is_value_class)

    def is_singleton(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names a SINGLETON class.
        When:    analyze call_resolutions (static_call_owner), build_ir (type_inference,
                 lower_expr) and cxx_emit (call_core, expr_ref), choosing a static call.
        Expects: tid: a TypeId minted by type_id.
        Returns: the class's is_singleton flag; False when `tid` is not a class.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        c = self.classes.get(tid)
        return bool(c and c.is_singleton)

    def is_namespace(self, tid: TypeId) -> bool:
        """Does:    tells whether `tid` names a NAMESPACE host.
        When:    type_resolution (_resolve_unclassified_strictly, _universe_declares),
                 analyze call_resolutions, build_ir (type_inference, debug_dump) and
                 cxx_emit call_core, which lowers its methods to `Name::m()`.
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` keys `namespaces`; False otherwise.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        # a NAMESPACE host (static free-function methods → `Name::m()`). Its own
        # registry now — a namespace is never a ClassInfo in `classes`.
        return tid in self.namespaces

    def is_heap_class(self, tid: TypeId) -> bool:
        """Does:    tells whether T is passed and stored as the bare nominal (`const T&`)
                 rather than as an owning `_ev_unique<T>`.
        When:    value_shape.param_value_shape, lowering a plain REFERENCE param (its only
                 production caller).
        Expects: tid: a TypeId minted by type_id.
        Returns: False for a value class; True for a root-module class or interface and
                 for any id with a module (a dep or kernel class); False for an id with
                 no module.
        Mutates: nothing.
        Fails:   never; an id with module None answers False.
        Errors:  never.

        A ROOT module's own classes and interfaces answer True, and so does a dependency
        or kernel class or interface referenced bare (the wrapper collections
        Dictionary/Set/Array, the abstract `Dictionary` interface); the comments in the
        body say why. Value classes are stack-resident.
        """
        if self.is_value_class(tid):
            return False
        if tid in self.root_classes:
            return True
        # A CROSS-MODULE (dep) class is a heap class too: a plain REFERENCE param to
        # it is a bare borrow `const T&`, matching an intra-module class and the
        # REFERENCE-field/local lowering (`lower_reference`, which never consulted
        # this). Keying ONLY on `root_classes` would send a dep user class down the
        # owning-handle path (`const _ev_unique<T>&`), and the deref'd borrow arg
        # (`const T`) could not bind. `is_heap_class`'s only production caller is the
        # REFERENCE-param lowering, so this is bounded.
        # A KERNEL class is no exception. Excluding `ENVZN` here would make a kernel
        # class answer FALSE in a consumer module while answering TRUE in the kernel's
        # own build (where it is in `root_classes`) — the SAME class with two different
        # REFERENCE-param ABIs depending on who compiles it. The kernel DECLARES
        # `int32_t compareTo(const ByteBuffer* other)`; a consumer that lowered the
        # call site as `const _ev_unique<ByteBuffer>&` would pass the owning handle
        # → "no viable conversion from '_ev_unique<ByteBuffer>' to
        # 'const ByteBuffer *'". The declaration is the truth and it is the same for
        # root and dep, so this predicate must be too.
        return tid.module is not None

    def is_shared_eligible(self, tid: TypeId) -> bool:
        """Does:    tells whether an owning handle to T is `_ev_shared<T>` rather than
                 `_ev_unique<T>`.
        When:    cxx_emit type_lowering (_owning_handle) and expr_index_create, at every
                 owning-handle site; analyze concurrent_scope_diagnostics (_synchronized).
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` is in `shared_eligible` or its ClassInfo is SHARED;
                 False otherwise.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        # decides _ev_shared<T> vs _ev_unique<T> at every owning-handle site.
        # EVERY `SHARED CLASS` is co-owned: its owner
        # is the first strong count, and each SHARED MUTABLE REFERENCE holder
        # shares it. The per-class `is_shared` marker rides in `.headers`, so a
        # dependency's SHARED CLASS (kernel Channel in a downstream module)
        # answers the same as a local one — a type's ABI never depends on who is
        # looking at it.
        if tid in self.shared_eligible:
            return True
        ci = self.classes.get(tid)
        return bool(ci is not None and getattr(ci, "is_shared", False))

    def is_blittable(self, tid: TypeId) -> bool:
        """Does:    tells whether T is in the resolved blittable closure.
        When:    build_ir support (_container_kind), and the emitter shell and kernel_emit,
                 which hand it to blittable_traits.is_trait_eligible.
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` is in `blittable`; False otherwise.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        # _ValueArray<T> vs _ObjectArray<T> backing — though V2.0 defers the
        # split to clang's ev_is_blittable_v<T>; carried for diagnostics
        return tid in self.blittable

    def is_cloneable(self, tid: TypeId) -> bool:
        """Does:    tells whether T is in the resolved cloneable closure.
        When:    cxx_emit decl_interface_enum (emit_interface), as it emits an interface's
                 clone() prototypes.
        Expects: tid: a TypeId minted by type_id.
        Returns: True when `tid` is in `cloneable_closure`; False otherwise.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        return tid in self.cloneable_closure

    def type_params_of(self, tid: TypeId) -> tuple[str, ...]:
        """Does:    lists the type parameters a class, interface or struct declares.
        When:    is_parametric; no other caller in the compiler.
        Expects: tid: a TypeId minted by type_id.
        Returns: the type parameter names from the first of classes, interfaces, structs
                 that holds `tid`; () when none does or it declares none.
        Mutates: nothing.
        Fails:   never; an unknown id answers ().
        Errors:  never.
        """
        for table in (self.classes, self.interfaces, self.structs):
            info = table.get(tid)
            if info is not None:
                return getattr(info, "type_params", ())
        return ()

    def is_parametric(self, tid: TypeId) -> bool:
        """Does:    tells whether a class, interface or struct declares type parameters.
        When:    the emitter shell (_group_is_slot_legal), checking a GROUP's members.
        Expects: tid: a TypeId minted by type_id.
        Returns: True when type_params_of is non-empty; False otherwise.
        Mutates: nothing.
        Fails:   never; an unknown id answers False.
        Errors:  never.
        """
        return bool(self.type_params_of(tid))
