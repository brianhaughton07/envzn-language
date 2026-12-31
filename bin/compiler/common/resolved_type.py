# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/resolved_type.py — the canonical, frozen, fully-resolved semantic type.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# build_ir stamps a ResolvedType on every EvIR node and cxx_emit lowers it; the
# analyzer reads it too.
#
# `ResolvedType` replaces the dual-purpose `ast_nodes.TypeRef` (which is BOTH a
# parser-written syntactic annotation AND an inferred type, physically aliased).
# Here the type is:
#   • frozen + hashable  (safe to attach to every IR node and dedup)
#   • canonical          (one object per distinct semantic type)
#   • structural         (the TypeRef flag-soup — is_array / is_optional / is_sso /
#                         fixed_dims / is_reference / is_mutable_reference — is
#                         resolved ONCE into a recursive wrapper tree and the flags
#                         are dropped)
#   • total              (there is no `TypeRef("?")` UNKNOWN sentinel; build_ir
#                         FAILS with a located diagnostic before producing a
#                         ResolvedType-less node)
#
# The C++ lowering of every shape here is `cxx_emit/type_lowering.py`
# (`lower_storage` and its siblings).
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


# ── Type identity (replaces name-string lookups) ─────────────────────────────
@dataclass(frozen=True)
class TypeId:
    """Stable identity of a *named* declaration (class/interface/struct/enum/
    group/primitive/foreign-bind type). Replaces the `str` keys that index
    `SymbolTables.classes` etc. — but keyed identity, not a name, so two
    same-named types from different modules never collide.

    `module` is never left blank: a declared type carries the module named at the
    top of its file (a dep type its origin module; `namespace` is the C++
    qualifier). A type nothing declares carries a MARKER saying why
    (`MODULE_MARKERS`): `<language>` for a primitive (`name` is the canonical
    primitive name, e.g. "int32"), STATUS, void, LAMBDA and the CXX_RESERVED
    names; `<template>` for a type parameter, whatever its `GIVEN` called it;
    `FOREIGN` for a FOREIGN TYPE / FOREIGN BIND handle. `is_declared` tells a real
    module from a marker.

    IDENTITY is `(name, module)` only — `namespace` is `compare=False`.
    The namespace is the C++ *qualifier*, which is functionally derived from the
    module (a dep's types all carry that dep's namespace); it varies only in
    REPRESENTATION (None vs "" vs the real string) at the many mint sites, so
    including it in eq/hash made a qualified `CREATE mda::Foo` (namespace="mda")
    miss its own decl `TypeId` (namespace=None) — a silent universe-dict miss.
    Dropping it from eq/hash unifies them; the VALUE stays stored
    and readable for lowering (`type_lowering._cxx_name`, the codec-synth qualifiers)."""

    name: str
    namespace: str | None = field(
        default=None, compare=False
    )  # C++ qualifier (identity-EXCLUDED: not in eq/hash)
    module: str | None = None  # origin module — was SymbolTables.declared_in


# The modules of types no Envzn module declares. Bracketed (and the reserved word
# FOREIGN) so none can collide with a real module name.
LANGUAGE_MODULE = "<language>"
TEMPLATE_MODULE = "<template>"
FOREIGN_MODULE = "FOREIGN"
MODULE_MARKERS = frozenset({LANGUAGE_MODULE, TEMPLATE_MODULE, FOREIGN_MODULE})
# The kernel's module — where a value-class-backed primitive's backing class lives.
KERNEL_MODULE = "ENVZN"


def is_declared(tid: "TypeId | None") -> bool:
    """Does:    tests whether a TypeId names a type some Envzn module declares, as opposed to a
             blank module or one of the MODULE_MARKERS.
    When:    ResolvedType.__post_init__, deciding whether a type carries a `symbol`;
             common/type_resolution and analyze/templates/key, when they qualify a type by its
             module.
    Expects: tid: a TypeId, or None.
    Returns: True when `tid.module` is set and is not `<language>`, `<template>` or `FOREIGN`; False
             for None, a blank module or a marker.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tid is not None and bool(tid.module) and tid.module not in MODULE_MARKERS


class TypeKind(Enum):
    # ── nominal heads ────────────────────────────────────────────────────────
    PRIMITIVE = auto()  # int8..float64, boolean, char8/16/32, byte, opaque, int128…
    CLASS = auto()  # heap class  → _ev_unique<T> / _ev_shared<T>
    VALUE_CLASS = auto()  # DynamicString / DynamicByteBuffer → bare stack value
    INTERFACE = auto()  # → _ev_unique<Iface> (handle to impl)
    STRUCT = auto()  # → bare value
    ENUM = auto()  # → `enum class : int32_t` (integer backing)
    GROUP = auto()  # → EvGroup_<Name> / EvNumeric (std::variant)
    STATUS = auto()  # → _EvStatus
    LAMBDA = auto()  # closure value (C++ lambda)
    VOID = auto()  # void / Void / VOID
    TYPE_PARAM = auto()  # an unbound type parameter `T` inside a template body
    FOREIGN_OPAQUE = auto()  # FOREIGN_TYPE BIND opaque Name → void* newtype
    FOREIGN_CONCRETE = auto()  # FOREIGN_TYPE BIND (cpp) Name  → cpp_type*  (text on the decl)
    CXX_RESERVED = (
        auto()
    )  # _cxxmutex / _cxxcondvar / _cxxsetiter / _cxxmapiter — the C++-only reserved types
    # ── kinds the analyzer resolves ────────────────────────────────────────────
    # The default resolver read each of these as a TYPE_PARAM "by elimination";
    # strict resolution names them. None of them is a value type, so none lowers.
    NAMESPACE = auto()  # a NAMESPACE named as a type (the receiver of a static call)
    OPAQUE_DISPATCH = auto()  # the receiver of a dispatch over an opaque value; args = candidates
    UNKNOWN = auto()  # the analyzer's `?` placeholder: a type no rule could determine

    # ── structural wrappers (args[0] = the wrapped/element type) ──────────────
    ARRAY = auto()  # T[]      → ENVZN::EvArray<elem>
    FIXED_ARRAY = auto()  # T[N]     → ENVZN::EvArray<elem>          (dims carried)
    # SSO = "STARTING-SIZE OPTIMIZATION".
    #
    # NOT "single sign-on", and — the one that will actually mislead a reader
    # here — NOT C++'s "small string optimization". Both of those describe
    # something this is not, and the second describes the very thing that was
    # REMOVED: an inline buffer living inside the object. There is no inline
    # buffer. `T[N+]` IS a `T[]` whose storage
    # starts at N elements — the same type, pre-sized, NOT a different one
    # and NOT a small-buffer optimization (that was removed; the name
    # outlived it and kept implying an inline buffer that no longer
    # exists). Renamed from SBO_ARRAY for exactly that reason:
    # anything that treats this kind as distinct from ARRAY is a bug —
    # see `_ovl_key`, where keying them apart silently resolved
    # `CREATE DynamicString(.data)` to the wrong constructor.
    SSO_ARRAY = auto()  # T[N+]    → ENVZN::EvArray<elem, N>       (dims carried)
    NDARRAY = (
        auto()
    )  # T[,]/T[m,n] → ENVZN::_NdArray<elem, RANK> (runtime shape; dims length = rank)
    FIXED_NDARRAY = auto()  # T[3,4]   → ENVZN::_NdArray<elem, RANK>   (compile-time literal dims)
    OPTIONAL = auto()  # T?       → _ev_unique<T> (class, nullptr=NONE) |
    #            std::optional<T> (prim/struct) |
    #            _ev_optional_t<T> (type-param)
    REFERENCE = auto()  # REFERENCE T / MUTABLE REFERENCE T / SHARED … (ref_shape)
    PIPE_XOR = auto()  # (T | STATUS) return → std::tuple<T, _EvStatus>
    MULTI = auto()  # (T, U, …) multi-return → std::tuple<T, U, …>


class RefShape(Enum):
    """Discriminates REFERENCE kinds. NONE is used by non-reference types."""

    NONE = auto()
    IMMUT = auto()  # REFERENCE T          → `const T*`            (lang 2.0)
    MUTABLE = auto()  # MUTABLE REFERENCE T  → `T*`
    WEAK = auto()  # REFERENCE T? (1.x)   → `_ev_weak<T>`
    SHARED = auto()  # SHARED MUTABLE REFERENCE T → `_ev_shared<T>`


class ValueShape(Enum):
    """The C++ REPRESENTATION shape an expression's result value takes at its
    use site. Decided ONCE upstream (build_ir) from the node's
    `type` (kind/ref_shape) + TypeUniverse predicates + `IrCall.returns_reference`,
    and STORED on the node, so the emitter READS a value's shape instead of the
    ~40 scattered sites each re-deriving it. The object-shape adapter
    (`_emit_borrow_arg`) bridges producer-shape → consumer-required-shape; this
    field is what tells it the producer shape without guessing.

    The four shapes are exactly what `type_lowering.lower_param`/`lower_reference`
    already decide today:
      • VALUE      — a primitive / struct / value-class / enum: a bare C++ value.
      • OWNING     — a heap class/interface owned via `_ev_unique<T>`/`_ev_shared<T>`.
      • BORROW     — a read-only borrow `const T*` (immutable String/ByteBuffer
                     borrow param, an `=@` IMMUT reference, a class-shaped `T*`).
      • VALUE_REF  — a `const T&` binding to a value-class/struct (no ownership)."""

    VALUE = auto()
    OWNING = auto()
    BORROW = auto()
    VALUE_REF = auto()


class Adjective(Enum):
    """Sticky runtime adjective (was TypeRef.runtime_adjectives — a list-on-the-
    type). Frozenset so it is order-independent and hashable."""

    UNSAFE = auto()
    DIRTY = auto()
    SECRET = auto()
    ENCRYPTED = auto()


# ── fixed-array dimensions (was IntDim / ConstDim) ───────────────────────────
@dataclass(frozen=True)
class Dim:
    """One fixed-array dimension. Exactly one of `value` / `const_name` is set.
    `const_name` is a class-scope CONSTANT name (resolved against the
    TypeUniverse's class_constants at lowering); `value` is a literal int."""

    value: int | None = None
    const_name: str | None = None
    # The class that declares `const_name`: the class the type is written in,
    # which is where the analyzer looks it up (`lookup_class_constant`). Set as
    # the matching CONSTANT IrVarRef's `owner` is, so a reader keys the size by
    # `<module>::<Owner>:<NAME>` and two modules' `CAP` cannot collide (translate
    # request constant_module). An annotation, not identity: compare=False, so a
    # field type resolved without class context still equals the same type
    # resolved inside a method.
    owner: "TypeId | None" = field(default=None, compare=False)


# ── the canonical type ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class ResolvedType:
    """A fully-resolved semantic type. Construction is total: build_ir never
    produces one for an unresolved node (it raises a CES diagnostic instead),
    so there is no `?` here. Frozen + hashable → canonical & node-attachable.

    Field usage by kind:
      • nominal heads (CLASS, STRUCT, …): `decl` is the TypeId; `args` are the
        resolved type-arguments of a parametric instantiation (empty otherwise).
      • PRIMITIVE / FOREIGN_* / CXX_RESERVED: `decl` carries the identity; `args`
        empty (except CXX_RESERVED setiter/mapiter which carry element args).
      • structural wrappers (ARRAY/FIXED_ARRAY/SSO_ARRAY/OPTIONAL/REFERENCE):
        `args == (inner,)` — the wrapped element/referent type.
      • PIPE_XOR / MULTI: `args` is the ordered tuple of slot types.
      • TYPE_PARAM: `decl.name` is the parameter name (e.g. "T"); no args.
    """

    kind: TypeKind
    decl: TypeId | None = None
    args: tuple["ResolvedType", ...] = ()
    ref_shape: RefShape = RefShape.NONE  # meaningful only when kind == REFERENCE
    adjectives: frozenset[Adjective] = frozenset()
    dims: tuple[Dim, ...] = ()  # meaningful only for FIXED_ARRAY / SSO_ARRAY

    # ── the two NAMES a reader of the EvIR finds a type by ───────────────────
    # Both are DERIVED from the fields above, so `__post_init__` writes them on
    # every construction (a mint site, `dataclasses.replace` and the `.evir`
    # decoder alike) and no reader composes either for itself. Both are
    # `compare=False`, like `namespace`: they name a type, they do not identify it.
    # Unlike `blit` they travel in the sidecar — a reader of the `.evir` is
    # exactly who needs them.
    #
    # `symbol` — the type symbol of a DECLARED type (CLASS, VALUE_CLASS,
    # STRUCT, INTERFACE, ENUM, and a template instance, which is a CLASS):
    # `ENVZN:String`, `ENVZN:Array[ENVZN:String]`, the same `type-symbol` every
    # method symbol begins with (`common/method_symbol.type_symbol`). None for
    # every other kind (translate request drop_symbol, ask 5).
    symbol: str | None = field(default=None, compare=False)
    # `backing` — the kernel value class a value-class-backed primitive is laid
    # out as: `TypeId("Number", module="ENVZN")` on `number`, `Complex` on
    # `complex`, `Decimal128` on `decimal128` (translate request primitive_backing,
    # ask 2). On a runtime-extent N-D array (NDARRAY), the `NativeNdArray[<elem>]`
    # instance it is (translate request derived_e2_nd_instance); see _nd_instance.
    # None everywhere else.
    backing: TypeId | None = field(default=None, compare=False)

    # ── two-axis blittability STAMP (see evir/blittability.py) ───────────────
    # A `blittability.Blit` — trivially-COPYABLE and trivially-RELOCATABLE, the
    # two independent mechanical properties any downstream verify pass or
    # emitter decision point needs (which backing an array takes, whether a
    # borrow may be byte-moved, whether `:=` can memcpy).
    #
    # `compare=False` → EXCLUDED from eq/hash, exactly like `namespace`, so
    # stamping never perturbs canonical identity or the universe dedup. Written
    # ONCE per canonical type object by `BlitTable.classify` (through the frozen
    # wall via `object.__setattr__`); because the type is canonical, stamping
    # the object once serves every reader, so there is no need to thread the
    # verdict through the ~hundreds of ResolvedType mint sites.
    #
    # Stamped ONLY for a self-contained type (no free type params at the call).
    # `Array[T]` stamps UNKNOWN — correct and deliberate: the TEMPLATE qualifier
    # names `T`, so there is nothing to instantiate and the honest answer is
    # "undecidable here". `Array[String]` stamps decided. None = not yet asked.
    # `transient` → skipped by evir/serialize.py's reflective schema: a derived
    # cache never reaches the wire, and the schema hash stays as if this field did
    # not exist (no sidecar invalidation).
    blit: object | None = field(
        default=None, compare=False, repr=False, metadata={"transient": True}
    )

    def __post_init__(self) -> None:
        """Does:    writes the two derived names, `symbol` and `backing`, onto a newly built type.
        When:    on every construction: each mint site, `dataclasses.replace` and the `.evir`
                 decoder.
        Expects: nothing beyond the fields already set.
        Returns: nothing.
        Mutates: self.symbol: the type symbol (common/method_symbol.type_symbol) for a declared
                 CLASS, VALUE_CLASS, STRUCT, INTERFACE or ENUM, else None. self.backing: the kernel
                 value class (`TypeId(name, module="ENVZN")`) for a value-class-backed primitive;
                 the `NativeNdArray[<elem>]` instance for a runtime-extent N-D array
                 (translate/REQUEST_derived_e2_nd_instance.md); else None. Both are written through the frozen wall with `object.__setattr__`.
        Fails:   never.
        Errors:  never.
        """
        symbol = None
        backing = None
        if self.kind in _SYMBOL_KINDS and is_declared(self.decl):
            from compiler.common.method_symbol import type_symbol

            symbol = type_symbol(self)
        elif self.kind is TypeKind.PRIMITIVE and self.decl is not None:
            from compiler.common import primitives

            backing_name = primitives.backing_class(self.decl.name)
            if backing_name is not None:
                backing = TypeId(backing_name, None, KERNEL_MODULE)
        elif self.kind is TypeKind.NDARRAY and self.args:
            backing = _nd_instance(self.args[0])
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "backing", backing)

    # ── convenience accessors ─────────────────────────────────────────────────
    @property
    def nominal(self) -> TypeId:
        """Does:    returns `decl`, narrowed to a TypeId.
        When:    a reader that has already established a kind that carries a `decl`:
                 cxx_emit/type_lowering and cxx_emit/emitter/decl_method.
        Expects: nothing; self must be a nominal head, PRIMITIVE, FOREIGN_*, CXX_RESERVED or
                 TYPE_PARAM.
        Returns: the TypeId in `decl`.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when `decl` is None: a build_ir bug, never a program error.

        Per "Field usage by kind" on the class, only the structural wrappers and
        PIPE_XOR / MULTI leave `decl` None. A reader uses this instead of `decl` so the
        invariant is stated once here, not re-narrowed at every site.
        """
        assert self.decl is not None, f"ResolvedType({self.kind}) carries no decl"
        return self.decl

    # (a wrapper's single child)
    @property
    def inner(self) -> "ResolvedType":
        """Does:    returns the wrapped, element or referent type of a structural wrapper.
        When:    every pass that looks through an array, optional or reference: build_ir, verify and
                 cxx_emit alike.
        Expects: nothing; self must be ARRAY, FIXED_ARRAY, SSO_ARRAY, NDARRAY, FIXED_NDARRAY,
                 OPTIONAL or REFERENCE.
        Returns: `args[0]`.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when self is not a wrapper kind: a compiler bug, never a user error.
        """
        assert self.kind in _WRAPPER_KINDS, f"{self.kind} is not a wrapper kind"
        return self.args[0]

    @property
    def is_wrapper(self) -> bool:
        """Does:    tests whether this type is a structural wrapper.
        When:    every pass that must look through a wrapper before reading the head, and
                 auto_clone._is_owning_class, which treats a wrapper's own copy as deep.
        Expects: nothing.
        Returns: True for ARRAY, FIXED_ARRAY, SSO_ARRAY, NDARRAY, FIXED_NDARRAY, OPTIONAL and
                 REFERENCE; False for every other kind.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.kind in _WRAPPER_KINDS

    @property
    def head(self) -> "ResolvedType":
        """Does:    peels every structural wrapper down to the nominal or primitive head.
        When:    receiver-shape decisions (dot vs arrow) and overload keys, across build_ir, verify
                 and cxx_emit.
        Expects: nothing.
        Returns: the innermost non-wrapper type; self when it is not a wrapper.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        t = self
        while t.kind in _WRAPPER_KINDS:
            t = t.args[0]
        return t


# The kinds that name a declared type, and so carry a `symbol`.
_SYMBOL_KINDS = frozenset(
    {
        TypeKind.CLASS,
        TypeKind.VALUE_CLASS,
        TypeKind.STRUCT,
        TypeKind.INTERFACE,
        TypeKind.ENUM,
    }
)

_WRAPPER_KINDS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
        TypeKind.OPTIONAL,
        TypeKind.REFERENCE,
    }
)


# ── small constructors for the common primitives (build_ir convenience) ──────
def prim(name: str) -> ResolvedType:
    """Does:    builds the canonical PRIMITIVE type for a primitive name.
    When:    the INT32 / INT64 / FLOAT64 / BOOLEAN / CHAR32 constants here; build_ir's coerce_pass;
             analyze/expr_diagnostics and expr_typing.
    Expects: name: a primitive name that is ALREADY canonical; build_ir canonicalizes aliases
             through the primitives table before calling this.
    Returns: a PRIMITIVE ResolvedType whose decl is `TypeId(name, None, "<language>")`.
    Mutates: nothing.
    Fails:   never: an alias or unknown name is not checked, and yields a type that equals no
             canonical one.
    Errors:  never.
    """
    return ResolvedType(TypeKind.PRIMITIVE, TypeId(name, None, LANGUAGE_MODULE))


INT32 = prim("int32")
INT64 = prim("int64")
FLOAT64 = prim("float64")
BOOLEAN = prim("boolean")
CHAR32 = prim("char32")
VOID = ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
STATUS = ResolvedType(TypeKind.STATUS, TypeId("STATUS", None, LANGUAGE_MODULE))


def _nd_instance(elem: ResolvedType) -> TypeId:
    """Does:    names the kernel instance a runtime-extent N-D array of `elem` is:
             `ENVZN:NativeNdArray[<elem symbol>]`, as the instance class's own TypeId.
    When:    ResolvedType.__post_init__, for each NDARRAY.
    Expects: elem: the element's ResolvedType.
    Returns: the instance's TypeId: `name` is the instance's symbol, which names it in every
             module (symbol coalescing puts the template's home, the kernel, in it); `module` is
             the kernel. A module that instantiates it for itself holds the class under its own
             module, so a reader joins on `name`. An `UNSAFE` handle element is named whole
             (`UNSAFE.HANDLE`), as the analyzer names the instance.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from type_symbol propagates.
    """
    from compiler.common import primitives
    from compiler.common.method_symbol import type_symbol

    name = getattr(elem.decl, "name", "") or ""
    inner = type_symbol(elem)
    if (
        elem.kind is TypeKind.PRIMITIVE
        and name in primitives.UNSAFE_PRIMITIVE_TYPES
        and Adjective.UNSAFE in elem.adjectives
    ):
        inner = f"UNSAFE.{name}"
    return TypeId(f"{KERNEL_MODULE}:NativeNdArray[{inner}]", None, KERNEL_MODULE)


def array_of(elem: ResolvedType) -> ResolvedType:
    """Does:    builds the runtime array type `T[]` of an element type.
    When:    build_ir's lower_expr.
    Expects: elem: the element's ResolvedType.
    Returns: an ARRAY ResolvedType with `args == (elem,)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ResolvedType(TypeKind.ARRAY, args=(elem,))


def ndarray_of(elem: ResolvedType, dims) -> ResolvedType:
    """Does:    builds a dense N-dimensional array type of an element type.
    When:    common/type_resolution, resolving an N-D TypeRef; build_ir's lower_expr.
    Expects: elem: the element's ResolvedType. dims: an iterable of Dim, one per axis, so rank ==
             len(dims); `Dim(value=None)` for an axis whose extent is not a type-level fact.
    Returns: a FIXED_NDARRAY when every axis has a literal extent (`T[3,4]`), else an NDARRAY
             (`T[,]`, `T[m,n]`); `args == (elem,)` and `dims` as a tuple.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    dims = tuple(dims)
    fixed = bool(dims) and all(d.value is not None for d in dims)
    return ResolvedType(
        TypeKind.FIXED_NDARRAY if fixed else TypeKind.NDARRAY, args=(elem,), dims=dims
    )


def optional_of(inner: ResolvedType) -> ResolvedType:
    """Does:    builds the optional type `T?` of an inner type.
    When:    tests (test_evir_nodes); no caller in the compiler.
    Expects: inner: the wrapped ResolvedType.
    Returns: an OPTIONAL ResolvedType with `args == (inner,)`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ResolvedType(TypeKind.OPTIONAL, args=(inner,))


def reference_to(referent: ResolvedType, shape: RefShape) -> ResolvedType:
    """Does:    builds a REFERENCE type of a given reference shape.
    When:    build_ir's lower_expr.
    Expects: referent: the referenced ResolvedType. shape: the RefShape (IMMUT, MUTABLE, WEAK,
             SHARED).
    Returns: a REFERENCE ResolvedType with `args == (referent,)` and `ref_shape == shape`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ResolvedType(TypeKind.REFERENCE, args=(referent,), ref_shape=shape)


def is_move_only_value(t: "ResolvedType | None") -> bool:
    """Does:    tests whether a type is a move-only primitive value (`opaque`, I.D.v (c)): one
             owner, so a transfer moves it and consumes the source.
    When:    the one test the IR passes and the backend share: build_ir's normalize_arg_ops,
             cxx_emit/emitter/reference and stmt_assign.
    Expects: t: a ResolvedType, or None.
    Returns: True for a PRIMITIVE whose name `common.primitives.is_move_only` names; False for None,
             a non-primitive or a primitive with no decl.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common import primitives

    return (
        t is not None
        and t.kind is TypeKind.PRIMITIVE
        and t.decl is not None
        and primitives.is_move_only(t.decl.name)
    )
