# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/primitives.py — Envzn primitive type registry
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.primitives
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Single source of truth for every Envzn primitive type — canonical name,
#   C++ lowering, kind, bit width, accepted aliases, induced C++ headers,
#   and active-vs-reserved state. Replaces the scattered `_type_aliases`,
#   `_ARITHMETIC_PRIMITIVE_NAMES`, and `BAKED_GROUP_MEMBERS` fragments that
#   previously had to be kept in lockstep across emitter / parser /
#   analyzer / module driver.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   The table is a tuple of `Primitive` dataclasses (`PRIMITIVES`). Active
#   entries lower to a real C++ name and are usable in source; reserved
#   entries protect a name from user collision but raise a clean diagnostic
#   if used as a type until their semantics ship.
#
#   Two index tables (`_BY_NAME`, `_BY_CPP`) and the frozenset
#   `_RESERVED_NAMES` are built once at module load after a `_validate()`
#   self-consistency sweep. Consumers reach the table only through the
#   public-API helpers at the bottom of the file — never by touching the
#   dicts directly.
#
#   Adding a new primitive is a one-row append to `PRIMITIVES`. No edit to
#   `ENVZN.hpp` is required; the compiler is the sole authority. `opaque`
#   (V1 Part G) is the lone exception — it requires a kernel-side
#   companion struct in `EV_opaque.hpp`. `void` / `Void` / `VOID` are
#   intentionally NOT in this table — they are return-shape syntax
#   (`RETURNS VOID`), not declarable type primitives.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   Active kinds: signed_int, unsigned_int, float, boolean, char, byte,
#   binary, opaque. Reserved kinds: complex_int, complex_float, decimal,
#   arbitrary_int, rational, bit, reserved_marker. `signed_int` /
#   `unsigned_int` are reused for the reserved 128-bit variants so future
#   activation slots cleanly into the same kind.
#
#   `_ACTIVE_ARITHMETIC_KINDS` enumerates the kinds eligible for operator
#   dispatch through the direct-C++-operator emit path (vs. operator-
#   method-call lowering).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   Dataclass + data
#     Primitive                       — name / cpp / kind / bit_width /
#                                       aliases / headers / state
#     PRIMITIVES                      — tuple of all primitive definitions
#
#   Module-level startup
#     _validate()                     — self-consistency check (fail-fast)
#     _BY_NAME, _BY_CPP               — index tables built after validation
#     _RESERVED_NAMES                 — frozenset of every name owned by
#                                       the table (canonicals + aliases)
#
#   Public API
#     is_primitive(name)              — any state, canonical or alias
#     is_active(name)                 — active (lowerable) only
#     is_reserved(name)               — reserved state only
#     is_arithmetic(name)             — active + arithmetic-eligible kind
#     canonical(name)                 — alias → canonical name
#     get(name)                       — name → Primitive entry
#     lower(name)                     — name → C++ type string
#     from_cpp(cpp)                   — reverse lookup, C++ → Primitive
#     headers_for(name)               — C++ headers induced by `name`
#     all_active()                    — every active primitive, table order
#     all_reserved()                  — every reserved primitive
#     all_active_cpp_headers()        — union of headers from active set
#     reserved_names()                — frozenset of every owned name
# ─────────────────────────────────────────────────────────────────────────────
"""
Canonical primitive type table for the Envzn compiler.

Single source of truth for every Envzn primitive: canonical name, C++
lowering, kind, bit width, accepted aliases, induced C++ headers, and
state (active vs reserved). Replaces the scattered `_type_aliases`,
`_ARITHMETIC_PRIMITIVE_NAMES`, and `BAKED_GROUP_MEMBERS` fragments that
previously had to be kept in lockstep across emitter / parser / analyzer
/ module driver.

Consumers reach the table only through the public API at the bottom of
this file (`is_primitive`, `canonical`, `lower`, `get`, `from_cpp`,
`is_arithmetic`, `is_active`, `is_reserved`, `headers_for`,
`all_active`, `all_reserved`, `all_active_cpp_headers`,
`reserved_names`).

Design notes:

  * Active primitives lower to a real C++ name and are usable in source.
  * Reserved primitives have their names protected (cannot be used as
    user identifiers / class names) but produce a clean diagnostic if
    referenced as a type until their semantics ship.
  * Adding a new primitive is a one-row addition here. No edit to
    `ENVZN.hpp` is required — the compiler is the sole authority.

`void` / `Void` / `VOID` are intentionally NOT in this table — they are
return-shape syntax (`RETURNS VOID`), not declarable type primitives.
A separate reserved-name path handles them.
"""

from dataclasses import dataclass


# ── Kind taxonomy ─────────────────────────────────────────────────────────
#
#   active kinds:
#     signed_int        int8 / int16 / int32 / int64
#     unsigned_int      uint8 / uint16 / uint32 / uint64
#     float             float32 / float64
#     boolean           boolean
#     char              char
#     byte              byte         (8-bit unsigned, distinct from uint8 only by intent)
#     binary            binary       (Bug #56 — opaque-byte sibling of char)
#     c_abi             C.size_t / C.ssize_t / C.long / C.unsignedLong
#                       (boundary-only; verbatim C spellings — FOREIGN decls only)
#
#   reserved kinds (no lowering yet):
#     complex_int       complex_int32
#     complex_float     complex_float32 / complex_float64
#     decimal           decimal128
#     arbitrary_int     bigint
#     rational          rational
#     bit               bit
#     reserved_marker   complex                  (bare placeholder; not a usable type)
#
#   `signed_int` / `unsigned_int` are reused for the reserved 128-bit
#   variants so that future activation slots cleanly into the same kind.


_ACTIVE_ARITHMETIC_KINDS: frozenset[str] = frozenset(
    {
        "signed_int",
        "unsigned_int",
        "float",
        "complex_int",
        "complex_float",
        "decimal",
        "arbitrary_int",
        "rational",
    }
)


@dataclass(frozen=True)
class Primitive:
    name: str  # canonical Envzn name
    cpp: str | None  # C++ lowering (None for reserved)
    kind: str  # see taxonomy above
    bit_width: int | None  # None for non-numeric / arbitrary-precision
    aliases: tuple[str, ...] = ()  # alternative Envzn names accepted in source
    headers: tuple[str, ...] = ()  # C++ headers required by the lowering
    state: str = "active"  # "active" | "reserved"
    # The kernel value class that backs a value-class-backed primitive (`number`
    # -> `Number`), by its Envzn name. Stated, not read off `cpp`: that column is
    # the C++ lowering, and the class sharing its spelling is a coincidence no
    # reader should lean on (translate request primitive_backing, Brian's ruling
    # 2026-10-21). None for every other primitive.
    backing_class: str | None = None


# ── The table ─────────────────────────────────────────────────────────────

PRIMITIVES: tuple[Primitive, ...] = (
    # ── Active integer primitives ────────────────────────────────────────
    Primitive("int8", "int8_t", "signed_int", 8, ("i8",), ("<cstdint>",)),
    Primitive("int16", "int16_t", "signed_int", 16, ("i16",), ("<cstdint>",)),
    # `int` / `integer` name the DEFAULT integer, and the default is 64-bit as of
    # 2026-08-25 (Brian). They aliased int32 until then, which made the friendliest
    # spelling in the language the one that could not hold a `.length` — the
    # opposite of what an unqualified name should mean. A narrower width is still
    # available, but it must now be asked for: `int32` names itself.
    Primitive("int32", "int32_t", "signed_int", 32, ("i32",), ("<cstdint>",)),
    Primitive("int64", "int64_t", "signed_int", 64, ("integer", "int", "i64"), ("<cstdint>",)),
    Primitive("uint8", "uint8_t", "unsigned_int", 8, ("u8",), ("<cstdint>",)),
    Primitive("uint16", "uint16_t", "unsigned_int", 16, ("u16",), ("<cstdint>",)),
    Primitive("uint32", "uint32_t", "unsigned_int", 32, ("u32",), ("<cstdint>",)),
    Primitive(
        "uint64",
        "uint64_t",
        "unsigned_int",
        64,
        (
            "uint",
            "u64",
        ),
        ("<cstdint>",),
    ),
    # ── Active float primitives ──────────────────────────────────────────
    Primitive("float32", "float", "float", 32, ("float", "f32"), ()),
    Primitive("float64", "double", "float", 64, ("f64",), ()),
    # ── Active special primitives ────────────────────────────────────────
    Primitive("boolean", "bool", "boolean", None, (), ()),
    Primitive("char8", "char8_t", "char", 8, ("c8",), ()),
    Primitive("char16", "char16_t", "char", 16, ("c16",), ()),
    Primitive("char32", "char32_t", "char", 32, ("char", "character", "c32"), ()),
    # bit_width 8, not None (2026-08-24). Both lower to `uint8_t` and both have
    # always been 8-bit unsigned — `int_range` returns 0..255 for them. The `None`
    # made every width-based rule silently skip them: `widens_to` bails at its
    # width guard, so a `binary` out of `ByteBuffer.at()` could not reach a
    # `uint32` even though nothing is lost, and `_narrowing_is_provably_safe`
    # refused to reason about a masked value landing in one. Their `kind` still
    # keeps them distinct where that matters (they are not `unsigned_int`, so the
    # decimal-approx set and the sign-family rules are unaffected).
    Primitive("binary", "binary", "binary", 8, (), ("<cstdint>",)),
    # ── Active type-erasure primitive (V1 Part G) ────────────────────────
    # `opaque` is backed by the kernel `PRIMITIVE Opaque` (opaque.ev: a kind and
    # a union), as `number` is by `Number` — but it stays MOVE-ONLY (is_move_only),
    # so it is not among the copy-by-value backings (value_class_backing_names).
    # Formatter/opaque plan Phase 5; the hand-written `_Opaque` of EV_opaque.hpp
    # is retired.
    Primitive("opaque", "Opaque", "opaque", None, (), (), backing_class="Opaque"),
    # ── Active value-class-backed numeric (V1 Part D — number/complex) ────
    # `number` is a primitive in the type system backed by the compiler-known
    # `Number` value-class (a pure-Envzn PRIMITIVE block over the Stage-0
    # UNION; emitted, never dev-instantiated). The constitution naming split
    # is kept (2026-06-23): lowercase surface name `number`, value-class
    # `Number`; `number` lowers to `Number`. Its own `kind="number"` keeps it
    # OUT of the shared int/float kinds — so it does not silently inherit
    # built-in Comparable/Hashable (it is Equatable-only; see the design doc).
    # Copy-by-value `value-class` semantics — NOT added to `is_move_only()`.
    Primitive("number", "Number", "number", None, (), (), backing_class="Number"),
    # ── Reserved (V1 Part D / Ring 1 — semantics TBD) ────────────────────
    # `complex` (V1 Part D, Stage 2) — a pair of `number`s, backed by the kernel
    # value-class `Complex` (Complex.ev). Copy-by-value; never dev-instantiated.
    Primitive(
        "complex", "Complex", "complex", None, (), (), state="active", backing_class="Complex"
    ),
    # The fixed-primitive complex_* names are RETIRED in favour of the single
    # `complex` (constitution I.D.i(g) / IV.B) — kept `state="reserved"` only so the
    # names are rejected (E2009 "reserved"), not silently reusable or held open for
    # a future typed-complex family.
    Primitive("complex_int32", None, "complex_int", 32, (), ("<complex>",), state="reserved"),
    Primitive("complex_float32", None, "complex_float", 32, (), ("<complex>",), state="reserved"),
    Primitive("complex_float64", None, "complex_float", 64, (), ("<complex>",), state="reserved"),
    # `decimal128` (V1 — promoted from reserved 2026-06-28, DESIGN_QUEUE #40) — an
    # IEEE 754-2008 exact base-10 primitive backed by the kernel value-class
    # `Decimal128` (Decimal128.ev): {int128 coefficient; int32 exponent}, value =
    # coefficient × 10^exponent. Value-class-backed (carries methods) like number,
    # but — unlike number — exact & cohort-normalized, so it IS Comparable+Hashable
    # (a valid Dictionary/Set key + SortedList element). See decimal128-design.md.
    # decimal alias added 9-10-26
    Primitive(
        "decimal128",
        "Decimal128",
        "decimal",
        128,
        ("decimal",),
        (),
        state="active",
        backing_class="Decimal128",
    ),
    # ── Active 128-bit integers (V1 — promoted from reserved 2026-06-02) ──
    # No `headers`: `__int128` / `unsigned __int128` are clang/gcc built-ins
    # (gated on __SIZEOF_INT128__), NOT declared in <cstdint>.
    Primitive("int128", "__int128", "signed_int", 128, ("i128",), (), state="active"),
    Primitive("uint128", "unsigned __int128", "unsigned_int", 128, ("u128",), (), state="active"),
    # ── Active C-ABI boundary types (FOREIGN declarations ONLY) ──────────
    # Four ATOMIC reserved words that happen to contain a dot. `C` is NOT a
    # namespace (Brian, 2026-08-06) — the lexer fuses `C` + `.` + an exact tail
    # into ONE keyword token, and any other `C.<word>` falls through untouched
    # (so `CLASS C` keeps working).
    #
    # WHY they exist: Envzn's fixed-width primitives lower to <cstdint> types.
    # On LP64, `size_t` is `unsigned long` while `uint64_t` is `unsigned long
    # long` (Darwin) — same width, DIFFERENT TYPE, and C++ refuses to convert
    # between pointers to them. So `size_t *` cannot be spelled with any
    # fixed-width primitive. Worse, which one "works" FLIPS by platform: on
    # Linux `uint64_t` IS `unsigned long`, so a broken binding compiles there
    # and fails on macOS. Naming the C type makes it correct by construction
    # everywhere. Proven by probes/cryptoExp/{c3hmac,c4sign,c5csize}.
    #
    # `kind="c_abi"` is in _FOREIGN_PRIMITIVE_KINDS ONLY — deliberately absent
    # from _ACTIVE_ARITHMETIC_KINDS and _NUMERIC_KINDS, so these carry no
    # arithmetic, no ordering, no `Numeric` membership. They have no guaranteed
    # width; that is their contract, not an oversight.
    Primitive("C.size_t", "size_t", "c_abi", None, (), ("<cstddef>",)),
    Primitive("C.ssize_t", "ssize_t", "c_abi", None, (), ("<sys/types.h>",)),
    Primitive("C.long", "long", "c_abi", None, (), ()),
    Primitive("C.unsignedLong", "unsigned long", "c_abi", None, (), ()),
    # `mode_t` (Brian, 2026-10-20, for chmod): `unsigned short` on Darwin, `unsigned
    # int` on Linux, so no fixed-width primitive matches it on both targets. A FOREIGN
    # BIND names the type its C declaration names (c-signature-catalog-design.md §5).
    Primitive("C.mode_t", "mode_t", "c_abi", None, (), ("<sys/types.h>",)),
    # ── Reserved (speculative — easier to drop later than add later) ─────
    Primitive("bigint", None, "arbitrary_int", None, (), (), state="reserved"),
    Primitive("rational", None, "rational", None, (), (), state="reserved"),
    Primitive("bit", None, "bit", 1, (), (), state="reserved"),
)


# ── Self-consistency check (runs on import; fail-fast) ────────────────────


def _validate() -> None:
    """Does:    checks the PRIMITIVES table for self-consistency and stops the import at the first
             inconsistency.
    When:    once, at module load, before `_BY_NAME`, `_BY_CPP` and `_RESERVED_NAMES` are built from
             the table.
    Expects: nothing; it reads PRIMITIVES.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never; every inconsistency raises.
    Errors:  AssertionError when two entries share a canonical name, an active entry has no C++
             lowering, a reserved entry declares one, a state is neither "active" nor "reserved", or
             an alias collides with a canonical name or with another entry's alias: a compiler bug
             in the table, never a user error. The import of this module fails with it.
    """
    canonicals: set[str] = set()
    alias_owners: dict[str, str] = {}
    for p in PRIMITIVES:
        if p.name in canonicals:
            raise AssertionError(f"primitives.py: duplicate canonical name {p.name!r}")
        canonicals.add(p.name)
        if p.state == "active" and p.cpp is None:
            raise AssertionError(f"primitives.py: active primitive {p.name!r} has no C++ lowering")
        if p.state == "reserved" and p.cpp is not None:
            raise AssertionError(
                f"primitives.py: reserved primitive {p.name!r} must not "
                f"declare a C++ lowering yet (got {p.cpp!r})"
            )
        if p.state not in ("active", "reserved"):
            raise AssertionError(f"primitives.py: {p.name!r} has unknown state {p.state!r}")
        for a in p.aliases:
            if a in canonicals:
                raise AssertionError(
                    f"primitives.py: alias {a!r} on {p.name!r} collides with a canonical name"
                )
            if a in alias_owners:
                raise AssertionError(
                    f"primitives.py: alias {a!r} on {p.name!r} also declared on {alias_owners[a]!r}"
                )
            alias_owners[a] = p.name
    # Second sweep: aliases must not shadow any other primitive's canonical.
    for a, owner in alias_owners.items():
        if a in canonicals:
            raise AssertionError(
                f"primitives.py: alias {a!r} on {owner!r} collides with a canonical name"
            )


_validate()


# ── Index tables (built once after validation) ────────────────────────────

_BY_NAME: dict[str, Primitive] = {}
for _p in PRIMITIVES:
    _BY_NAME[_p.name] = _p
    for _a in _p.aliases:
        _BY_NAME[_a] = _p

# Reverse-lookup uses first-wins: when several Envzn primitives share a
# C++ lowering (e.g. `uint8`, `byte`, and `binary` all lower to `uint8_t`),
# the entry earliest in `PRIMITIVES` is the "primary" interpretation
# returned by `from_cpp` — typically the most general numeric reading.
_BY_CPP: dict[str, Primitive] = {}
for _p in PRIMITIVES:
    if _p.cpp is not None and _p.cpp not in _BY_CPP:
        _BY_CPP[_p.cpp] = _p

_RESERVED_NAMES: frozenset[str] = frozenset(
    {p.name for p in PRIMITIVES} | {a for p in PRIMITIVES for a in p.aliases}
)


# ── Public API ────────────────────────────────────────────────────────────


def is_primitive(name: str) -> bool:
    """Does:    tests whether `name` names a primitive, canonical or alias, active or reserved.
    When:    wherever a pass asks whether a type name is a primitive: is_builtin_type_name here,
             analyze/templates/substitute, template_qualifier_diagnostics, expr_diagnostics,
             expr_typing, cross_module_diagnostics, common/identity_facts, cxx_emit/emitter/when.
    Expects: name: an Envzn type spelling.
    Returns: True when the table owns the name; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return name in _BY_NAME


def is_active(name: "str | None") -> bool:
    """Does:    tests whether `name` resolves to an active (lowerable) primitive.
    When:    analyzer checks that treat a primitive differently from a class: expr_diagnostics,
             analyze/support, serde_diagnostics, multi_return_diagnostics.
    Expects: name: an Envzn type spelling, canonical or alias, or None.
    Returns: True for an active primitive; False for a reserved one, for a name that is not a
             primitive, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An absent name resolves to nothing, so it is not active: stated here rather than left
    to the dict lookup, which is keyed by `str`.
    """
    if name is None:
        return False
    p = _BY_NAME.get(name)
    return bool(p and p.state == "active")


def is_reserved(name: "str | None") -> bool:
    """Does:    tests whether `name` resolves to a reserved-state primitive.
    When:    tests (test_number, test_complex); no caller in the compiler.
    Expects: name: an Envzn type spelling, canonical or alias, or None.
    Returns: True for a reserved primitive; False for an active one, for a name that is not a
             primitive, and for None (see `is_active`).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if name is None:
        return False
    p = _BY_NAME.get(name)
    return bool(p and p.state == "reserved")


def names_of_kind(*kinds: str) -> frozenset:
    """Does:    lists every active primitive whose `kind` is one of `kinds`.
    When:    wherever the compiler asks which primitives are integers, floats or chars:
             analyze/expr_typing, expr_diagnostics, foreign_bind_diagnostics, serde_diagnostics,
             evir/build_ir/codec_synthesis, cxx_emit/emitter/support, and pod_primitive_names and
             _ffi_buffer_elems here.
    Expects: kinds: registry kind strings: `signed_int`, `unsigned_int`, `float`, `char`, `binary`,
             `boolean`, `decimal`, `complex`, `number`, `opaque`, `c_abi`.
    Returns: a frozenset of canonical names; empty when no active primitive has any of the kinds.
    Mutates: nothing.
    Fails:   an unknown kind matches nothing and is not reported.
    Errors:  never.

    THE ONE PLACE a "which primitives are integers / floats / chars" question is
    answered. Six compiler sites hand-listed these instead, and one had drifted:
    `foreign_bind_diagnostics._INT_TYPES` still named eight integers on
    2026-09-15, three months after `int128`/`uint128` graduated to V1
    (2026-06-02), so an FFI bind over a 128-bit integer was not recognised as an
    integer at all.

    Deriving means the next primitive to arrive is picked up by every caller on
    the day it is declared, which is the property a list cannot have.
    """
    return frozenset(p.name for p in all_active() if p.kind in kinds)


INT_KINDS = ("signed_int", "unsigned_int")


def pod_primitive_names() -> frozenset:
    """Does:    lists the primitives that are POD scalars: trivially copyable, so a STRUCT made only
             of them stays memcpy-able and emits as a plain aggregate.
    When:    cxx_emit/kernel_emit and cxx_emit/kernel_headers, laying out a STRUCT;
             analyze/loop_elision.
    Expects: nothing.
    Returns: a frozenset of the canonical names of every active integer, float, char, `binary` and
             `boolean` primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    THE SINGLE SOURCE. This was a hand-written frozenset duplicated verbatim in
    two emit-side modules (`cxx_emit/kernel_emit.py` and a second one since retired),
    kept in sync by hand; both copies carried `char`, which is not a primitive (the
    characters are char8/char16/char32), and both missed int128/uint128 (`__int128` is a
    POD scalar). Excluded by construction: the reserved kinds, which have no lowering,
    and `opaque`/`number`/`complex`, which are class-backed.
    """
    return names_of_kind(*INT_KINDS, "float", "char", "binary", "boolean")


def is_value_class_backed(name: "str | None") -> bool:
    """Does:    tests whether `name` is a primitive backed by a compiler-known Envzn value class,
             and so, unlike a bare scalar primitive, carries methods, operators and fields.
    When:    exempting these from the "primitives carry no methods/fields" guards (E2023/E2024) and
             routing member access through the backing class: analyze/expr_diagnostics, expr_typing,
             evir/build_ir lower_expr, type_inference and normalize_storage_cells, evir/arg_ops.
    Expects: name: an Envzn type spelling, canonical or alias, or None.
    Returns: True for an active `number` (-> `Number`), `complex` (-> `Complex`), `decimal128` (->
             `Decimal128`) or `opaque` (-> `Opaque`); False for every other name and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    This is the sanctioned exception in the design. `decimal128` is value-class-backed
    (it carries methods), but it is NOT excluded from Hashable/Comparable the way
    number/complex are (it is exact + cohort-normalized); see
    template_qualifier_diagnostics.py. `opaque` is here but stays move-only, so it is
    not in `value_class_backing_names`.
    """
    if name is None:
        return False
    p = _BY_NAME.get(name)
    # `opaque` is backed by `Opaque` too (its fields and methods are the backing's),
    # but stays move-only — so it is here and NOT in value_class_backing_names.
    return bool(p and p.state == "active" and p.kind in ("number", "complex", "decimal", "opaque"))


def backing_class(name: "str | None") -> "str | None":
    """Does:    names the kernel value class that backs the primitive `name` (`number` -> `Number`).
    When:    common/resolved_type, common/identity_facts, analyze/access_proofs, reference_checker,
             union_diagnostics, unsafe_access_diagnostics, analyze/templates/methods.
    Expects: name: an Envzn type spelling, or None or "". An alias resolves through `canonical`
             first.
    Returns: the backing class's Envzn name (`Number`, `Complex`, `Decimal128`, `Opaque`); None when
             `name` is empty, is not a primitive, is reserved, or is a primitive with no backing
             class.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    p = _BY_NAME.get(canonical(name) or "") if name else None
    return p.backing_class if p is not None and p.state == "active" else None


# The backing classes of the native arrays (native-array-primitive-design §19):
# `T[]` is `NativeArray[T]` and `T[,]` is `NativeNdArray[T]`, by-value move-only
# value classes. A method returning one returns it BY VALUE, as `complex` is, not
# through the class-shaped `T*` convention (evir/shape_queries.is_class_shaped).
ARRAY_BACKING_CLASSES = frozenset({"NativeArray", "NativeNdArray"})


def value_class_backing_names() -> frozenset[str]:
    """Does:    lists the C++ class names that back a copy-by-value, value-class-backed primitive.
    When:    flagging those classes as value classes in a TypeUniverse: common/type_resolution,
             analyze/undefined_type_diagnostics, cross_module_diagnostics, cxx_emit/kernel_emit,
             cxx_emit/emitter decl_class and call_core.
    Expects: nothing.
    Returns: a frozenset of the `cpp` lowering of every active primitive of kind `number`, `complex`
             or `decimal`: `Number`, `Complex`, `Decimal128`. `Opaque` is left out because `opaque`
             is move-only.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    These classes ARE value-classes (copy-by-value, never owning-handle-wrapped) by
    design. Flag them so in any TypeUniverse, including a downstream MODULE build where
    the class arrives as a kernel DEPENDENCY (and the source `is_primitive` flag may not
    survive).
    """
    return frozenset(
        p.cpp
        for p in PRIMITIVES
        if p.state == "active" and p.kind in ("number", "complex", "decimal") and p.cpp
    )


def is_arithmetic(name: str) -> bool:
    """Does:    tests whether `name` is an active primitive eligible for arithmetic-style operator
             dispatch: the operators emit directly as the C++ operator, bypassing
             operator-method-call lowering.
    When:    no caller in the compiler or its tests; part of this module's public API.
    Expects: name: an Envzn type spelling, canonical or alias.
    Returns: True for an active primitive whose kind is in `_ACTIVE_ARITHMETIC_KINDS`; False
             otherwise. A reserved primitive answers False until its semantics ship.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    p = _BY_NAME.get(name)
    return bool(p and p.state == "active" and p.kind in _ACTIVE_ARITHMETIC_KINDS)


def smallest_unsigned_for(bits: int) -> str:
    """Does:    names the narrowest unsigned primitive that holds `bits` bits.
    When:    typing a HEX or BINARY literal by smallest fit: common/literal_types and
             analyze/expr_typing.
    Expects: bits: the number of bits the literal's spelling states.
    Returns: "uint8", "uint16", "uint32", "uint64" or "uint128".
    Mutates: nothing.
    Fails:   a count over 128 still answers "uint128", which cannot hold it.
    Errors:  never.

    Backs smallest-fit typing of a HEX or BINARY literal (2026-08-25). Those two
    spellings ARE a statement about width: `0x3F` says "six bits", `0x0A` says
    "one byte", so forcing them into int32 is the compiler overriding the thing
    the developer wrote. A DECIMAL literal makes no such claim and keeps the
    default integer type instead.

    Unsigned because a bit-spelling denotes a bit pattern, not a signed quantity:
    `0xFF` is 255, never -1.
    """
    for name in ("uint8", "uint16", "uint32", "uint64", "uint128"):
        p = _BY_NAME.get(name)
        if p is not None and p.bit_width is not None and bits <= p.bit_width:
            return name
    return "uint128"


ENUM_BACKINGS = ("int8", "int16", "int32", "int64")


def enum_backing(values) -> "str | None":
    """Does:    picks the integer an enum is backed by: the narrowest SIGNED width that holds every
             case's value (I.K.viii(b), Brian 2026-11-29).
    When:    analyze/expr_typing, typing an enum value, and evir/build_ir/builder, lowering an enum.
    Expects: values: the cases' integer values, any iterable, or None.
    Returns: "int8", "int16", "int32" or "int64"; "int8" for an enum with no cases.
    Mutates: nothing.
    Fails:   returns None when some value lies outside `int64`, which the parser refuses (E1021).
    Errors:  never.

    Signed always, so a negative case is legal and no signedness is chosen: `= 200`
    backs as `int16`, not `uint8`.
    """
    values = tuple(values or ())
    for name in ENUM_BACKINGS:
        low, high = int_range(_BY_NAME[name])
        if all(low <= v <= high for v in values):
            return name
    return None


def smallest_char_for(codepoint: int) -> str:
    """Does:    names the narrowest char primitive that holds `codepoint` AS A WHOLE.
    When:    typing a char literal: common/literal_types, analyze/primitive_proofs,
             octet_diagnostics, expr_diagnostics.
    Expects: codepoint: an integer code point.
    Returns: "char8" for 0..0x7F; "char16" for up to 0xFFFF, surrogates excluded; "char32" for
             everything else, lone surrogates and negative values included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The char sibling of `smallest_unsigned_for`, and deliberately NOT the same
    test. That one asks how many BITS a spelling wrote; this one asks what the
    code point IS, because `char8` and `char16` are UTF-8 and UTF-16 CODE UNITS,
    not small integers. U+00E7 is 231 and fits in eight bits, but its UTF-8 form
    is two bytes (0xC3 0xA7), so it does not fit ONE char8. Reading this ladder
    as a bit-width test is exactly the wrong answer, and the boundary is 0x7F,
    not 0xFF.

    The ranges are the ones `char32 AS char8` / `char32 AS char16` already
    enforce at conversion (docs/CONVERSIONS.md):

        cp <= 0x7F                          -> char8    ('a')
        cp <= 0xFFFF, excluding surrogates  -> char16    (U+00E7)
        otherwise                           -> char32    (astral)

    A lone surrogate (U+D800..U+DFFF) is not a scalar value and never rides in a
    char16 on its own, so it falls through to char32 with the astral planes.
    """
    if 0 <= codepoint <= 0x7F:
        return "char8"
    if 0 <= codepoint <= 0xFFFF and not (0xD800 <= codepoint <= 0xDFFF):
        return "char16"
    return "char32"


def widens_to(src: str, dst: str) -> bool:
    """Does:    tests whether `src` widens implicitly to `dst` on the Part F numeric widening
             lattice: no information is lost in the value model.
    When:    common_numeric and admission_kind here; common/overload_resolution and
             analyze/expr_diagnostics.
    Expects: src, dst: primitive spellings, canonical or alias.
    Returns: True for equal spellings; a signed int into a wider-or-equal signed int; an unsigned
             int into a wider-or-equal unsigned int; any integer into any float; float32 into
             float64; any int or float into `number`, except a 128-bit integer; any int, float or
             `number` into `complex`; `binary` into a strictly wider unsigned int or a float. False
             otherwise: a name that is not a primitive, sign-mixing, narrowing, anything into
             `binary`, and `binary` to or from a same-width type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Sign-mixing and narrowing are NOT widening: they require an explicit conversion
    (E2007).
    """
    if src == dst:
        return True
    sp = _BY_NAME.get(canonical(src) or src)
    dp = _BY_NAME.get(canonical(dst) or dst)
    if sp is None or dp is None:
        return False
    # Widening INTO `number` (the value-class-backed unified numeric): any
    # int*/float* source widens implicitly in and records its subtype. The
    # widen-in SITE lowers to an exact-typed `Number(int64_t/double)`
    # construction (see cxx_emit), so C++ ctor selection is unambiguous.
    # `number` has no fixed bit_width, so this precedes the bit-width guard.
    # Narrowing OUT of `number` stays explicit (no `number`-as-source edge).
    if dp.kind == "number":
        # ...except a 128-bit integer (2026-11-06; docs/CONVERSIONS.md §2g row 412,
        # Brian's ruling (b) of 2026-11-02): a `number` holds an integer only up to
        # uint64 (its INTEGER and UNSIGNED arms), so `int128` / `uint128` reach it
        # through the fallible `w AS number` (NumberConversions). Admitting the edge
        # here made `number n = w` compile to `Number(static_cast<int64_t>(w))`, a
        # silent truncation, and made E2105 refuse the documented `AS`.
        if sp.kind in ("signed_int", "unsigned_int") and (sp.bit_width or 0) > 64:
            return False
        return sp.kind in ("signed_int", "unsigned_int", "float")
    # Widening INTO `complex` mirrors `number` above, one rung further out:
    # any int*/float*/number source widens implicitly and lands on the real
    # axis with a synthesized zero imaginary part. This is the edge
    # `docs/CONVERSIONS.md` §2g already documents as implicit/total, and the
    # lowering has been in `cxx_emit` all along -- `complex c = i` emits
    # `Complex(Number(i), Number(0))` and prints `7 + 0i`. What was missing was
    # only the ANALYZER knowing the edge exists, which is why the two arms
    # disagreed: a DECLARATION admitted it (the destination-kind whitelist in
    # `_check_numeric_coercion` skipped the check entirely, so it passed by
    # omission) while an ASSIGNMENT one line later reported E10096. Same
    # conversion, two answers, decided by which side of the `=` the variable
    # was born. Like `number`, `complex` has no fixed bit_width, so this
    # precedes the bit-width guard. Narrowing OUT stays explicit.
    if dp.kind == "complex":
        return sp.kind in ("signed_int", "unsigned_int", "float", "number")
    if sp.bit_width is None or dp.bit_width is None:
        return False
    # An octet is an 8-bit unsigned quantity, so for the WIDENING lattice it can
    # borrow `unsigned_int`'s rules — but ONLY once it is already crossing to a
    # strictly wider type. At the SAME width, `binary` and `uint8` are not two
    # views of one thing; they are an octet and a number, and turning one into
    # the other is a reinterpretation that has to be asked for.
    #
    # Normalising unconditionally is what made them interchangeable: `8 >= 8`
    # passed in both directions, so `binary b = someUint8` and `uint8 n =
    # someBinary` were implicit, and `DynamicByteBuffer.append(uint8)` compiled
    # at 15 kernel call sites that clang could not question either, both types
    # having lowered to `uint8_t`.
    #
    # Widening OUT is untouched — `binary -> uint32`/`uint64`/`float64` is total
    # and stays implicit, which is what every ByteBuffer read depends on. So does
    # `binary -> int32` remaining a sign-mix, exactly as `uint8 -> int32` is. And
    # narrowing IN is unaffected, because a provably-masked value takes
    # `_narrowing_is_provably_safe`, not this function: `binary b = (v BAND 0xFF)`
    # still compiles, which is the idiom every codec is written in.
    _OCTET = ("binary",)
    s_oct = sp.kind in _OCTET
    d_oct = dp.kind in _OCTET
    if s_oct != d_oct:
        if d_oct:
            return False  # nothing implicitly BECOMES an octet
        if dp.bit_width <= sp.bit_width:
            return False  # same width is reinterpretation
    sk = "unsigned_int" if s_oct else sp.kind
    dk = "unsigned_int" if d_oct else dp.kind
    if sk == "signed_int" and dk == "signed_int":
        return dp.bit_width >= sp.bit_width
    if sk == "unsigned_int" and dk == "unsigned_int":
        return dp.bit_width >= sp.bit_width
    if sk in ("signed_int", "unsigned_int") and dk == "float":
        return True
    if sk == "float" and dk == "float":
        return dp.bit_width >= sp.bit_width
    return False


# ── conversion admissibility (I.F / §28.3) ──────────────────────────────────
# DISTINCT FROM `widens_to`, and deliberately NOT folded into it. `widens_to` is
# the ARITHMETIC lattice: `common_numeric` above asks it what type `a + b` yields,
# so an edge added there changes how binary-op result types are inferred and moves
# emitted code. This asks a different question — "may this value cross into that
# slot with no explicit conversion?" — and the answers differ on purpose.
#
# It CONSUMES `widens_to` rather than restating it, then adds the edges ruled on
# 2026-08-23:
#
#   * OCTETS ARE 8-BIT UNSIGNED. `byte`/`binary` carry `bit_width = None`, which
#     makes `widens_to` bail at its width guard, so an octet cannot currently
#     widen into anything at all. They widen like `uint8`.
#   * SAME WIDTH IS A REINTERPRET. `char32 <-> uint32`, `char8 <-> int8` and kin
#     move no bits; cross-width does (`int32 -> char8` truncates), so that stays
#     explicit.
#   * INTEGER -> decimal128 is total and implicit (docs/CONVERSIONS.md §2h);
#     float -> decimal128 stays FALLIBLE and is NOT admitted here. IEEE 754 makes
#     binary->decimal a rounding conversion that signals `inexact` — only ~5.7% of
#     binary64 values land exactly in decimal128's 34 significant digits.
_OCTETS = ("binary",)


def _admit_kind_width(name: str):
    """Does:    reads a primitive's canonical name, kind and bit width, with the octet `binary`
             normalised to 8-bit unsigned.
    When:    admission_kind, for its same-width reinterpret and integer-to-decimal128 clauses.
    Expects: name: a type spelling, canonical or alias.
    Returns: a 3-tuple (canonical name, kind, bit_width): ("binary", "unsigned_int", 8) for
             `binary`; (name, None, None) when `name` is not a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    c = canonical(name) or name
    p = _BY_NAME.get(c)
    if p is None:
        return c, None, None
    if c in _OCTETS:
        return c, "unsigned_int", 8
    return c, p.kind, p.bit_width


def admission_kind(src: str, dst: str) -> "str | None":
    """Does:    names WHICH clause of the default-deny conversion check admits `src` -> `dst` with
             no explicit conversion.
    When:    assignment_admits here, and common/coercion, which reports the clause that fired
             instead of collapsing it to a bool (Phase 4d.1).
    Expects: src, dst: primitive spellings, canonical or alias.
    Returns: "identity" when the two spellings are equal; "widen" for a `widens_to` edge or an
             integer of at most 64 bits into `decimal128`; "reinterpret" for a same-width
             char/unsigned pair; None when refused, including `binary` to or from any non-octet and
             a fixed-width int, uint or float into `complex`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The three clauses: "identity" (src and dst name the same primitive: I.D, no bits
    move, no value changes); "widen" (I.F's numeric widening lattice: no information is
    lost in the value model); "reinterpret" (the bits are relabelled, not moved, and no
    value changes either, but it is not the identity pair). `assignment_admits` is a
    thin boolean wrapper over this so the two can never disagree.
    """
    if src == dst:
        return "identity"
    # THE OCTET CROSSES NOTHING IMPLICITLY, in either direction (Brian,
    # 2026-09-08: "no implicit widening out"; "a number is not a binary —
    # requires AS/INTO"). I.D.i(b.i) keeps `binary`, `uint8` and `char8` apart
    # "because an octet and a small number are different things and the
    # compiler is expected to say so" — and until this gate it said so only
    # on the way IN. `binary -> uint32`/`float64`/`char` was admitted as a
    # widening, which is a WIDTH answer to a KIND question: reading the bits as
    # a number is a decision, and `INTO` is where it is written. Sits ahead of
    # `widens_to` on purpose — that lattice still knows the octet's width for
    # the TYPER (a mixed `b + n` computes at the number's width), but the
    # typer's join and this admission are two different questions.
    if (canonical(src) in _OCTETS) != (canonical(dst) in _OCTETS):
        return None
    # A FIXED-WIDTH REAL INTO A `complex` SLOT IS A DOOR, NOT A WIDENING (Brian,
    # 2026-11-01; translate/REQUEST_real_into_complex). I.D.i(b.iv): a crossing into
    # a value class is E10096 at every position, and `complex` is not on the
    # implicit list for an `int*`/`uint*`/`float*` source, so it is written
    # `x INTO complex` (ComplexConversions). `number` -> `complex` stays implicit
    # (ruling (a), 2026-11-02): a complex's real part IS a `number`, so no
    # information moves between models. `widens_to` keeps the edge, because it is
    # the ARITHMETIC lattice: a real OPERAND still computes in the complex domain
    # (`z + 1`, `f * c`), which is an operand, not a slot.
    _dp = _BY_NAME.get(canonical(dst) or dst)
    _sp = _BY_NAME.get(canonical(src) or src)
    if (
        _dp is not None
        and _dp.kind == "complex"
        and _sp is not None
        and _sp.kind in ("signed_int", "unsigned_int", "float")
    ):
        return None
    if widens_to(src, dst):
        return "widen"
    _sc, sk, sw = _admit_kind_width(src)
    _dc, dk, dw = _admit_kind_width(dst)
    if sk is None or dk is None:
        return None
    ints = ("signed_int", "unsigned_int")
    # Same width, char on one side. Admitted ONLY when neither side is SIGNED —
    # `char32 <-> uint32` moves no bits and changes no value, so it stays implicit.
    # `char32 <-> int32` is a SIGN CROSS wearing a char costume and now needs an
    # explicit AS/INTO, exactly as `uint32 <-> int32` does.
    # (2026-08-25, Brian: sign changes "should be required to be explicitly chosen
    # by the dev … and the same for the parallel char types".)
    if sw and dw and sw == dw and "char" in (sk, dk) and {sk, dk} <= {"char", "unsigned_int"}:
        return "reinterpret"
    # RETIRED 2026-09-18 (Phase 8, Brian's char ruling B1) — a char used to
    # WIDEN into any strictly wider integer, which is why `int64 n = c` and
    # `int64 n = c + p` were both implicit. I.D.i(b.ii) types the offset's
    # result as the CODE POINT'S OWN type ("a code point moved by an integer is
    # still a code point"), so an integer slot receiving one is a crossing like
    # any other and owes an `INTO`/`AS`; and a bare `int64 n = c` is the same
    # crossing with the offset left out. The DISTANCE `c1 - c2` is unaffected —
    # `expr_typing._char_arith_type` types it `int32` outright, so it never
    # asks this question. The same-width char/unsigned REINTERPRET above stays:
    # that is the 2026-08-25 ruling on relabelled bits, a different question
    # from reading a code point as a number.
    # if sk == "char" and dk in ints and sw and dw and dw > sw:
    #     return "widen"
    # integer -> decimal128 is total; float -> decimal128 is NOT (fallible)
    #
    # ...but only up to 64 BITS. decimal128 carries 34 significant digits and
    # int128/uint128 need 39, so that widen is FALLIBLE (Bug #269) and owes an
    # explicit `AS`. This clause did not test the width, so `decimal128 d := v`
    # on an `int128` was admitted here, sailed through the default-deny check,
    # and reached clang as `static_cast<Decimal128>((__int128)v)` — "no matching
    # conversion". Two other places in the compiler already drew this exact line
    # (`build_ir._widen_into_decimal` returns None above 64 bits, and
    # `expr_diagnostics._DECIMAL_APPROX_WIDEN` is built with the same predicate);
    # the admission lattice was the one that did not, so it admitted a crossing
    # the lowering then refused to build. (Phase 8 family #2's full matrix,
    # 2026-09-21: 18 of the 86 BROKEN rows, nine slot positions x two members.)
    if sk in ints and dk == "decimal":
        return "widen" if (sw is None or sw <= 64) else None
    return None


def assignment_admits(src: str, dst: str) -> bool:
    """Does:    tests whether a `src` value may enter a `dst` slot with NO explicit conversion.
    When:    the default-deny conversion check: analyze/support and analyze/expr_diagnostics.
    Expects: src, dst: primitive spellings, canonical or alias.
    Returns: True when `admission_kind` admits the crossing (identity and every `widens_to` edge
             among them); False when it needs an `AS`/`INTO` (or the truncating cast).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Thin wrapper over `admission_kind`, which says which clause is which; kept separate
    so every existing boolean call site is untouched.
    """
    return admission_kind(src, dst) is not None


def int_range(prim) -> "tuple[int, int] | tuple[None, None]":
    """Does:    gives [min, max] for a fixed-width integer-family primitive.
    When:    enum_backing and mixed_sign_arith_mode here; analyze/primitive_proofs, expr_typing and
             support; common/literal_types, coercion and overload_resolution.
    Expects: prim: a Primitive entry, not a name.
    Returns: (min, max): (0, 255) for `binary`, which is 8-bit unsigned; the two's-complement range
             for a signed int; (0, 2**w - 1) for an unsigned int; (None, None) for anything else,
             chars and floats included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    HOME: here rather than in `analyze/`, because both the diagnostics (does this
    constant fit its declared type?) and the TYPER (does this literal fit the
    operand it sits beside?) need the same answer, and `analyze/expr_typing` may not
    reach into `analyze/expr_diagnostics`: that edge runs the other way. A second
    copy is how one range comes to have two answers. (Moved 2026-08-24.)
    """
    if prim.kind in ("binary",):
        return 0, 255
    w = prim.bit_width
    if w is None:
        return None, None
    if prim.kind == "signed_int":
        return -(1 << (w - 1)), (1 << (w - 1)) - 1
    if prim.kind == "unsigned_int":
        return 0, (1 << w) - 1
    return None, None


# ── MIXED-SIGN INTEGER OPERANDS (Phase 8 family #2, Brian's rulings 1 and 2) ──
# C converts the signed operand to unsigned before a mixed-sign comparison, so a
# negative value becomes enormous and the comparison silently INVERTS: `-1 < 1u`
# is false. Envzn answers the arithmetic question instead. These two functions
# are the whole decision, asked once in build_ir and STAMPED on `IrBinary`; the
# emitter reads the stamp and never re-derives it (the phase contract, and the
# re-derivation the fallback census exists to catch).
#
# HOME: here, beside `widens_to`/`common_numeric`, because the answer is a fact
# about the two primitives and nothing else — no AST, no IR, no slot. A second
# copy in either phase is how one pair comes to have two answers.

_INT_KINDS = ("signed_int", "unsigned_int")


def _signed_unsigned(a: str, b: str) -> "tuple | None":
    """Does:    splits a mixed-sign integer pair into its signed and unsigned members.
    When:    mixed_sign_compare_mode and mixed_sign_arith_mode.
    Expects: a, b: the two operand type spellings, canonical or alias.
    Returns: (signed Primitive, unsigned Primitive, signed_is_left) when exactly one is a signed
             integer and the other an unsigned one; None otherwise, including a name that is not a
             primitive, a same-sign pair, `binary` and any char.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately narrow: `binary` and the `char*` family are NOT integers for this
    question. An octet's rules are I.D.i(b.i)'s and a code point's are (c.ii)'s, both
    already settled, and neither is what "mixed sign" means here.
    """
    pa = _BY_NAME.get(canonical(a) or a)
    pb = _BY_NAME.get(canonical(b) or b)
    if pa is None or pb is None:
        return None
    if pa.kind not in _INT_KINDS or pb.kind not in _INT_KINDS:
        return None
    if pa.kind == pb.kind:
        return None
    return (pa, pb, True) if pa.kind == "signed_int" else (pb, pa, False)


def mixed_sign_compare_mode(left: str, right: str) -> str:
    """Does:    names WHICH shim a mixed-sign comparison of `left` and `right` owes.
    When:    evir/build_ir/lower_expr, which asks once and stamps the answer on IrBinary for the
             emitter to read.
    Expects: left, right: the operand type spellings, in source order.
    Returns: "" when the pair is not mixed-sign or C++ already compares it exactly; "wide" when both
             fit `__int128`; "su" or "us" for a `uint128` against a signed type, naming the operand
             order (signed left, or unsigned left).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    C++ gets it RIGHT whenever the unsigned operand promotes to a signed `int`:
    `uint8`/`uint16` both promote to `int32`, so `int32 vs uint8` compares two
    signed values and no negative is harmed. It gets it WRONG exactly when the
    unsigned operand survives promotion at a width at least the signed operand's:
    then the common type is unsigned and every negative inverts. Hence the
    condition in the body, which is Brian's ruling stated as a predicate.

    The MODE is then a width question: every pair whose unsigned side is not
    `uint128` fits `__int128` exactly, so promoting both is exact and needs NO
    guards ("wide"); only `uint128` against a signed type needs the guarded
    sequence, and there the suffix carries the operand ORDER because the C
    function's parameters are `(signed, unsigned)`.
    """
    su = _signed_unsigned(left, right)
    if su is None:
        return ""
    sp, up, signed_is_left = su
    if sp.bit_width is None or up.bit_width is None:
        return ""
    if not (up.bit_width >= 32 and up.bit_width >= sp.bit_width):
        return ""
    if up.bit_width < 128:
        return "wide"
    return "su" if signed_is_left else "us"


def mixed_sign_arith_mode(left: str, right: str, result: str) -> str:
    """Does:    names WHICH shim a mixed-sign `+ - *` owes.
    When:    evir/build_ir/lower_expr, which asks once and stamps the answer on IrBinary for the
             emitter to read.
    Expects: left, right: the operand type spellings, in source order. result: the expression's
             result type spelling.
    Returns: "su" or "us" (the operand order; `-` needs it to pick `sub` vs `rsub`) when an operand
             does not fit the result; "" to keep the existing lowering: the pair is not mixed-sign,
             the result is not a fixed-width integer, or both operands fit it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `_ev_checkadd<R>` static_casts BOTH operands to the result type `R` and only
    then does the checked op, so it is exact precisely when both operand ranges
    fit `R`: `int64 s = i32 + u32` already computes the right answer. It goes
    wrong when an operand does not fit `R` (`int64 + uint64`, anything against a
    `uint128`), because the cast happens before the check and loses the value it
    was supposed to range-check. There the work moves to the wide accumulator:
    compute in a type big enough to be exact, then range-check INTO `R` and
    panic if it does not fit, the shape the octet offset already has.
    """
    su = _signed_unsigned(left, right)
    if su is None:
        return ""
    rp = _BY_NAME.get(canonical(result) or result)
    if rp is None or rp.kind not in _INT_KINDS or rp.bit_width is None:
        return ""
    # Both bounds are tested, not just the low one: `int_range` returns
    # `tuple[int, int] | tuple[None, None]`, so narrowing one member tells a
    # reader — and mypy — nothing about the other.
    rlo, rhi = int_range(rp)
    if rlo is None or rhi is None:
        return ""
    for p in (su[0], su[1]):
        lo, hi = int_range(p)
        if lo is None or hi is None or lo < rlo or hi > rhi:
            break
    else:
        return ""  # both operands fit R — already exact
    return "su" if su[2] else "us"


def common_numeric(a: str, b: str) -> str | None:
    """Does:    finds the implicit result type of arithmetic over numeric types `a` and `b`:
             whichever the other widens to.
    When:    analyze/expr_typing, typing a binary arithmetic expression.
    Expects: a, b: the operand type spellings, canonical or alias.
    Returns: the canonical name of the shared or wider type (a spelling that is not a primitive
             comes back as given when both sides are equal); None when the two are sign-mixed or
             otherwise incompatible, and the caller keeps its prior result-type behaviour.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ca = canonical(a) or a
    cb = canonical(b) or b
    if ca == cb:
        return ca
    if widens_to(ca, cb):
        return cb
    if widens_to(cb, ca):
        return ca
    return None


def is_move_only(name: "str | None") -> bool:
    """Does:    tests whether `name` is a move-only primitive: one whose C++ lowering has a deleted
             copy-constructor / `operator=`, so it can be moved but never value-copied.
    When:    analyze/param_modes, move_analysis, expr_diagnostics, template_qualifier_diagnostics;
             common/resolved_type.is_move_only_value and common/ast_nodes.
    Expects: name: an Envzn type spelling, or None or "".
    Returns: True for `opaque`, today the sole member; False for every other name, for None and for
             "".
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `opaque` is the type-erased box backed by the kernel `Opaque`, which offers an
    explicit `clone()` instead of value copy.

    Its value has one owner, so it is bound like an object (I.D.v (c)): a
    plain parameter of the type owns its argument, every transfer is `:=` and
    moves it, and the source is consumed (param_modes, move_analysis, the
    `=`/`:=` rule in expr_diagnostics; `resolved_type.is_move_only_value` for
    the IR and the backend). translate/REQUEST_opaque_move-DELIVERED.md.

    Move-only primitives do NOT satisfy the value-semantics interfaces
    (Hashable / Equatable / Comparable / Cloneable) and so are not valid
    value-semantic generic-collection elements: `Array[opaque]`,
    `Set[opaque]`, `SortedList[opaque]` are rejected at the use site
    (E2114) rather than exploding in clang. Heterogeneous storage is a
    separate, deliberate abstraction, not Array-of-erased-boxes.
    """
    p = _BY_NAME.get(name) if name else None
    return bool(p and p.kind == "opaque")


def canonical(name: str) -> str | None:
    """Does:    resolves any Envzn name, canonical or alias, to its canonical primitive name.
    When:    throughout analysis: analyze/expr_diagnostics, expr_typing, primitive_proofs, support,
             qualifier_licence; common/foreign_bounds; and most functions here.
    Expects: name: an Envzn type spelling.
    Returns: the canonical name (`int` -> `int64`); None when `name` is not a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    p = _BY_NAME.get(name)
    return p.name if p else None


def get(name: str) -> Primitive | None:
    """Does:    looks up the Primitive entry for any Envzn name, canonical or alias.
    When:    analyze/expr_diagnostics, expr_typing, primitive_proofs; evir/build_ir/coerce_pass;
             common/coercion, overload_resolution and c_catalog.
    Expects: name: an Envzn type spelling.
    Returns: the Primitive entry, in either state; None when `name` is not a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _BY_NAME.get(name)


def lower(name: str) -> str | None:
    """Does:    lowers an Envzn name, canonical or alias, to its C++ type name.
    When:    cxx_emit/emitter/expr_operator and when, cxx_emit/kernel_headers;
             analyze/templates/substitute, support, expr_typing; ffi_c_pointee and
             when_primitive_candidates here.
    Expects: name: an Envzn type spelling.
    Returns: the C++ spelling (`int64` -> `int64_t`); None when `name` is not a primitive or is
             reserved.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    p = _BY_NAME.get(name)
    return p.cpp if (p and p.state == "active") else None


# gh #412: a native array crosses a FOREIGN BIND as a pointer to its element's
# C type, for EVERY element type: `const T*` for a read parameter, `T*` under
# LOAD. The element's C type is its primitive lowering (`int32_t`, `double`,
# `char32_t`, …) except where that lowering is an Envzn-only C++ type with no C
# spelling. Those two are overridden here, each to the C type it is
# layout-identical to.
_FFI_C_SPELLING_OVERRIDE: dict[str, str] = {
    "binary": "uint8_t",  # EV_binary.hpp static_asserts the layout
    "char8": "char",  # char8_t (C++20) converts to no char*
}


def _ffi_buffer_elems() -> frozenset:
    """Does:    collects the element types a native array may have to cross a FOREIGN BIND as a
             pointer to its elements.
    When:    once, at module load, to build FFI_BUFFER_ELEMS.
    Expects: nothing.
    Returns: a frozenset: every active char, `binary`, integer, float and `C.*` primitive, plus
             `HANDLE`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # `C.*` and `UNSAFE.HANDLE` arrays cross as `size_t *` / `void **` (Brian,
    # 2026-11-02, native-array-primitive-design §14.3).
    return frozenset(
        names_of_kind("char", "binary")
        | names_of_kind(*INT_KINDS)
        | names_of_kind("float")
        | names_of_kind("c_abi")
        | {"HANDLE"}
    )


def ffi_c_pointee(element_name: str) -> str | None:
    """Does:    names the C type a native array of `element_name` points at across a FOREIGN BIND
             (gh #412).
    When:    evir/build_ir/normalize_foreign_ops; cxx_emit/emitter call_core and call_args;
             cxx_emit/kernel_headers; common/c_catalog._element_c.
    Expects: element_name: the array's element type spelling.
    Returns: "uint8_t" for `binary`, "char" for `char8`, otherwise the primitive's C++ lowering;
             None when the element is not an active primitive (`HANDLE` included).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    override = _FFI_C_SPELLING_OVERRIDE.get(element_name)
    if override is not None:
        return override
    return lower(element_name)


def from_cpp(cpp: str) -> Primitive | None:
    """Does:    looks up a C++ type name and returns the Primitive entry that lowers to it.
    When:    no caller in the compiler or its tests; meant for error-message round-tripping.
    Expects: cpp: a C++ type spelling.
    Returns: the active primitive owning that lowering; when several share it, the one earliest in
             PRIMITIVES. None when no primitive lowers to `cpp`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _BY_CPP.get(cpp)


def headers_for(name: str) -> tuple[str, ...]:
    """Does:    lists the C++ headers required to lower `name`.
    When:    tests (test_c_abi_types); no caller in the compiler.
    Expects: name: an Envzn type spelling, canonical or alias.
    Returns: the entry's header tuple, in either state; () when it needs none or `name` is not a
             primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    p = _BY_NAME.get(name)
    return p.headers if p else ()


def all_active() -> tuple[Primitive, ...]:
    """Does:    lists every active (lowerable) primitive.
    When:    names_of_kind, when_primitive_candidates and BAKED_GROUP_MEMBERS here;
             analyze/expr_diagnostics, expr_typing, qualifier_licence, blittability_diagnostics;
             parse/parser/decl_method.
    Expects: nothing.
    Returns: a tuple of Primitive entries, in table order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tuple(p for p in PRIMITIVES if p.state == "active")


def all_reserved() -> tuple[Primitive, ...]:
    """Does:    lists every reserved-state primitive.
    When:    common/template_names and analyze/templates/key.
    Expects: nothing.
    Returns: a tuple of Primitive entries, in table order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tuple(p for p in PRIMITIVES if p.state == "reserved")


def all_active_cpp_headers() -> frozenset[str]:
    """Does:    collects the C++ headers required by every active primitive.
    When:    no caller in the compiler or its tests; part of this module's public API.
    Expects: nothing.
    Returns: a frozenset of header spellings (`<cstdint>`, `<cstddef>`, ...).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Until the emitter switches to per-use header inclusion, this is the minimum prelude
    set the kernel must always include.
    """
    return frozenset(h for p in PRIMITIVES if p.state == "active" for h in p.headers)


# Compiler-baked GROUPs (`Numeric`, `Foreign_Parameters`, `Foreign_Array_Elements`),
# derived from the active primitive set. Relocated here from emitter.py (audit R1,
# 2026-06-01) so the parser can validate GROUP-typed `CREATE` without importing the
# emitter; emitter.py re-exports these for back-compat.
# `binary` is NOT here. `GROUP Numeric` is DECLARED in the kernel
# (`kernel/src/interfaces.ev`) and that declaration is the authority;
# this table only bakes the same set in for the compiler's own use, so it must
# not disagree. It did, for as long as both existed: the baked set carried
# `binary` (14 members) while the declared one did not (13), so
# `WHEN T IS Numeric` admitted a `binary` that `GIVEN TYPE T IS Numeric`
# rejected — the same question answered two ways depending on which path asked.
#
# The correction is behaviour-neutral, which is why it can be made at all:
# `binary`, `byte` and `uint8` all lower to `uint8_t`, so the emitted
# `is_same_v` chain carried THREE identical terms and a `binary` subject still
# matches through `byte`. Dropping it removes a duplicate, not a case.
# Pinned by tests/test_group_closure.py::test_baked_numeric_matches_the_kernel.
# NO OCTET KIND IS NUMERIC. `binary` was already excluded ("a bit pattern is not
# a number", CONVERSIONS.md 2e.i) while `byte` was admitted — the same
# asymmetry that let an octet be used interchangeably with a number. With `byte`
# retired, the octet is uniformly outside `GROUP Numeric`, which is what the
# kernel declaration in interfaces.ev now says and what this bakes.
_NUMERIC_KINDS: frozenset[str] = frozenset(
    {
        "signed_int",
        "unsigned_int",
        "float",
    }
)
_FOREIGN_PRIMITIVE_KINDS: frozenset[str] = frozenset(
    {
        "signed_int",
        "unsigned_int",
        "float",
        "binary",
        "boolean",
        "char",
        # `c_abi` is boundary-ONLY: it belongs here (so the C.* types are legal
        # Foreign_Parameters / Foreign_Array_Elements) and in NEITHER
        # _ACTIVE_ARITHMETIC_KINDS nor _NUMERIC_KINDS.
        "c_abi",
    }
)
BAKED_GROUP_MEMBERS: dict[str, list[str]] = {
    "Numeric": [p.name for p in all_active() if p.kind in _NUMERIC_KINDS],
    "Foreign_Parameters": [p.name for p in all_active() if p.kind in _FOREIGN_PRIMITIVE_KINDS]
    + ["String", "STATUS"],
    "Foreign_Array_Elements": [p.name for p in all_active() if p.kind in _FOREIGN_PRIMITIVE_KINDS],
}
BAKED_GROUP_NAMES: frozenset[str] = frozenset(BAKED_GROUP_MEMBERS)


# ── the static `WHEN` predicate's primitive facts — ONE authority, two readers ──
# A `WHEN` over a template's type parameter is decided in two places: the C++
# emitter's `if constexpr` (`cxx_emit/emitter/when.py:_when_cond`) and the
# monomorphizer's arm selection (`analyze/templates/substitute.py`, #76). The
# analyzer may not import the emitter, so the facts both read live here, and the
# two cannot disagree about them.

# Value-class-backed primitives (by C++ backing-class name) that satisfy an
# operator-interface through their SYNTHESIZED methods rather than C++
# inheritance, so an `is_base_of` test misses them. decimal128 is exact +
# cohort-normalized (its equals/isLessThan/hash are all value-based), so it is
# Hashable + Comparable + Equatable — a valid Dictionary key and SortedList
# element. (number/complex stay out: Equatable-only and not used via these arms.)
VALUE_CLASS_IFACE_IMPLEMENTERS: dict[str, tuple[str, ...]] = {
    "Hashable": ("Decimal128",),
    "Comparable": ("Decimal128",),
    "Equatable": ("Decimal128",),
}


def when_primitive_candidates() -> tuple[str, ...]:
    """Does:    lists the C++ types `WHEN T IS PRIMITIVE` tests against.
    When:    cxx_emit/emitter/when, building the `if constexpr` chain; analyze/templates/substitute,
             selecting the arm (#76); analyze/qualifier_licence.
    Expects: nothing.
    Returns: a tuple of C++ spellings of every active primitive except `opaque` and the C-ABI types,
             in table order, each spelling once.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `opaque` is excluded (move-only; no value semantics). So are the C-ABI
    boundary types (#5): they are FOREIGN-declaration-only (I.D.x), a local of
    one cannot even be declared, so no instantiation can ever supply one, and
    including them would emit redundant arms that differ by platform (`size_t` IS
    `unsigned long` on Darwin and `uint64_t` on Linux).
    """
    out: list[str] = []
    for p in all_active():
        if p.kind in ("opaque", "c_abi"):
            continue
        low = lower(p.name)
        if low is not None:
            out.append(low)
    return tuple(dict.fromkeys(out))


# `_cxx*` reserved primitive type names → their C++ template lowering. The
# KEYS are the reserved-name set the analyzer gates on (cxx_restriction /
# cxx_wrapper diagnostics); the VALUES are the emit-time lowering targets used
# by `type_lowering`. Shared here in `primitives` (rather than `type_lowering`)
# so the analyzer never has to import the emitter for it — the same reasoning
# that moved BAKED_GROUP_* here (phase-separation R1). The `_cxx*` family is a
# fixed, language-level reserved set, so this is a primitives fact, not an
# emitter detail.
CXX_RESERVED_TYPES: dict[str, str] = {
    "_cxxmutex": "ENVZN::_cxx_mutex",
    "_cxxcondvar": "ENVZN::_cxx_condvar",
    # DEAD-CANDIDATE 2026-11-06 — `_cxxrawthread` retired (RawThread holds an UNSAFE.HANDLE to a
    # C thread box; native-array-primitive-design §12.3, as built). Remove after a clean full run.
    # "_cxxrawthread":   "ENVZN::_cxx_rawthread",
    # `_cxxatomic` retired in Phase 8.4 — replaced by the AtomicX
    # concrete-types-per-T family (AtomicBool / AtomicInt8..64 /
    # AtomicUint8..64 / AtomicChar / AtomicByte), each a thin Envzn
    # class wrapping UNSAFE.HANDLE + C11 stdatomic shims via FOREIGN
    # BIND. See kernel/src/AtomicBool.ev for the pattern.
    "_cxxsetiter": "ENVZN::_cxx_setiter",  # parametric — Bug #51
    "_cxxmapiter": "ENVZN::_cxx_mapiter",  # parametric — Bug #52
    # Phase 8.10 P6 (2026-05-26): `_cxxstring` / `_cxx_string` retired.
    # `_EvStatus.message` migrated to `_ValueArray<char8_t>` (Phase 8.10);
    # `_emit_string_arg`'s `_cxxstring` branch retired; the EV_cxxtext.hpp
    # struct + file deleted. The reserved-type name is no longer recognised.
    # Phase 8.6 (2026-05-26): `_cxxbytes` / `_cxx_bytes` retired with the
    # ByteBuffer storage migration. Mapping retired; no live consumer.
    # Phase 8.7 (2026-05-26): `_cxxsmallstring` / `_cxxsmallbytes` retired.
    # SSO storage now spelled `T[N+]` in Envzn and lowered via the
    # `is_sso` intercept in `lower_storage`.
    # Phase 8.8 (2026-05-26): `_cxxexception` retired. The kernel
    # `Error` class is now magic-by-name in the emitter; `std::exception`
    # is injected as its C++ base in `emit_class` without a surface
    # EXTENDS clause.
}


def reserved_names() -> frozenset[str]:
    """Does:    returns every Envzn name owned by the primitive table: canonicals and aliases, any
             state.
    When:    common/kernel_names, gating user-defined identifiers so nobody can declare `class
             integer` or `int rational = 0`.
    Expects: nothing.
    Returns: the frozenset `_RESERVED_NAMES`, built once at module load.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _RESERVED_NAMES


# UNSAFE.X primitive -> its C++ lowering. Relocated from
# emit/type_lowering.py (2026-06-17, Phase 3 Step A) -- shared by both emit paths.
# HANDLE is the untyped C pointer, so it lowers to `void*` in C and C++ alike
# (Brian, 2026-11-02, native-array-primitive-design §14.3): it has no pointee to
# null-check on a dereference, which is all `_UnsafeHandle<void>` added. A raw
# pointer has no constructor either, so a HANDLE field carries its own `= nullptr`
# (cxx_emit decl_class `_field_line`) and a local its `= {}`. The typed pointees
# keep `_UnsafeHandle<T>` and its null-checked `->`.
UNSAFE_PRIMITIVE_TYPES: dict[str, str] = {
    "HANDLE": "void*",
    "MUTEX": "ENVZN::_UnsafeHandle<pthread_mutex_t>",
    "CONDVAR": "ENVZN::_UnsafeHandle<pthread_cond_t>",
}

# How each UNSAFE.X primitive crosses the C ABI — a FACT, not C++ text, so a
# backend that never sees the C++ spelling (translate's LLVM dictionary, via
# compiler_facts) reads it from here (translate/REQUEST_foreign_marshal_ops-DELIVERED.md
# item 3). Every one is a C pointer today.
UNSAFE_PRIMITIVE_ABI: dict[str, str] = {
    "HANDLE": "pointer",
    "MUTEX": "pointer",
    "CONDVAR": "pointer",
}


def unsafe_lowers_to_raw_pointer(name: str) -> bool:
    """Does:    tests whether UNSAFE.<name> lowers to a bare C pointer (no wrapper class), so
             nothing but its declaration can give it a null initial value.
    When:    cxx_emit/kernel_emit, cxx_emit/kernel_headers and cxx_emit/emitter/decl_class, deciding
             whether a declaration writes its own null initializer.
    Expects: name: the UNSAFE member without its prefix (`HANDLE`).
    Returns: True for `HANDLE` (`void*`); False for `MUTEX`, `CONDVAR` and any name not in
             UNSAFE_PRIMITIVE_TYPES.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return UNSAFE_PRIMITIVE_TYPES.get(name, "").endswith("*")


# Type names that are legal in type position but have NO declaration to resolve
# against — not in this table, and not in any `.ev`. Every pass that answers
# "is this a known type name?" needs them, and they lived in two places before:
# `analyze/undefined_type_diagnostics._SPECIAL_TYPE_NAMES` and, by omission,
# `kernel_glue._PRIMITIVE_TYPE_NAMES` (which got the text builtins only because
# they happen to appear in the kernel's own symbol table, and would have missed
# any builtin the kernel does not itself declare). One list, here, beside the
# other name-sets the same passes already read from this module.
#
#   void/Void/VOID  — deliberately absent from the primitive table (see header)
#   STATUS          — the status type, not a primitive
#   LAMBDA          — type-position keyword for a lambda-valued param (I.J.iii)
#   text/binary     — kernel classes, but treated as language-level builtins so
#                     the check is right even in a kernel-less context (the
#                     pass-unit harness); mirrors how BAKED_GROUP_MEMBERS bakes
#                     "String"/"STATUS"
BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "void",
        "Void",
        "VOID",
        "STATUS",
        "LAMBDA",
        "String",
        "ByteBuffer",
        "DynamicString",
        "DynamicByteBuffer",
    }
)


# The ALWAYS-PRESENT containers (I.D.vii.b). A `String` or `ByteBuffer` value can
# never be EMPTY, and a field of either type is auto-initialized to its default
# before INIT runs (I.E.e.i) — so neither needs an INIT assignment (E2079), neither
# can be read while non-POPULATED (E2080), and `IS VALID` on one is itself an error
# (E6068) because the test could never be false.
#
# ONE HOME, because the fact had four and they disagreed. The emitter had both
# names (`_ALWAYS_PRESENT` in cxx_emit/type_lowering.py) and `IS VALID`
# applicability had both, while the E2079 and E2080 filters hard-coded a bare
# `t.name == "String"` and omitted ByteBuffer — so a `ByteBuffer` field was
# rejected by the analyzer with a remedy (`use IS VALID`) that is E6068, and the
# only way out was the INIT assignment I.E(e.ii) exists to avoid. gh #209.
#
# Lives here rather than in either phase: `analyze/` must not import from
# `cxx_emit/`, so a fact both phases need belongs in the shared root — the same
# reasoning BUILTIN_TYPE_NAMES above is written down for.
# The dynamic pair joined 2026-08-24, when `DynamicString`/`DynamicByteBuffer`
# stopped being VALUE CLASSes. Value semantics had been supplying this property
# implicitly — a value is always there — so the set never needed to name them.
# As heap classes they need it stated, or the Constitution's own I.D.vi.c example
# (`DynamicString db` then `db->append(...)`, smokes/a1_I_D_vi_c_dynamicString)
# stops compiling with E2080. The fact itself is unchanged and always was true of
# all four: a text buffer cannot be absent, only empty.
# Derived from `GROUP Text` (2026-09-15). Types always in scope without an import — `GROUP Text`, read from the kernel.
def always_present_type_names() -> frozenset:
    """Does:    lists the ALWAYS-PRESENT text types: the members of the kernel's `GROUP Text`.
    When:    analyze/init_field_diagnostics and field_validity_diagnostics (E2079, E2080),
             is_valid_applicability_diagnostics (E6068), ownership_proofs, oop_diagnostics,
             multi_return_diagnostics; cxx_emit/type_lowering.
    Expects: nothing.
    Returns: a frozenset of the group's members for this build (`String`, `ByteBuffer`,
             `DynamicString`, `DynamicByteBuffer`).
    Mutates: nothing.
    Fails:   returns an empty frozenset when the build has scanned no kernel headers; empty means
             "cannot answer", not "no members" (common/kernel_inventory.active_group).
    Errors:  never.
    """
    from compiler.common.kernel_inventory import active_group

    return active_group("Text")


# The TEXT-FAMILY classes whose BY-VALUE parameter binds a read-only BORROW
# rather than taking ownership. This is an ABI fact, not a taste:
#
#     METHOD greet(String s)          ->  int32_t greet(const String* s)
#     METHOD b(ByteBuffer x)          ->  int32_t b(const ByteBuffer* x)
#     METHOD c(DynamicString d)       ->  int32_t c(DynamicString& d)
#
# so a borrowed argument satisfies such a parameter exactly, and E3038
# (`memory:borrow-into-owning-param`) must not fire on it. That is I.I(c.i) —
# "a by-value `String` parameter binds a read-only borrow of the referent".
#
# ONE HOME, and the reason is a bug we already paid for. The analyzer kept its own
# list (`_NON_OWNING_CLASS_NAMES`) holding only the DYNAMIC pair, because when it
# was written `String` still lowered to the owning handle `const _ev_unique<T>&`.
# The 2026-08-10 borrow-ABI unification (#292) flipped String/ByteBuffer to
# `const T*` and nothing told the analyzer, so for a month E3038 rejected the
# constitution's own example — the one whose comment reads "no copy, no E3038"
# (gh #207). A name list encoding an ABI fact goes stale silently the moment the
# ABI moves; keeping the fact in one place, next to the reason, is what stops the
# next ABI change from doing it again.
#
# NOT the same set as `cxx_emit`'s `_HANDLE_ABI_CLASSES`, which is the IMMUTABLE
# pair only ({String, ByteBuffer} -> `const T*`); the dynamic pair reaches its
# borrow form (`T&`) down a different branch of the same table. Both are borrows,
# which is the only property this set claims.
#
# The fully-derived form — asking the lowering table `param_is_borrow_target()`
# rather than naming types — is not reachable from `analyze/`, which runs before
# that table exists and must not import `cxx_emit`. It is already planned as
# "Sub-step B" in `evir/value_shape.py`; when it lands, this set is what
# it replaces.
# Derived from `GROUP Text` (2026-09-15). Class params passed as a BORROW (`const T*`) — `GROUP Text`, read from the kernel.
def borrow_param_class_names() -> frozenset:
    """Does:    lists the text-family classes whose by-value parameter binds a read-only BORROW: the
             members of the kernel's `GROUP Text`.
    When:    analyze/arg_ownership_diagnostics, so E3038 does not fire on a borrowed argument passed
             to such a parameter.
    Expects: nothing.
    Returns: a frozenset of the group's members for this build.
    Mutates: nothing.
    Fails:   returns an empty frozenset when the build has scanned no kernel headers; empty means
             "cannot answer", not "no members" (common/kernel_inventory.active_group).
    Errors:  never.
    """
    from compiler.common.kernel_inventory import active_group

    return active_group("Text")


def is_builtin_type_name(name: str) -> bool:
    """Does:    tests whether `name` is a language-level type name needing no declaration: a
             primitive, a baked GROUP, a `_cxx*` reserved type, an UNSAFE handle, or one of
             BUILTIN_TYPE_NAMES.
    When:    analyze/resolve_names, undefined_type_diagnostics, receiver_diagnostics,
             oop_diagnostics, cross_module_diagnostics.
    Expects: name: a type spelling.
    Returns: True when any of those sets owns the name; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The declaration-independent half of "is this a known type"; callers add their own
    symbol-table lookup on top, because they legitimately differ on which table (local
    `SymbolTables` vs the cross-module current/kernel symbol sets).
    """
    return (
        is_primitive(name)
        or name in BUILTIN_TYPE_NAMES
        or name in BAKED_GROUP_NAMES
        or name in CXX_RESERVED_TYPES
        or name in UNSAFE_PRIMITIVE_TYPES
    )


# The element types a native array may have to cross a FOREIGN BIND as a pointer to
# its elements (I.N(h.vi)): the char family, `binary`, every integer and every float,
# the `C.*` widths and `UNSAFE.HANDLE`.
# One registry for both ends: the EvIR's crossing ops (`evir/build_ir/
# normalize_foreign_ops.py`) and the C++ emitter read it (moved here from
# `cxx_emit/emitter/call_args.py`, 2026-11-02).
FFI_BUFFER_ELEMS: frozenset = _ffi_buffer_elems()


# The fixed-width Envzn integer a C-ABI value becomes when it enters Envzn storage
# (I.D.x): the widest of the C type's own signedness, so the entry can never narrow.
# The same rule as the C++ emitter's `_c_abi_canon` (std::is_signed_v), written out
# per name because the analyzer types the value before any C++ exists. Read for a
# `C.*` FOREIGN return and for an element read of a `C.*` native array (Brian,
# 2026-11-02: "an element read into Envzn yields a fixed-width value").
# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
C_ABI_ENVZN_TYPE: dict[str, str] = {
    "C.size_t":       "uint64",
    "C.ssize_t":      "int64",
    "C.long":         "int64",
    "C.unsignedLong": "uint64",
    "C.mode_t":       "uint64",
}
# fmt: on
