# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/blittable_traits.py — the ONE source of truth for
# `ev_is_blittable<T>` specialization emission (kernel + module paths).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# `ev_is_blittable<T>` (EV_object_array.hpp) is the C++-compile-time switch that
# selects `_ValueArray<T>` (flat, blittable) vs `_ObjectArray<T>` (handle-bearing,
# clone-on-copy) for a `T[]`. Its default is `is_arithmetic || is_enum`, so a
# blittable STRUCT or VALUE CLASS needs an explicit specialization or its `T[]`
# wrongly picks `_ObjectArray`.
#
# This logic lived in TWO places — `cxx_emit/emitter/shell.py` (module types) and
# `cxx_emit/kernel_emit.py` (kernel STRUCTs only) — and drifted: the module copy
# gained VALUE-CLASS + generic support, the kernel copy did not, so kernel value
# classes (e.g. ShallowSlot) silently stayed `_ObjectArray`. Unifying here so both
# paths share the eligibility rule and the spec shape; the kernel path now covers
# value classes too.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

# The String family is blittable in the closure but INTENTIONALLY stays
# `_ObjectArray` (its four-form storage is handle-bearing) — never emit a trait.
# Derived from `GROUP Text` in the kernel (2026-09-15) — the four text/binary
# classes, read rather than mirrored. Three separate compiler lists held this
# same quartet by hand.


def _string_family() -> frozenset:
    from compiler.common.kernel_inventory import active_group

    return active_group("Text")


def is_trait_eligible(x, is_blittable) -> bool:
    """Does STRUCT / VALUE CLASS `x` get an `ev_is_blittable` specialization?

    `is_blittable` is a callable `TypeId -> bool` (the closure lookup —
    `em.u.is_blittable`). A GENERIC type is eligible only when its TEMPLATE
    qualifier forces every type param blittable (`all_type_params_blittable`,
    set in build_ir): then every valid instantiation is blittable and an
    unconditional partial specialization is sound. A generic WITHOUT the
    BLITTABLE qualifier stays `_ObjectArray` (its args aren't guaranteed
    blittable — a bare `ev_is_blittable<G>` would be ill-formed anyway)."""
    if x.id.name in _string_family() or not is_blittable(x.id):
        return False
    if getattr(x, "type_params", ()):
        return getattr(x, "all_type_params_blittable", False)
    return True


def trait_spec(x, ns_prefix: str = "") -> str:
    """The `ev_is_blittable<T> : std::true_type` specialization line for `x`.

    `ns_prefix` qualifies the type name for the module path (e.g. `"mymod::"`),
    and is `""` for the kernel (whose headers already sit inside `namespace
    ENVZN`, where `ev_is_blittable` lives). A generic type emits a partial
    specialization over its type params; a non-generic emits a full one."""
    tp = getattr(x, "type_params", ())
    name = f"{ns_prefix}{x.id.name}"
    if tp:  # generic → partial spec
        head = ", ".join(f"typename {p}" for p in tp)
        args = ", ".join(tp)
        return f"template<{head}> struct ev_is_blittable<{name}<{args}>> : std::true_type {{}};"
    return f"template<> struct ev_is_blittable<{name}> : std::true_type {{}};"


def forward_decl(x, kind: str = "class") -> str:
    """A forward declaration for `x` so the (early-placed) trait specialization
    names a declared type. `kind` is `class` for value classes, `struct` for
    structs. Generic types get a templated forward decl."""
    tp = getattr(x, "type_params", ())
    if tp:
        head = ", ".join(f"typename {p}" for p in tp)
        return f"template<{head}> {kind} {x.id.name};"
    return f"{kind} {x.id.name};"
