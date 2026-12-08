# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/native_array_surface.py — the 1-D native array's surface, from NativeArray.ev.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.native_array_surface
# ─────────────────────────────────────────────────────────────────────────────
"""The 1-D native array's developer surface, read from its declaration.

Behind the switch gate (common/native_gate.py), a `T[]`'s methods are the methods
`kernel/src/NativeArray.ev` declares — the array's one declaration — instead of
the union scanned from the C++ templates' headers (common/kernel_inventory.
scan_array_substrate). native-array-primitive-design §2.1, §19.2.
"""

from __future__ import annotations

from compiler.common.ast_nodes import TypeRef

_NATIVE_ARRAY = "NativeArray"


def native_array_decl(classes):
    """The `PRIMITIVE NativeArray[T]` declaration among `classes` — the template,
    or, in a module that only consumes it, one of its instances (each carries the
    template's whole surface) — or None."""
    instance = None
    for c in classes or ():
        if getattr(c, "name", None) == _NATIVE_ARRAY and getattr(c, "is_primitive", False):
            return c
        if (
            instance is None
            and getattr(c, "template_id", None) == f"ENVZN:{_NATIVE_ARRAY}"
            and getattr(c, "is_primitive", False)
        ):  # an instance, not a host
            instance = c
    return instance


def _generic_name(name: str) -> str:
    """A generic method's instance (`_EV_IN11convertFromA5int32E`) is that method
    of the declaration (§11); any other name is itself."""
    from compiler.common.instance_names import is_member_identifier

    if not is_member_identifier(name):
        return name
    i = 6
    j = i
    while name[j].isdigit():
        j += 1
    n = int(name[i:j])
    return name[j : j + n]


def native_array_methods(decl, called=()) -> frozenset:
    """Every method name the declaration gives a `T[]`, plus each `called` name
    that is an instance of one of its generic methods."""
    names = {m.name for m in getattr(decl, "methods", ()) or ()}
    return frozenset(names | {c for c in called if _generic_name(c) in names})


def native_array_return(decl, method_name: str, recv_t: TypeRef):
    """What `recv_t->method_name(…)` returns, in the receiver's terms: the class's
    `T` is the array's element, and `NativeArray[T]` is the array itself. None
    when the declaration has no such method."""
    method_name = _generic_name(method_name)
    m = next((m for m in getattr(decl, "methods", ()) or () if m.name == method_name), None)
    if m is None:
        return None
    rt = m.return_type
    if rt is None:
        return TypeRef("void")
    if rt.name == "T" and not rt.params:
        return TypeRef(
            recv_t.name, params=recv_t.params, origin=recv_t.origin, namespace=recv_t.namespace
        )
    if rt.name == _NATIVE_ARRAY:
        return TypeRef(
            recv_t.name,
            params=recv_t.params,
            origin=recv_t.origin,
            namespace=recv_t.namespace,
            is_array=True,
        )
    return rt
