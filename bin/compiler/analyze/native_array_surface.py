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
scan_array_substrate).
"""

from __future__ import annotations

from compiler.common.ast_nodes import TypeRef

_NATIVE_ARRAY = "NativeArray"


def native_array_decl(classes):
    """Does:    finds the `PRIMITIVE NativeArray[T]` declaration among `classes`.
    When:    callsite_conformance, building the array method set; expr_typing, typing a
             method call on a `T[]` receiver.
    Expects: classes: an iterable of ClassDecls, or None.
    Returns: the template when present; else, in a module that only consumes it, the
             first of its instances (each carries the template's whole surface); else
             None.
    Mutates: nothing.
    Fails:   None when no primitive class is named NativeArray or instantiates it.
    Errors:  never.
    """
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
    """Does:    maps a generic method's instance name back to the method it instantiates:
             `_EV_IN11convertFromA5int32E` is `convertFrom`.
    When:    native_array_methods and native_array_return, for each method name.
    Expects: name: a method name, plain or an instance name.
    Returns: the declared method name, read from the length-prefixed segment after the
             six-character `_EV_IN` prefix; any other name unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  ValueError or IndexError for a malformed instance name (no digits after
             the prefix, or the name ends inside the digits): a compiler bug, never a
             user error.
    """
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
    """Does:    lists every method a `T[]` has under the NativeArray declaration.
    When:    callsite_conformance, when the program or a dependency declares NativeArray.
    Expects: decl: the NativeArray ClassDecl (from native_array_decl). called: the method
             names the program calls, instance names included.
    Returns: a frozenset of the declared method names, plus each `called` name that is
             an instance of one of the declaration's methods.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _generic_name's errors propagate.
    """
    names = {m.name for m in getattr(decl, "methods", ()) or ()}
    return frozenset(names | {c for c in called if _generic_name(c) in names})


def native_array_return(decl, method_name: str, recv_t: TypeRef):
    """Does:    gives the type `recv_t->method_name(…)` returns, in the receiver's terms.
    When:    expr_typing, typing a method call on a `T[]` receiver.
    Expects: decl: the NativeArray ClassDecl. method_name: the called name, plain or a
             generic instance name. recv_t: the receiver's TypeRef (the array).
    Returns: `void` for a method with no RETURNS; for a bare `T`, a TypeRef of the
             receiver's own name, parameters, origin and namespace (the element); for
             `NativeArray`, that same TypeRef marked as an array; otherwise the declared
             return type unchanged.
    Mutates: nothing.
    Fails:   None when the declaration has no method of that name.
    Errors:  none of its own; _generic_name's errors propagate.
    """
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
