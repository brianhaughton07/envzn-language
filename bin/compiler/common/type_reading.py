# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/type_reading.py — the questions a reader asks of a resolved type.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A reader of a type asks a handful of questions; each has ONE answer, read from
# the ResolvedType. They answer exactly as the TypeRef fields they replace did
# (tests/test_resolved_type_readers.py pins each against the field), so a
# migrated reader decides as before.
#
# The analyzer (analyze/resolve_names.py), the conversion algebra — the overload
# matcher in common/ among it — and build_ir all read resolved types through
# these, so they live in the shared root. analyze/resolve_names re-exports
# every name but `with_head` and `is_bare`, so a reader imports those from here.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.common.type_reading — the reading vocabulary over ResolvedType."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import RefShape, TypeKind

if TYPE_CHECKING:
    from compiler.common.resolved_type import ResolvedType

# The container layers whose element is the type a TypeRef names: `T[]`, `T[N]`,
# `T[N+]`, the N-D forms, and `T?`.
_CONTAINER_KINDS = frozenset(
    {
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
        TypeKind.OPTIONAL,
    }
)
# The array forms a TypeRef flags with `is_array` / `fixed_dims` / `is_sso` / `is_ndarray`.
_ARRAY_KINDS = _CONTAINER_KINDS - {TypeKind.OPTIONAL}


def _unreferenced(resolved: "ResolvedType | None") -> "ResolvedType | None":
    """Does:    peels one REFERENCE layer off a type: `REFERENCE Circle[]` -> `Circle[]`.
    When:    the readers below that look behind a REFERENCE (head_of, is_array_like, element_of,
             array_dims, is_bare and the array tests); expr_diagnostics,
             status_exhaustiveness_diagnostics and value_class_diagnostics call it directly.
    Expects: resolved: a ResolvedType, or None.
    Returns: the referenced type when `resolved` is a REFERENCE with an argument; otherwise
             `resolved` itself, None included.
    Mutates: nothing.
    Fails:   never; a REFERENCE with no argument comes back unchanged.
    Errors:  never.
    """
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def head_of(resolved: "ResolvedType | None") -> "ResolvedType | None":
    """Does:    finds the nominal head a TypeRef's `.name` named: the type with its REFERENCE
             and container layers peeled (`REFERENCE Circle[]` -> `Circle`).
    When:    head_name, head_module, head_namespace and head_args; lower_expr, naming a
             literal's type from the analyzer's stamp.
    Expects: resolved: a ResolvedType, or None.
    Returns: the innermost type under the outer REFERENCE and every array or optional layer;
             None for None.
    Mutates: nothing.
    Fails:   never; a container layer with no argument stops the peel and is returned itself.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    while current is not None and current.kind in _CONTAINER_KINDS and current.args:
        current = current.args[0]
    return current


def head_name(resolved: "ResolvedType | None") -> "str | None":
    """Does:    names the nominal head, as `TypeRef.name` did.
    When:    the most-read question here: the analyzer's diagnostics and proofs (expr_diagnostics,
             support, receiver_diagnostics, octet_diagnostics, format_calls, ...), the overload
             matcher (overload_resolution) and build_ir (builder, lower_expr, lower_stmt).
    Expects: resolved: a ResolvedType, or None.
    Returns: the element's name for an array, the referenced type's for a reference, "?" for
             the unknown type.
    Mutates: nothing.
    Fails:   answers None when there is no type, or when the head carries no declaration.
    Errors:  never.
    """
    head = head_of(resolved)
    if head is None:
        return None
    if head.kind is TypeKind.UNKNOWN:
        return "?"
    return head.decl.name if head.decl is not None else None


def head_module(resolved: "ResolvedType | None") -> "str | None":
    """Does:    names the module that declares the nominal head: the fact a bare `TypeRef.name`
             could not carry.
    When:    receiver_diagnostics and resolve_names, telling a dependency's type from a local
             one that shadows it (shadowing_module).
    Expects: resolved: a ResolvedType, or None.
    Returns: the head's `decl.module`.
    Mutates: nothing.
    Fails:   answers None when there is no type, or when the head carries no declaration.
    Errors:  never.
    """
    head = head_of(resolved)
    return head.decl.module if head is not None and head.decl is not None else None


# Modules a type is never keyed by: the kernel (its types resolve everywhere by their
# bare name), the language and template markers, and FOREIGN handles; "" and None mean
# no module was recorded.
_LOCAL_LIKE_MODULES = frozenset({None, "", "ENVZN", "<language>", "<template>", "FOREIGN"})


def head_namespace(resolved: "ResolvedType | None", home: "str | None") -> "str | None":
    """Does:    names the DEPENDENCY module that declares the head (`mda::TextColumn` -> `mda`),
             or None for a local type.
    When:    support (receiver_type_name, receiver_type_key, _type_key), operator_plans,
             qualifier_licence and param_modes, keying a type as `(name, module)` for a
             dependency's declaration and by bare name for a local one.
    Expects: resolved: a ResolvedType, or None. home: the module being compiled (the
             SymbolTables' `current_module`).
    Returns: the head's declaring module when it is another, non-kernel module than `home`;
             None for a type of `home`, a kernel type, a primitive, a type parameter or a
             FOREIGN handle.
    Mutates: nothing.
    Fails:   answers None when there is no type, or when the head carries no declaration.
    Errors:  never.

    Read from the declaration's own module: a TypeId's `namespace` is never a copy of the
    module, so a module-qualified reference and an unqualified one key alike.
    """
    head = head_of(resolved)
    if head is None or head.decl is None:
        return None
    module = head.decl.module
    return None if module in _LOCAL_LIKE_MODULES or module == (home or "") else module


def head_args(resolved: "ResolvedType | None") -> tuple:
    """Does:    lists the type arguments of the nominal head, what `TypeRef.params` held
             (`Column[int64]` -> `(int64,)`).
    When:    overload_resolution, expr_diagnostics, templates/uses, param_modes
             and arg_ownership_diagnostics.
    Expects: resolved: a ResolvedType, or None.
    Returns: the head's arguments as a tuple; empty for a non-parametric head and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    head = head_of(resolved)
    return tuple(head.args) if head is not None else ()


def is_array_like(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type, behind any REFERENCE, is an array of any form: `T[]`,
             `T[N]`, `T[N+]`, or N-D.
    When:    receiver_diagnostics, support, octet_diagnostics, expr_diagnostics,
             value_class_diagnostics, status_exhaustiveness_diagnostics, field_validity_diagnostics
             and resolve_names.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for ARRAY, FIXED_ARRAY, SSO_ARRAY, NDARRAY and FIXED_NDARRAY; False for any
             other type, an optional `T?` and None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return current is not None and current.kind in _ARRAY_KINDS


def is_reference(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type is a read-only `REFERENCE T`.
    When:    the ownership checks: reference_field_diagnostics, move_rhs_diagnostics,
             arg_ownership_diagnostics, rebind_source_diagnostics,
             is_valid_applicability_diagnostics and field_validity_diagnostics.
    Expects: resolved: a ResolvedType, or None.
    Returns: True only for a REFERENCE whose ref_shape is IMMUT; False for a MUTABLE REFERENCE,
             any other type and None. Only the outer layer is read.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        resolved is not None
        and resolved.kind is TypeKind.REFERENCE
        and resolved.ref_shape is RefShape.IMMUT
    )


def is_mutable_reference(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type is a `MUTABLE REFERENCE T`.
    When:    the same ownership checks that ask is_reference: reference_field_diagnostics,
             move_rhs_diagnostics, arg_ownership_diagnostics, rebind_source_diagnostics,
             is_valid_applicability_diagnostics and field_validity_diagnostics.
    Expects: resolved: a ResolvedType, or None.
    Returns: True only for a REFERENCE whose ref_shape is MUTABLE; False for a read-only
             REFERENCE, any other type and None. Only the outer layer is read.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        resolved is not None
        and resolved.kind is TypeKind.REFERENCE
        and resolved.ref_shape is RefShape.MUTABLE
    )


def is_dynamic_array(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type, behind any REFERENCE, is a growable array: `T[]` or the
             pre-sized `T[N+]`. What a TypeRef's `is_array` flag answered (the SSO form sets it
             too).
    When:    expr_diagnostics above all; format_calls, loop_elision, arg_ownership_diagnostics,
             pipe_caller_diagnostics, overload_resolution and lower_expr.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for ARRAY and SSO_ARRAY; False for a fixed `T[N]`, the N-D forms, any other
             type and None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return current is not None and current.kind in (TypeKind.ARRAY, TypeKind.SSO_ARRAY)


def element_of(resolved: "ResolvedType | None") -> "ResolvedType | None":
    """Does:    finds the element type of an array, behind any REFERENCE.
    When:    octet_diagnostics, status_exhaustiveness_diagnostics and expr_diagnostics.
    Expects: resolved: a ResolvedType, or None.
    Returns: the first type argument of an array of any form.
    Mutates: nothing.
    Fails:   answers None for a type that is not an array (an optional `T?` included), for an
             array with no argument, and for None.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    if current is not None and current.kind in _ARRAY_KINDS and current.args:
        return current.args[0]
    return None


def is_fixed_array(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type, behind any REFERENCE, is a 1-D fixed array `T[N]`: what
             a TypeRef's `fixed_dims` flagged.
    When:    expr_diagnostics, move_rhs_diagnostics, loop_elision, format_calls,
             overload_resolution and rebind_source_diagnostics.
    Expects: resolved: a ResolvedType, or None.
    Returns: True only for FIXED_ARRAY; False for a fixed N-D `T[R,C]`, any other type and None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return current is not None and current.kind is TypeKind.FIXED_ARRAY


def is_sso_array(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type, behind any REFERENCE, is a pre-sized growable array
             `T[N+]`: what a TypeRef's `is_sso` flagged.
    When:    expr_diagnostics, support, rebind_source_diagnostics and format_calls.
    Expects: resolved: a ResolvedType, or None.
    Returns: True only for SSO_ARRAY; False for any other type and None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return current is not None and current.kind is TypeKind.SSO_ARRAY


def is_ndarray(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type, behind any REFERENCE, is an N-D array, `T[,]` or
             `T[R,C]`: what a TypeRef's `is_ndarray` flagged.
    When:    expr_diagnostics, loop_elision, move_rhs_diagnostics and overload_resolution.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for NDARRAY and FIXED_NDARRAY; False for any other type and None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return current is not None and current.kind in (TypeKind.NDARRAY, TypeKind.FIXED_NDARRAY)


def array_dims(resolved: "ResolvedType | None") -> tuple:
    """Does:    reads the dims a type carries, behind any REFERENCE.
    When:    expr_diagnostics, loop_elision, format_calls, rebind_source_diagnostics,
             move_rhs_diagnostics and callsite_conformance.
    Expects: resolved: a ResolvedType, or None.
    Returns: the `dims` as a tuple: the extents of a fixed, SSO or N-D array. The kind is not
             checked; any other type carries no dims, so it answers ().
    Mutates: nothing.
    Fails:   answers () for None.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return tuple(current.dims) if current is not None else ()


def is_primitive(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type itself, with no array or reference layer, is a
             primitive.
    When:    re-exported by resolve_names; no caller in the compiler reads it today
             (`primitives.is_primitive`, a test on a NAME, is a different function).
    Expects: resolved: a ResolvedType, or None.
    Returns: True when its kind is PRIMITIVE; False for `REFERENCE int32`, `int32[]` and None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return resolved is not None and resolved.kind is TypeKind.PRIMITIVE


def with_head(resolved: "ResolvedType", head: "ResolvedType") -> "ResolvedType":
    """Does:    replaces the nominal head of a type, keeping every REFERENCE and container
             layer (`T[]` with `T` -> `binary` is `binary[]`): what renaming a TypeRef's `.name`
             did.
    When:    expr_diagnostics._resolve_pinned, putting a pinned type parameter's primitive in
             its place; itself, once per layer.
    Expects: resolved: the type to rewrite, never None. head: the new head.
    Returns: a new type with the same layers around `head`; `head` itself when `resolved` has
             no REFERENCE or container layer.
    Mutates: nothing; each layer is copied with dataclasses.replace.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        return dataclasses.replace(resolved, args=(with_head(resolved.args[0], head),))
    if resolved.kind in _CONTAINER_KINDS and resolved.args:
        return dataclasses.replace(resolved, args=(with_head(resolved.args[0], head),))
    return head


def is_bare(resolved: "ResolvedType | None") -> bool:
    """Does:    tests whether the type is a bare name: no array or optional layer and no type
             arguments (`T`, not `T[]` or `Pair[T]`). What a TypeRef with no `is_array`,
             `params` or `fixed_dims` was.
    When:    expr_diagnostics: _bind_method_type_param and _bind_receiver_type_param, before
             binding a type parameter's slot.
    Expects: resolved: a ResolvedType, or None.
    Returns: True when, behind any REFERENCE, the type is no container and has no arguments;
             False otherwise and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    current = _unreferenced(resolved)
    return current is not None and current.kind not in _CONTAINER_KINDS and not current.args
