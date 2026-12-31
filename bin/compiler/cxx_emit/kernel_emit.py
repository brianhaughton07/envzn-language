# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/kernel_emit.py — the kernel's `EV_*.hpp` headers, as units
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.cxx_emit.kernel_emit
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Renders the kernel's headers — one EV_<name>.hpp per class, namespace and
#   CONVERSIONS host, plus the bulk headers (enums, interfaces, errors, unions,
#   struct aliases, structs, out-of-line method definitions, the include
#   aggregator and the FOREIGN glue) — from an EvIR that has already been
#   lowered, verified and certified. It renders; it never writes. The caller
#   (cxx_emit/driver.emit_kernel, driven by driver/pipeline.py) writes the units in
#   the order this file returns them.
#
#   The AST drives orchestration (which headers exist, in what order, which
#   class is a singleton or a namespace); the EvIR drives every body. The
#   orchestration helpers that key only on names and the AST — topological
#   order, the error-subclass closure, interface forward declarations, the
#   include aggregator, the FOREIGN glue, the header preamble — live in
#   cxx_emit/kernel_headers.py.
# ─────────────────────────────────────────────────────────────────────────────
"""The kernel's `EV_*.hpp` headers, rendered as artifact units. See module banner."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from compiler.cxx_emit.kernel_headers import (
    _header_preamble,
    _generation_stamp,
    error_subclass_closure,
    _interface_forward_decls,
    render_kernel_includes_hpp,
    render_kernel_foreign_hpp,
    render_kernel_cstructs_h,
)
from compiler.cxx_emit.emitter import IrEmitter
from compiler.cxx_emit.driver import ArtifactUnit

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def _kernel_header_unit(
    output_directory: Path, file_name: str, render_text, *, rewrite_when_unchanged: bool = False
) -> ArtifactUnit:
    """Does:    wraps a kernel header as an artifact unit: an `EV_*.hpp` in the output
             directory, listed in module_plan.json under emitted.headers, never compiled
             on its own.
    When:    _render_kernel_header, _render_kernel_struct_headers, _render_statics_header,
             _render_method_definitions_header, and render_kernel_units for its fixed
             headers.
    Expects: output_directory: where the header is written. file_name: its name.
             render_text: a zero-argument function returning its text.
             rewrite_when_unchanged: True to write it on every build even when its text
             is unchanged.
    Returns: a new `hpp` ArtifactUnit.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ArtifactUnit(
        kind="hpp",
        relative_path=file_name,
        output_root=output_directory,
        language="cxx",
        compiles=False,
        object_path=None,
        listed_in_plan_headers=True,
        rewrite_when_unchanged=rewrite_when_unchanged,
        render_text=render_text,
    )


def _kernel_instance_unit(
    output_directory: Path, file_name: str, text: str, *, leaks
) -> "ArtifactUnit":
    """Does:    wraps a kernel template instance's header or weak-bodies file as an artifact
             unit, after checking the receipt: no in-memory instance
             symbol may reach C++.
    When:    render_kernel_units, for each file of the kernel's instance units.
    Expects: output_directory: where the file is written. file_name: its name; a `.cpp`
             is compiled, anything else is a header. text: its rendered text. leaks: the
             in-memory instance symbols that must not appear in it.
    Returns: an `instance_cpp` unit (compiled to `<stem>.o`) or an `instance_hpp` unit
             (listed in the plan's headers).
    Mutates: nothing.
    Fails:   never.
    Errors:  RuntimeError naming up to five symbols when any instance symbol survives in
             the text: a compiler bug, never a user error.
    """
    survived = [symbol for symbol in leaks if symbol in text]
    if survived:
        raise RuntimeError(f"template instance symbol(s) reached C++: {survived[:5]}")
    compiles = file_name.endswith(".cpp")
    return ArtifactUnit(
        kind="instance_cpp" if compiles else "instance_hpp",
        relative_path=file_name,
        output_root=output_directory,
        language="cxx",
        compiles=compiles,
        object_path=file_name[:-4] + ".o" if compiles else None,
        listed_in_plan_headers=not compiles,
        rewrite_when_unchanged=False,
        render_text=_already_rendered(text),
    )


def _already_rendered(contents: str):
    """Does:    makes a render function for text that has already been rendered.
    When:    every unit this file builds; ArtifactUnit takes a render function, not text.
    Expects: contents: the finished text.
    Returns: a zero-argument function returning `contents`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return lambda: contents


def _render_kernel_header(
    emitter: IrEmitter,
    output_directory: Path,
    *,
    unit_sink: "list[ArtifactUnit]",
    file_stem: str,
    source_label: str,
    ir_classes=(),
    ir_namespaces=(),
    ir_enums=(),
    ir_interfaces=(),
    ir_conversions=(),
    singleton_for: str | None = None,
    extra_header_lines=(),
    method_definitions_sink: "list | None" = None,
) -> None:
    """Does:    renders one kernel header and appends it to `unit_sink`: the preamble,
             `#pragma once`, any `extra_header_lines`, then the bodies of the given IR
             nodes in a fixed order (conversions, classes, namespaces, enums, interfaces).
    When:    render_kernel_units: one per class, NAMESPACE and CONVERSIONS host, then
             EV_enums, EV_interfaces and EV_errors.
    Expects: emitter: the one IrEmitter rendering the whole kernel. output_directory:
             where the header goes. unit_sink: the units so far. file_stem: the header's
             name without `.hpp`. source_label: what the preamble names as its source.
             ir_classes, ir_namespaces, ir_enums, ir_interfaces, ir_conversions: the
             IR nodes to render. singleton_for: the one SINGLETON class in this header,
             or None. extra_header_lines: lines placed before the bodies.
             method_definitions_sink: where out-of-line method definitions go, or None.
    Returns: nothing.
    Mutates: appends one unit to unit_sink; extends method_definitions_sink with the
             out-of-line definitions the emitter stashed for each class and interface;
             the emitter's own temp counters advance.
    Fails:   never.
    Errors:  none of its own; an error from the emitter propagates.

    A singleton is emitted as `class _<Name>` plus one global instance named `<Name>`, so
    user code's `<Name>->method()` resolves against the instance. Its header carries a
    comment explaining the rename and ends with the instance declaration.
    """
    rendered_bodies: list[str] = []
    for conversion_node in ir_conversions:
        rendered_bodies.append(emitter.emit_conversions(conversion_node))
    for class_node in ir_classes:
        class_body = emitter.emit_class(class_node)
        # A singleton is emitted as `class _<Name>` plus one global instance
        # named `<Name>`, so user code's `<Name>->method()` resolves against the
        # instance; the class itself has to be renamed out of the instance's way.
        if singleton_for == class_node.id.name:
            class_body = emitter._singleton_class_rename(class_body, class_node.id.name)
        rendered_bodies.append(class_body)
        # emit_class stashed this class's out-of-line method DEFINITIONS (none for
        # a template or singleton class, or in inline mode). They are gathered
        # into EV_method_defs.hpp, which is included after every class header, so
        # a body may use any kernel type. Headers that have no class with
        # out-of-line bodies pass no sink.
        if method_definitions_sink is not None:
            method_definitions_sink.extend(getattr(emitter, "_pending_class_defs", None) or [])
    for namespace_node in ir_namespaces:
        rendered_bodies.append(emitter.emit_namespace(namespace_node))
    for enum_node in ir_enums:
        rendered_bodies.append(emitter.emit_enum(enum_node))
    for interface_node in ir_interfaces:
        rendered_bodies.append(emitter.emit_interface(interface_node))
        # An interface's forwarders are defined out of line too (dispatch.py).
        if method_definitions_sink is not None:
            method_definitions_sink.extend(getattr(emitter, "_pending_class_defs", None) or [])
    body_text = "\n\n".join(rendered_bodies)

    header = _header_preamble(source_label)
    # Only a singleton's header explains the rename; no other header says anything here.
    if singleton_for is not None:
        header += (
            "//\n"
            f"// Singleton-class pattern: emitted as `class _{singleton_for}` with a\n"
            f"// global `{singleton_for}` instance (held in never-destroyed storage) so user-side\n"
            f"// `{singleton_for}->method(...)` lowers against the variable rather\n"
            "// than the type.\n"
        )
    contents = header + "#pragma once\n\n"
    # Only EV_interfaces.hpp carries extra lines (its forward declarations).
    if extra_header_lines:
        contents += "\n".join(extra_header_lines) + "\n\n"
    contents += f"{body_text}\n"
    # The singleton's one global instance follows the renamed class.
    if singleton_for is not None:
        contents += (
            f"\n// Singleton instance — provides the user-facing `{singleton_for}` identifier.\n"
            f"{emitter._singleton_instance_decl(singleton_for)}\n"
        )
    unit_sink.append(
        _kernel_header_unit(output_directory, f"{file_stem}.hpp", _already_rendered(contents))
    )


# The primitive names a POD struct field may have. One source of truth:
# primitives.pod_primitive_names() (kernel_headers.py reads the same function).
from compiler.common import primitives as _pod_prims

_POD_PRIMITIVE_NAMES = _pod_prims.pod_primitive_names()


def _is_pod_fixed_array(t) -> bool:
    """Does:    tests whether a type is `T[N]` with one literal extent over a POD scalar: C's
             `T name[N]`.
    When:    _is_pod_compatible_struct_field.
    Expects: t: a field's TypeRef.
    Returns: True for one positive integer extent over a POD primitive, not an ndarray
             and with no start dims; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    dims = getattr(t, "fixed_dims", None) or []
    extent = getattr(dims[0], "value", dims[0]) if len(dims) == 1 else None  # IntDim(15)
    return (
        isinstance(extent, int)
        and extent > 0
        and not getattr(t, "is_ndarray", False)
        and not getattr(t, "start_dims", None)
        and getattr(t, "name", None) in _POD_PRIMITIVE_NAMES
    )


def _is_raw_unsafe_handle(t) -> bool:
    """Does:    tests whether a type is `UNSAFE.HANDLE`, or any UNSAFE handle that lowers to a
             bare C pointer.
    When:    _is_pod_compatible_struct_field.
    Expects: t: a field's TypeRef, or None.
    Returns: True when it carries the UNSAFE adjective and its name lowers to a raw
             pointer; False otherwise, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None
        and "UNSAFE" in (getattr(t, "runtime_adjectives", None) or ())
        and _pod_prims.unsafe_lowers_to_raw_pointer(getattr(t, "name", "") or "")
    )


def _is_pod_compatible_struct_field(field_type, module_structs, enum_names, visiting=None) -> bool:
    """Does:    tests whether a STRUCT field's type is POD-compatible: a primitive scalar, an
             ENUM (int32-shaped), a fixed array of POD scalars, a raw-pointer UNSAFE
             handle, or a POD-compatible STRUCT (transitively). Pure AST.
    When:    _collect_boundary_pod_struct_names, for each field of each reachable struct;
             and itself, for a nested STRUCT.
    Expects: field_type: the field's TypeRef, or None. module_structs: the module's
             STRUCTs by name. enum_names: its ENUM names. visiting: the structs on the
             current path, or None at the top.
    Returns: True when POD-compatible. False for None, an array, an EMPTY-able field, a
             class, String, an interface, and for a struct that refers back to itself: a
             cycle is not POD.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # An array or an EMPTY-able field always carries a non-trivial member.
    if (
        field_type is None
        or getattr(field_type, "is_array", False)
        or getattr(field_type, "is_optional", False)
    ):
        return False
    # A fixed array of POD scalars (`int32[15] dims`) is C's inline array: POD
    # (`EvNdArr`'s dims / strides).
    if _is_pod_fixed_array(field_type):
        return True
    # A raw-pointer UNSAFE handle (`UNSAFE.HANDLE`) is a C `void *`: POD, and the C
    # layout of `EvArr.data`.
    if _is_raw_unsafe_handle(field_type):
        return True
    # A primitive scalar and an enum are POD by definition.
    if field_type.name in _POD_PRIMITIVE_NAMES or field_type.name in enum_names:
        return True
    # A nested STRUCT is POD only if every one of its own fields is. `visiting`
    # stops a self-referential struct from recursing forever: a cycle is not POD.
    if field_type.name in module_structs:
        visiting = visiting or set()
        if field_type.name in visiting:
            return False
        return all(
            _is_pod_compatible_struct_field(
                field.type, module_structs, enum_names, visiting | {field_type.name}
            )
            for field in module_structs[field_type.name].fields
        )
    # Anything else (a class, String, an interface) is a handle, not POD.
    return False


def _collect_boundary_pod_struct_names(program) -> set:
    """Does:    finds the STRUCTs that cross a FOREIGN BIND signature AND are POD-compatible
             (transitively). Pure AST.
    When:    _render_kernel_struct_headers, deciding which structs are only aliases here.
    Expects: program: the kernel's Program (its `foreigns`, `structs` and `enums`).
    Returns: the names: every struct a FOREIGN BIND names as its return type, a parameter
             or an extra return, closed over nested struct fields, then kept only when
             every field is POD-compatible. Empty when there is no FOREIGN or no STRUCT.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Boundary-POD-ness is COMPUTED from the FOREIGN binds, not a declaration flag, so it is
    derived here rather than read off IrStruct.is_boundary_pod (which reflects only the
    AST attribute and is False for e.g. DateTimeFields). A plain FOREIGN (not BIND) has no
    C signature to cross, so it seeds nothing.
    """
    foreign_declarations = getattr(program, "foreigns", None) or []
    struct_declarations = getattr(program, "structs", None) or []
    # No FOREIGN or no STRUCT means nothing can cross the boundary.
    if not foreign_declarations or not struct_declarations:
        return set()
    module_structs = {struct.name: struct for struct in struct_declarations}
    enum_names = {enum.name for enum in (getattr(program, "enums", None) or [])}
    # Seed with every STRUCT a FOREIGN BIND names directly: its return type,
    # its parameters, its extra returns. A plain FOREIGN (not BIND) has no C
    # signature to cross, so it seeds nothing.
    seeded_struct_names: set = set()
    for foreign_declaration in foreign_declarations:
        if not getattr(foreign_declaration, "is_bind", False):
            continue
        return_type = foreign_declaration.return_type
        if return_type is not None and return_type.name in module_structs:
            seeded_struct_names.add(return_type.name)
        for parameter in getattr(foreign_declaration, "params", None) or []:
            if parameter.type is not None and parameter.type.name in module_structs:
                seeded_struct_names.add(parameter.type.name)
        for extra_return in getattr(foreign_declaration, "extra_returns", None) or []:
            if extra_return.type is not None and extra_return.type.name in module_structs:
                seeded_struct_names.add(extra_return.type.name)
    # Close over nested STRUCT fields: a struct inside a boundary struct crosses too.
    reachable_struct_names: set = set()
    pending_struct_names = list(seeded_struct_names)
    while pending_struct_names:
        struct_name = pending_struct_names.pop()
        # Already visited, or a name that is not a STRUCT of this module.
        if struct_name in reachable_struct_names or struct_name not in module_structs:
            continue
        reachable_struct_names.add(struct_name)
        for field in module_structs[struct_name].fields:
            if (
                field.type is not None
                and field.type.name in module_structs
                and field.type.name not in reachable_struct_names
            ):
                pending_struct_names.append(field.type.name)
    # Only the POD-compatible ones get the global C form; the rest stay in-namespace.
    return {
        struct_name
        for struct_name in reachable_struct_names
        if all(
            _is_pod_compatible_struct_field(field.type, module_structs, enum_names)
            for field in module_structs[struct_name].fields
        )
    }


def _render_kernel_struct_headers(
    ir_emitter: IrEmitter, program, output_directory: Path, unit_sink: "list[ArtifactUnit]"
) -> None:
    """Does:    renders the POD-declaration headers and appends them, in this order: one
             `EV_<name>.hpp` per class-dependent UNION, then EV_unions.hpp,
             EV_struct_aliases.hpp and EV_structs.hpp.
    When:    render_kernel_units, after EV_errors.
    Expects: ir_emitter: the kernel's IrEmitter. program: the kernel's Program, for the
             boundary-POD and union scans. output_directory: where the headers go.
             unit_sink: the units so far.
    Returns: nothing.
    Mutates: appends the units to unit_sink; the emitter's temp counters advance.
    Fails:   never; each fixed header is produced even when empty, so its include always
             resolves.
    Errors:  none of its own; an error from the emitter propagates.

      - EV_unions.hpp — kernel UNION storage, early-include. A union whose arms hold a
        kernel value class gets its own EV_<name>.hpp instead; one that crosses a FOREIGN
        BIND is only an alias to its C form in EV_cstructs.h (the boundary-STRUCT rule).
      - EV_struct_aliases.hpp — early-include `using <name> = ::_EV_ENVZN_<name>;`
        aliases for FOREIGN-BIND-crossing (boundary-POD) structs; their global
        POD form lives in EV_foreign.hpp.
      - EV_structs.hpp — late-include in-namespace definitions for every other
        struct, plus the blittable trait specializations.

    `STATUS` is excluded: its C++ form `_EvStatus` is hand-written. No Envzn
    method bodies are rendered here — only struct, union, field and alias declarations.
    """
    struct_nodes = ir_emitter.ir.root.structs
    boundary_pod_struct_names = _collect_boundary_pod_struct_names(program)
    alias_lines: list[str] = []
    struct_definitions: list[str] = []
    blittable_trait_lines: list[str] = []
    for struct_node in struct_nodes:
        # STATUS is the hand-written `_EvStatus` (EV_status.hpp); emitting it would collide.
        if struct_node.id.name == "STATUS":
            continue
        # A boundary-POD struct's real definition is the global `::_EV_ENVZN_<name>`
        # in EV_foreign.hpp, so in the namespace it is only an alias. Every other
        # struct is defined here in full.
        if struct_node.id.name in boundary_pod_struct_names:
            alias_lines.append(f"using {struct_node.id.name} = ::_EV_ENVZN_{struct_node.id.name};")
        else:
            struct_definitions.append(ir_emitter.emit_struct(struct_node))
        # A blittable struct routes EvArray<T> to the flat _ValueArray backing.
        # The eligibility and spec logic is shared with the module path
        # (emitter/shell.py) through cxx_emit/blittable_traits; the String family
        # stays on _ObjectArray. Kernel VALUE CLASSes get theirs in
        # render_kernel_units' forward-declaration block.
        from compiler.cxx_emit.blittable_traits import is_trait_eligible, trait_spec

        if is_trait_eligible(struct_node, ir_emitter.u.is_blittable):
            blittable_trait_lines.append(trait_spec(struct_node))
    generation_stamp = _generation_stamp()

    # Kernel-internal UNION storage goes in its OWN early-include header
    # (EV_unions.hpp, sequenced right after EV_enums.hpp by
    # kernel_headers.render_kernel_includes_hpp), not with the structs, which
    # late-include after String. A union's arms are primitives (raw int64/float64
    # storage), so it is dependency-free and must precede any per-class header
    # that names a union as a field type (e.g. Number's `NumStore store`). The
    # file is always produced, empty-but-valid when the kernel has no UNION, so
    # the unconditional `#include "EV_unions.hpp"` always resolves.
    from compiler.cxx_emit.kernel_headers import class_dependent_unions

    _late_unions = class_dependent_unions(program)
    # A union that crosses a FOREIGN BIND is defined ONCE, as C, in EV_cstructs.h;
    # the namespace holds only an alias to it (the boundary-STRUCT rule).
    from compiler.cxx_emit.kernel_headers import collect_boundary_pod_union_names

    _c_unions = collect_boundary_pod_union_names(program)
    union_definitions = [
        (
            f"using {union_node.id.name} = ::_EV_ENVZN_{union_node.id.name};"
            if union_node.id.name in _c_unions
            else ir_emitter.emit_union(union_node)
        )
        for union_node in getattr(ir_emitter.ir.root, "unions", ())
        if union_node.id.name not in _late_unions
    ]
    # A union whose arms hold a kernel value class gets its own
    # EV_<name>.hpp, which kernel_include_order places topologically.
    for union_node in getattr(ir_emitter.ir.root, "unions", ()):
        if union_node.id.name in _late_unions:
            _text = (
                "// AUTO-GENERATED kernel UNION storage (class-dependent arms).\n"
                "#pragma once\n" + ir_emitter.emit_union(union_node) + "\n"
            )
            unit_sink.append(
                _kernel_header_unit(
                    output_directory,
                    f"EV_{union_node.id.name.lower()}.hpp",
                    _already_rendered(_text),
                )
            )
    unions_header = [
        "// AUTO-GENERATED kernel UNION storage definitions.",
        f"// Generated by: {generation_stamp}",
        "// Source of truth: UNION declarations in kernel .ev files. Do not edit",
        "// by hand. Regenerate by recompiling the ENVZN kernel module.",
        "//",
        "// Early-include (right after EV_enums.hpp): a UNION's arms are",
        "// primitives, so it is dependency-free and must precede any per-class",
        "// header that names it as a field type (e.g. Number's `NumStore store`).",
        "//",
        "// This file is NOT namespace-wrapped — include it from inside a",
        "// `namespace ENVZN { ... }` block in ENVZN.hpp.",
        "#pragma once",
        "",
    ]
    unions_contents = "\n".join(unions_header) + (
        "\n\n".join(union_definitions) + "\n" if union_definitions else ""
    )
    unit_sink.append(
        _kernel_header_unit(output_directory, "EV_unions.hpp", _already_rendered(unions_contents))
    )

    aliases_header = [
        "// AUTO-GENERATED kernel STRUCT boundary aliases.",
        f"// Generated by: {generation_stamp}",
        "// Source of truth: STRUCTs in `structs.ev` that cross a FOREIGN BIND",
        "// boundary. Do not edit by hand.",
        "//",
        "// Each `using <name> = ::_EV_ENVZN_<name>;` aliases the global",
        "// POD form emitted into EV_foreign.hpp. Early-include (before any",
        "// per-class hpp that uses one of these aliases) — the global POD",
        "// form is in scope at global `::` from EV_foreign.hpp.",
        "//",
        "// This file is NOT namespace-wrapped — include it from inside a",
        "// `namespace ENVZN { ... }` block in ENVZN.hpp.",
        "#pragma once",
        "",
    ]
    aliases_contents = "\n".join(aliases_header) + (
        "\n".join(alias_lines) + "\n" if alias_lines else ""
    )
    unit_sink.append(
        _kernel_header_unit(
            output_directory, "EV_struct_aliases.hpp", _already_rendered(aliases_contents)
        )
    )

    structs_header = [
        "// AUTO-GENERATED kernel STRUCT in-namespace definitions.",
        f"// Generated by: {generation_stamp}",
        "// Source of truth: non-FOREIGN STRUCTs in `structs.ev`. Do not",
        "// edit by hand. Regenerate by recompiling the ENVZN kernel module.",
        "//",
        "// Late-include (after String) — some structs have `String` fields",
        "// whose inline copy ctors call `String::clone()`, which needs String",
        "// complete. `EV_struct_aliases.hpp` carries the early-include",
        "// boundary-POD `using` aliases.",
        "//",
        "// `STATUS` is excluded — its C++ form (`_EvStatus`) lives in",
        "// EV_status.hpp because the compiler emits `STATUS` references",
        "// as `_EvStatus` rather than the verbatim name.",
        "//",
        "// This file is NOT namespace-wrapped — include it from inside a",
        "// `namespace ENVZN { ... }` block in ENVZN.hpp.",
        "#pragma once",
        "",
    ]
    structs_contents = (
        "\n".join(structs_header)
        + "\n\n".join(struct_definitions)
        + ("\n" if struct_definitions else "")
    )
    # The trait block appears only when some struct is blittable.
    if blittable_trait_lines:
        structs_contents += (
            "\n// Blittability traits — these STRUCTs copy as plain bytes (ev_is_blittable,\n"
            "// EV_handles.hpp).\n" + "\n".join(blittable_trait_lines) + "\n"
        )
    unit_sink.append(
        _kernel_header_unit(output_directory, "EV_structs.hpp", _already_rendered(structs_contents))
    )


def render_kernel_units(
    evir,
    program: "Program",
    output_directory: Path,
    foreign_meta=None,
) -> "list[ArtifactUnit]":
    """Does:    renders the kernel's headers and compiled units as artifact units, in write
             order, from an EvIR that has already been lowered, verified and certified.
    When:    cxx_emit/driver.emit_kernel, for the bootstrap kernel build.
    Expects: evir: the kernel's EvIR (the caller ran driver/lowering_sequence
             .lower_and_verify). program: the kernel's Program, which drives
             orchestration (which headers exist, their order, the error closure, lookup
             by name). output_directory: where every unit goes. foreign_meta: the
             manifest's `foreign` block, or None.
    Returns: the units through cxx_emit/driver.unity_batches: a header per class,
             NAMESPACE and CONVERSIONS host, EV_enums, EV_interfaces, EV_errors, the
             struct and union headers, the template-instance units when there are any,
             EV_statics.hpp, EV_method_defs.hpp, EV_method_bodies.cpp,
             EV_kernel_includes.hpp, EV_cstructs.h, EV_foreign.hpp, and
             EV_thread_entry.cpp when the kernel has a raw thread entry.
    Mutates: nothing outside the units; it writes no file.
    Fails:   never.
    Errors:  RuntimeError from _kernel_instance_unit when an instance symbol reaches C++,
             a compiler bug; otherwise an error from the emitter propagates.

    ONE IrEmitter renders every class: its temp counters accumulate across classes, so
    per-class emitters would change the emitted bytes. The IR drives every body; the
    lookups read the emitter's own DROP-FREE copy of the EvIR, else a leaked IrDrop
    renders a stray `#line` and blank line per drop. A kernel lowered with its template
    instances renders them into units of their own, from IR whose instance symbols are
    renamed, and the per-class walk sees the kernel WITHOUT
    instances or generic templates (a generic emits no C++). A CONVERSIONS host is
    rendered by the conversions loop, never as a class, so its `_cv_*` operators are not
    dropped. Out-of-line definitions are split (C18): a small body
    stays inline in EV_method_defs.hpp, every other goes to EV_method_bodies.cpp,
    compiled into libENVZN. EV_buildinfo_data.hpp is not rendered here: it is
    provenance, written by the driver. The conversion-order check over the written
    headers is the driver's (driver/kernel_header_checks.py), since it reports a
    diagnostic.
    """
    units: "list[ArtifactUnit]" = []
    # A kernel lowered with its template instances renders them into
    # units of their own, from IR whose instance symbols are renamed; the
    # per-class orchestration below walks the kernel WITHOUT instances or generic
    # templates (a generic emits no C++).
    from compiler.cxx_emit import instances as template_instances

    found_instances = template_instances.instances_of(evir)
    if found_instances or getattr(evir.target, "monomorphized", False):
        evir = template_instances.rename(evir, found_instances, "ENVZN")
        if getattr(evir.target, "monomorphized", False):
            evir = template_instances.drop_generic_methods(evir)
        program = template_instances.kernel_view(program)
    ir_emitter = IrEmitter(evir)
    # Each non-template, non-singleton class renders a DECLARATION-only
    # EV_<name>.hpp; its method DEFINITIONS are gathered here and rendered into
    # EV_method_defs.hpp, which EV_kernel_includes.hpp pulls in AFTER every class
    # header — so a kernel body may use any kernel type without an ordering
    # constraint.
    out_of_line_method_definitions: list[str] = []
    # IrEmitter renders a DROP-FREE view (it strips the IrDrop scope-exit markers
    # on construction). The lookups below read nodes from the EvIR and hand them
    # back to the emitter, so they must read the SAME stripped module — else a
    # leaked IrDrop renders a stray `#line` and blank line per drop.
    evir = ir_emitter.ir

    class_node_by_name = {node.id.name: node for node in evir.root.classes}
    namespace_node_by_name = {node.id.name: node for node in evir.root.namespaces}
    enum_node_by_name = {node.id.name: node for node in evir.root.enums}
    interface_node_by_name = {node.id.name: node for node in evir.root.interfaces}
    conversion_node_by_name = {node.name: node for node in evir.root.conversions}

    error_classes_in_superclass_order = error_subclass_closure(program)
    error_class_names = {error_class.name for error_class in error_classes_in_superclass_order}

    # One header per class, in AST order (the order the include aggregator expects).
    for class_declaration in program.classes:
        # The Error family is rendered together into EV_errors.hpp further down.
        if class_declaration.name in error_class_names:
            continue
        # A CONVERSIONS host is a NAMESPACE class that also carries operators.
        # The conversions loop below owns it, because `emit_conversions` emits the
        # helpers AND the operators into ONE namespace; taking the plain-namespace
        # path here would emit the helpers only and silently drop every `_cv_*`
        # operator (modules then fail with "no member named '_cv_into__…'").
        if getattr(class_declaration, "operators", None):
            continue
        # A NAMESPACE is its own construct (IrNamespace) and renders through the
        # namespace path, never as a class (CharClassifier, HexCodec, Math,
        # FloatFormat, UTFCodec, …).
        if class_declaration.is_namespace:
            _render_kernel_header(
                ir_emitter,
                output_directory,
                unit_sink=units,
                file_stem=f"EV_{class_declaration.name.lower()}",
                source_label=f"NAMESPACE declaration ({class_declaration.name}.ev)",
                ir_namespaces=[namespace_node_by_name[class_declaration.name]],
            )
            continue
        singleton_name = class_declaration.name if class_declaration.is_singleton else None
        _render_kernel_header(
            ir_emitter,
            output_directory,
            unit_sink=units,
            file_stem=f"EV_{class_declaration.name.lower()}",
            source_label=f"CLASS declaration ({class_declaration.name}.ev)",
            ir_classes=[class_node_by_name[class_declaration.name]],
            singleton_for=singleton_name,
            method_definitions_sink=out_of_line_method_definitions,
        )

    for conversions_declaration in getattr(program, "conversions", None) or []:
        _render_kernel_header(
            ir_emitter,
            output_directory,
            unit_sink=units,
            file_stem=f"EV_{conversions_declaration.name.lower()}",
            source_label=f"CONVERSIONS declaration ({conversions_declaration.name}.ev)",
            ir_conversions=[conversion_node_by_name[conversions_declaration.name]],
        )

    _render_kernel_header(
        ir_emitter,
        output_directory,
        unit_sink=units,
        file_stem="EV_enums",
        source_label="ENUM declarations (enums.ev)",
        ir_enums=[enum_node_by_name[enum_declaration.name] for enum_declaration in program.enums],
    )

    interface_forward_declarations = _interface_forward_decls(program)
    # Forward-declare the value-class-backed primitive backings (Number / Complex /
    # Decimal128). A `WHEN K IMPLEMENTS <I>` predicate may name one (e.g.
    # `is_same_v<K, Decimal128>` so decimal128 routes to the Hashable arm) inside a
    # class emitted BEFORE that primitive; is_same_v only needs an incomplete type,
    # so an early forward declaration resolves the reference.
    from compiler.common import primitives

    value_class_backing_forward_declarations = [
        f"class {backing_name};" for backing_name in sorted(primitives.value_class_backing_names())
    ]
    # Blittable VALUE CLASSes need their `ev_is_blittable<T>` specialization
    # emitted EARLY (before any EvArray<T> instantiation inside a later class
    # body) — the kernel counterpart of the module path (emitter/shell.py), via
    # the SHARED cxx_emit/blittable_traits helper so the two never drift again.
    # Kernel headers already sit inside `namespace ENVZN` (where ev_is_blittable
    # lives), so no namespace juggling. The spec names an incomplete forward-
    # declared type — legal; EvArray<T> needs T complete and instantiates later.
    from compiler.cxx_emit.blittable_traits import is_trait_eligible, trait_spec, forward_decl

    blittable_value_classes = [
        class_node
        for class_node in evir.root.classes
        if getattr(class_node, "is_value_class", False)
        and is_trait_eligible(class_node, ir_emitter.u.is_blittable)
    ]
    blittable_value_class_forward_declarations = [
        forward_decl(class_node, "class") for class_node in blittable_value_classes
    ]
    blittable_value_class_traits = [
        trait_spec(class_node) for class_node in blittable_value_classes
    ]
    all_forward_declarations = (
        value_class_backing_forward_declarations
        + blittable_value_class_forward_declarations
        + interface_forward_declarations
    )
    # The forward-declaration block appears only when there is something to declare.
    interfaces_extra_lines = (
        [
            "// Forward declarations of kernel classes/structs referenced by",
            "// interface signatures / WHEN-IMPLEMENTS predicates but not yet emitted.",
        ]
        + all_forward_declarations
        if all_forward_declarations
        else []
    )
    # The trait block appears only when some value class is blittable.
    if blittable_value_class_traits:
        interfaces_extra_lines = (
            interfaces_extra_lines
            + [
                "",
                "// Blittable VALUE CLASS ev_is_blittable specializations "
                "(they copy as plain bytes).",
            ]
            + blittable_value_class_traits
        )
    _render_kernel_header(
        ir_emitter,
        output_directory,
        unit_sink=units,
        file_stem="EV_interfaces",
        source_label="INTERFACE declarations (interfaces.ev et al)",
        ir_interfaces=[
            interface_node_by_name[interface_declaration.name]
            for interface_declaration in program.interfaces
        ],
        extra_header_lines=interfaces_extra_lines,
        method_definitions_sink=out_of_line_method_definitions,
    )

    _render_kernel_header(
        ir_emitter,
        output_directory,
        unit_sink=units,
        file_stem="EV_errors",
        source_label="CLASS declarations (Error.ev)",
        ir_classes=[
            class_node_by_name[error_class.name]
            for error_class in error_classes_in_superclass_order
        ],
        method_definitions_sink=out_of_line_method_definitions,
    )

    _render_kernel_struct_headers(ir_emitter, program, output_directory, units)
    instance_units = None
    if found_instances:
        instance_units = template_instances.kernel_instance_units(ir_emitter, found_instances)
        units.append(
            _kernel_header_unit(
                output_directory,
                "EV_instance_decls.hpp",
                _already_rendered(instance_units.forward_decls),
            )
        )
        for file_name, text in instance_units.files:
            units.append(
                _kernel_instance_unit(
                    output_directory, file_name, text, leaks=[i.symbol for i in found_instances]
                )
            )
    # EV_buildinfo_data.hpp is not rendered here: it is provenance, not emission,
    # so driver/buildinfo._write_kernel_buildinfo writes it after these units.
    # A13: the accessor of every IDENTITY static a kernel body read, rendered last
    # so every body (instances included) has recorded its uses. They get their own
    # header, EV_statics.hpp, which the aggregator includes right after
    # EV_structs.hpp: `Identity` is complete there, and it precedes every body that
    # can call them, a NAMESPACE's inline methods (EV_fields.hpp) as well as the
    # out-of-line definitions.
    _render_statics_header(output_directory, units, ir_emitter.static_value_block(namespaced=False))
    # C18: a small body stays inline in EV_method_defs.hpp, where
    # every consumer's optimizer can inline it; every other is defined once, in
    # EV_method_bodies.cpp, compiled into libENVZN (decl_class.LIB_MARK).
    from compiler.cxx_emit.emitter.decl_class import DeclClassMixin as _DC

    _mark = _DC.LIB_MARK
    inline_definitions = [d for d in out_of_line_method_definitions if not d.startswith(_mark)]
    library_definitions = [
        d[len(_mark) :] for d in out_of_line_method_definitions if d.startswith(_mark)
    ]
    _render_method_definitions_header(output_directory, inline_definitions, units)
    units.append(
        ArtifactUnit(
            kind="entry_cpp",
            relative_path="EV_method_bodies.cpp",
            output_root=output_directory,
            language="cxx",
            compiles=True,
            object_path="EV_method_bodies.o",
            listed_in_plan_headers=False,
            rewrite_when_unchanged=False,
            render_text=_already_rendered(
                "// AUTO-GENERATED — the kernel's library method bodies (C18). Do not edit.\n"
                '#include "ENVZN.hpp"\n\nnamespace ENVZN {\n\n'
                + "\n\n".join(library_definitions)
                + "\n\n} // namespace ENVZN\n"
            ),
        )
    )
    # The include aggregator and the FOREIGN glue are rewritten on every build
    # (`write_text`, never write-if-changed), as they always have been.
    units.append(
        _kernel_header_unit(
            output_directory,
            "EV_kernel_includes.hpp",
            _already_rendered(render_kernel_includes_hpp(program, instance_units=instance_units)),
            rewrite_when_unchanged=True,
        )
    )
    units.append(
        _kernel_header_unit(
            output_directory,
            "EV_cstructs.h",
            _already_rendered(render_kernel_cstructs_h(program)),
            rewrite_when_unchanged=True,
        )
    )
    units.append(
        _kernel_header_unit(
            output_directory,
            "EV_foreign.hpp",
            _already_rendered(render_kernel_foreign_hpp(program, foreign_meta)),
            rewrite_when_unchanged=True,
        )
    )
    # A raw thread's C entry: one compiled
    # unit of its own, because C links to it by name and it must be defined once.
    thread_entry = getattr(evir.root, "thread_entry", None)
    if thread_entry is not None:
        units.append(
            ArtifactUnit(
                kind="entry_cpp",
                relative_path="EV_thread_entry.cpp",
                output_root=output_directory,
                language="cxx",
                compiles=True,
                object_path="EV_thread_entry.o",
                listed_in_plan_headers=False,
                rewrite_when_unchanged=False,
                render_text=_already_rendered(ir_emitter.emit_thread_entry(thread_entry)),
            )
        )
    from compiler.cxx_emit.driver import unity_batches

    return unity_batches(units, module="ENVZN")


def _render_statics_header(
    output_directory: Path, unit_sink: "list[ArtifactUnit]", static_lines
) -> None:
    """Does:    renders EV_statics.hpp — the kernel's IDENTITY accessors (A13), unwrapped
             and guarded — and appends it.
    When:    render_kernel_units, after every body is rendered so each has recorded its
             uses; tests/test_identity_static.py.
    Expects: output_directory: where the header goes. unit_sink: the units so far.
             static_lines: the accessor lines, possibly empty.
    Returns: nothing.
    Mutates: appends one unit to unit_sink.
    Fails:   never; with no accessor the file holds a `(none ...)` comment, because the
             aggregator includes it unconditionally.
    Errors:  never.
    """
    header = _header_preamble("IDENTITY static accessors")
    body = "\n".join(static_lines) if static_lines else "// (none — no kernel body reads IDENTITY)"
    contents = (
        header
        + "//\n"
        + "// NOT namespace-wrapped — EV_kernel_includes.hpp includes it inside\n"
        + "// `namespace ENVZN`, right after EV_structs.hpp.\n"
        + "#pragma once\n\n"
        + body
        + "\n"
    )
    unit_sink.append(
        _kernel_header_unit(output_directory, "EV_statics.hpp", _already_rendered(contents))
    )


def _render_method_definitions_header(
    output_directory: Path,
    method_definitions: "list[str]",
    unit_sink: "list[ArtifactUnit]",
    # DEAD-CANDIDATE 2026-12-03 — no caller passes it (the IDENTITY accessors render in
    # EV_statics.hpp). Remove after a clean full run:
    # static_lines=(),
) -> None:
    """Does:    renders EV_method_defs.hpp — the kernel's inline out-of-line method
             DEFINITIONS — and appends it.
    When:    render_kernel_units, with the definitions that stay inline (C18).
    Expects: output_directory: where the header goes. method_definitions: the definition
             texts. unit_sink: the units so far.
    Returns: nothing.
    Mutates: appends one unit to unit_sink.
    Fails:   never; with no definition (inline mode) the file is a stub comment, because
             the aggregator includes it unconditionally.
    Errors:  never.

    EV_kernel_includes.hpp pulls it in LAST (after every class header), inside
    `namespace ENVZN`, so each `inline Class::method(){...}` sees every kernel type
    complete.
    """
    header = _header_preamble("out-of-line kernel method definitions")
    # In inline mode no definitions were gathered; the file is still produced, as
    # a stub, because the aggregator includes it unconditionally.
    body = (
        "\n\n".join(method_definitions)
        if method_definitions
        else ("// (empty — method bodies are inline in this build)")
    )
    # DEAD-CANDIDATE 2026-12-03 — no caller passes `static_lines` (the IDENTITY accessors
    # render in EV_statics.hpp, `_render_statics_header`), so this branch never runs.
    # Remove after a clean full run:
    # if static_lines:
    #     body = "\n".join(static_lines) + "\n" + body
    contents = (
        header
        + "//\n"
        + "// NOT namespace-wrapped — EV_kernel_includes.hpp includes it inside\n"
        + "// `namespace ENVZN`, after every class header, so all types are complete.\n"
        + "#pragma once\n\n"
        + body
        + "\n"
    )
    unit_sink.append(
        _kernel_header_unit(output_directory, "EV_method_defs.hpp", _already_rendered(contents))
    )
