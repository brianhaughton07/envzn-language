# compiler/analyze/module_structure_diagnostics.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Module-structure rules checked on a module's parsed source files before they are merged: one
top-level declaration per file named after it (§17), the MODULE line (E9049 / E9050), an empty or
declaration-less file (E9025), a type declared in two files (E9010), FOREIGN placement, and the
file-scoped ALIAS rewrite. Moved out of module_driver.py in Phase 4 of 11 of the compiler stage
restructure; the build runs the per-file half as the parse driver's `after_each_file`, so diagnostics
keep their order."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.common.kernel_surface import KernelSurface

from dataclasses import fields as dc_fields
from dataclasses import is_dataclass
from pathlib import Path

from compiler.common import ces
from compiler.analyze.cross_module_diagnostics import _validate_all_foreigns
from compiler.analyze.foreign_bind_diagnostics import check_against_c_catalog

from compiler.analyze.cross_module_diagnostics import _alias_error
from compiler.analyze.support import apply_aliases
from compiler.common.ast_nodes import AliasDecl
from compiler.common.ast_nodes import IdentityExpr
from compiler.common.ast_nodes import Program
from compiler.common.ast_nodes import TypeRef
from compiler.common.ast_nodes import VarRef


def _validate_file_org(path: Path, program: Program) -> None:
    """Enforce §17 file-placement rules for module-mode `.ev` files."""
    name = path.name
    # THE PARSER OWNS §17 PLACEMENT — do not re-check it here. `_file_rule`
    # (parse/parser/support.py:229) classifies the file by basename, and
    # `_check_decl_placement` (parse/parser/stmt_control.py:197) fires the
    # located, coded diagnostic inline as each top-level keyword is consumed:
    #   interfaces.ev + CLASS/ENUM        -> E9003
    #   structs.ev + CLASS/ENUM/IFACE/GRP -> E9004
    #   enums.ev + CLASS/IFACE/GRP/STRUCT -> E9031
    #   regular file + GROUP              -> E9007
    # and, once the whole file is read, `_check_regular_file_layout`
    # (parse/parser/decl_toplevel.py) judges a regular file's layout:
    #   a second principal                -> E9005
    #   a STRUCT / ENUM outside a class file, or beside another lone one
    #                                     -> E9008 / E9031
    # Nothing outside the parser is filename-aware — the lexer takes
    # `source_file` only to stamp locations, and analyze/verify/emit never
    # branch on it. This function ran on the finished Program and could only
    # ever fire SECOND, so its copies of those five rules were unreachable
    # (deleted 2026-08-05, #57; probe-verified per site, then a clean
    # full-suite run).
    #
    # The three early returns below ARE load-bearing: they exempt the three
    # special files from the one-decl-per-file rule at the end of the function.
    if name in ("interfaces.ev", "structs.ev", "enums.ev"):
        return
    # All other files hold one principal (CLASS / NAMESPACE / INTERFACE /
    # PRIMITIVE / CONVERSIONS) or a lone STRUCT or ENUM; a class file may also hold
    # its own structs and enums, which are file-scoped (E9073, checked across the
    # module's files in `check_class_file_type_scope`). The parser owns all of it.
    # The GROUP (E9007) and ENUM (E9031) checks that used to sit here were
    # deleted with the five above — same reason, same evidence.
    #


def _resolve_aliases_per_file(programs: list["Program"], kernel_surface: "KernelSurface") -> None:
    """#48 ALIAS — FILE-SCOPED dep-import resolution. Runs after parsing every .ev
    but BEFORE `_merge_programs`, so each Program still owns ONLY its own file's
    `aliases` and TypeRefs — the alias binding is naturally scoped to its file (the
    merge would otherwise collapse per-file identity, and TypeRefs carry no source
    file). Doing it here is what makes `ALIAS` file-local without a per-file scope
    container.

    A TYPE alias (`ALIAS Mod::Type`) rewrites every BARE mention of `Type` in its
    file — in a type annotation (`TypeRef`) or a CREATE/THROW/MATCH-WHEN class-name
    position — to the qualified `Mod::Type` (via `apply_aliases`), so the downstream
    namespace/symbol/emit pipeline resolves it as the dep type, exactly as if the
    developer had written `Mod::Type` at each site. A short name that ALSO names a
    type declared in the same file, or is aliased twice, is ambiguous → E2108 (any
    collision must fail; Brian 2026-07-17). The alias TARGET's EXISTENCE (`Mod::Type`
    is a real type) is checked in the second pass, `_validate_namespaces`, which
    holds the dep universe. Namespace-function aliases (`ALIAS Ns.func`) bind a call
    name, not a type, and are resolved at call sites (a later increment)."""
    # namespace → member function names, for the whole-namespace `ALIAS Ns` form
    # (import-all). Kernel namespaces (Math, HexCodec, …) + this module's own
    # namespaces (across all files). A dep namespace's members are not expandable
    # here (whole-import of a dep namespace is rejected in _validate_namespaces).
    members_by_namespace: dict = {
        namespace_name: set(member_names)
        for namespace_name, member_names in kernel_surface.namespace_members().items()
    }
    for any_file_program in programs:
        for class_decl in any_file_program.classes:
            # Only a NAMESPACE's functions can be imported by a whole-namespace ALIAS.
            if getattr(class_decl, "is_namespace", False):
                members_by_namespace.setdefault(class_decl.name, set()).update(
                    method.name for method in class_decl.methods
                )

    for file_program in programs:
        aliases = getattr(file_program, "aliases", None) or []
        # A file with no ALIAS lines has nothing to rewrite.
        if not aliases:
            continue
        local_types = {
            declaration.name
            for declaration in (
                file_program.classes
                + file_program.structs
                + file_program.enums
                + file_program.interfaces
                + file_program.groups
            )
        }
        local_methods = {
            method.name for class_decl in file_program.classes for method in class_decl.methods
        }
        type_map: dict = {}
        func_map: dict = {}
        aliases_by_short_name: dict = {}  # any bound short name → its decl (cross-kind collision)
        # PASS 1 — explicit type + single-function aliases.
        for alias in aliases:
            # Whole-namespace imports expand in pass 2, once every explicit name is bound.
            if alias.is_whole_namespace:
                continue
            # The same short name bound twice in one file is ambiguous, whatever the kinds.
            if alias.short_name in aliases_by_short_name:
                _alias_error(
                    2108,
                    alias,
                    f"'{alias.short_name}' is aliased more than once in "
                    f"this file (to '{aliases_by_short_name[alias.short_name].qualified_name}' and "
                    f"'{alias.qualified_name}')",
                )
            # `ALIAS Ns.func` binds a call name, so it collides with local methods.
            if alias.is_namespace_func:
                if alias.short_name in local_methods:
                    _alias_error(
                        2108,
                        alias,
                        f"the alias name '{alias.short_name}' already "
                        f"names a method in this file — a bare `{alias.short_name}"
                        f"(...)` would be ambiguous; rename or qualify",
                    )
                func_map[alias.short_name] = alias
            # `ALIAS Mod::Type` binds a type name, so it collides with local types.
            else:
                if alias.short_name in local_types:
                    _alias_error(
                        2108,
                        alias,
                        f"the alias name '{alias.short_name}' already "
                        f"names a type declared in this file — remove the "
                        f"alias or rename the local type",
                    )
                type_map[alias.short_name] = alias
            aliases_by_short_name[alias.short_name] = alias
        # PASS 2 — whole-namespace imports: expand each real namespace into one
        # func-alias per member (so the existing namespace-function rewrite handles
        # the bare calls). Every imported name must clear the SAME collision bar.
        for alias in aliases:
            # Explicit aliases were handled in pass 1.
            if not alias.is_whole_namespace:
                continue
            members = members_by_namespace.get(alias.qualified_name)
            if not members:
                continue  # unknown namespace → E2107 in _validate_namespaces
            for member_name in sorted(members):
                # An imported function that a local method already names would make a bare call ambiguous.
                if member_name in local_methods:
                    _alias_error(
                        2108,
                        alias,
                        f"importing namespace '{alias.qualified_name}' "
                        f"brings in '{member_name}', which already names a method in this "
                        f"file — a bare `{member_name}(...)` would be ambiguous",
                    )
                target = f"{alias.qualified_name}.{member_name}"
                previous_alias = aliases_by_short_name.get(member_name)
                # The name is already bound in this file; only the same target is tolerated.
                if previous_alias is not None:
                    if previous_alias.qualified_name == target:
                        continue  # same target (a redundant explicit alias) — fine
                    _alias_error(
                        2108,
                        alias,
                        f"importing namespace '{alias.qualified_name}' "
                        f"brings in '{member_name}', already aliased to "
                        f"'{previous_alias.qualified_name}'",
                    )
                func_map[member_name] = AliasDecl(
                    qualified_name=target,
                    short_name=member_name,
                    is_namespace_func=True,
                    source_file=alias.source_file,
                    line=alias.line,
                )
                aliases_by_short_name[member_name] = func_map[member_name]
        apply_aliases(file_program, type_map, func_map)


_GROUPING_FILES = ("interfaces.ev", "structs.ev", "enums.ev")


def _class_file_types(ev_files, programs) -> dict:
    """The module's class-file types, I.N (g.i): each STRUCT or ENUM declared at the
    top level of a regular file whose principal is a CLASS (not a NAMESPACE, a
    CONVERSIONS block or a PRIMITIVE). Returns name → (the declaring file's index,
    the grouping file the type could move to)."""
    declared_in: dict = {}
    for file_index, (source_file, program) in enumerate(zip(ev_files, programs)):
        if Path(source_file).name in _GROUPING_FILES:
            continue
        holds_a_class = any(
            not getattr(class_decl, "is_namespace", False)
            and not getattr(class_decl, "is_primitive", False)
            for class_decl in program.classes
        )
        if not holds_a_class or program.interfaces:
            continue
        for declaration in program.structs:
            declared_in.setdefault(declaration.name, (file_index, "structs.ev"))
        for declaration in program.enums:
            declared_in.setdefault(declaration.name, (file_index, "enums.ev"))
    return declared_in


def _type_name_mentions(node, own_module: str, seen: set):
    """Yield (name, node) for every mention of a type by a bare (or own-module
    qualified) name in the AST subtree `node`: a type annotation (`TypeRef`), a
    CREATE / PANIC / MATCH-WHEN type name, an `IDENTITY(T)` subject, and a bare
    name in expression position (`Mode.ON`, a static call on a type)."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _type_name_mentions(item, own_module, seen)
        return
    if not is_dataclass(node) or id(node) in seen:
        return
    seen.add(id(node))
    local = (None, "", own_module)
    if isinstance(node, TypeRef):
        if getattr(node, "namespace", None) in local:
            yield node.name, node
    elif isinstance(node, VarRef):
        if getattr(node, "qualifier", None) in local:
            yield node.name, node
    elif isinstance(node, IdentityExpr):
        if node.subject_name and getattr(node, "subject_namespace", None) in local:
            yield node.subject_name, node
    else:
        for name_field, namespace_field in (
            ("class_name", "class_namespace"),
            ("type_name", "type_name_namespace"),
        ):
            value = getattr(node, name_field, None)
            if isinstance(value, str) and getattr(node, namespace_field, None) in local:
                yield value, node
    for node_field in dc_fields(node):
        yield from _type_name_mentions(getattr(node, node_field.name), own_module, seen)


def _class_file_holding(program):
    """The one CLASS a class file holds (not a NAMESPACE or a PRIMITIVE), or None."""
    for class_decl in program.classes:
        if not getattr(class_decl, "is_namespace", False) and not getattr(
            class_decl, "is_primitive", False
        ):
            return class_decl
    return None


def _report_9073(source_file, node, name: str, detail: str, situation: str | None = None) -> None:
    """Report one E9073 at `node`; a direct API call (no CES engine) gets a ValueError."""
    line = getattr(node, "line", 0) or 0
    col = getattr(node, "col", 0) or 0
    if ces._ces:
        ces._ces.report_error(
            9073, str(source_file), line, col, at=node, situation=situation, detail=detail
        )
        return
    raise ValueError(f"{source_file}:{line}:{col}: E9073 {detail}")


def check_class_file_type_scope(ev_files, programs, module_name: str) -> None:
    """E9073 (I.N (g.i)): a STRUCT or ENUM declared beside its class, in the class's
    file, is scoped to that file. Naming it from any other file of the module is
    refused at the use; inside its own file it may be the type of the class's
    PRIVATE fields (and appear in method bodies), never of a field that is not
    PRIVATE, which would hand it to every file that reads the field. A parameter
    or return type is E9074's (`check_signature_types_in_pool`). Runs before the
    merge, while each Program is still one file, and after the file-scoped ALIAS
    rewrite, so a name an ALIAS bound to a dependency's type is already qualified
    and not mistaken for the local one."""
    declared_in = _class_file_types(ev_files, programs)
    if not declared_in:
        return
    for file_index, (source_file, program) in enumerate(zip(ev_files, programs)):
        reported: set = set()
        # In source order, so the use reported is the file's first.
        mentions = sorted(
            _type_name_mentions(program, module_name, set()),
            key=lambda mention: (
                getattr(mention[1], "line", 0) or 0,
                getattr(mention[1], "col", 0) or 0,
            ),
        )
        for name, node in mentions:
            # Only a class-file type named outside its own file, once per name.
            if name not in declared_in or name in reported:
                continue
            home, grouping_file = declared_in[name]
            if home == file_index:
                continue
            reported.add(name)
            home_file = Path(ev_files[home]).name
            _report_9073(
                source_file,
                node,
                name,
                f"'{name}' is declared in {home_file} beside its class, so only "
                f"that file may use it; move it to {grouping_file} or its own {name}.ev",
            )
        # In the class file itself: a field that is not PRIVATE may not hold one.
        class_decl = _class_file_holding(program)
        if class_decl is None:
            continue
        shadowed = set(getattr(class_decl, "type_params", None) or []) | {
            getattr(nested, "name", None)
            for nested in getattr(class_decl, "nested_decls", None) or []
        }
        for field_decl in class_decl.fields:
            # A PRIVATE field is the sanctioned home; a CONSTANT is a primitive or String.
            if "PRIVATE" in (field_decl.modifiers or []) or field_decl.is_constant:
                continue
            for name, node in _type_name_mentions(field_decl.type, module_name, set()):
                if name in shadowed or name not in declared_in:
                    continue
                home, grouping_file = declared_in[name]
                if home != file_index:
                    continue  # reported above as a use from another file
                _report_9073(
                    source_file,
                    node,
                    name,
                    f"'{name}' is file-scoped to {Path(source_file).name}, so it cannot "
                    f"be the type of the public field '{field_decl.name}'; make the "
                    f"field PRIVATE, or move {name} to {grouping_file}",
                    situation="public_field",
                )
                break


def _signature_type_refs(signature):
    """The TypeRefs of a method signature: each parameter's, the return type, and
    each further return slot's (a MethodDecl, an InitDecl, or an interface's
    MethodSig)."""
    for param in getattr(signature, "params", None) or []:
        yield getattr(param, "type", None)
    yield getattr(signature, "return_type", None)
    for extra in getattr(signature, "extra_returns", None) or []:
        yield getattr(extra, "type", None)


def _module_signatures(program):
    """(owner, signature, type parameters in scope) for every method signature in
    one file: a class's, a NAMESPACE's or a PRIMITIVE's METHODs and INITs, and an
    interface's method signatures. FOREIGN BIND declarations are not methods and
    live in `program.foreigns`, which this never reads."""
    for class_decl in list(program.classes) + list(getattr(program, "primitives", None) or []):
        class_scope = set(getattr(class_decl, "type_params", None) or []) | {
            getattr(nested, "name", None)
            for nested in getattr(class_decl, "nested_decls", None) or []
        }
        inits = [getattr(class_decl, "init", None)] + list(
            getattr(class_decl, "extra_inits", None) or []
        )
        for init in inits:
            if init is not None:
                yield init, class_scope
        for method in getattr(class_decl, "methods", None) or []:
            yield method, class_scope | set(getattr(method, "type_params", None) or [])
    for interface in program.interfaces:
        interface_scope = set(getattr(interface, "type_params", None) or [])
        for method_sig in interface.methods:
            yield method_sig, interface_scope


def check_signature_types_in_pool(ev_files, programs, module_name: str) -> None:
    """E9074 (I.N (g.i)): a STRUCT or ENUM that is a parameter or return type of
    any method — any visibility, an INIT, an interface's method — is declared in
    `structs.ev` or `enums.ev`, where every file of the module (and every reader
    of its `.headers`) finds it. Declared in its own file or beside a class, it is
    refused at the signature. A class-file type named in another file's signature
    is already E9073 there, so only its own file reports it here. Types of the
    kernel and the dependencies are not declared in this module's files and are
    never judged. Runs where E9073 does: before the merge, after the ALIAS rewrite."""
    outside_pool: dict = {}  # name → (declaring file's index, kind, grouping file)
    for file_index, (source_file, program) in enumerate(zip(ev_files, programs)):
        if Path(source_file).name in _GROUPING_FILES:
            continue
        for declaration in program.structs:
            outside_pool.setdefault(declaration.name, (file_index, "STRUCT", "structs.ev"))
        for declaration in program.enums:
            outside_pool.setdefault(declaration.name, (file_index, "ENUM", "enums.ev"))
    if not outside_pool:
        return
    class_file_types = _class_file_types(ev_files, programs)
    for file_index, (source_file, program) in enumerate(zip(ev_files, programs)):
        reported: set = set()
        for signature, in_scope in _module_signatures(program):
            for type_ref in _signature_type_refs(signature):
                for name, node in _type_name_mentions(type_ref, module_name, set()):
                    if name in in_scope or name in reported or name not in outside_pool:
                        continue
                    home, kind, grouping_file = outside_pool[name]
                    # A class-file type used from another file is E9073's.
                    if name in class_file_types and home != file_index:
                        continue
                    reported.add(name)
                    home_file = Path(ev_files[home]).name
                    line = getattr(node, "line", 0) or getattr(signature, "line", 0) or 0
                    col = getattr(node, "col", 0) or 0
                    at = node if getattr(node, "line", 0) else signature
                    detail = (
                        f"{kind} {name} is declared in {home_file}, but it is in a method "
                        f"signature; move {kind} {name} to {grouping_file}"
                    )
                    if ces._ces:
                        ces._ces.report_error(
                            9074, str(source_file), line, col, at=at, detail=detail
                        )
                        continue
                    raise ValueError(f"{source_file}:{line}:{col}: E9074 {detail}")


def _first_declaration(program):
    """The file's earliest top-level declaration: where a missing MODULE line is
    reported, since the line belongs directly above it."""
    decls = [
        d
        for group in (
            program.classes,
            program.interfaces,
            program.structs,
            program.enums,
            program.groups,
            getattr(program, "foreigns", None) or [],
            getattr(program, "foreign_type_binds", None) or [],
        )
        for d in (group or [])
        if (getattr(d, "line", 0) or 0) > 0
    ]
    return min(decls, key=lambda d: (d.line, getattr(d, "col", 0) or 0), default=None)


def require_module_line(program, source_file: str, expected: str | None = None) -> None:
    """E9049: every `.ev` file opens with `MODULE <name>` (I.N.d.ii). A type's
    module is the name written there, so a file without one has types that belong
    to nothing. Fired by a module build (any target) and by a single-file build."""
    if program.module_name is not None:
        return
    first = _first_declaration(program)
    line = (getattr(first, "line", 0) or 1) if first is not None else 1
    col = (getattr(first, "col", 0) or 1) if first is not None else 1
    detail = f"expected: MODULE {expected}" if expected else "expected: MODULE <name>"
    if ces._ces:
        ces._ces.report_fatal(9049, source_file, line, col, detail=detail, at=first)
    raise ValueError(f"{source_file}:{line}:{col}: E9049 missing MODULE line — {detail}")


def check_source_file_structure(source_file, program, manifest) -> None:
    """The module-structure rules for one parsed `.ev` file `source_file` (its
    Program `program`): E9025 (no top-level declaration), the §17
    one-declaration-per-file rule, and the MODULE line (E9049 required in every file, E9050 must match the
    manifest). Run by the build right after each file parses — the parse driver's
    `after_each_file` — so a fatal one stops the build where it always has."""
    # 9025: .ev file declaring no top-level type. A FOREIGN-only file used
    # to be EXCLUDED here (`and not p.foreigns`) and fell through to an
    # uncoded raise in `_validate_file_org` — a raw traceback for a real
    # file shape (#57). It is now the `foreign_only` situation: a FOREIGN
    # BIND declares an external symbol, it does not declare the type the
    # file is named for, so the §17 one-decl-per-file rule still applies.
    if ces._ces and not (
        program.classes
        or program.enums
        or program.interfaces
        or program.structs
        or program.groups
        or program.primitives
        or getattr(program, "conversions", None)
    ):
        # The situation picks the message: FOREIGN-only, an empty file, or a file
        # with content but no declaration each need a different remedy.
        situation = (
            "foreign_only"
            if program.foreigns
            else "empty"
            if not source_file.stat().st_size
            else "no_declaration"
        )
        ces._ces.report_fatal(9025, str(source_file), 0, 0, situation=situation)
    _validate_file_org(source_file, program)
    # §17 MODULE declaration enforcement.
    # - Required on every .ev, whatever the module's target (I.N.d.ii).
    # - When present, must match the module's declared name.
    require_module_line(program, str(source_file), manifest.name)
    if program.module_name is not None and program.module_name != manifest.name:
        # 9050: MODULE declaration disagrees with the manifest name.
        # Reported only inside a CES session; a direct API call still gets the ValueError.
        if ces._ces:
            ces._ces.report_fatal(
                9050,
                str(source_file),
                1,
                0,
                detail=f"declared {program.module_name!r}, manifest {manifest.name!r}",
            )
        raise ValueError(
            f"{source_file.name}: `MODULE {program.module_name}` does not match "
            f"the module's declared name '{manifest.name}' in {manifest.name}.json."
        )


def check_module_source_set(ev_files, programs, manifest, kernel_surface=None) -> None:
    """The rules over all of a module's parsed files together, before they are
    merged: a type declared in two files (E9010), and FOREIGN placement per file
    (each Program still owns its own `foreigns` list until the merge)."""
    # 9010: duplicate type name across .ev files in the same module.
    first_file_by_type_name: dict[str, str] = {}  # name → first file
    for source_file, program in zip(ev_files, programs):
        for declaration in (
            program.classes + program.enums + program.interfaces + program.structs + program.groups
        ):
            # Already declared by an earlier file: this file holds the duplicate.
            if declaration.name in first_file_by_type_name:
                # Reported only inside a CES session, where report_fatal stops the build.
                if ces._ces:
                    ces._ces.report_fatal(9010, str(source_file), 0, 0)
                break
            first_file_by_type_name[declaration.name] = source_file.name

    # §17 FOREIGN — per-file enforcement, before merging. Runs here so each
    # Program still owns its own `foreigns` list (merging collapses that).
    _validate_all_foreigns(
        programs,
        ev_files,
        manifest,
        kernel_structs=(
            kernel_surface.structs()
            if kernel_surface is not None and manifest.name != "ENVZN"
            else frozenset()
        ),
    )
    # Each FOREIGN BIND against the C it names, in the module's C catalog.
    check_against_c_catalog(programs, ev_files, manifest)
