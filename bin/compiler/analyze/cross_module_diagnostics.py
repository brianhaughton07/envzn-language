# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/cross_module_diagnostics.py — the CROSS-MODULE analyzer checks.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Extracted from module_driver.py 2026-07-24 (phase 3b). These four are analyzer
# passes, not orchestration: each decides program legality by reading the local
# program against its dependency programs. They lived in the driver only because
# that is where `dep_programs` was in scope — a location accident, not a design.
#
#   _validate_namespaces      namespace resolution, reserved names, shadowing,
#                             leading-underscore rules (the bulk, ~810 LOC)
#   _validate_all_foreigns    FOREIGN / BIND validation, per-file PRE-MERGE
#   _check_modify_contract    E1098 — a non-MODIFY method must not mutate *this*
#   _alias_error              shared reporting helper (E2107 / E2108)
#
# Kernel name tables come from `compiler.kernel_glue`; the TypeRef formatter from
# `compiler.analyze.support`. Nothing here imports driver/ — the dependency
# runs orchestrator -> analyzer, never back.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import fields as dc_fields, is_dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from compiler.common.kernel_surface import KernelSurface

from compiler.common.ast_nodes import *  # noqa: F401,F403  (AST node types)

from compiler.common import template_names
from compiler.analyze.support import (
    _iter_type_refs,
    _iter_vardecls,
    _iter_method_calls,
    _iter_class_name_refs,
    _iter_var_refs,
)
from compiler.common import ces
from compiler.analyze.templates import uses as template_uses
from compiler.common import primitives
from compiler.common.ces import file_of, span_of
import sys
from pathlib import Path
from compiler.analyze.foreign_bind_diagnostics import (
    validate_foreign_bind_decls,
    validate_foreign_bind_redeclarations,
)
from compiler.common.kernel_names import (
    RESERVED_EV_NAMES,
    _KERNEL_SHADOW_EXEMPT,
    _PRIMITIVE_TYPE_NAMES,
    _EV_INTERFACES,
    _EV_ABSTRACT_CLASSES,
    _EV_SINGLETONS,
)
from compiler.analyze.kernel_surface_names import _declared_type_names
from compiler.analyze.support import _typeref_to_str
from compiler.analyze.control_flow_scope import (
    body_label,
    body_owner,
    index_for,
    owner_class,
    _TYPE_PARAM_HOSTS,
)
from compiler.common.ast_node_index import group_by_node
from compiler.common.supertype_edges import class_interface_refs, class_parent_ref


_NO_TYPE_PARAMS: frozenset[str] = frozenset()


def _type_param_scopes(program: "Program") -> "Callable[[object], frozenset[str]]":
    """`id(node)` → the type-parameter names bound where that node stands.

    A type parameter belongs to the declaration whose `GIVEN` names it — a CLASS,
    INTERFACE, STRUCT or generic METHOD (`control_flow_scope._TYPE_PARAM_HOSTS`) —
    and to everything written inside that declaration. The walks in this file reach
    a type name through a bare `TypeRef`, a `CreateExpr`, a `WhenClause` or a class
    header, none of which knows what encloses it, so the scope is computed once,
    top down, and looked up by node. A host is recorded with its OWN parameters
    already in scope: a generic METHOD's return type, and a class's `IMPLEMENTS`
    edge, are inside the declaration they belong to.

    The declarations are walked first and the rest of the program after, so a node
    also reachable some other way keeps the scope of the declaration it is written
    in. Nothing here knows a parameter's NAME; the set is whatever was declared.

    Returns the lookup, not the table: a `TypeRef` carries no `nid`, so the table
    is keyed by object identity, and that key stays inside this function."""
    scopes: dict[int, frozenset[str]] = {}

    def walk(obj, scope: frozenset[str]) -> None:
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item, scope)
            return
        if not is_dataclass(obj) or isinstance(obj, type):
            return
        oid = id(obj)
        if oid in scopes:
            return
        if type(obj).__name__ in _TYPE_PARAM_HOSTS:
            own = [
                p if isinstance(p, str) else getattr(p, "name", "")
                for p in (getattr(obj, "type_params", None) or ())
            ]
            if own:
                scope = scope | frozenset(n for n in own if n)
        scopes[oid] = scope
        for f in dc_fields(obj):
            walk(getattr(obj, f.name), scope)

    for group in ("classes", "interfaces", "structs"):
        walk(getattr(program, group, None), _NO_TYPE_PARAMS)
    walk(program, _NO_TYPE_PARAMS)

    def scope_of(node) -> frozenset[str]:
        oid = id(node)
        return scopes[oid] if oid in scopes else _NO_TYPE_PARAMS

    return scope_of


def _argument_syms(symbol: str, out: dict) -> None:
    """Every `module:Name` an instance symbol's arguments name, recursively."""
    if not template_names.is_instance_name(symbol):
        return
    for a in template_names.origin(symbol)[2]:
        _one_argument_syms(a, out)


def _one_argument_syms(a: str, out: dict) -> None:
    """The `module:Name`s one type argument symbol names: itself, or an instance's
    template and (recursively) its arguments."""
    if template_names.is_instance_name(a):
        home, template, _args = template_names.origin(a)
        out.setdefault(home, set()).add(template)
        _argument_syms(a, out)
    elif ":" in a:
        mod, _, bare = a.partition(":")
        out.setdefault(mod, set()).add(bare)


def _validate_as_home(
    program: "Program",
    module_name: str,
    dep_programs: "dict[str, Program] | None",
    kernel_surface: "KernelSurface",
) -> None:
    """The §17 rules over each dependency template's instances in `program`, from
    their home module's view: the home's own declarations and its dependencies
    resolve, and so do the arguments `module_name` supplied — nothing else."""
    import dataclasses as _dc

    groups: dict = {}
    for d in list(program.classes) + list(program.interfaces):
        home = template_uses.home_module(d, module_name)
        if home != module_name:
            groups.setdefault(home, []).append(d)
    deps = dict(dep_programs or {})
    for home, decls in groups.items():
        args: dict = {}
        for d in decls:
            _argument_syms(getattr(d, "name", "") or "", args)
            # A dependency NAMESPACE's generic-method instances live in a host this
            # module declares; their arguments are on each instance, not in the
            # host's name (#468).
            for m in getattr(d, "methods", None) or ():
                for a in getattr(m, "instance_args", None) or ():
                    _one_argument_syms(a, args)
        home_program = deps.get(home)
        if home_program is not None:
            args.setdefault(home, set()).update(_declared_type_names(home_program))
        view = _dc.replace(
            program,
            classes=[d for d in decls if d in program.classes],
            interfaces=[d for d in decls if d in program.interfaces],
            structs=[],
            enums=[],
            groups=[],
            aliases=[],
            # This module's CONVERSIONS blocks are its own code, not the instances':
            # left in, they were re-checked from the home's view, where the types
            # they name (this module's) do not resolve (E2103, found 2026-10-21).
            conversions=[],
            # The FOREIGNs the instances brought from home (`.evir`), not this module's.
            foreigns=[
                fd
                for fd in (getattr(program, "foreigns", None) or ())
                if getattr(fd, "resolved_from", "") == f"evir:{home}"
            ],
            foreign_type_binds=(
                list(getattr(program, "foreign_type_binds", None) or [])
                + list(getattr(home_program, "foreign_type_binds", None) or [])
            ),
        )
        _validate_namespaces(
            view,
            home,
            {m: p for m, p in deps.items() if m != home},
            kernel_surface,
            argument_syms=args,
        )


def _validate_namespaces(
    program: "Program",
    module_name: str,
    dep_programs: "dict[str, Program] | None",
    kernel_surface: "KernelSurface",
    index=None,
    *,
    argument_syms: "dict[str, set] | None" = None,
) -> None:
    """Enforce §17 rules:
    4B.1  Reserved ENVZN names cannot be shadowed by a local declaration.
    4B.2  Qualified references 'ns::X' — 'ns' must be ENVZN, the current
          module, or a dep declared in dependencies.json; 'X' must be
          declared in that module.
    4B.3  Bare names — must resolve in the current module, in ENVZN, or
          match a language primitive; otherwise error directing the dev to
          qualify and declare.
    4B.5  No declared identifier may begin with '_' (reserved for the
          compiler)."""
    # D-a: every rule here is about the code of the module it is checked AS. An
    # instance of a dependency's template is that dependency's code: it is checked
    # in full, but from its HOME module's view (#76, Brian 2026-10-15) — a kernel
    # template's own names are legal in the kernel and must never surface in a
    # developer's build, and the only names substitution added are the arguments
    # this module supplied, visible there as the instance's arguments.
    declared_here = program  # every declaration, the compiler's hosts included
    program = template_uses.own_code(program, module_name)
    if program is not declared_here:
        _validate_as_home(declared_here, module_name, dep_programs, kernel_surface)
        # The FOREIGNs those instances brought from home are the home's too.
        import dataclasses as _dc

        program = _dc.replace(
            program,
            foreigns=[
                fd
                for fd in (getattr(program, "foreigns", None) or ())
                if not str(getattr(fd, "resolved_from", "") or "").startswith("evir:")
                or fd.resolved_from == f"evir:{module_name}"
            ],
        )

    deps = dep_programs or {}
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    ev_syms = kernel_surface.symbols()
    cur_syms = _declared_type_names(program)
    # V1 Part E: FOREIGN_TYPE BIND handle names (opaque → `void*`, concrete →
    # typed pointer `<cpp> *`) are valid bare types in their declaring module —
    # usable as local / param / field types in regular Envzn code, not only
    # in FOREIGN BIND signatures.
    cur_syms = cur_syms | {tb.name for tb in getattr(program, "foreign_type_binds", [])}
    dep_syms = {name: _declared_type_names(p) for name, p in deps.items()}
    # Checked as a dependency's home (above): the instances' arguments are visible,
    # bare and qualified by the module that declares each.
    for mod, names in (argument_syms or {}).items():
        cur_syms = cur_syms | names
        if mod != module_name:
            dep_syms[mod] = dep_syms.get(mod, set()) | names

    def _declared_at(module: str, name: str) -> bool:
        """Is `name` declared by `module` — this one, a dependency, or the kernel?"""
        if module == "ENVZN":
            # A compilation AS the kernel may be one file of it (`--single` with
            # `MODULE ENVZN`, the pass tests): the staged kernel's declarations are
            # the rest of the same module. Behind the switch gate an array argument
            # is `ENVZN:NativeArray[T]`, a real template declared there (§19.2).
            return name in cur_syms or name in ev_syms or name in dep_syms.get("ENVZN", ())
        if module == module_name:
            return name in cur_syms
        return name in dep_syms.get(module, ())

    def _instance_resolves(symbol: str) -> bool:
        """A template instance's symbol (`ENVZN:LinkedList[m:Elem]`), resolved the way
        its authored spelling would be: the template is declared in its home module,
        and every argument is a primitive, a type its module declares, or an
        instance that resolves in turn. RETARGET wrote it, so this holds by
        construction — and is checked anyway, never assumed (#76 Phase 8)."""
        home, template, args = template_names.origin(symbol)
        if not template_names.is_native_selector(home, template) and not _declared_at(
            home, template
        ):
            # `ENVZN:EvArray[int32]` is a native array argument (`int32[]`), named
            # by the backends' shared selector — not a template; its element is
            # what must resolve (parseTypeFormsSmoke, `Queue OF (Array OF int32)`).
            return False
        for a in args:
            if template_names.is_instance_name(a):
                if not _instance_resolves(a):
                    return False
            elif ":" in a:
                mod, _, bare = a.partition(":")
                if not _declared_at(mod, bare):
                    return False
            elif not (
                a in _PRIMITIVE_TYPE_NAMES
                or primitives.is_primitive(a)
                or (
                    a.startswith("UNSAFE.")
                    and a[len("UNSAFE.") :] in primitives.UNSAFE_PRIMITIVE_TYPES
                )
            ):
                return False
        return True

    top_level_decls: list[tuple[str, str, object]] = (
        [(c.name, "CLASS", c) for c in program.classes]
        + [(s.name, "STRUCT", s) for s in program.structs]
        + [(e.name, "ENUM", e) for e in program.enums]
        + [(i.name, "INTERFACE", i) for i in program.interfaces]
        + [(g.name, "GROUP", g) for g in program.groups]
    )

    # 4B.1 Reserved ENVZN names
    # Carve-out: the ENVZN kernel module *is* the source of these names —
    # `System`, `Stdio`, `Process`, `Math`, `Convert`, `File`, `Path` are
    # declared in `kernel/src/<Name>.ev`. The shadowing check
    # only applies to consumer modules (Networking, AdvancedMath, user
    # apps, etc.) where redeclaring a kernel name would create a real
    # name-resolution conflict at FQN dispatch.
    if module_name != "ENVZN":
        _prog_src = getattr(program, "source_file", "") or ""
        for dname, kind, decl in top_level_decls:
            _src = getattr(decl, "source_file", "") or _prog_src
            _line = getattr(decl, "line", 0) or 0
            if dname in RESERVED_EV_NAMES:
                # Bug #202: a located CES diagnostic, not a raw ValueError traceback.
                if ces._ces:
                    ces._ces.report_fatal(9041, _src, _line, 0)  # raises RecoverableError
                raise ValueError(
                    f"E9041: {kind} '{dname}' shadows a reserved ENVZN name. "
                    f"Reserved names {sorted(RESERVED_EV_NAMES)} may not be redeclared. "
                    f"See ENVZN_CONSTITUTION.md §17 Reserved ENVZN Names."
                )
            # 4B.1b — a module may NOT declare a type whose name collides with any
            # kernel (ENVZN) class/struct/interface/group. The shadow silently
            # poisons type resolution: a concrete local field can be mis-typed as
            # the kernel generic's `T` (a `Box`-shadow typed `inner` as TYPE_PARAM,
            # making the IR emit `_ev_ref_of(...)` instead of `&this->inner`).
            elif dname in kernel_surface.toplevel_types() and dname not in _KERNEL_SHADOW_EXEMPT:
                # Bug #202: a located CES diagnostic, not a raw ValueError traceback.
                if ces._ces:
                    ces._ces.report_fatal(9040, _src, _line, 0)  # raises RecoverableError
                raise ValueError(
                    f"E9040: {kind} '{dname}' shadows kernel type 'ENVZN::{dname}'. "
                    f"Kernel (ENVZN) types are not shadowable — a module may not declare a "
                    f"class/struct/interface/group/enum with the same name as a kernel type, "
                    f"because the shadow silently corrupts type resolution (a concrete local "
                    f"field can be mis-typed as the kernel generic's `T`). Rename the local "
                    f"{kind.lower()}. See ENVZN_CONSTITUTION.md §17 Module system."
                )

    # 4B.5 Leading-underscore check on every declared identifier.
    # Compiler-generated method names matching `__op_*__` (operator
    # overload internal names produced by the parser when the user
    # writes `OPERATOR + (...)`) are exempt — that prefix-suffix
    # shape is the dunder convention reserved for compiler-generated
    # operator dispatch.
    def _reject_underscore(name: str, where: str, node=None) -> None:
        """Fire E1020 (located) if `name` starts with '_' (reserved for
        compiler-generated names). Routes through CES `report_fatal` so a
        leading-underscore identifier yields a clean located diagnostic, never
        a raw traceback (Bug #246). `node`, when supplied, carries the line.

        The ENVZN kernel is exempt: it OWNS the `_`-reserved namespace, and the
        quad-array de-templatization declares `_ValueArray` and its siblings in
        `.ev` there. This mirrors the parser's carve-out on the same code
        (`parse/parser/decl_method.py::_expect_type_name`) — the rule is checked
        in BOTH phases, so exempting only one leaves the other firing."""
        if module_name == "ENVZN":
            return
        # A generic-method instance (`_EV_IN4echoA5int32E`, §11) or its host
        # (`_EV_NS…`) is compiler-named: the rule is checked on the name the
        # developer wrote inside it (`echo`, the namespace), never skipped.
        name = template_names.authored_name(name)
        if name and name.startswith("_") and not (name.startswith("__op_") and name.endswith("__")):
            if ces._ces:
                src = getattr(node, "source_file", "") or getattr(program, "source_file", "") or ""
                line = getattr(node, "line", 0) or 0
                ces._ces.report_fatal(1020, src, line, 0)
            # Fallback only when no CES engine is wired (never in normal builds).
            raise ValueError(
                f"{where} '{name}' begins with '_'. Leading underscores are "
                f"reserved for compiler-generated names (PART I Naming Rules)."
            )

    for dname, kind, _decl in top_level_decls:
        _reject_underscore(dname, kind, _decl)
    for c in program.classes:
        for f in c.fields:
            _reject_underscore(f.name, f"field '{c.name}'.", f)
        if c.init is not None:
            for p in c.init.params:
                _reject_underscore(p.name, f"INIT parameter in {c.name}", p)
        for ei in c.extra_inits:
            for p in ei.params:
                _reject_underscore(p.name, f"INIT parameter in {c.name}", p)
        for m in c.methods:
            _reject_underscore(m.name, f"method '{c.name}'.", m)
            for p in m.params:
                _reject_underscore(p.name, f"parameter in {c.name}.{m.name}", p)
            if m.return_name:
                _reject_underscore(m.return_name, f"return name in {c.name}.{m.name}")
            for er in m.extra_returns:
                _reject_underscore(er.name, f"extra return in {c.name}.{m.name}")
    # Struct fields (§17 audit: structs follow the same field-name rule).
    for s in program.structs:
        for f in s.fields:
            _reject_underscore(f.name, f"field '{s.name}'.", f)
    # Enum cases — case names are user-declared identifiers and follow the
    # same rule (Bug #36 clarification, 2026-05-02).
    for e in program.enums:
        for case in e.cases:
            _reject_underscore(case, f"enum case in {e.name}")
    # Interface method signatures — names, params, returns, extra returns.
    for i in program.interfaces:
        for ms in i.methods:
            _reject_underscore(ms.name, f"interface method '{i.name}'.")
            for p in ms.params:
                _reject_underscore(p.name, f"parameter in {i.name}.{ms.name}")
            if ms.return_name:
                _reject_underscore(ms.return_name, f"return name in {i.name}.{ms.name}")
            for er in ms.extra_returns:
                _reject_underscore(er.name, f"extra return in {i.name}.{ms.name}")
    # FOREIGN free-function declarations at file top.
    for fd in program.foreigns:
        _reject_underscore(fd.name, "FOREIGN")
        for p in fd.params:
            _reject_underscore(p.name, f"parameter in FOREIGN {fd.name}")
        if fd.return_name:
            _reject_underscore(fd.return_name, f"return name in FOREIGN {fd.name}")
        for er in fd.extra_returns:
            _reject_underscore(er.name, f"extra return in FOREIGN {fd.name}")
    # Local variables inside any method body (§17 audit finding A).
    for vd in _iter_vardecls(program):
        if not getattr(vd, "compiler_named", False):
            _reject_underscore(vd.name, "local variable", vd)

    # Bug #46 Phase 1 — storage shorthand visibility (E2064). T[] / {T} /
    # {K: V} fields must be declared INTERNAL (module-private) or PRIVATE
    # (class-private). Public storage breaks the wrap-and-encapsulate
    # contract. The marker is set by `parse_field_decl` when the type is
    # `T[]` at field position; here we only need to check the FieldDecl's
    # access modifiers.
    for c in program.classes:
        for f in c.fields:
            if not getattr(f.type, "is_storage", False):
                continue
            if f.is_internal:
                continue
            if "PRIVATE" in (f.modifiers or []):
                continue
            if ces._ces:
                ces._ces.report_fatal(
                    2064, getattr(c, "source_file", "") or "", getattr(f, "line", 0) or 0, 0
                )
            raise ValueError(
                f"field '{c.name}.{f.name}' uses storage shorthand "
                f"({f.type.name}[]) but is neither INTERNAL nor PRIVATE. "
                f"Public storage breaks encapsulation — add INTERNAL or "
                f"PRIVATE."
            )

    # Bug #46 Phase 1.5b — storage shorthand non-copyable (E2063). Reading
    # a storage field as a value (e.g. `T[] copy := .data`) would copy the
    # whole vector — silent O(n) for primitive T, hard compile error for
    # class T (vector<unique_ptr<T>> is non-copyable). The rule: a storage
    # field cannot appear as the RHS of any assignment / declaration. It
    # may only be referenced as a method receiver (`.data->insert(...)`)
    # or as an indexer base (`.data[i]` — yields the element, not the
    # storage). Detection here covers the common SELF-rooted shape; cross-
    # instance reads (`other.data`) are caught at typing time once the
    # local-var typing pass is wired (Phase 2 of the analyzer plan).
    _storage_stmts = group_by_node(
        [
            (owner_class(index, owner), (owner, e.node))
            for e in index.nodes_of_kind(("VarDecl", "AssignStmt", "SelfAssignStmt"))
            for owner in (body_owner(index, e),)
            if owner is not None
        ],
        key=lambda t: t[0],
    )

    def _statements_by_class(cls):
        """(owner, statement) for every assignment / declaration in `cls`."""
        for owner_cls, items in _storage_stmts:
            if owner_cls is cls:
                return [pair for _c, pair in items]
        return []

    for c in program.classes:
        storage_fields = {f.name for f in c.fields if getattr(f.type, "is_storage", False)}
        if not storage_fields:
            continue

        def _check_rhs(rhs, where: str) -> None:
            """Reject copy/move of a storage-shorthand SELF field on the RHS."""
            if (
                isinstance(rhs, FieldAccess)
                and isinstance(rhs.obj, SelfRef)
                and rhs.field in storage_fields  # noqa: B023 — called only within this iteration
            ):
                if ces._ces:
                    ces._ces.report_fatal(
                        2063,
                        getattr(c, "source_file", "") or "",  # noqa: B023 — called only within this iteration
                        getattr(rhs, "line", 0) or 0,
                        0,
                    )
                raise ValueError(
                    f"{where}: storage shorthand field '.{rhs.field}' "
                    f"cannot be copied or moved. Wrap reads in a method "
                    f"call (.{rhs.field}->insert(...)) or pass a "
                    f"REFERENCE to the wrapping class."
                )

        # Every assignment / declaration in this class's executable bodies
        # (METHODs, INITs, CONVERSIONS operators, CLEANUP), from the node index.
        # The old walk recursed through `body`/`else_body` and IF arms only, so a
        # storage copy inside a loop of another kind, a MATCH arm or a RECOVER
        # clause was never seen (Phase 7 of 11, step 4).
        for owner, s in _statements_by_class(c):
            ctx = body_label(c, owner)
            # `=@` is a REFERENCE rebind, not a copy/move of storage —
            # the LHS observes the storage without taking ownership of
            # it, so reading a storage-shorthand field as `=@` RHS is
            # well-formed. The non-copyable rule (E2063) is about
            # `:=` / `=` shapes that would mass-copy or move-out the
            # underlying vector; `=@` only takes its address.
            if getattr(s, "op", "=") == "=@":
                pass
            elif isinstance(s, VarDecl) and s.init is not None:
                _check_rhs(s.init, f"{ctx} VarDecl '{s.name}'")
            elif isinstance(s, AssignStmt):
                _check_rhs(s.expr, f"{ctx} assignment to '{s.name}'")
            elif isinstance(s, SelfAssignStmt):
                _check_rhs(s.expr, f"{ctx} self-assignment to '.{s.field}'")

    # Bug #49 — WHEN T IMPLEMENTS X validation (E1096 / E1097).
    # Walks every method body in every class; for each
    # WhenImplementsStmt, checks that the named type parameter is in
    # scope (an entry of the enclosing class's `type_params`) and that
    # the named interface is declared (current module + ENVZN kernel
    # interfaces + dep modules).
    known_interfaces = {i.name for i in program.interfaces}
    known_interfaces.update(_EV_INTERFACES)
    # As known_classes below: every interface the symbol tables can see.
    known_interfaces |= set(
        (getattr(getattr(program, "symbols", None), "interfaces", None) or {}).keys()
    )
    for ns, dp in (dep_programs or {}).items():
        for i in getattr(dp, "interfaces", None) or []:
            known_interfaces.add(i.name)
    # Class + group name sets for the `WHEN <subj> IS <Type>` kind-check
    # (E1104): `IS` names a class / abstract class / GROUP / PRIMITIVE.
    known_classes = {c.name for c in program.classes}
    # The kernel arrives as the kernel SURFACE, not a dependency program, so its
    # classes come from the symbol tables: without them `WHEN x IS String` in a
    # module was E1104 (found by `opaque`'s `WHEN held IS T` at T = String).
    known_classes |= set((getattr(getattr(program, "symbols", None), "classes", None) or {}).keys())
    known_enums = {e.name for e in (getattr(program, "enums", None) or [])}
    known_structs = {s.name for s in (getattr(program, "structs", None) or [])}
    known_groups = {g.name for g in (getattr(program, "groups", None) or [])}
    known_groups.add("Numeric")  # the kernel's built-in numeric GROUP
    # Same-module groups + their members, and the set of templated (parametric)
    # class names — drive the V1 group-IS boundary (E1105): a group-IS target
    # must be declared in THIS module with all-non-parametric members (or the
    # baked Numeric). Cross-module groups await GROUP augmentation; parametric-
    # member groups await template-matching — both V2.
    local_group_members = {
        g.name: list(g.members) for g in (getattr(program, "groups", None) or [])
    }
    templated_class_names = {c.name for c in program.classes if getattr(c, "type_params", None)}
    for ns, dp in (dep_programs or {}).items():
        for c in getattr(dp, "classes", None) or []:
            known_classes.add(c.name)
            if getattr(c, "type_params", None):
                templated_class_names.add(c.name)
        for g in getattr(dp, "groups", None) or []:
            known_groups.add(g.name)
        for e in getattr(dp, "enums", None) or []:
            known_enums.add(e.name)
        for st in getattr(dp, "structs", None) or []:
            known_structs.add(st.name)
    # E6092 in a WHEN predicate (2026-09-24): a parametric interface or class
    # named there must carry its type arguments, as in every other position
    # that names one. The name SETS above cannot answer "is it parametric", so
    # keep each declaration's type parameters, local first (a local shadow wins).
    _tparams_of: dict = {}
    for ns, dp in (dep_programs or {}).items():
        for d in list(getattr(dp, "interfaces", None) or []) + list(
            getattr(dp, "classes", None) or []
        ):
            if getattr(d, "type_params", None):
                _tparams_of[d.name] = d.type_params
    for d in list(program.interfaces) + list(program.classes):
        if getattr(d, "type_params", None):
            _tparams_of[d.name] = d.type_params
        else:
            _tparams_of.pop(d.name, None)

    def _check_when_args(s, base: str, kind: str, source_file: str, where: str) -> None:
        _tp = [
            p if isinstance(p, str) else getattr(p, "name", str(p))
            for p in (_tparams_of.get(base) or [])
        ]
        if not _tp or getattr(s, "interface_type_args", None):
            return
        _pred = getattr(s, "predicate", "IMPLEMENTS")
        _want = f"{base}[{', '.join(_tp)}]"
        if ces._ces:
            ces._ces.report_fatal(
                6092,
                source_file,
                getattr(s, "line", 0) or 0,
                0,
                at=s,
                detail=f"WHEN {s.type_param_name} {_pred} names parametric {kind} "
                f"{base!r} bare, but it declares {len(_tp)} type "
                f"parameter(s) ({', '.join(_tp)}) — write `{_want}` or "
                f"`{base} OF …`",
            )
        raise ValueError(
            f"{where}: WHEN {s.type_param_name} {_pred} {base} — parametric "
            f"{kind} named without its type argument(s). (E6092)"
        )

    def _check_when(
        stmts,
        type_param_set: set,
        where: str,
        source_file: str = "",
        value_names: frozenset = frozenset(),
    ) -> None:
        """Validate each `WHEN <T> IMPLEMENTS X` / `WHEN <T> IS X` in `stmts`
        against the known interface / class / GROUP names. Checks only — the
        statements come from the node index (Phase 7 of 11, step 4), so nested
        WHENs arrive as statements of their own."""
        for s in stmts:
            if isinstance(s, WhenImplementsStmt):
                pred = getattr(s, "predicate", "IMPLEMENTS")
                # `named` is the type as written, for messages; `base` drops the
                # `Module::` scope (e.g. ENVZN::Shape), which the parser stores
                # apart (Phase 8 step 4) — the known-name sets are keyed by bare name.
                named = s.qualified_interface_name
                base = s.interface_name
                # A retargeted target (`ENVZN:LinkedList[ENVZN:String]`, run 2) is
                # checked as it was written — its template against the known names,
                # its arguments resolved — never skipped (#76 Phase 8). It carries
                # its arguments, so E6092's bare-parametric rule is met.
                instance_args = False
                if template_names.is_instance_name(named):
                    if not _instance_resolves(named):
                        if ces._ces:
                            ces._ces.report_fatal(1104, source_file, getattr(s, "line", 0) or 0, 0)
                        raise ValueError(
                            f"{where}: WHEN {s.type_param_name} {pred} "
                            f"{template_names.shown(named)} does not resolve. (E1104)"
                        )
                    named = base = template_names.origin(named)[1]
                    instance_args = True
                if pred == "IS":
                    # `IS` names a class / abstract class / GROUP / PRIMITIVE.
                    # The subject may be a type parameter OR a value, so no
                    # type-param requirement here (a value subject's static
                    # type is checked by the emitter; V1 routes a polymorphic
                    # value to ELSE).
                    if named == "PRIMITIVE":
                        pass  # the category — OK.
                    elif (
                        named in ("ARRAY", "FOREIGN_TYPE", "VALUE CLASS", "CLASS")
                        and s.type_param_name in type_param_set
                    ):
                        pass  # a shape category, decided per instance (I.K.iii(b))
                    elif base in type_param_set and not s.interface_name_namespace:
                        # A type-parameter TARGET (`WHEN held IS T`): the type is
                        # decided per instance, and the instance names it.
                        pass
                    elif getattr(s, "target_from_type_param", False) and base in known_interfaces:
                        pass  # `WHEN held IS T`, T bound to an interface — the same test
                    elif base in known_classes:
                        # concrete class / abstract — OK, if a template carries its args.
                        if not instance_args:
                            _check_when_args(s, base, "class", source_file, where)
                    elif primitives.is_primitive(base):
                        pass  # an individual primitive (int32, float64, …) — OK.
                    elif base == "Numeric":
                        pass  # baked, all-primitive members — OK everywhere.
                    elif base in local_group_members:
                        # Same-module group — V1 requires all-non-parametric
                        # members (template-matching of parametric members is V2).
                        parametric = [
                            m for m in local_group_members[base] if m in templated_class_names
                        ]
                        if parametric:
                            if ces._ces:
                                ces._ces.report_fatal(
                                    1105, source_file, getattr(s, "line", 0) or 0, 0
                                )
                            raise ValueError(
                                f"{where}: WHEN {s.type_param_name} IS {named} — "
                                f"group '{named}' has parametric member(s) "
                                f"{parametric}; parametric-member group-IS is V2. (E1105)"
                            )
                    elif base in known_groups:
                        # A group, but cross-module (declared in a dependency).
                        if ces._ces:
                            ces._ces.report_fatal(1105, source_file, getattr(s, "line", 0) or 0, 0)
                        raise ValueError(
                            f"{where}: WHEN {s.type_param_name} IS {named} — "
                            f"'{named}' is a cross-module GROUP; group-IS is "
                            f"same-module-only in V1 (cross-module awaits GROUP "
                            f"augmentation `GROUP {base} += {{ ... }}`). (E1105)"
                        )
                    else:
                        if ces._ces:
                            ces._ces.report_fatal(1104, source_file, getattr(s, "line", 0) or 0, 0)
                        # Intentional, specific diagnostics for the kinds that
                        # are deliberately NOT WHEN…IS targets: an ENUM (dispatch
                        # its cases with MATCH instead) and a STRUCT (a value
                        # type with no subtyping; nothing to narrow). A
                        # struct-member GROUP tagged union would discriminate via
                        # `WHEN x IS <member>` — revisit if that lands.
                        if base in known_enums:
                            hint = " — enums are not WHEN…IS targets; use MATCH on the enum's cases"
                            kind = "an ENUM"
                        elif base in known_structs:
                            hint = (
                                " — structs are not WHEN…IS targets in V1 "
                                "(a struct is a value type with no subtyping)"
                            )
                            kind = "a STRUCT"
                        elif base in known_interfaces:
                            hint = " (use IMPLEMENTS for an interface)"
                            kind = "an interface"
                        else:
                            hint = ""
                            kind = "not a known class / GROUP / PRIMITIVE"
                        raise ValueError(
                            f"{where}: WHEN {s.type_param_name} IS {named} — "
                            f"`IS` names a class / abstract class / GROUP / "
                            f"PRIMITIVE, but '{named}' is {kind}{hint}. (E1104)"
                        )
                else:
                    # IMPLEMENTS names an interface. The subject is a type
                    # parameter (compile time) or a VALUE in scope — a parameter
                    # or a local — tested at run time, like `WHEN x IS C`
                    # (I.K.iii(b)). Anything else names nothing: E1096.
                    if (
                        s.type_param_name not in type_param_set
                        and s.type_param_name not in value_names
                    ):
                        if ces._ces:
                            ces._ces.report_fatal(1096, source_file, getattr(s, "line", 0) or 0, 0)
                        raise ValueError(
                            f"{where}: WHEN {s.type_param_name} IMPLEMENTS "
                            f"{named} — '{s.type_param_name}' is "
                            f"not a type parameter or a value in scope. "
                            f"Type parameters in scope: "
                            f"{sorted(type_param_set) or '(none)'}."
                        )
                    if base in type_param_set and not s.interface_name_namespace:
                        continue  # a type-parameter TARGET, named by the instance
                    if named not in known_interfaces:
                        if getattr(s, "target_from_type_param", False) and base in known_classes:
                            continue  # `WHEN held IMPLEMENTS T`, T bound to a class
                        if named in known_classes or named in known_groups:
                            if ces._ces:
                                ces._ces.report_fatal(
                                    1104, source_file, getattr(s, "line", 0) or 0, 0
                                )
                            raise ValueError(
                                f"{where}: WHEN {s.type_param_name} IMPLEMENTS "
                                f"{named} — IMPLEMENTS names an interface, but "
                                f"'{named}' is a class / GROUP (use IS). (E1104)"
                            )
                        if ces._ces:
                            ces._ces.report_fatal(1097, source_file, getattr(s, "line", 0) or 0, 0)
                        raise ValueError(
                            f"{where}: WHEN {s.type_param_name} IMPLEMENTS "
                            f"{named} — '{named}' is not a declared INTERFACE."
                        )
                    if not instance_args:
                        _check_when_args(s, base, "interface", source_file, where)
                continue

    def _value_names(owner) -> frozenset:
        """The values a `WHEN <value> …` subject may name in this body: its
        parameters and every local it declares."""
        names = {getattr(p, "name", None) for p in (getattr(owner, "params", None) or [])}
        stack = list(getattr(owner, "body", None) or [])
        while stack:
            n = stack.pop()
            if isinstance(n, VarDecl):
                names.add(n.name)
            if isinstance(n, (list, tuple)):
                stack.extend(n)
            elif hasattr(n, "__dataclass_fields__"):
                for f in n.__dataclass_fields__:
                    v = getattr(n, f, None)
                    if isinstance(v, (list, tuple)) or hasattr(v, "__dataclass_fields__"):
                        stack.append(v)
        names.discard(None)
        return frozenset(names)

    # Every WHEN in an executable body (METHODs, INITs, CONVERSIONS operators,
    # CLEANUP), from the node index. The old walk recursed through its own list
    # of block fields and never entered a MATCH or VALUE-MATCH arm, a RECOVER
    # clause, a CLEANUP block or an operator body (Phase 7 of 11, step 4).
    for entry in index.nodes_of_kind("WhenImplementsStmt"):
        owner = body_owner(index, entry)
        if owner is None:
            continue
        when_cls = owner_class(index, owner)
        type_param_set = set(getattr(when_cls, "type_params", None) or [])
        # A generic METHOD's own type parameters are in scope too (`put[T]`).
        type_param_set |= set(getattr(owner, "type_params", None) or [])
        c_src = getattr(when_cls, "source_file", "") or ""
        _check_when(
            [entry.node], type_param_set, body_label(when_cls, owner), c_src, _value_names(owner)
        )
        # The positive branch (Phase 9 of 11, step 4): every refusal above is fatal,
        # so a WHEN that returns names a real target of the right kind.
        _ledger = getattr(program, "verdict_ledger", None)
        if _ledger is not None and _ledger.has_entry(entry.node):
            from compiler.analyze.acceptance.obligations import PREDICATE_WELLFORMED
            from compiler.analyze.acceptance.proof import vouch

            if _ledger.entry_of(entry.node).owes(PREDICATE_WELLFORMED.name):
                vouch(program, entry.node, PREDICATE_WELLFORMED, "when_predicates")

    # Bug #46 Phase 4 — Hashable + Equatable enforcement on storage T/K.
    # When `{T}` or `{K: V}` storage names a concrete class T (or K), that
    # class must IMPLEMENTS both Hashable and Equatable so the underlying
    # `_EvHash<T>` / `_EvEqual<T>` template specialisations link. Type
    # parameters (e.g. the `T` in `Set[T]`'s storage) and parameters that
    # don't resolve to a concrete class in the current module are skipped
    # — the latter cases land at instantiation-site checking (deferred,
    # gated on the Phase-2 typing pass exposing symbol-table lookups
    # across modules). Primitive / String / STATUS / enum / STRUCT params
    # carry their own well-known dispatch and aren't checked here.
    _PRIM_LIKE = _PRIMITIVE_TYPE_NAMES | {"String", "STATUS"}
    # Each class's IMPLEMENTS edges, as refs: the Equatable test asks by template head.
    class_impls = {c.name: class_interface_refs(c) for c in program.classes}
    enum_struct_names = {e.name for e in program.enums} | {s.name for s in program.structs}
    # DEAD-CANDIDATE 2026-10-13 — the module-wide union of CLASS-level type-parameter
    # names. Two defects in one set: a METHOD-level parameter was never in it, so
    # `METHOD firstOf[A, B]` could not name its own parameters (gh #403), and a
    # class-level one was in it for the whole module, so any declaration could name
    # another template's parameter (gh #417). Replaced by `_type_param_scopes`,
    # which answers per node. Remove after a clean full-suite run.
    # type_param_names: set[str] = set()
    # for c in program.classes:
    #     type_param_names.update(c.type_params or [])
    scope_of = _type_param_scopes(program)
    for c in program.classes:
        for f in c.fields:
            if not getattr(f.type, "is_storage", False):
                continue
            # M2/M3: a Set / Dictionary instance answers through its origin.
            if template_uses.head(f.type) == "Set":
                params_to_check = template_uses.type_args(f.type)[:1]
            elif template_uses.head(f.type) == "Dictionary":
                # Map: only K (params[0]) needs to be hashable+equatable; V
                # has no constraint per the spec.
                params_to_check = template_uses.type_args(f.type)[:1]
            else:
                # T[] storage — element T has no hashable/equatable rule
                # (vector ops don't require them); skip.
                continue
            for p in params_to_check:
                if not isinstance(p, TypeRef):
                    continue
                if p.name in _PRIM_LIKE or p.name in enum_struct_names:
                    continue
                if p.name in (c.type_params or ()):
                    # Generic — defer to instantiation-site check.
                    continue
                if p.name not in class_impls:
                    # Unknown / cross-module — defer.
                    continue
                impls = class_impls[p.name]
                missing = []
                if not any(i.name == "Hashable" for i in impls):
                    missing.append("Hashable")
                if not any(template_uses.head(i) == "Equatable" for i in impls):
                    missing.append(f"Equatable[{p.name}]")
                if missing:
                    raise ValueError(
                        f"field '{c.name}.{f.name}' uses storage shorthand "
                        f"with class '{p.name}', but '{p.name}' does not "
                        f"IMPLEMENTS {' + '.join(missing)}. Hash-based "
                        f"storage requires Hashable + Equatable so the "
                        f"underlying _EvHash / _EvEqual template "
                        f"specialisations resolve."
                    )

    # C/C++ `<primitive>_t` names → Envzn bare names. Used to fire a
    # focused "drop the _t" diagnostic when a developer types a C header
    # name in a TypeRef position (common when porting numerics — Ryu /
    # FNV / FFI bodies all surface this).
    _C_TYPE_SUFFIX_MAP = {
        "int8_t": "int8",
        "int16_t": "int16",
        "int32_t": "int32",
        "int64_t": "int64",
        "uint8_t": "uint8",
        "uint16_t": "uint16",
        "uint32_t": "uint32",
        "uint64_t": "uint64",
    }

    # Helpers for 4B.2 / 4B.3 resolution
    def _is_legal_bare(name: str, node=None) -> bool:
        """True if `name` resolves without a namespace (primitive / current module /
        ENVZN), or is a type parameter bound where `node` stands."""
        # "?" is the sentinel TypeRef used for `$?` discard slots and the
        # placeholder `first_type` on pre-declared multi-assigns. Not a
        # real type — skip namespace resolution.
        if name == "?":
            return True
        # `LAMBDA` is the higher-order-function pseudo-type (Bug #59 / I.F.v).
        # It is legal ONLY in parameter position; this walk is context-free, so it
        # accepts LAMBDA everywhere and the position guard
        # (method_sig_diagnostics._check_lambda_position) rejects it in
        # field/local/return/element position with a guided V2-upgrade diagnostic.
        if name == "LAMBDA":
            return True
        # A template INSTANCE's symbol (`ENVZN:Equatable[m:Elem]`): RETARGET put it
        # there; its template and every argument must resolve (#76 Phase 8).
        if template_names.is_instance_name(name):
            return _instance_resolves(name)
        return (
            name in _PRIMITIVE_TYPE_NAMES
            or name in cur_syms
            or name in ev_syms
            # A type parameter is legal exactly where its `GIVEN` binds it: inside
            # the CLASS / INTERFACE / STRUCT / generic METHOD that declares it,
            # under whatever name the developer chose (gh #403, #417).
            or name in scope_of(node)
        )

    def _validate_qualified(ns: str, name: str, loc: str, at=None) -> None:
        """Resolve a `ns::name` qualified reference against known modules."""
        if ns == "ENVZN":
            pass
            #     if name not in ev_syms and name not in _PRIMITIVE_TYPE_NAMES:
            #         raise ValueError(f"{loc}: ENVZN has no public type '{name}'.")
        elif ns == module_name:
            pass
            #     if name not in cur_syms:
            #         raise ValueError(
            #             f"{loc}: current module '{module_name}' has no type '{name}'."
            #         )
        elif ns in dep_syms:
            pass
            #     if name not in dep_syms[ns]:
            #         raise ValueError(
            #             f"{loc}: dependency '{ns}' has no public type '{name}' "
            #             f"(check {ns}.headers)."
            #         )
        else:
            # E9026 (Bug #246): undeclared cross-module dependency — route
            # through CES so it's a located diagnostic, not a raw traceback.
            if ces._ces:
                # SPANS PROTOCOL: located at the qualified name when the caller
                # has its node (a TypeRef, an EXTENDS/IMPLEMENTS supertype).
                _f = (
                    (file_of(at) if at is not None else "")
                    or getattr(program, "source_file", "")
                    or ""
                )
                _ln, _col = span_of(at)[:2] if at is not None else (0, 0)
                ces._ces.report_fatal(
                    9026,
                    _f,
                    _ln,
                    _col,
                    at=at,
                    detail=f"{loc}: module '{ns}' is not declared in "
                    f"dependencies.json. Add a dependency entry or "
                    f"drop the '{ns}::' qualifier.",
                )
            raise ValueError(
                f"{loc}: module '{ns}' is not declared in dependencies.json. "
                f"Add a dependency entry or drop the '{ns}::' qualifier."
            )

    # #48 ALIAS — second-pass EXISTENCE check. Every ALIAS target must name a REAL
    # entity in the app's universe; a misspelled / non-existent target is E2107. This
    # pass holds the universe (ev_syms / cur_syms / dep_syms + the namespace tables),
    # so it is where the check belongs (the per-file rewrite already ran in
    # _resolve_aliases_per_file). Validates the DECLARATION whether or not it was used.
    #   • `ALIAS Mod::Type`  — Type must be a declared type (or namespace) in Mod.
    #   • `ALIAS Ns.func`     — Ns must be a real namespace; when Ns is first-party its
    #     `func` membership is checked too (a kernel namespace's members are validated
    #     downstream by the rewritten `Ns.func(...)` call).
    _kernel_ns = kernel_surface.namespace_names()
    _local_ns = {c.name: c for c in program.classes if getattr(c, "is_namespace", False)}
    _dep_ns = {
        c.name: c for dp in deps.values() for c in dp.classes if getattr(c, "is_namespace", False)
    }
    for a in getattr(program, "aliases", None) or []:
        if getattr(a, "is_whole_namespace", False):
            # `ALIAS Math` — the namespace must be a real KERNEL or first-party
            # namespace (the ones whose members are expandable). A dep namespace's
            # members are not yet importable whole → a clear limitation error.
            if a.qualified_name in _kernel_ns or a.qualified_name in _local_ns:
                continue
            if a.qualified_name in _dep_ns:
                _alias_error(
                    2107,
                    a,
                    f"whole-namespace ALIAS of a dependency namespace "
                    f"('{a.qualified_name}') is not supported — alias its "
                    f"functions individually (`ALIAS {a.qualified_name}.func`)",
                )
            _alias_error(
                2107,
                a,
                f"no namespace '{a.qualified_name}' exists — the "
                f"whole-namespace ALIAS needs a real namespace (e.g. `Math`)",
            )
        if getattr(a, "is_namespace_func", False):
            a_ns, _d, a_fn = a.qualified_name.partition(".")
            ns_cls = _local_ns.get(a_ns) or _dep_ns.get(a_ns)
            if a_ns in _kernel_ns:
                continue  # kernel namespace; member checked downstream
            if ns_cls is None:
                _alias_error(
                    2107,
                    a,
                    f"no namespace '{a_ns}' exists — check the "
                    f"spelling; ALIAS of a namespace function needs a real "
                    f"namespace (e.g. `Math`)",
                )
            elif a_fn not in {m.name for m in ns_cls.methods}:
                _alias_error(
                    2107, a, f"namespace '{a_ns}' has no function '{a_fn}' — check the spelling"
                )
            continue
        # The `ALIAS Mod::Type` form: the parser stores the module apart and the
        # type is the bound short name (Phase 8 step 4).
        a_ns, a_nm = a.qualified_name_namespace or "", a.short_name
        exists = (
            (a_ns == "ENVZN" and (a_nm in ev_syms or a_nm in _PRIMITIVE_TYPE_NAMES))
            or (a_ns == module_name and a_nm in cur_syms)
            or (a_ns in dep_syms and a_nm in dep_syms[a_ns])
        )
        if not exists:
            detail = (
                f"ALIAS {a.qualified_name}: no type '{a_nm}' is declared in "
                f"'{a_ns}' — check the spelling, and that '{a_ns}' is a declared "
                f"dependency that exports '{a_nm}'."
            )
            if ces._ces:
                ces._ces.report_fatal(
                    2107,
                    getattr(a, "source_file", "") or "",
                    getattr(a, "line", 0),
                    0,
                    detail=detail,
                    at=a,
                )
            raise ValueError(f"{detail} (E2107)")

    # 4B.2 + 4B.3 — TypeRef walk (field types, params, returns, generic args,
    # VarDecl types, struct fields, interface method sigs — everything).
    for tr in _iter_type_refs(program):
        # V1 Part E Phase 8 — UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR
        # primitives. Recognised when `runtime_adjectives` includes
        # "UNSAFE" and the bare name is one of the UNSAFE primitive type
        # names. These are kernel-internal primitives — they aren't in
        # `cur_syms` / `ev_syms` because they're not declared as classes
        # or structs; the lowering registry in `type_lowering.py` is
        # what makes them real.
        if "UNSAFE" in getattr(tr, "runtime_adjectives", []):
            from compiler.common.primitives import UNSAFE_PRIMITIVE_TYPES

            if tr.name in UNSAFE_PRIMITIVE_TYPES:
                _vouch_unsafe_known(program, tr)
                continue
            # 2142: UNSAFE.<name> naming no known unsafe primitive.
            if ces._ces:
                ces._ces.report_fatal(
                    2142,
                    getattr(tr, "source_file", "") or "",
                    getattr(tr, "line", 0) or 0,
                    0,
                    detail=f"UNSAFE.{tr.name}; valid: "
                    f"{', '.join(sorted(UNSAFE_PRIMITIVE_TYPES.keys()))}",
                )
            raise ValueError(
                f"UNSAFE.{tr.name} is not a recognised UNSAFE primitive type. "
                f"Valid names: {', '.join(sorted(UNSAFE_PRIMITIVE_TYPES.keys()))}."
            )
        if tr.namespace:
            _validate_qualified(tr.namespace, tr.name, f"type '{tr.namespace}::{tr.name}'", at=tr)
        else:
            if not _is_legal_bare(tr.name, tr):
                # Focused diagnostic for C/C++ `<primitive>_t` type names —
                # a copy-paste-from-C-headers footgun (Ryu / FNV / FFI work
                # all surface it). The generic "not found" message would
                # work but doesn't point at the cause; this carve-out names
                # the Envzn equivalent so the fix is a single rename.
                # SPANS PROTOCOL. Both arms reported `("", 0, 0)` until
                # 2026-09-03 — no file, no line, no column — and rendered as
                # `at :0:0`, while `tr` was in scope the whole time carrying a
                # full span. The sibling E2142 arm twenty lines above always
                # passed `source_file` + `line`, so this was an outlier, not a
                # limitation. `file_of`/`span_of` are the single readers (#15
                # Phase 3) and `at=tr` supplies the caret range.
                _f = file_of(tr) or getattr(program, "source_file", "") or ""
                _ln, _col = span_of(tr)[:2]
                envzn_form = _C_TYPE_SUFFIX_MAP.get(tr.name)
                if envzn_form is not None:
                    detail = (
                        f"type '{tr.name}' not found — Envzn uses "
                        f"'{envzn_form}' (no `_t` suffix); C/C++ "
                        f"`<primitive>_t` names do not resolve here."
                    )
                    if ces._ces:
                        ces._ces.report_fatal(2103, _f, _ln, _col, detail=detail, at=tr)
                    raise SyntaxError(f"{detail} (E2103)")
                # ONE ERROR, ONE MESSAGE. `undefined_type_diagnostics` is the
                # AUTHORITATIVE "type not found" check (its own docstring says
                # so) and runs FIRST, so this arm was emitting a SECOND E2103
                # for the same name on the same line. It still runs, because it
                # reaches TypeRef positions that pass does not walk — it just
                # declines when that pass already spoke. (Brian, 2026-09-03.)
                _already = getattr(program, "_e2103_reported", None) or ()
                if (_f, _ln, tr.name) in _already or ("", _ln, tr.name) in _already:
                    continue
                detail = (
                    f"type '{tr.name}' not found — bare names resolve to "
                    f"the current module or ENVZN only; declare its source "
                    f"module in dependencies.json and use "
                    f"'modulename::{tr.name}', or check for a typo."
                )
                if ces._ces:
                    ces._ces.report_fatal(2103, _f, _ln, _col, detail=detail, at=tr)
                raise SyntaxError(f"{detail} (E2103)")

    # 5.2 — CREATE RHS qualification on interface/abstract LHS.
    #
    # Rule (§17): when the LHS declared type is an interface or abstract class,
    # the shortcut `CREATE(args)` is forbidden — the dev must name the concrete
    # implementation. And when the RHS explicitly names a class, that class
    # must be concrete.
    def _classify(ns: str, name: str) -> str:
        """Return 'interface', 'abstract', 'concrete', or 'other' for the type
        'ns::name' (ns == '' means current-module)."""
        if ns == "" or ns == module_name:
            if any(i.name == name for i in program.interfaces):
                return "interface"
            for c in program.classes:
                if c.name == name:
                    return "abstract" if c.is_abstract else "concrete"
            return "other"
        if ns == "ENVZN":
            if name in _EV_INTERFACES:
                return "interface"
            if name in _EV_ABSTRACT_CLASSES:
                return "abstract"
            if name in ev_syms:
                return "concrete"
            return "other"
        dp = deps.get(ns)
        if dp is None:
            return "other"
        if any(i.name == name for i in dp.interfaces):
            return "interface"
        for c in dp.classes:
            if c.name == name:
                return "abstract" if c.is_abstract else "concrete"
        return "other"

    for vd in _iter_vardecls(program):
        if not isinstance(vd.type, TypeRef):
            continue
        if not isinstance(vd.init, CreateExpr):
            continue
        # AN ARRAY LHS IS CONCRETE, whatever its ELEMENT is (2026-09-16).
        # `vd.type.name` is the ELEMENT name, so `IColumn[] out := CREATE(n)`
        # classified as "interface" and E6079 fired — but the CREATE targets the
        # ARRAY, not an element: `CREATE(n)` gives the array a capacity and
        # constructs no IColumn at all. `IColumn[]` is a perfectly concrete type
        # and there is nothing for the shortcut to fail to infer. Eleven legal
        # sites in Data/DataFrame.ev alone were rejected.
        #
        # All three array spellings must be tested: only the dynamic `T[]` sets
        # `is_array`; the fixed `T[N]` and pre-sized `T[N+]` set `fixed_dims` and
        # leave `is_array` FALSE (cheat sheet, three bugs' worth of history).
        if getattr(vd.type, "is_array", False) or getattr(vd.type, "fixed_dims", None):
            continue
        lhs_ns = vd.type.namespace or ""
        lhs_kind = _classify(lhs_ns, vd.type.name)
        if lhs_kind not in ("interface", "abstract"):
            continue  # concrete LHS — either form of CREATE is fine
        qual_lhs = f"{lhs_ns}::{vd.type.name}" if lhs_ns else vd.type.name
        # The parser auto-fills CreateExpr.class_name from the LHS type for the
        # shortcut form, so we check `was_shortcut` (preserved by the parser)
        # rather than class_name emptiness.
        if vd.init.was_shortcut:
            # 6079: CREATE shortcut has no concrete type to infer from an
            # interface / ABSTRACT CLASS LHS.
            if ces._ces:
                ces._ces.report_fatal(
                    6079,
                    getattr(vd, "source_file", "") or "",
                    getattr(vd, "line", 0) or 0,
                    0,
                    detail=f"{lhs_kind} '{qual_lhs}'",
                )
            raise ValueError(
                f"CREATE shortcut not allowed for {lhs_kind} type '{qual_lhs}'. "
                f"Name the concrete implementation: "
                f"`{qual_lhs} {vd.name} = CREATE modulename::ConcreteImpl(...)`. "
                f"See ENVZN_CONSTITUTION.md §17 CREATE with qualified types."
            )
        rhs_ns, rhs_name = vd.init.class_namespace or "", vd.init.class_name
        rhs_kind = _classify(rhs_ns, rhs_name)
        if rhs_kind == "interface":
            # E6029 (Bug #246): CREATE on a non-concrete type — located
            # diagnostic, never a raw traceback. `detail` carries the
            # interface-specific wording.
            if ces._ces:
                ces._ces.report_fatal(
                    6029,
                    getattr(vd, "source_file", "") or getattr(program, "source_file", "") or "",
                    getattr(vd, "line", 0) or 0,
                    0,
                    detail=f"CREATE target '{vd.init.qualified_class_name}' is an "
                    f"interface; specify a concrete class that "
                    f"implements it.",
                )
            raise ValueError(
                f"CREATE target '{vd.init.qualified_class_name}' is an interface; "
                f"specify a concrete class that implements it."
            )
        if rhs_kind == "abstract":
            # E6029 for abstract CREATE is owned by the analyzer pass
            # (oop_diagnostics._check_create_abstract); reporting here too
            # would double-fire. Skip — which also removes the former
            # raw-traceback raise (Bug #246). The interface case above has
            # no analyzer owner yet, so it still reports here.
            continue

    # Member-access operator rule (per ENVZN_CONSTITUTION.md §Member Access):
    #   - a NAMESPACE has no instance — its free functions are reached with `.`
    #     (`Math.sqrt(x)`); using `->` is E1104.
    #   - a class/singleton instance method is reached with `->` (`obj->m()`);
    #     using `.` is the Bug #19 error (`.` is for fields/constants).
    # Compiler-internal synthetic calls (FOREIGN, SUPER, implicit-self, print
    # shorthand) set used_arrow=True at construction; a namespace `.`-call sets
    # used_arrow=False. NAMESPACE names visible here = local + dep + kernel.
    # Every namespace this module declares — a host for a dependency's generic-
    # method instances (§11, `_EV_NS…`) included: it is a NAMESPACE declaration
    # like any other, though its code is the home's and `own_code` sets it aside.
    _ns_names = {c.name for c in declared_here.classes if getattr(c, "is_namespace", False)}
    for _p in deps.values():
        _ns_names |= {
            c.name
            for c in (getattr(_p, "classes", None) or [])
            if getattr(c, "is_namespace", False)
        }
    _ns_names |= kernel_surface.namespace_names()
    for mc in _iter_method_calls(program):
        obj = mc.obj
        recv_bare = None
        if isinstance(obj, VarRef):
            recv_bare = obj.name  # bare; a qualifier is stored apart (Phase 8 step 6b)
        is_ns = recv_bare is not None and recv_bare in _ns_names
        if is_ns:
            # NAMESPACE: `.` is correct; `->` is E1104.
            if mc.used_arrow:
                if ces._ces:
                    _src = (
                        getattr(mc, "source_file", "") or getattr(program, "source_file", "") or ""
                    )
                    ces._ces.report_fatal(1106, _src, getattr(mc, "line", 0) or 0, 0)
                raise ValueError(
                    f"E1106: namespace method `{recv_bare}->{mc.method}(...)` must use "
                    f"`.` — a NAMESPACE has no instance. Rewrite as "
                    f"`{recv_bare}.{mc.method}(...)`. See ENVZN_CONSTITUTION.md §Member Access."
                )
            continue
        if mc.used_arrow:
            continue
        # Non-namespace receiver with `.` on a method — the Bug #19 error.
        singleton_name: str | None = None
        if isinstance(obj, VarRef):
            if recv_bare in _EV_SINGLETONS:
                if obj.qualifier in (None, "ENVZN"):
                    singleton_name = recv_bare
        # E1124 — reaching a method with `.`. This raised a BARE ValueError
        # until 2026-09-14, so the most ordinary mistake in the language
        # reached the developer as a Python traceback: no code, no location,
        # no remedy, and the build looked like a compiler crash rather than a
        # source error. It is not a rare path — ANY `receiver.method(...)` in
        # any module lands here.
        recv_name = singleton_name or (obj.qualified_name if isinstance(obj, VarRef) else "<expr>")
        # The call node itself carries no line — the position rides the
        # RECEIVER (same shape `call_type_arg_diagnostics._loc` documents), so
        # point at the receiver and let the range run from there.
        _at = obj if getattr(obj, "line", 0) else mc
        if ces._ces:
            ces._ces.report_fatal(
                1124,
                (
                    getattr(mc, "source_file", "")
                    or getattr(obj, "source_file", "")
                    or getattr(program, "source_file", "")
                    or ""
                ),
                getattr(_at, "line", 0) or 0,
                0,
                at=_at,
                detail=(
                    f"`{recv_name}.{mc.method}(...)` reaches a method with "
                    f"`.` — write `{recv_name}->{mc.method}(...)`. "
                    + (
                        "A singleton is no exception: `.` is field access on it too."
                        if singleton_name is not None
                        else "Fields use `.`; methods use `->`."
                    )
                ),
            )
        raise ValueError(
            f"Method call `{recv_name}.{mc.method}(...)` must use `->` for "
            f"methods. Rewrite as `{recv_name}->{mc.method}(...)`. "
            f"Fields use `.`; methods use `->` "
            f"(ENVZN_CONSTITUTION.md §Memory Model > Member Access)."
        )

    # `Namespace::member` / `Namespace::method()` — `::` is module qualification
    # (`evTest::TestRunner`), NOT namespace-member access (which is `.`). Reject
    # when the qualified head names a NAMESPACE (E1109). `Module::Type` stays
    # valid. `Math::PI` parses as a VarRef `PI` qualified by `Math`; `Math::sqrt(x)` as a
    # MethodCallExpr whose method is "Math::sqrt" — check both qualified names.
    def _ns_scope_head(qualified: str) -> "str | None":
        if not qualified or "::" not in qualified:
            return None
        head = qualified.split("::", 1)[0]
        return head if head in _ns_names else None

    def _reject_ns_scope(qualified: str, mc_line: int) -> None:
        head = _ns_scope_head(qualified)
        if head is None:
            return
        member = qualified.split("::", 1)[1]
        if ces._ces:
            ces._ces.report_fatal(1109, getattr(program, "source_file", "") or "", mc_line or 0, 0)
        raise ValueError(
            f"E1109: `{qualified}` reaches a NAMESPACE member with `::`; a "
            f"NAMESPACE is not a module — use `.` (`{head}.{member}`). `::` is "
            f"module qualification only. See ENVZN_CONSTITUTION.md §Namespace."
        )

    for mc in _iter_method_calls(program):
        _reject_ns_scope(getattr(mc, "method", "") or "", getattr(mc, "line", 0) or 0)
    for vr in _iter_var_refs(program):
        _reject_ns_scope(vr.qualified_name, getattr(vr, "line", 0) or 0)

    # 4B.2 + 4B.3 — CREATE, WHEN, EXTENDS, IMPLEMENTS, GROUP members walk.
    _edges_judged: dict = {}  # edge ref nid -> reached the E6089 test
    _edges_refused: set = set()
    for ref_str, ctx, owner in _iter_class_name_refs(program):
        # Parametric EXTENDS/IMPLEMENTS arrives templated (e.g.
        # `BidirectionalIterator<T>`). Strip the tail and validate the
        # base name only — type-arg validation happens at TypeRef sites.
        lookup_str = ref_str.split("<", 1)[0] if "<" in ref_str else ref_str
        if "::" in lookup_str:
            ns, _, bare = lookup_str.partition("::")
            _validate_qualified(ns, bare, f"{ctx} '{ref_str}'")
            if ctx in ("EXTENDS", "IMPLEMENTS") and getattr(owner, "nid", None) is not None:
                # A module-qualified supertype names a declared type of that module
                # (resolved just above); a primitive belongs to no module, so the
                # edge cannot name one (E6089's question, answered by its form).
                _edges_judged[owner.nid] = True
        else:
            # A GROUP member is now diagnosed by `group_diagnostics` as E6080,
            # anchored to the member's own (line, col). This walk has neither a
            # code nor a location — it is a bare `raise ValueError`, so it
            # reached the developer as a Python TRACEBACK. Firing both means the
            # located diagnostic prints and is then buried by the traceback,
            # because report_fatal raises RecoverableError under the multi-error
            # cap and `run_pipeline` continues to the next pass.
            #
            # ONLY the GROUP arm is ceded — `group_diagnostics` reports it as
            # E6080 anchored to the member's own (line, col), and firing both
            # would print the located diagnostic and then bury it.
            if ctx == "GROUP member":
                continue
            if ctx in ("EXTENDS", "IMPLEMENTS"):
                # Every supertype edge reaching this test, per class (Phase 9 of 11,
                # step 4): a class all of whose edges passed is proven below.
                _edges_judged[owner.nid] = True  # `owner` is the edge's own ref
            # E6089 — a PRIMITIVE named as a supertype. Checked BEFORE the
            # name-resolution test below, because a primitive is a perfectly
            # legal bare type name: `_is_legal_bare("int32")` is True, so this
            # sailed through every check here and reached clang. When anything
            # did speak up it was the WRONG diagnostic — the inheritance
            # machinery took the primitive for a Cloneable base and reported
            # E2039 "Cloneable subclass must declare its own clone()", sending
            # the developer after a missing method rather than an impossible
            # base. (2026-09-03.)
            # A `_cxx*` base is E6060's ("cannot EXTENDS / IMPLEMENTS a
            # `_cxx*` type"), not this check's. Those names ARE in the
            # primitive table, so `is_builtin_type_name` says True and E6089
            # fired on top of E6060 — two codes for one error at one location,
            # which is how `e6060_cxxInheritance` began reporting a pair.
            # E6060 is the specific diagnosis and names the remedy (use the
            # kernel wrapper), so it wins. (2026-09-03.)
            if (
                ctx in ("EXTENDS", "IMPLEMENTS")
                and lookup_str not in _CXX_RESERVED
                and (
                    primitives.is_builtin_type_name(lookup_str)
                    or lookup_str in _VALUE_CLASS_BACKERS
                )
            ):
                _edges_refused.add(owner.nid)
                if ces._ces:
                    from compiler.common.ces import RecoverableError

                    _kw = ctx
                    detail = (
                        f"`{lookup_str}` is a primitive; {_kw} needs "
                        f"{'a CLASS' if ctx == 'EXTENDS' else 'an INTERFACE'}"
                    )
                    _ln, _col, _eln, _ = span_of(owner)
                    try:
                        ces._ces.report_error(
                            6089,
                            file_of(owner) or getattr(program, "source_file", "") or "",
                            _ln,
                            _col,
                            detail=detail,
                            situation=("extends" if ctx == "EXTENDS" else "implements"),
                            at=(None if (_eln and _ln and _eln > _ln) else owner),
                        )
                    except RecoverableError:
                        pass
                continue
            if not _is_legal_bare(lookup_str, owner):
                # E2103 — "type name resolves to no in-scope type". This was a
                # bare `raise ValueError` until 2026-09-03 (gh #260), so an
                # undeclared `IMPLEMENTS`/`EXTENDS`/`CREATE`/`WHEN` reached the
                # developer as a PYTHON TRACEBACK: the analysis was right and
                # the reporting was absent. The blocker was that
                # `_iter_class_name_refs` yielded names with no node, so there
                # was no location to report; it now yields the owning
                # declaration as a third element.
                #
                # The caret lands on the DECLARATION HEADER, not the offending
                # name — `ClassDecl.implements` is a `list[str]` and cannot
                # carry a span. That is the honest limit of the current AST.
                if ces._ces:
                    from compiler.common.ces import RecoverableError

                    detail = (
                        f"{ctx} names `{ref_str}`, which is not declared "
                        f"in this module and is not part of ENVZN. Declare "
                        f"it here, or qualify it as "
                        f"`modulename::{ref_str}` and add that module to "
                        f"this module's manifest dependencies."
                    )
                    ln, col, end_ln, _end_col = span_of(owner)
                    # SPAN ONLY WHEN THE SPAN IS USEFUL. A `CreateExpr` /
                    # `WhenClause` span is tight — it covers the expression that
                    # names the type, which is exactly the subject. A
                    # `ClassDecl` span covers the WHOLE CLASS BODY, so `at=`
                    # rendered the caret across 40 lines and appended
                    # "… through line 43" for a name in the header. A point at
                    # the declaration line reads far better than a span that
                    # underlines everything, so multi-line owners drop to a
                    # point. (The right answer is a span on the name itself, but
                    # `ClassDecl.implements` is a `list[str]` and cannot carry
                    # one — see `_iter_class_name_refs`.)
                    multiline = bool(end_ln) and bool(ln) and end_ln > ln
                    try:
                        ces._ces.report_error(
                            2103,
                            file_of(owner) or getattr(program, "source_file", "") or "",
                            ln,
                            col,
                            detail=detail,
                            at=(None if multiline else owner),
                        )
                    except RecoverableError:
                        pass
                    continue
                raise ValueError(
                    f"line {getattr(owner, 'line', 0)}: E2103 — {ctx} "
                    f"references type '{ref_str}' which isn't declared in "
                    f"the current module or ENVZN."
                )

    # The positive branch of E6089: a class every one of whose supertype edges this
    # walk tested, and none named a primitive. A `::`-qualified edge is not tested.
    _ledger = getattr(program, "verdict_ledger", None)
    if _ledger is not None:
        from compiler.analyze.acceptance.obligations import BASE_NOT_PRIMITIVE
        from compiler.analyze.acceptance.proof import vouch

        for _c in program.classes:
            _refs = [r for r in [class_parent_ref(_c), *class_interface_refs(_c)] if r is not None]
            if _ledger.has_entry(_c) and all(
                getattr(r, "nid", None) in _edges_judged
                and getattr(r, "nid", None) not in _edges_refused
                for r in _refs
            ):
                vouch(program, _c, BASE_NOT_PRIMITIVE, "cross_module")


# The compiler-known value classes that BACK a primitive — `number` -> `Number`,
# `complex` -> `Complex`, `decimal128` -> `Decimal128`. A developer never
# instantiates one (I.D.g: "a primitive backed by a compiler-known special class
# that a developer never instantiates directly"), so naming one as a supertype is
# the same category error as naming the primitive, and gets the same code.
# Without them `CLASS X EXTENDS Number` reported E6007 "Cannot extend a FINAL
# CLASS" — true, but it describes the wrong property.
# Derived — `primitives.value_class_backing_names()` already answers this; the
# hand-written {Complex, Decimal128, Number} was a copy of its output.
_VALUE_CLASS_BACKERS: frozenset = primitives.value_class_backing_names()
# The kernel-internal `_cxx*` bridge types. Owned by E6060 in the
# EXTENDS/IMPLEMENTS position; imported rather than re-listed so the two
# checks cannot drift on the set.
from compiler.common.primitives import CXX_RESERVED_TYPES as _CXX_RESERVED


def _rooted_at_self(expr) -> bool:
    while isinstance(expr, (FieldAccess, IndexExpr)):
        expr = expr.obj
    return isinstance(expr, SelfRef)


def _vouch_unsafe_known(program, typeref) -> None:
    """The positive branch of E2142: `UNSAFE.<name>` names a known unsafe primitive."""
    ledger = getattr(program, "verdict_ledger", None)
    if (
        ledger is None
        or not ledger.has_entry(typeref)
        or not ledger.entry_of(typeref).owes("UNSAFE_ADJECTIVE_KNOWN")
    ):
        return
    from compiler.analyze.acceptance.obligations import UNSAFE_ADJECTIVE_KNOWN
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, typeref, UNSAFE_ADJECTIVE_KNOWN, "cross_module")


def _vouch_self_modify_calls(program, body, judged=None) -> None:
    """SELF_MODIFY_IN_MODIFY for every call in a body the E1098 walk passed, or in a
    body that may modify SELF (an INIT, a MODIFY or AUTO method) (Phase 9 of 11,
    step 4)."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance.obligations import SELF_MODIFY_IN_MODIFY
    from compiler.analyze.acceptance.proof import vouch

    for call in _iter_method_calls(body or []):
        if ledger.has_entry(call) and (judged is None or judged(call)):
            vouch(program, call, SELF_MODIFY_IN_MODIFY, "modify_contract")


def _vouch_modify_contract(program, method) -> None:
    from compiler.analyze.acceptance.obligations import MODIFY_CONTRACT
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, method, MODIFY_CONTRACT, "modify_contract")


def _passes_a_self_field(body, program=None, cls=None) -> bool:
    """Some call in `body` hands `.field` (a SELF field) to a parameter that could
    change it: a FOREIGN LOAD (C writes it), a MUTABLE REFERENCE, a plain (owning)
    parameter given a field that is not a primitive (a move), or a callee this
    cannot resolve. A read REFERENCE, a FOREIGN plain parameter (C reads it) and a
    primitive copied into a plain one change nothing."""
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    stack = [body]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if not is_dataclass(node) or isinstance(node, (str, int, float, bool)):
            continue
        if isinstance(node, MethodCallExpr):
            for i, a in enumerate(node.args or []):
                if (
                    isinstance(a, FieldAccess)
                    and isinstance(a.obj, SelfRef)
                    and _may_change(node, i, a, program, cls)
                ):
                    return True
        stack.extend(getattr(node, f.name) for f in dc_fields(node))
    return False


def _may_change(call, i: int, arg, program, cls) -> bool:
    """Whether argument `i` of `call`, the SELF field `arg`, can be changed by it."""
    if program is None:
        return True
    foreign = isinstance(call.obj, VarRef) and call.obj.name == "FOREIGN"
    if foreign:
        decl = next(
            (f for f in (getattr(program, "foreigns", None) or []) if f.name == call.method), None
        )
    else:
        record = (getattr(program, "call_resolutions", None) or {}).get(call.nid)
        decl = record.decl if record is not None else None
    params = list(getattr(decl, "params", None) or []) if decl is not None else []
    if i >= len(params) or getattr(params[i], "variadic", False):
        return True
    param = params[i]
    if getattr(param, "is_load", False) or getattr(param, "is_mutable_reference", False):
        return True
    if getattr(param, "is_reference", False) or foreign:
        return False
    field = next((f for f in (getattr(cls, "fields", None) or []) if f.name == arg.field), None)
    from compiler.common import primitives

    if field is None:
        return True
    name = getattr(field.type, "name", "") or ""
    if primitives.is_primitive(name):
        return False
    # An enum is a value: a plain parameter receives a copy of it (I.F.iv(c.i)).
    symbols = getattr(program, "symbols", None)
    if symbols is not None and not getattr(field.type, "is_array", False) and symbols.is_enum(name):
        return False
    nested = {
        d.name for d in (getattr(cls, "nested_decls", None) or []) if type(d).__name__ == "EnumDecl"
    }
    return name not in nested


def _check_modify_contract(program: "Program", dep_programs: "dict[str, Program] | None") -> None:
    """E1098: enforce that non-MODIFY methods don't mutate `*this`."""
    from compiler.common.ast_nodes import (
        SelfAssignStmt,
        IndexedAssignStmt,
        FieldAccess,
        SelfRef,
        VarRef,
        MethodCallExpr,
    )
    from dataclasses import is_dataclass, fields as dc_fields

    # Build per-class: MODIFY-method set + field-name → field-type-name map
    # + field-name → is-REFERENCE map. The REFERENCE map lets us skip
    # `.refField->modifyMethod()` calls — mutating through a REFERENCE
    # mutates the referee's state, not self's.
    all_classes: list = list(program.classes)
    for _ns, dp in (dep_programs or {}).items():
        all_classes.extend(getattr(dp, "classes", []) or [])
    modify_set: dict[str, set[str]] = {}
    field_type_class: dict[str, dict[str, str]] = {}
    field_is_ref: dict[str, dict[str, bool]] = {}
    for c in all_classes:
        modify_set.setdefault(c.name, set())
        for m in c.methods or []:
            if getattr(m, "is_modify", False):
                modify_set[c.name].add(m.name)
        ftypes: dict[str, str] = {}
        frefs: dict[str, bool] = {}
        for f in c.fields or []:
            tn = getattr(f.type, "name", None)
            if tn:
                ftypes[f.name] = tn
            # Both REFERENCE and MUTABLE REFERENCE (incl. SHARED MUTABLE
            # REFERENCE) fields count: a `.refField->modifyMethod()` call
            # mutates the referee, not self, regardless of mutability. The
            # mutable variant matters for the SHARED MUTABLE REFERENCE
            # monitor-handle pattern (e.g. WorkerBody driving WorkerPoolCore
            # from its non-MODIFY TaskStarter.start()).
            frefs[f.name] = bool(getattr(f, "is_reference", False)) or bool(
                getattr(f, "is_mutable_reference", False)
            )
        field_type_class[c.name] = ftypes
        field_is_ref[c.name] = frefs

    # Seed implicit-MODIFY methods on compiler-known `_cxx*` wrapper types.
    # These types have no source-level declaration (no class body), so the
    # parser never marks them MODIFY — but their underlying std:: methods
    # mutate observable state, and the emitter lowers them to non-const
    # C++ calls. Without this seed, the analyzer treats a call like
    # `.mutex->lock()` as non-mutating; emit then puts the surrounding
    # Envzn method in a `const` C++ method body and clang rejects the
    # non-const std::mutex::lock call. Bugs #40 / #41 / #42 / #44.
    #
    # V1 Part E Phase 8 — `_cxxmutex` / `_cxxcondvar` seeds retired: the
    # Mutex.ev / ThreadCondition.ev classes now hold `UNSAFE.MUTEX` /
    # `UNSAFE.CONDVAR` fields and dispatch through FOREIGN BIND shims
    # (FOREIGN::ev_mutex_lock(.native) etc.), so the surrounding Envzn
    # methods carry explicit `MODIFY METHOD` annotations and the seed
    # is no longer needed. `_cxxrawthread` stays until Phase 8.10 lands.
    # `_cxxatomic[T]`: NONE of the operations are MODIFY at Envzn level
    # — std::atomic's load / store / compare_exchange_strong are all
    # marked `const` in C++ (thread-safe by design). The `mutable`
    # `_cxxatomic` field convention lets them be called through a const
    # Atomic[T] handle. This stays until Phase 8.4 lands the AtomicX
    # family that retires `_cxxatomic`.
    # DEAD-CANDIDATE 2026-11-06 — `_cxxrawthread` retired (RawThread holds an UNSAFE.HANDLE to a
    # C thread box; native-array-primitive-design §12.3, as built). Remove after a clean full run.
    # modify_set.setdefault("_cxxrawthread", set()).update(
    #     {"spawn", "join", "detach"})

    def _resolve_self_field_chain(receiver, current_class):
        """Return the class name of the field at the end of a `.f1.f2…` chain
        rooted at self, OR None if the receiver isn't a self-rooted field
        chain, OR None when any field in the chain is REFERENCE (mutations
        through a REFERENCE land on the referee, not self).
        """
        chain: list = []
        node = receiver
        while isinstance(node, FieldAccess):
            chain.append(node.field)
            node = node.obj
        rooted = isinstance(node, SelfRef) or (isinstance(node, VarRef) and node.name == "__self__")
        if not rooted or not chain:
            return None
        chain.reverse()
        cur = current_class
        for fname in chain:
            # If this hop is through a REFERENCE field, the call no longer
            # targets self — it targets the referee's state. Not a
            # self-mutation; return None so the caller skips it.
            if field_is_ref.get(cur, {}).get(fname, False):
                return None
            cur = field_type_class.get(cur, {}).get(fname)
            if cur is None:
                return None
        return cur

    def _through_reference(receiver, current_class) -> bool:
        """A self-rooted chain whose hops resolve up to a REFERENCE field: a call on
        it modifies the referee, which the rule judged and passed."""
        chain: list = []
        node = receiver
        while isinstance(node, FieldAccess):
            chain.append(node.field)
            node = node.obj
        if not (
            isinstance(node, SelfRef) or (isinstance(node, VarRef) and node.name == "__self__")
        ):
            return False
        cur = current_class
        for fname in reversed(chain):
            if field_is_ref.get(cur, {}).get(fname, False):
                return True
            cur = field_type_class.get(cur, {}).get(fname)
            if cur is None:
                return False
        return False

    def _walk(node, current_class, source_file, violations):
        """Walk an AST node, collecting MODIFY-contract violations into `violations`."""
        # Direct field writes.
        if isinstance(node, SelfAssignStmt):
            line = getattr(node, "line", 0) or 0
            violations.append((source_file, line, "writes self field"))
        elif isinstance(node, IndexedAssignStmt):
            tgt = getattr(
                node, "target", None
            )  # DEAD-CANDIDATE 2026-10-10 — dropped names no AST node declares (Phase 7 of 11, step 16): `lhs` fallback.
            # The target is the SUBSCRIPT (`IndexExpr`), whose `obj` is the array:
            # peel every subscript down to it (gh #397). The test used to ask
            # whether the subscript itself was the self field, which it never is,
            # so `.items[0] = 7` in a plain METHOD escaped E1098 and reached clang
            # writing through a const `this`. A self-field chain through a
            # REFERENCE field writes the referee, not self, and stays legal.
            while type(tgt).__name__ in ("IndexExpr", "MultiIndexExpr"):
                tgt = getattr(tgt, "obj", None)
            if isinstance(tgt, FieldAccess) and (
                (
                    isinstance(tgt.obj, SelfRef)
                    and not field_is_ref.get(current_class, {}).get(tgt.field, False)
                )
                or _resolve_self_field_chain(tgt, current_class) is not None
            ):
                line = getattr(node, "line", 0) or 0
                violations.append((source_file, line, "writes self field via index"))
        # MODIFY calls.
        if isinstance(node, MethodCallExpr):
            line = getattr(node, "line", 0) or 0
            if isinstance(node.obj, SelfRef) or (
                isinstance(node.obj, VarRef) and node.obj.name == "__self__"
            ):
                if node.method in modify_set.get(current_class, set()):
                    violations.append(
                        (
                            source_file,
                            line,
                            f"calls MODIFY method `{current_class}.{node.method}` on *this",
                        )
                    )
            elif isinstance(node.obj, FieldAccess):
                target_class = _resolve_self_field_chain(node.obj, current_class)
                if target_class is not None and node.method in modify_set.get(target_class, set()):
                    violations.append(
                        (
                            source_file,
                            line,
                            f"calls MODIFY method `{target_class}.{node.method}` through self-field",
                        )
                    )
        # Recurse.
        if isinstance(node, (list, tuple)):
            for item in node:
                _walk(item, current_class, source_file, violations)
            return
        if is_dataclass(node) and not isinstance(node, (str, int, float, bool)):
            for f in dc_fields(node):
                _walk(getattr(node, f.name), current_class, source_file, violations)

    for c in program.classes:
        # An INIT may modify SELF by definition; the rule never walks one.
        for init in [c.init, *(getattr(c, "extra_inits", None) or [])]:
            if init is not None:
                _vouch_self_modify_calls(program, init.body)
        # Nor a CLEANUP, which ends the object: it may modify what it tears down.
        cleanup = getattr(c, "cleanup", None)
        if cleanup is not None:
            _vouch_self_modify_calls(program, getattr(cleanup, "body", cleanup))
        for m in c.methods or []:
            # MODIFY methods may freely mutate; AUTO bodies are compiler-
            # generated; abstract methods have no body.
            if getattr(m, "is_modify", False) or getattr(m, "is_auto", False):
                _vouch_modify_contract(program, m)  # may modify
                _vouch_self_modify_calls(program, m.body)
                continue
            if not (m.body or []):
                _vouch_modify_contract(program, m)
                continue
            # REFERENCE returns from a non-MODIFY method are intentional —
            # they hand back a `const T*` (read-only handle). Allowed.
            violations: list = []
            for s in m.body:
                _walk(s, c.name, getattr(s, "source_file", "") or "", violations)
            # The positive branch (Phase 9 of 11, step 4): no field written, and no
            # SELF field handed to a call (the argument rule's field-move case, E1098
            # situation `field_move`, cannot arise without one).
            if not violations and not _passes_a_self_field(m.body, program, c):
                _vouch_modify_contract(program, m)
            if not violations:
                # Every call the walk judged: a `.field` receiver whose class did not
                # resolve passed through unjudged, so it is not proven.
                _vouch_self_modify_calls(
                    program,
                    m.body,
                    lambda call, owner=c.name: (
                        not (
                            isinstance(call.obj, FieldAccess)
                            and _rooted_at_self(call.obj)
                            and _resolve_self_field_chain(call.obj, owner) is None
                            and not _through_reference(call.obj, owner)
                        )
                    ),
                )
            if violations and ces._ces:
                # One diagnostic per method. Surface the first violation's
                # line; subsequent ones share the same fix shape.
                src, line, _ = violations[0]
                ces._ces.report_fatal(1098, src, line, 0)


def _alias_error(code: int, a: "AliasDecl", detail: str) -> None:
    """Fire an ALIAS diagnostic (E2107 unresolved-target / E2108 ambiguous) as a
    located CES error and stop the build — any alias problem is a hard error
    (Brian 2026-07-17). Mirrors the dual-mode `_validate_namespaces` reporting:
    report_fatal when CES is live, always raise so a non-CES caller still fails."""
    msg = f"ALIAS {a.qualified_name}: {detail}"
    if ces._ces:
        ces._ces.report_fatal(code, a.source_file or "", a.line, 0, detail=msg, at=a)
    raise ValueError(f"{a.source_file}:{a.line}: {msg} (E{code})")


def _validate_all_foreigns(
    programs: list["Program"],
    ev_paths: list["Path"],
    manifest: "ModuleManifest",
    kernel_structs: "frozenset[str]" = frozenset(),
) -> None:
    """§17 FOREIGN — per-file enforcement.

    Called from `compile_module` after parsing every .ev in the module but
    before `_merge_programs` (so each Program still owns its own `foreigns`
    list and we can attribute errors to the right file).

    Enforces:
      • FOREIGN-not-allowed — any FOREIGN decl without `allows-foreign: true`
      • FOREIGN-illegal-type — signature param/return outside `Foreign_Parameters`
        or a STRUCT with a transitively-disallowed field
      • FOREIGN-duplicate — two FOREIGN decls with the same name in the same file
      • FOREIGN-call-undeclared — `FOREIGN::name(…)` with no matching decl in the
        SAME file (per-file scope)
      • FOREIGN-call-arity — call arg count doesn't match declaration
      • FOREIGN-declared-unused (warning) — decl present but never called
    """
    # Collect module-wide STRUCTs so FOREIGN decls in any file can reference a
    # STRUCT declared in structs.ev.
    module_structs: dict[str, StructDecl] = {}
    for p in programs:
        for s in p.structs:
            module_structs[s.name] = s
        # A UNION crosses like a STRUCT: when every arm transitively does (the kernel's
        # `NumStore` to the SNAPSHOT formatters, 2026-11-12). Its C form is the
        # `typedef union _EV_<mod>_<name>` in EV_cstructs.h.
        for u in getattr(p, "unions", None) or []:
            module_structs[u.name] = u
    # An ENUM crosses a FOREIGN BIND as its int32 value (Brian, 2026-11-12) — the value
    # the compiler or the developer assigned each case.
    # The enums that cross a FOREIGN BIND as an int32 (Brian, 2026-11-12): those
    # whose backing fits one (I.K.viii(b.i)). An int64-backed enum is no boundary
    # type, so a bind naming one is refused rather than truncated at the cast.
    from compiler.common.primitives import enum_backing as _enum_backing

    def _crosses_as_int32(e) -> bool:
        raw = getattr(e, "raw_values", None) or {}
        values = [raw[c] for c in e.cases if c in raw] or range(1, len(e.cases) + 1)
        return _enum_backing(values) in ("int8", "int16", "int32")

    module_enums = frozenset(
        e.name for p in programs for e in (getattr(p, "enums", None) or []) if _crosses_as_int32(e)
    )

    any_foreign = any(
        p.foreigns
        or getattr(p, "foreign_constants", None)
        or getattr(p, "foreign_type_binds", None)
        for p in programs
    )
    if any_foreign and not manifest.allows_foreign:
        # Attribute the diagnostic to the first offending file + its first
        # FOREIGN BIND-family declaration (E3042; I.N(h) — the allows_foreign
        # opt-in). programs and ev_paths are parallel.
        off_src, off_line = "", 0
        for pp, path in zip(programs, ev_paths):
            decls = (
                list(pp.foreigns or [])
                + list(getattr(pp, "foreign_constants", None) or [])
                + list(getattr(pp, "foreign_type_binds", None) or [])
            )
            if decls:
                off_src, off_line = str(path), (getattr(decls[0], "line", 0) or 0)
                break
        if ces._ces:
            ces._ces.report_fatal(3042, off_src, off_line, 0)
        else:
            raise ValueError(
                f"FOREIGN declarations not permitted in module '{manifest.name}' — "
                f'add `"allows-foreign": true` to {manifest.name}.json. See E3042.'
            )

    # Strict type-rule for FOREIGN signatures: primitives, String, STATUS, or
    # STRUCTs whose fields are transitively legal. No optionals, arrays, or
    # collection-parameterized types at the boundary.
    def is_foreign_legal(t: TypeRef, _visiting: set[str] | None = None) -> bool:
        """Recursively check if `t` is a legal FOREIGN boundary type."""
        if t.is_optional:
            return False
        if t.is_array:
            return t.name in primitives.BAKED_GROUP_MEMBERS["Foreign_Array_Elements"]
        if t.name in primitives.BAKED_GROUP_MEMBERS["Foreign_Parameters"]:
            return True
        if t.name in module_structs:
            visiting = _visiting or set()
            if t.name in visiting:  # cycle guard (self-referential struct)
                return True
            visiting = visiting | {t.name}
            return all(is_foreign_legal(f.type, visiting) for f in module_structs[t.name].fields)
        return False

    for p, path in zip(programs, ev_paths):
        # Duplicate-name check within this file.
        seen: dict[str, ForeignDecl] = {}
        for fd in p.foreigns:
            if fd.name in seen:
                # E9010 — this raised a bare ValueError, which reached the developer
                # as "the compiler failed unexpectedly" (2026-11-30).
                if ces._ces:
                    ces._ces.report_fatal(
                        9010,
                        str(path),
                        getattr(fd, "line", 0) or 0,
                        0,
                        at=fd,
                        situation="foreign_twice",
                        detail=(
                            f"`{fd.name}` is bound at line "
                            f"{getattr(seen[fd.name], 'line', 0) or 0} and again here"
                        ),
                    )
                raise ValueError(f"{path.name}: FOREIGN '{fd.name}' declared twice in this file.")
            seen[fd.name] = fd

        # V1 Part E — boundary-type / marker / constant checks for
        # `FOREIGN BIND` declarations (codes 2090–2097).
        validate_foreign_bind_decls(p, path, module_structs, kernel_structs, module_enums)

        # Strict type-check: params, return, and extra returns.
        # V1 Part E: `FOREIGN BIND` decls use the boundary-type rule above;
        # the legacy `Foreign_Parameters` rule below applies only to the
        # bodyless legacy `FOREIGN funcname(...)` declaration form.
        for fd in p.foreigns:
            if getattr(fd, "is_bind", False):
                continue
            for param in fd.params:
                if not is_foreign_legal(param.type):
                    raise ValueError(
                        f"{path.name}: FOREIGN '{fd.name}' parameter '{param.name}' "
                        f"has type '{_typeref_to_str(param.type)}' which is not "
                        f"foreign-legal. Allowed: primitives, String, STATUS, and "
                        f"STRUCTs whose fields are transitively foreign-legal. "
                        f"See ENVZN_CONSTITUTION.md §17 FOREIGN — Type rule."
                    )
            if fd.return_name and not is_foreign_legal(fd.return_type):
                raise ValueError(
                    f"{path.name}: FOREIGN '{fd.name}' return type "
                    f"'{_typeref_to_str(fd.return_type)}' is not foreign-legal. "
                    f"See ENVZN_CONSTITUTION.md §17 FOREIGN — Type rule."
                )
            for er in fd.extra_returns:
                if not is_foreign_legal(er.type):
                    raise ValueError(
                        f"{path.name}: FOREIGN '{fd.name}' extra return '{er.name}' "
                        f"type '{_typeref_to_str(er.type)}' is not foreign-legal. "
                        f"See ENVZN_CONSTITUTION.md §17 FOREIGN — Type rule."
                    )

        # Walk every call site in this file; validate `FOREIGN::name(args)`.
        declared_names = {fd.name for fd in p.foreigns}
        declared_by_name = {fd.name: fd for fd in p.foreigns}
        referenced_names: set[str] = set()
        for mc in _iter_method_calls(p):
            if isinstance(mc.obj, VarRef) and mc.obj.name == "FOREIGN":
                name = mc.method
                referenced_names.add(name)
                if name not in declared_names:
                    # Was a bare `raise ValueError`, which the top level printed
                    # as prose — the developer got a raw Python traceback where a
                    # located diagnostic belonged (measured, and filed as
                    # negatives/callsiteForeignArity, category `crash`).
                    if ces._ces:
                        ces._ces.report_fatal(
                            2109,
                            str(path),
                            getattr(mc, "line", 0) or 0,
                            getattr(mc, "col", 0) or 0,
                            at=mc,
                        )
                    raise ValueError(
                        f"{path.name}: `FOREIGN::{name}` not declared in this file. "
                        f"Add a `FOREIGN BIND {name}(...)` declaration at the top "
                        f"of {path.name} — a FOREIGN declaration is scoped to the "
                        f"file that makes it."
                    )
                fd = declared_by_name[name]
                if len(mc.args) != len(fd.params):
                    if ces._ces:
                        ces._ces.report_fatal(
                            2138,
                            str(path),
                            getattr(mc, "line", 0) or 0,
                            getattr(mc, "col", 0) or 0,
                            at=mc,
                        )
                    raise ValueError(
                        f"{path.name}: `FOREIGN::{name}` expects {len(fd.params)} "
                        f"argument(s), got {len(mc.args)}."
                    )

        # Warning: unused FOREIGN declaration in this file.
        #
        # `referenced_names` is built from `FOREIGN::name(...)` call sites in the
        # .ev AST, so it cannot see a binding whose caller is compiler-SYNTHESIZED
        # C++ — the emitter writes `ENVZN::_value_array_throw_oob(...)` into every
        # bounds check without any .ev naming it. Such a declaration is load-bearing
        # and the remedy below ("Remove it") would break the emitted code, so the
        # author marks it `CALLED_BY_EMITTER` and it is exempt here.
        for fd in p.foreigns:
            if getattr(fd, "called_by_emitter", False):
                continue
            if fd.name not in referenced_names:
                print(
                    f"warning: {path.name}: FOREIGN declaration '{fd.name}' is "
                    f"never called in this file. Remove it or use it.",
                    file=sys.stderr,
                )

    # V1 Part E — cross-file conflicting redeclaration (E2097).
    validate_foreign_bind_redeclarations(programs, ev_paths)


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walkers _validate_namespaces used before
# the node index (Phase 7 step 4). The storage-shorthand walk (E2063) followed `body`,
# `else_body` and IF arms only; the WHEN IMPLEMENTS walk (E1096/E1097) followed a field
# list and the IF arms. Both stopped at class METHOD/INIT bodies. Replaced by index reads
# scoped by `body_owner`; remove after a clean full-suite run.
#
# (1) storage-shorthand walk, nested in the per-class loop:
# def _walk(stmts, ctx: str) -> None:
#     """Recurse into stmts and apply `_check_rhs` to every RHS expression."""
#     for s in stmts:
#         # `=@` is a REFERENCE rebind, not a copy/move of storage —
#         # the LHS observes the storage without taking ownership of
#         # it, so reading a storage-shorthand field as `=@` RHS is
#         # well-formed. The non-copyable rule (E2063) is about
#         # `:=` / `=` shapes that would mass-copy or move-out the
#         # underlying vector; `=@` only takes its address.
#         if getattr(s, "op", "=") == "=@":
#             pass
#         elif isinstance(s, VarDecl) and s.init is not None:
#             _check_rhs(s.init, f"{ctx} VarDecl '{s.name}'")
#         elif isinstance(s, AssignStmt):
#             _check_rhs(s.expr, f"{ctx} assignment to '{s.name}'")
#         elif isinstance(s, SelfAssignStmt):
#             _check_rhs(s.expr,
#                          f"{ctx} self-assignment to '.{s.field}'")
#         # Recurse into nested statement bodies.
#         for attr in ("body", "else_body"):
#             nested = getattr(s, attr, None)
#             if isinstance(nested, list):
#                 _walk(nested, ctx)
#         if isinstance(s, IfStmt):
#             if s.if_clause is not None:
#                 _walk(s.if_clause.body or [], ctx)
#             for ec in (s.elif_clauses or []):
#                 _walk(ec.body or [], ctx)
#             if s.else_body:
#                 _walk(s.else_body, ctx)
# if c.init is not None:
#     _walk(c.init.body or [], f"{c.name}.INIT")
# for ei in c.extra_inits:
#     _walk(ei.body or [], f"{c.name}.INIT")
# for m in c.methods:
#     _walk(m.body or [], f"{c.name}.{m.name}")
#
# (2) the recursive tail of _walk_when and its per-class driver:
#                 _check_when_args(s, base, "interface", source_file, where)
#             _walk_when(s.if_body or [], type_param_set, where, source_file)
#             _walk_when(s.else_body or [], type_param_set, where, source_file)
#             continue
#         for attr in ("body", "else_body", "if_body",
#                       "try_body", "finally_body"):
#             v = getattr(s, attr, None)
#             if isinstance(v, list):
#                 _walk_when(v, type_param_set, where, source_file)
#         if isinstance(s, IfStmt):
#             if s.if_clause is not None:
#                 _walk_when(s.if_clause.body or [], type_param_set, where,
#                            source_file)
#             for ec in (s.elif_clauses or []):
#                 _walk_when(ec.body or [], type_param_set, where, source_file)
#             if s.else_body:
#                 _walk_when(s.else_body, type_param_set, where, source_file)
# for c in program.classes:
#     type_param_set = set(c.type_params or [])
#     c_src = getattr(c, "source_file", "") or ""
#     if c.init is not None:
#         _walk_when(c.init.body or [], type_param_set, f"{c.name}.INIT", c_src)
#     for ei in c.extra_inits:
#         _walk_when(ei.body or [], type_param_set, f"{c.name}.INIT", c_src)
#     for m in c.methods:
#         _walk_when(m.body or [], type_param_set, f"{c.name}.{m.name}", c_src)
