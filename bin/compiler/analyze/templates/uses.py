# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/uses.py — which template a type is a use of.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.templates.uses
#
# Forty analyzer sites (design Appendix A.2) ask whether a type IS a Set, a
# Dictionary, an Iterator, by comparing `t.name` with a literal, and a handful more
# (A.3, M3) read its element type from `t.params`. Before RETARGET both answers
# are in the TypeRef. After it the TypeRef names the instance (`ENVZN:Set[int32]`)
# and carries no params, so every one of those sites would stop matching — the
# design's measurement: bounds-checked subscripts lowered as raw indexing in 26
# targets, serde synthesis vanishing in 7, set algebra refused.
#
# The answer moves, it is not re-derived: a retargeted TypeRef records its ORIGIN
# (template, arguments as written), and an instance declaration records its
# `template_args`. Nothing here parses argument types back out of a mangled name.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import template_names as names


def _is_resolved(t) -> bool:
    """Does:    tests whether `t` is a ResolvedType (the analyzer's readers ask about
             resolved types, and are answered in kind).
    When:    head and type_args, choosing how to read their argument.
    Expects: t: any value.
    Returns: True for a ResolvedType; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.resolved_type import ResolvedType

    return isinstance(t, ResolvedType)


def head(t) -> str:
    """Does:    names the template a type is a use of, or the type's own name when it is not one.
    When:    the analyzer's type-identity sites, through `template_uses.head`:
             serde, cross_module, oop, array_bool, mutex_data_access, foreign_bind, expr and
             cxx_wrapper diagnostics, array_proofs and more.
    Expects: t: a ResolvedType, a TypeRef, a bare name string, or None.
    Returns: the template's name, read from an instance name, a ResolvedType's head, or a retargeted
             TypeRef's ORIGIN; otherwise the name itself; "" for None or a nameless value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return ""
    if isinstance(t, str):
        return names.origin(t)[1] if names.is_instance_name(t) else t
    if _is_resolved(t):
        from compiler.common.type_reading import head_name

        return head(head_name(t) or "")
    origin = getattr(t, "origin", None)
    if origin is not None:
        return origin[0]
    name = getattr(t, "name", None) or ""
    return names.origin(name)[1] if names.is_instance_name(name) else name


def type_args(t, symbols=None) -> list:
    """Does:    lists a use's type arguments, as written: the TypeRef's own params, its
             ORIGIN's if RETARGET renamed it, else the instance declaration's `template_args` looked
             up in `symbols`.
    When:    the sites that read an element type: serde_diagnostics, cross_module_diagnostics and
             others, through `template_uses.type_args`.
    Expects: t: a ResolvedType, a TypeRef, or None. symbols: the SymbolTables, or None.
    Returns: the arguments: TypeRefs for a TypeRef, ResolvedTypes for a ResolvedType. [] when none
             of those answers.
    Mutates: nothing.
    Fails:   returns [] for None, for an instance name with no `symbols`, and for a ResolvedType
             instance when `symbols` has no type_universe or no declaration of that name.
    Errors:  never.

    A ResolvedType is answered in kind: its own arguments, else its instance
    declaration's `template_args` resolved in the run's universe
    (`symbols.type_universe`) — a resolved instance names its declaration, which
    records them; nothing is parsed back out of the mangled name.
    """
    if t is None:
        return []
    if _is_resolved(t):
        from compiler.common.type_reading import head_args, head_name

        own = list(head_args(t))
        name = head_name(t) or ""
        if own or not names.is_instance_name(name) or symbols is None:
            return own
        decl = (getattr(symbols, "classes", None) or {}).get(name) or (
            getattr(symbols, "interfaces", None) or {}
        ).get(name)
        universe = getattr(symbols, "type_universe", None)
        if universe is None:
            return []
        from compiler.common.type_resolution import resolve_typeref

        return [resolve_typeref(a, universe) for a in (getattr(decl, "template_args", None) or [])]
    origin = getattr(t, "origin", None)
    if origin is not None:
        return list(origin[1])
    name = getattr(t, "name", None) or ""
    if not names.is_instance_name(name):
        return list(getattr(t, "params", None) or [])
    if symbols is None:
        return []
    decl = (getattr(symbols, "classes", None) or {}).get(name) or (
        getattr(symbols, "interfaces", None) or {}
    ).get(name)
    return list(getattr(decl, "template_args", None) or [])


def home_module(decl, current: str) -> str:
    """Does:    names the module a declaration's code belongs to: an instance's is
             its TEMPLATE's home, anything else's is the module being compiled.
    When:    the visibility and identity checks (cross_module, identity, internal_type_visibility,
             receiver diagnostics); without_home and own_code.
    Expects: decl: a declaration, possibly a template instance carrying `template_id` (`home:Name`).
             current: the module being compiled.
    Returns: the home module from `template_id`, else `current`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Visibility decisions read this, not the compile's module, or a kernel template
    instantiated in a consumer reads as consumer code.
    """
    template_id = getattr(decl, "template_id", None)
    return template_id.split(":", 1)[0] if template_id else current


def without_home(program, home: str):
    """Does:    removes from a program the classes and interfaces whose code is `home`'s (D-a), so a
             check that exempts a module's own code exempts that module's template instances too,
             wherever they are analyzed.
    When:    cxx_restriction_diagnostics and concurrency_migration_diagnostics, exempting the kernel
             (`ENVZN`).
    Expects: program: a Program. home: the module whose code to drop.
    Returns: the program itself when it holds no such declaration (the common case costs nothing);
             otherwise a shallow copy holding only the other classes and interfaces.
    Mutates: nothing; the original program is untouched.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    def keep(d):
        """Does:    tests whether a declaration's code is not `home`'s.
        When:    without_home, for each class and interface.
        Expects: d: a class or interface declaration.
        Returns: True when its home module ("" for a non-instance) differs from `home`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return home_module(d, "") != home

    classes = list(getattr(program, "classes", None) or ())
    interfaces = list(getattr(program, "interfaces", None) or ())
    if all(keep(d) for d in classes + interfaces):
        return program
    return dataclasses.replace(
        program,
        classes=[d for d in classes if keep(d)],
        interfaces=[d for d in interfaces if keep(d)],
    )


def own_code(program, module: str):
    """Does:    removes from a program the instances whose code is ANOTHER module's (D-a): a
             dependency template's body was checked at home, and substitution brought in only the
             arguments the consumer's own uses supplied.
    When:    cross_module_diagnostics, before it checks the module's own declarations.
    Expects: program: a Program. module: the module being compiled.
    Returns: the program itself when every declaration is the module's own; otherwise a shallow copy
             holding only those.
    Mutates: nothing; the original program is untouched.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    def keep(d):
        """Does:    tests whether a declaration's code is `module`'s own.
        When:    own_code, for each class and interface.
        Expects: d: a class or interface declaration.
        Returns: True when its home module is `module`, as it is for every non-instance.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return home_module(d, module) == module

    classes = list(getattr(program, "classes", None) or ())
    interfaces = list(getattr(program, "interfaces", None) or ())
    if all(keep(d) for d in classes + interfaces):
        return program
    return dataclasses.replace(
        program,
        classes=[d for d in classes if keep(d)],
        interfaces=[d for d in interfaces if keep(d)],
    )
