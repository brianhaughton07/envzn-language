# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/templates/uses.py — which template a type is a use of (#76 M2/M3).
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
    """Is `t` a ResolvedType (Phase 8 of 11: the analyzer's readers ask about
    resolved types, and are answered in kind)?"""
    from compiler.common.resolved_type import ResolvedType

    return isinstance(t, ResolvedType)


def head(t) -> str:
    """The template a type is a use of, or the type's own name if it is not one.
    Accepts a ResolvedType, a TypeRef or a bare name string; `None` answers ""."""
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
    """The type arguments of a use, as written: the TypeRef's own params, its
    ORIGIN's if RETARGET renamed it, else the instance declaration's
    `template_args` looked up in `symbols`. [] when none of those answers.

    A ResolvedType is answered in kind: its own arguments, else its instance
    declaration's `template_args` resolved in the run's universe
    (`symbols.type_universe`) — a resolved instance names its declaration, which
    records them; nothing is parsed back out of the mangled name."""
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
    """The module a declaration's code belongs to (design §7.4 D-a): an instance's
    is its TEMPLATE's home (`template_id` is `home:Name`), anything else's is the
    module being compiled. Visibility decisions read this, not the compile's
    module, or a kernel template instantiated in a consumer reads as consumer code."""
    template_id = getattr(decl, "template_id", None)
    return template_id.split(":", 1)[0] if template_id else current


def without_home(program, home: str):
    """`program` without the declarations whose code is `home`'s (D-a): a check that
    exempts a module's own code (`module_name == "ENVZN"`) must exempt that module's
    template instances too, wherever they are analyzed. The program itself when it
    holds none — the common case costs nothing."""
    import dataclasses

    def keep(d):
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
    """`program` without the instances whose code is ANOTHER module's (D-a): a
    dependency template's body was checked at home, and substitution brought in
    only the arguments the consumer's own uses supplied."""
    import dataclasses

    def keep(d):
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
