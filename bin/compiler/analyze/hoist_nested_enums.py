# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/hoist_nested_enums.py — a class's nested ENUM, at module scope.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.hoist_nested_enums
#
# Behind the switch gate (common/native_gate.py) an array of a class's own nested
# enum — `IntKeyedDictionary`'s `PRIVATE SlotState[] states` — is a
# `NativeArray[SlotState]` instance the class holds by value. That instance must be
# complete before the class's layout, and it names the enum, which is declared
# only inside that layout: C++ cannot break the cycle (a C++ template could; a
# concrete class cannot). Brian, 2026-11-03: hoist nested enums.
#
# An ENUM never depends on its class's type parameters, so it is one type for
# every instance of a template class. It is moved to module scope under a
# compiler-made name — the class's name, then the enum's (`IntKeyedDictionary
# SlotState`): no leading `_` (E1020) and no `__` (reserved in C++) — and every
# reference to it inside the class is re-pointed at that name. From there it is
# an ordinary module enum, which every later stage already handles.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses

from compiler.common import ast_nodes as ast


def hoisted_name(owner: str, enum: str) -> str:
    """The module-scope name of `owner`'s nested enum `enum`."""
    return f"{owner}{enum}"


def hoist_nested_enums(program, dependency_programs=None) -> None:
    """Move every class's nested ENUM to `program.enums`, renamed, and re-point the
    class's references to it (type names and enum-value reads). In place.

    A NAMESPACE is left alone: it holds nothing by value, so it has no cycle. A
    DEPENDENCY's class — a published template this module instantiates — is
    re-pointed the same way, but its enum is not declared again here: its home
    module hoisted it and publishes it under the same name."""
    for c in list(getattr(program, "classes", None) or ()):
        _hoist_class(c, program.enums)
    for dep in (dependency_programs or {}).values():
        decls = list(getattr(dep, "published_templates", None) or ()) + list(
            getattr(dep, "classes", None) or ()
        )
        for c in decls:
            _hoist_class(c, None)


def _hoist_class(c, enums_out) -> None:
    if getattr(c, "class_kind", None) is ast.ClassKind.NAMESPACE:
        return
    nested = list(getattr(c, "nested_decls", None) or ())
    enums = [d for d in nested if isinstance(d, ast.EnumDecl)]
    if not enums:
        return
    renames = {}
    for e in enums:
        new = hoisted_name(c.name, e.name)
        renames[e.name] = new
        if enums_out is not None:
            e.name = new
            enums_out.append(e)
            c.hoisted_enums.append(e)
    c.nested_decls = [d for d in nested if not isinstance(d, ast.EnumDecl)]
    _repoint(c, renames)


def _repoint(node, renames: dict, seen: set | None = None) -> None:
    """Rename, under `node`, each bare TypeRef and VarRef naming a hoisted enum."""
    seen = seen if seen is not None else set()
    if node is None or isinstance(node, (str, bytes, int, float, bool)) or id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, (list, tuple)):
        for x in node:
            _repoint(x, renames, seen)
        return
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return
    if isinstance(node, ast.TypeRef) and node.namespace is None and node.name in renames:
        node.name = renames[node.name]
    elif isinstance(node, ast.VarRef) and node.name in renames:
        node.name = renames[node.name]
    for f in dataclasses.fields(node):
        _repoint(getattr(node, f.name, None), renames, seen)
