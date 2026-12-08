# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/type_id_modules.py — no type leaves the verifier without a module.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""No type leaves the verifier without a module (E9061).

A `TypeId` is `(name, module)`. The module is what keeps two same-named types
from different modules apart, so it is never optional: a declared type carries
the module named at the top of its file, and a type no module declares carries
the marker saying why (`<language>`, `<template>`, `FOREIGN`). A blank module —
or the parser's `?` placeholder standing in for one — means a mint site never
asked where its type was declared.

This runs once per build, right after `run_verify`, over everything the verifier
certified. It does not guess and it does not repair: it names the node, the field
path to the id, the type and its kind, and the declaration it sits in, and stops
the build. That is the point — a blank found here is a compiler defect located,
not a collision found later in a dictionary that quietly missed."""

import dataclasses

_ENCLOSING = (
    "IrClass",
    "IrInterface",
    "IrStruct",
    "IrEnum",
    "IrGroup",
    "IrNamespace",
    "IrForeignTypeBind",
    "IrForeignBind",
    "IrMethod",
    "IrInit",
    "IrConversionOp",
)
_MAX_LISTED = 10


def _is_blank(module) -> bool:
    """Does:    tests whether a TypeId's module is missing.
    When:    _blank_type_ids, at every TypeId.
    Expects: module: a TypeId's module string, or None.
    Returns: True for None, "" or the parser's `?` placeholder.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not module or module == "?"


def _label(node) -> str:
    """Does:    names an enclosing declaration as `<node class> <name>`.
    When:    _blank_type_ids, entering a declaration listed in _ENCLOSING.
    Expects: node: an IR declaration node.
    Returns: e.g. `IrClass Money`, the name read from `id.name`, else `name`, else `?`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ident = getattr(node, "id", None)
    name = getattr(ident, "name", None) or getattr(node, "name", None) or "?"
    return f"{type(node).__name__} {name}"


def _located(span) -> bool:
    """Does:    tests whether a span points at a real source line.
    When:    _blank_type_ids, _describe and check_type_id_modules, choosing a location.
    Expects: span: a Span, or None.
    Returns: True when `span` is present with a line above 0.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return span is not None and (getattr(span, "line", 0) or 0) > 0


def _blank_type_ids(root):
    """Does:    finds every TypeId with a blank or `?` module reachable from `root`.
    When:    check_type_id_modules.
    Expects: root: the root IrModule (or any EvIR dataclass).
    Returns: a list of `(TypeId, kind name, field path, enclosing declarations, nearest
             span)`, in walk order; empty when every id has a module.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.resolved_type import ResolvedType, TypeId

    found = []
    seen = set()
    fields_of = {}

    def walk(x, path, enclosing, span, kind):
        """Does:    descends one value of the IR, recording each blank TypeId it reaches.
        When:    _blank_type_ids, from `root`; itself, recursively, through containers and
                 dataclass fields.
        Expects: x: any IR value. path: the `Class.field` steps so far. enclosing: the
                 labels of the declarations it is inside. span: the nearest located span.
                 kind: the nearest enclosing ResolvedType's kind name, or `-`.
        Returns: nothing.
        Mutates: `found`, `seen` (an object-identity visited-set) and `fields_of` (a
                 per-class field-name cache), all of the enclosing _blank_type_ids.
        Fails:   skips scalars, classes, non-dataclass objects and any dataclass already
                 visited.
        Errors:  never.
        """
        if x is None or isinstance(x, (str, bytes, int, float, bool)):
            return
        if isinstance(x, TypeId):
            if _is_blank(x.module):
                found.append((x, kind, path, enclosing, span))
            return
        if isinstance(x, (list, tuple, frozenset, set)):
            for item in x:
                walk(item, path, enclosing, span, kind)
            return
        if isinstance(x, dict):
            for k, v in x.items():
                walk(k, path, enclosing, span, kind)
                walk(v, path, enclosing, span, kind)
            return
        cls = type(x)
        if not dataclasses.is_dataclass(x) or isinstance(x, type):
            return
        # An object-identity visited-set: the IR shares subtrees, and a walk
        # that re-entered them would multiply its cost. Intra-walk only.
        oid = id(x)
        if oid in seen:
            return
        seen.add(oid)
        if cls.__name__ in _ENCLOSING:
            enclosing = enclosing + (_label(x),)
        own_span = getattr(x, "span", None)
        if _located(own_span):
            span = own_span
        if isinstance(x, ResolvedType):
            kind = x.kind.name
        names = fields_of.get(cls)
        if names is None:
            names = fields_of[cls] = tuple(f.name for f in dataclasses.fields(x))
        for name in names:
            walk(getattr(x, name), path + (f"{cls.__name__}.{name}",), enclosing, span, kind)

    walk(root, (), (), None, "-")
    return found


def _describe(entry) -> str:
    """Does:    renders one blank-module finding as a line of the E9061 detail.
    When:    check_type_id_modules, for each of the first _MAX_LISTED findings.
    Expects: entry: one tuple from _blank_type_ids.
    Returns: `type 'X' (kind K, module '?') in <enclosing> at <last 4 path steps>
             [<file:line:col> | no span]`, with `module scope` when nothing encloses it.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    tid, kind, path, enclosing, span = entry
    where = " > ".join(enclosing) or "module scope"
    at = f"{span.file}:{span.line}:{span.col}" if _located(span) else "no span"
    return (
        f"type {tid.name!r} (kind {kind}, module {tid.module!r}) "
        f"in {where} at {' -> '.join(path[-4:])} [{at}]"
    )


def check_type_id_modules(evir) -> None:
    """Does:    stops the build if any `TypeId` reachable from `evir.root` has a blank or `?`
             module.
    When:    driver/lowering_sequence.lower_and_verify, after run_verify and
             check_value_slot_defaults, before the sidecar is written;
             tests/test_type_id_module.py.
    Expects: evir: the verified EvIR.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when every id has a module.
    Errors:  E9061, fatal, so the build fails, located at the first finding that has a
             span; its detail lists up to 10 offending ids with their node paths. A
             ValueError with the same detail when no CES is live.
    """
    found = _blank_type_ids(evir.root)
    if not found:
        return
    from compiler.common import ces

    first_span = next((e[4] for e in found if _located(e[4])), None)
    detail = (
        f"{len(found)} type id(s) with no module:\n  "
        + "\n  ".join(_describe(e) for e in found[:_MAX_LISTED])
        + (f"\n  … and {len(found) - _MAX_LISTED} more" if len(found) > _MAX_LISTED else "")
    )
    file = getattr(first_span, "file", "") or ""
    line = getattr(first_span, "line", 0) or 0
    col = getattr(first_span, "col", 0) or 0
    if ces._ces:
        # `at=` carries the END of the range.
        ces._ces.report_fatal(9061, file, line, col, detail=detail, at=first_span)
    raise ValueError(f"{file}:{line}:{col}: E9061 {detail}")
