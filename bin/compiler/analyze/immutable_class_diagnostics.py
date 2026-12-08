# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/immutable_class_diagnostics.py — the five rules of an
# IMMUTABLE CLASS (I.K.i(c), Brian 2026-11-23).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.immutable_class_diagnostics
#
# An IMMUTABLE class's instance cannot change once its INIT returns:
#
#   E6114  it declares no MODIFY method — and a method that is not MODIFY cannot
#          write a field, so nothing writes one after INIT;
#   E6115  every INIT sets every data field, and no write ever sets one to EMPTY;
#   E6116  every data field is a primitive, an enum, an IMMUTABLE class, a STRUCT
#          whose fields are all of these, or a native array whose elements are —
#          the rule is deep;
#   E6117  no data field is a REFERENCE, MUTABLE REFERENCE or SHARED one, whose
#          referent its owner may change;
#   E6118  a class that EXTENDS an IMMUTABLE class is IMMUTABLE.
#
# An analyzer fact only: it changes no lowering. A field typed by a type
# parameter is judged in each instance, where its type is known.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common import ces


def _where(node, src: str) -> "tuple[str, int, int]":
    """`(file, line, col)` of `node`, for a report; each rule names its own code."""
    return (
        getattr(node, "source_file", "") or src,
        getattr(node, "line", 0) or 0,
        getattr(node, "col", 0) or 0,
    )


def _data_fields(c) -> list:
    return [f for f in (getattr(c, "fields", None) or []) if not getattr(f, "is_constant", False)]


def _class_decl(program, resolved):
    tables = getattr(program, "symbols", None)
    decl = getattr(resolved, "decl", None)
    if tables is None or decl is None:
        return None
    return tables.declaration("classes", decl.name, decl.module)


def _struct_decl(program, resolved):
    tables = getattr(program, "symbols", None)
    decl = getattr(resolved, "decl", None)
    if tables is None or decl is None:
        return None
    return tables.declaration("structs", decl.name, decl.module)


def _why_mutable(program, resolved, seen=None) -> "str | None":
    """None when `resolved` is a type an IMMUTABLE class may hold (rule 3), else
    the reason it is not."""
    from compiler.common.resolved_type import TypeKind
    from compiler.common.type_reading import head_name

    seen = [] if seen is None else seen
    kind = resolved.kind
    if kind in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.TYPE_PARAM):
        return None  # a type parameter is judged in each instance
    if kind in (
        TypeKind.ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.FIXED_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    ):
        element = resolved.args[0] if resolved.args else None
        if element is None:
            return None
        why = _why_mutable(program, element, seen)
        return None if why is None else f"its elements: {why}"
    if kind is TypeKind.STRUCT:
        struct = _struct_decl(program, resolved)
        if struct is None or any(struct is s for s in seen):
            return None
        seen.append(struct)
        from compiler.analyze.resolve_names import resolve_operand

        for f in getattr(struct, "fields", None) or []:
            inner = resolve_operand(program, f.type)
            if inner is None:
                continue
            why = _why_mutable(program, inner, seen)
            if why is not None:
                return f"STRUCT `{head_name(resolved)}`'s field `{f.name}`: {why}"
        return None
    if kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS):
        cls = _class_decl(program, resolved)
        if cls is not None and getattr(cls, "is_immutable", False):
            return None
        return f"`{head_name(resolved)}` is not an IMMUTABLE class"
    if kind is TypeKind.INTERFACE:
        return f"`{head_name(resolved)}` is an interface, which a mutable class may implement"
    return f"`{head_name(resolved)}` is not a type an IMMUTABLE class may hold"


def diagnose_immutable_classes(program, context) -> None:
    """E6114–E6118 over every class the program declares or instances."""
    if not ces._ces:
        return
    from compiler.analyze.resolve_names import resolve_operand
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    src = getattr(program, "source_file", "") or ""
    tables = getattr(program, "symbols", None)
    hierarchy = build_type_hierarchy(tables) if tables is not None else None
    index = getattr(context, "node_index", None)
    for c in getattr(program, "classes", None) or []:
        csrc = getattr(c, "source_file", "") or src
        # Rule 5 — inherited.
        if not getattr(c, "is_immutable", False):
            parent = None
            if hierarchy is not None:
                parent_key = hierarchy.parent_class(c.name)
                if parent_key is not None:
                    parent = hierarchy.declaration_of(parent_key, "classes")
            if parent is not None and getattr(parent, "is_immutable", False):
                ces._ces.report_error(
                    6118,
                    *_where(c, csrc),
                    at=c,
                    detail=f"`{c.name}` EXTENDS the IMMUTABLE class "
                    f"`{parent.name}`, so it must be IMMUTABLE too",
                )
            continue
        # Rule 1 — no MODIFY method.
        for m in getattr(c, "methods", None) or []:
            if getattr(m, "is_modify", False):
                ces._ces.report_error(
                    6114,
                    *_where(m, csrc),
                    at=m,
                    detail=f"`{m.name}` is a MODIFY method of the IMMUTABLE class `{c.name}`",
                )
        fields = _data_fields(c)
        # Rules 3 and 4 — what a field may be.
        for f in fields:
            if (
                getattr(f, "is_reference", False)
                or getattr(f, "is_mutable_reference", False)
                or "SHARED" in (getattr(f, "modifiers", None) or [])
            ):
                ces._ces.report_error(
                    6117,
                    *_where(f, csrc),
                    at=f,
                    detail=f"field `{f.name}` borrows its referent, which its owner may change",
                )
                continue
            resolved = resolve_operand(program, f.type)
            if resolved is None:
                continue
            why = _why_mutable(program, resolved)
            if why is not None:
                ces._ces.report_error(
                    6116, *_where(f, csrc), at=f, detail=f"field `{f.name}`: {why}"
                )
        # Rule 2 — every INIT sets every field, and nothing sets one to EMPTY.
        inits = ([c.init] if getattr(c, "init", None) is not None else []) + list(
            getattr(c, "extra_inits", None) or []
        )
        if fields and not inits:
            ces._ces.report_error(
                6115,
                *_where(c, csrc),
                at=c,
                detail=f"the IMMUTABLE class `{c.name}` has data fields and no INIT to set them",
            )
        for init in inits:
            assigned, emptied = _self_writes(index, init)
            for f in fields:
                if f.name not in assigned:
                    ces._ces.report_error(
                        6115,
                        *_where(init, csrc),
                        at=init,
                        detail=f"this INIT does not set field `{f.name}`",
                    )
            for node, name in emptied:
                ces._ces.report_error(
                    6115,
                    *_where(node, csrc),
                    at=node,
                    detail=f"field `{name}` is set to EMPTY; a field of an "
                    f"IMMUTABLE class is always present",
                )


def _self_writes(index, init) -> tuple:
    """`(names assigned, [(node, name) set to EMPTY])` for the SELF fields an INIT's
    body writes."""
    assigned: set = set()
    emptied: list = []
    from compiler.analyze.path_validity_proofs import _subtree

    for n in _subtree(getattr(init, "body", None) or []):
        if type(n).__name__ != "SelfAssignStmt" or getattr(n, "chain", None):
            continue
        assigned.add(n.field)
        if type(getattr(n, "expr", None)).__name__ == "NoneLit":
            emptied.append((n, n.field))
    return assigned, emptied
