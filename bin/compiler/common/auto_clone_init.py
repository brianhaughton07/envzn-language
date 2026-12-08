# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/auto_clone_init.py — the INIT an AUTO clone() builds its copy through
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.auto_clone_init
#
# A template whose fields include ones typed by a type parameter cannot be built by a
# zero-argument INIT: such a field must be assigned (E2079), and a T has no value to
# invent. Its AUTO clone() therefore constructs the copy through the one INIT that takes
# exactly those fields, in declaration order, and assigns each straight from its
# parameter. The analyzer refuses a template that has no such INIT (E6056); build_ir
# builds the copy through it. Both read the answer here, so they cannot disagree.
# ─────────────────────────────────────────────────────────────────────────────
"""The argument-loaded INIT an AUTO clone() constructs a template's copy through."""

from __future__ import annotations

from compiler.common.ast_nodes import SelfAssignStmt, VarRef


def type_param_fields(generic) -> list:
    """Does:    lists the fields of a template whose declared type is one of its type
             parameters.
    When:    field_loaded_init; clone_diagnostics, choosing the INIT an AUTO clone() needs;
             build_ir's auto_clone.
    Expects: generic: the template's own ClassDecl (its type parameters declared), or None.
    Returns: those fields in declaration order: neither CONSTANT nor REFERENCE, and the
             bare parameter itself (not an array of it). [] for None or a non-template.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    tparams = set(getattr(generic, "type_params", None) or [])
    if not tparams:
        return []
    out = []
    for f in getattr(generic, "fields", None) or []:
        t = getattr(f, "type", None)
        if (
            getattr(t, "name", None) in tparams
            and not getattr(t, "is_array", False)
            and not getattr(f, "is_constant", False)
            and not getattr(f, "is_reference", False)
            and not getattr(t, "is_reference", False)
        ):
            out.append(f)
    return out


def _type_key(t) -> tuple:
    """Does:    reduces a written type to what identifies it, its source position left out.
    When:    _loads_fields, comparing a parameter's type with a field's.
    Expects: t: a TypeRef, or None.
    Returns: a tuple of the name, namespace, array and dimension shape, reference flags
             and the keys of its type arguments.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return ()
    return (
        getattr(t, "name", None),
        getattr(t, "namespace", None),
        bool(getattr(t, "is_array", False)),
        tuple(getattr(t, "fixed_dims", None) or ()),
        bool(getattr(t, "is_sso", False)),
        bool(getattr(t, "is_ndarray", False)),
        getattr(t, "nd_rank", 0),
        bool(getattr(t, "is_reference", False)),
        bool(getattr(t, "is_mutable_reference", False)),
        tuple(_type_key(p) for p in getattr(t, "params", None) or ()),
    )


def _writes_to(node, names: set, out: list) -> None:
    """Does:    collects every self-field assignment, at any depth, to one of the named fields.
    When:    _loads_fields, checking no other statement writes a loaded field.
    Expects: node: an AST node, list or value. names: the field names. out: the list to fill.
    Returns: nothing.
    Mutates: out: appends each such SelfAssignStmt.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            stack.extend(cur)
            continue
        if not dataclasses.is_dataclass(cur) or isinstance(cur, type):
            continue
        if isinstance(cur, SelfAssignStmt) and cur.field in names:
            out.append(cur)
        stack.extend(getattr(cur, f.name, None) for f in dataclasses.fields(cur))


def _uses_of(node, name: str) -> tuple:
    """Does:    counts how a body uses one local name.
    When:    _loads_fields, for each loaded parameter.
    Expects: node: an AST node, list or value. name: the parameter name.
    Returns: `(reads, writes)`: reads, the VarRefs to it; writes, every other node that names
             it as a target or declares it (an assignment, a declaration, a multi-assignment
             slot).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    reads = writes = 0
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            stack.extend(cur)
            continue
        if not dataclasses.is_dataclass(cur) or isinstance(cur, type):
            continue
        if isinstance(cur, VarRef):
            reads += cur.name == name
        else:
            targets = [getattr(cur, "name", None), getattr(cur, "first_name", None)]
            targets += list(getattr(cur, "extra_names", None) or [])
            writes += sum(1 for t in targets if t == name)
        stack.extend(getattr(cur, f.name, None) for f in dataclasses.fields(cur))
    return reads, writes


def _loads_fields(init, fields: list) -> bool:
    """Does:    tells whether an INIT takes exactly the given fields and assigns each straight
             from its own parameter.
    When:    field_loaded_init, for each INIT of the template.
    Expects: init: an InitDecl. fields: the type-parameter fields, in declaration order.
    Returns: True only when: it has one parameter per field; parameter k is plain (not
             REFERENCE, MUTABLE REFERENCE, LOAD or variadic) and written with field k's exact
             type; the body's top level assigns field k from parameter k (`.f := p` or
             `.f = p`, no chain); no other statement anywhere in it writes any of those
             fields; and each loaded parameter is read exactly once, by that assignment, and
             never written, rebound, redeclared or moved.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The assignment is the proof that parameter k IS field k. A matching type alone cannot
    tell `INIT(T a, T b)` from one whose body swaps them, and neither can the assignment if
    the parameters were rebound first (`T t := x  x := y  y := t`); so a loaded parameter is
    touched by nothing else.
    """
    params = list(getattr(init, "params", None) or [])
    if len(params) != len(fields):
        return False
    for p, f in zip(params, fields, strict=True):
        if (
            getattr(p, "is_reference", False)
            or getattr(p, "is_mutable_reference", False)
            or getattr(p, "is_load", False)
            or getattr(p, "variadic", False)
            or _type_key(p.type) != _type_key(f.type)
        ):
            return False
    names = {f.name for f in fields}
    writes: list = []
    _writes_to(getattr(init, "body", None) or [], names, writes)
    if len(writes) != len(fields):
        return False
    top = [s for s in getattr(init, "body", None) or [] if isinstance(s, SelfAssignStmt)]
    for p, f in zip(params, fields, strict=True):
        hit = [
            s
            for s in top
            if s.field == f.name
            and not (getattr(s, "chain", None) or [])
            and s.op in (":=", "=")
            and isinstance(s.expr, VarRef)
            and s.expr.name == p.name
        ]
        if len(hit) != 1:
            return False
        if _uses_of(getattr(init, "body", None) or [], p.name) != (1, 0):
            return False
    return True


def field_loaded_init(generic) -> tuple:
    """Does:    finds the INIT an AUTO clone() of a template builds its copy through.
    When:    clone_diagnostics (E6056) and build_ir's auto_clone.
    Expects: generic: the template's own ClassDecl, or None.
    Returns: `(fields, index)`: the type-parameter fields in declaration order, and the
             position, among the class's INITs (the primary first, then each extra INIT in
             source order), of the single INIT that loads them (_loads_fields). `([], None)`
             when the template has no such field; `(fields, None)` when no INIT, or more than
             one, loads them.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    fields = type_param_fields(generic)
    if not fields:
        return [], None
    inits = all_inits(generic)
    hits = [i for i, ii in enumerate(inits) if _loads_fields(ii, fields)]
    return fields, (hits[0] if len(hits) == 1 else None)


def all_inits(cls) -> list:
    """Does:    lists a class's INITs in the order field_loaded_init indexes them.
    When:    field_loaded_init; build_ir's auto_clone, picking the instantiation's INIT at the
             index the template's answer names.
    Expects: cls: a ClassDecl.
    Returns: the primary INIT first, when there is one, then each extra INIT in source order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = [cls.init] if getattr(cls, "init", None) is not None else []
    return out + list(getattr(cls, "extra_inits", None) or [])


def needed_init_signature(fields: list) -> str:
    """Does:    spells the INIT a template's AUTO clone() needs, for E6056's detail.
    When:    clone_diagnostics, reporting a template with no such INIT.
    Expects: fields: the type-parameter fields, in declaration order.
    Returns: `INIT(T held)`, `INIT(K key, V value)`: each field's type and name, in order.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "INIT(" + ", ".join(f"{f.type.name} {f.name}" for f in fields) + ")"
