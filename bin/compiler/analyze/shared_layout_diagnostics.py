# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/shared_layout_diagnostics.py — a SHARED object's layout may
# need at most 8-byte alignment (E3049)
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   A shared object is allocated as `[ count : 8 ][ object ]`: the strong count
#   is the 8-byte word at `obj − 8`, and the allocation starts and is freed at
#   `obj − 8`, for every shared object. The allocator returns 16-aligned memory, so the
#   object lands 8 bytes in — right for any layout that needs at most 8-byte
#   alignment, wrong for one that needs 16.
#
#   Only `int128`, `uint128` and `decimal128` need 16. So a SHARED CLASS may not
#   carry one — directly, inside an inline STRUCT / VALUE CLASS / UNION field,
#   or through a by-value `T` field at an instantiation. That is a documented
#   known limitation (Constitution I.K.ii(e)), not a gap: the remedy is to hold
#   the value behind a class-typed field, or to keep it out of the monitor.
#
#   Checked at the SHARED CLASS declaration (its concrete fields), and at every
#   type-position use `S[Args]` of a generic SHARED CLASS whose by-value `T`
#   field is over-aligned at those arguments (`Cell[int128]`, not `Cell[String]`
#   — a class argument is stored as a handle).
# ─────────────────────────────────────────────────────────────────────────────
"""E3049 — a SHARED CLASS layout that needs more than 8-byte alignment."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from compiler.common import ces

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

# The layouts that need 16-byte alignment. `decimal128` is `{int128; int32}`,
# so it is listed by both spellings (the primitive and its backing class).
_ALIGN16 = frozenset({"int128", "uint128", "decimal128", "Decimal128"})

_UNSEEN = 0  # a stand-in or an unseen dependency type: decided later


def _fire(src: str, line: int, msg: str, at=None) -> None:
    """Does:    reports E3049 and ends the pass.
    When:    diagnose_shared_layout, at the first over-aligned SHARED CLASS field.
    Expects: src, line: the location. msg: the per-site detail. at: the node to span, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E3049, fatal, so the build fails. A ValueError naming E3049 always follows, which
             the pass-unit harness (no CES engine) captures.
    """
    if ces._ces:
        ces._ces.report_fatal(
            3049,
            src,
            line,
            (getattr(at, "col", 0) or 0) if at is not None else 0,
            detail=msg,
            at=at,
        )
    raise ValueError(f"line {line}: {msg} (E3049)")


def _decl_index(program: "Program") -> dict:
    """Does:    indexes every STRUCT, CLASS and UNION in scope by name.
    When:    diagnose_shared_layout, first; shared_class_diagnostics, vouching SHARED_SHAPE.
    Expects: program: the analyzed Program; its `symbols` may be missing.
    Returns: name -> declaration: the program's own, those merged from dependencies into
             `program.symbols`, and each class's nested declarations that carry fields. The
             first declaration of a name wins.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    decls: dict = {}
    tables = getattr(program, "symbols", None)
    for group in ("structs", "classes", "unions"):
        for d in getattr(program, group, None) or []:
            decls.setdefault(getattr(d, "name", ""), d)
        for d in (getattr(tables, group, None) or {}).values():
            decls.setdefault(getattr(d, "name", ""), d)
    for c in getattr(program, "classes", None) or []:
        for nd in getattr(c, "nested_decls", None) or []:
            if getattr(nd, "fields", None) is not None:
                decls.setdefault(getattr(nd, "name", ""), nd)
    return decls


def _is_heap(d) -> bool:
    """Does:    tests whether a declaration is a heap CLASS (or interface), stored as a handle
             whatever it holds.
    When:    _align_of, before measuring an aggregate's fields.
    Expects: d: a declaration.
    Returns: True for a class-like declaration that is neither a VALUE CLASS nor a primitive;
             False for a STRUCT or UNION (no `is_value_class`), a VALUE CLASS, or a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return hasattr(d, "is_value_class") and not (
        getattr(d, "is_value_class", False) or getattr(d, "is_primitive", False)
    )


def _align_of(t, decls: dict, subst: dict, seen: frozenset) -> int:
    """Does:    computes the alignment a field of type `t` imposes on its enclosing object.
    When:    _overaligned_field, for each data field; _bind and _aggregate_align, recursively.
    Expects: t: a TypeRef, or None. decls: _decl_index's map. subst: type parameter ->
             alignment bound at this instantiation. seen: the aggregates being measured.
    Returns: 16 for int128, uint128 and decimal128; 8 for a reference, an array or a heap
             class (all handles); a bound parameter's alignment from subst; the largest field
             alignment for an inline aggregate; _UNSEEN (0) for None or an unknown name.
    Mutates: nothing.
    Fails:   answers _UNSEEN, decided later, when the type is unknown here.
    Errors:  never.
    """
    if t is None:
        return _UNSEEN
    if getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False):
        return 8
    if getattr(t, "is_array", False) or (getattr(t, "fixed_dims", None) or []):
        return 8  # an array is a heap-backed handle
    name = getattr(t, "name", None)
    if name in subst:
        return subst[name]
    if name in _ALIGN16:
        return 16
    d = decls.get(name)
    if d is None or _is_heap(d):
        return 8 if d is not None else _UNSEEN
    return _aggregate_align(d, decls, _bind(d, t, decls, subst, seen), seen)


def _bind(d, t, decls: dict, subst: dict, seen: frozenset) -> dict:
    """Does:    binds this instantiation's argument alignments onto `d`'s type parameters.
    When:    _align_of, entering a generic aggregate; diagnose_shared_layout, at each use
             `S[Args]` of a generic SHARED CLASS.
    Expects: d: the generic declaration. t: the TypeRef with its arguments. decls, subst,
             seen: as for _align_of.
    Returns: type parameter -> alignment, for each parameter that has an argument; a
             parameter with none is left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    bound: dict = {}
    args = list(getattr(t, "params", None) or [])
    for i, p in enumerate(getattr(d, "type_params", None) or []):
        if i < len(args):
            bound[p] = _align_of(args[i], decls, subst, seen)
    return bound


def _aggregate_align(d, decls: dict, subst: dict, seen: frozenset) -> int:
    """Does:    computes an inline aggregate's alignment: the largest of its data fields'.
    When:    _align_of, for a STRUCT, UNION or VALUE CLASS field.
    Expects: d: the aggregate declaration. decls, subst: as for _align_of. seen: the
             aggregates already being measured.
    Returns: the largest field alignment, at least 1; _UNSEEN when `d` is already in seen.
    Mutates: nothing.
    Fails:   answers _UNSEEN for a recursive value type, which has its own error.
    Errors:  never.
    """
    name = getattr(d, "name", None)
    if name in seen:
        return _UNSEEN  # recursive value type: own error
    seen = seen | {name}
    best = 1
    for f in getattr(d, "fields", None) or []:
        if getattr(f, "is_constant", False):
            continue  # `static constexpr`, not storage
        best = max(best, _align_of(getattr(f, "type", None), decls, subst, seen))
    return best


def _overaligned_field(c, decls: dict, subst: dict):
    """Does:    finds the first data field of SHARED CLASS `c` that needs more than 8-byte
             alignment under `subst`.
    When:    diagnose_shared_layout, at the declaration and at each instantiation;
             shared_class_diagnostics, vouching SHARED_SHAPE.
    Expects: c: the class declaration. decls: _decl_index's map. subst: type parameter ->
             alignment, {} at the declaration.
    Returns: that field, or None when every data field needs 8 or less.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for f in getattr(c, "fields", None) or []:
        if getattr(f, "is_constant", False):
            continue
        if _align_of(getattr(f, "type", None), decls, subst, frozenset({c.name})) > 8:
            return f
    return None


def _typerefs(node, line: int, out: list, seen: set) -> None:
    """Does:    collects every TypeRef reachable from a node, each with the nearest enclosing
             source line, by a plain structural walk over the AST dataclasses.
    When:    diagnose_shared_layout, over each class, to find the instantiations `S[Args]`;
             itself, recursively.
    Expects: node: an AST node, list or tuple. line: the line so far. out: the list to fill.
             seen: object ids already visited.
    Returns: nothing.
    Mutates: out, one (TypeRef, line) per TypeRef; seen, which exists for termination only
             (whitelisted in tests/test_nid_grep_zero.py).
    Fails:   never.
    Errors:  never.
    """
    oid = id(node)  # visited-set for TERMINATION only (whitelisted)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(node, (list, tuple)):
        for x in node:
            _typerefs(x, line, out, seen)
        return
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return
    line = getattr(node, "line", None) or line
    if type(node).__name__ == "TypeRef":
        out.append((node, line))
    for fld in dataclasses.fields(node):
        v = getattr(node, fld.name, None)
        if isinstance(v, (list, tuple)) or dataclasses.is_dataclass(v):
            _typerefs(v, line, out, seen)


def diagnose_shared_layout(program: "Program") -> None:
    """Does:    rejects a SHARED CLASS layout that needs more than 8-byte alignment (E3049,
             I.K.ii(e)).
    When:    the analyzer pipeline's `shared_layout` pass (pipeline_definition);
             tests/test_shared_arc.py.
    Expects: program: the analyzed Program.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no SHARED CLASS is in scope.
    Errors:  E3049, through _fire, at the first over-aligned field: at a SHARED CLASS
             declaration, or at a use `S[Args]` whose by-value type argument needs 16. It is
             fatal, so the build fails.
    """
    decls = _decl_index(program)
    src = getattr(program, "source_file", "") or ""
    shared = {
        n: d
        for n, d in decls.items()
        if getattr(d, "is_shared", False) and hasattr(d, "is_value_class")
    }
    if not shared:
        return
    # 1. The declaration: concrete fields (a by-value `T` is decided per use).
    for c in getattr(program, "classes", None) or []:
        if not getattr(c, "is_shared", False):
            continue
        f = _overaligned_field(c, decls, subst={})
        if f is not None:
            _fire(
                getattr(c, "source_file", "") or src,
                getattr(f, "line", 0) or getattr(c, "line", 0),
                f"SHARED CLASS `{c.name}` field `{f.name}` needs 16-byte "
                f"alignment (an int128, uint128 or decimal128 is stored inline); "
                f"a shared object may need at most 8",
                at=f,
            )
    # 2. Each instantiation `S[Args]` of a generic SHARED CLASS.
    refs: list = []
    for c in getattr(program, "classes", None) or []:
        _typerefs(c, getattr(c, "line", 0) or 0, refs, set())
    for t, line in refs:
        d = shared.get(getattr(t, "name", None))
        if d is None or not getattr(t, "params", None) or not getattr(d, "type_params", None):
            continue
        f = _overaligned_field(d, decls, _bind(d, t, decls, {}, frozenset()))
        if f is not None:
            args = ", ".join(getattr(a, "name", "?") for a in t.params)
            _fire(
                src,
                line,
                f"`{d.name}[{args}]`: SHARED CLASS field `{f.name}` holds its "
                f"type argument inline, which needs 16-byte alignment here; a "
                f"shared object may need at most 8",
                at=t,
            )
