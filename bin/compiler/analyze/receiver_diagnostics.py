# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/receiver_diagnostics.py — receiver-aware analyzer diagnostics
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.receiver_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Phase 3 of the analyzer pass implementation plan. The Phase-1 typing
#   side-table (`program.expr_types`) resolves the receiver class at every
#   FieldAccess / MethodCallExpr / IndexExpr; this file collects the
#   diagnostics that become practical once that information is available:
#   cross-module INTERNAL access (L-7), Cloneable inheritance enforcement
#   (L-14), receiver-class-aware Condition-3 dispatch for the structural
#   REFERENCE validator (L-10.2), and method-existence checks on explicitly-
#   typed receivers (E6065). Also hosts the legacy typed-VarRef F7
#   implicit-self + Bug #24 INTERNAL-access validators retained for
#   back-compat coverage.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Codes fired (raised through CES then re-thrown as ValueError):
#     E2038 — redundant `IMPLEMENTS` redeclared by a child class
#     E2039 — Cloneable parent without clone() override in the child
#     E2068 — clone() declared on a non-Cloneable class
#     E6034 — cross-module access of an INTERNAL field/method
#     E6065 — method not declared on the receiver's static class/interface
#
#   Three independent walks consume `program.expr_types` and
#   `program.symbols`: `diagnose_internal_access` (L-7),
#   `diagnose_cloneable_inheritance` (L-14), and `diagnose_method_existence`
#   (E6065). All three are no-ops when expr_types/symbols are missing
#   (single-file mode). Per-method `RecoverableError` recovery is applied
#   so one bad receiver doesn't hide errors in sibling methods.
#
#   `build_ref_returning_methods_by_class` produces a
#   `(class_name, method_name) → True` registry consumed by Bug #33's
#   structural validator (L-10.2) — also seeds the implicit
#   `_cxxsetiter.value` / `_cxxmapiter.key` REFERENCE-returning entries
#   that model cursor methods on the kernel iterator wrappers.
#   `is_ref_returning_call` is the per-call test that downstream
#   diagnostic passes consume.
#
#   The legacy validators `_validate_self_method_calls` (F7) and
#   `_validate_internal_access` cover typed-VarRef receivers
#   only and remain wired into the pipeline alongside the expr_types-driven
#   passes — they're not yet retired since they catch one or two shapes
#   the new passes intentionally defer.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   L-7 — cross-module INTERNAL access (expr_types-driven)
#     diagnose_internal_access(program)
#     _walk_for_internal(stmts, ...)
#     _stmt_walk_for_internal(stmt, ...)
#     _expr_walk_for_internal(expr, ...)
#     _check_internal(recv_t, member, kind, ...)
#
#   L-10.2 — REFERENCE-returning method registry
#     build_ref_returning_methods_by_class(program, dep_programs)
#     is_ref_returning_call(method_call, expr_types, registry)
#
#   L-14 — Cloneable inheritance enforcement
#     diagnose_cloneable_inheritance(program)
#
#   E6065 — method existence on explicit-typed receivers
#     _bare_type_name(raw)
#     _resolve_type_method_names(name, lookup)
#     diagnose_method_existence(program)
#
#   F7 / Bug #24 — legacy typed-VarRef validators
#     _validate_self_method_calls(program, dep_programs)
#     _validate_internal_access(program, module_name, dep_programs)
#
#   Module constants
#     _SYSTEM_METHODS / _EV_KERNEL_FREE_FUNCTIONS / _BUILTIN_RECEIVER_SKIP
# ─────────────────────────────────────────────────────────────────────────────
"""Receiver-aware analyzer diagnostics.

Phase 3 of the analyzer-pass implementation plan: now that
`program.expr_types` resolves the receiver class at every FieldAccess /
MethodCallExpr / IndexExpr (Phase 1), three independent checks become
practical with one walk:

  L-7  — cross-module INTERNAL access. The pre-existing
         `_validate_internal_access` (in module_driver.py) only handled
         typed-VarRef receivers; this version walks every FieldAccess /
         MethodCallExpr regardless of receiver shape and reads the
         receiver's class from `expr_types`. Chained accesses
         (`a.b.c.someInternal()`), loop binds, match binds, indexed
         receivers, and call-result receivers are all covered.

  L-10.2 — receiver-class-aware Condition-3 dispatch. Bug #33's
           structural validator currently uses a flat set of
           REFERENCE-returning method names. With expr_types we can
           build a `(class, method) → bool` registry instead, so a
           same-named method on a non-REFERENCE-returning class no
           longer slips through Condition 3.

  L-14 — Cloneable inheritance enforcement. When `Parent IMPLEMENTS
         Cloneable` and `Child EXTENDS Parent`, require Child to also
         declare `IMPLEMENTS Cloneable` (with its own clone() — AUTO
         or hand-written). Otherwise the inherited clone() drops the
         child's added fields silently.

Each diagnostic is independent; failures raise immediately on first
hit. No-op when `program.expr_types` or `program.symbols` is missing
(single-file mode).
"""

from __future__ import annotations
from compiler.common.ast_nodes import type_by_nid
from compiler.common import template_names
from compiler.analyze.templates import uses as template_uses

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.common.ces import file_of
from compiler.common.ast_nodes import (
    FieldAccess,
    MethodCallExpr,
    VarRef,
    SelfRef,
    Program,
)

# DEAD-CANDIDATE 2026-10-07 — AssignStmt, VarDecl: used only by the retired walkers below.
from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    member_name,
    owned,
    owner_params,
    visible_locals,
)

# DEAD-CANDIDATE 2026-10-27 (Phase 8 step 9) — the receiver checks read the resolved
# type's shape (`is_array_like`); nothing here asks `is_array_receiver` any more.
# from compiler.analyze.support import is_array_receiver
from compiler.analyze.resolve_names import (
    ensure_expression_types_resolved,
    head_module,
    head_name,
    is_array_like,
    resolved_of,
    shadowing_module,
    table_key,
)
from compiler.analyze.support import (
    _iter_method_calls,
    _iter_vardecls,
    _iter_field_accesses,
)
from compiler.common.supertype_edges import (
    TypeKey,
    display_key,
    parent_key,
    parent_name,
    class_parent_ref,
    class_interface_refs,
    interface_parent_refs,
    qualified_edge_name,
    render_edge,
    parent_refs,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import ClassDecl, TypeRef


# ── L-7: cross-module INTERNAL access (typed-receiver-aware) ──────────────


def diagnose_internal_access(program: "Program", index=None) -> None:
    """L-7. Walk every FieldAccess and MethodCallExpr in every method/
    INIT body; resolve the receiver's class via `program.expr_types`;
    reject when the access targets an INTERNAL member declared in a
    *different* module.

    Replaces the typed-VarRef-only `_validate_internal_access` (now
    below in this file, moved from module_driver.py) — that function still runs (untouched by this
    phase) for back-compat coverage; this layer adds the
    chained/loop/index/call-result receiver shapes."""
    expr_types = getattr(program, "expr_types", None) or {}
    tables = getattr(program, "symbols", None)
    if not expr_types or tables is None:
        return
    current_module = tables.current_module
    # Per-method recovery (Bug #98 follow-up) — see expr_diagnostics
    # for the rationale.
    from compiler.common.ces import RecoverableError

    index = index_for(program, index, getattr(program, "source_file", "") or "")
    # Each receiver's resolved type (Phase 8 of 11, step 9), read in place of its
    # TypeRef.
    resolved_types = ensure_expression_types_resolved(program, index)
    # Every member read and every assignment in every executable body, off the
    # shared node index (Phase 7 step 5). The walks this replaces visited INIT
    # and METHOD bodies for reads (through a list of statement and expression
    # fields that missed lambdas, VALUE MATCH arms and most expression kinds)
    # and METHOD bodies alone for writes — so `p._length = 100000`, the gh #196
    # forge, was unchecked in an INIT, a CONVERSIONS operator or CLEANUP. One
    # report per body, as before: a fatal stops the rest of that body.
    stopped: list = []
    for entry, owner, c in owned(index, ("FieldAccess", "MethodCallExpr")):
        if any(o is owner for o in stopped):
            continue
        try:
            # D-a: an instance's body belongs to its template's home module.
            # A template class's member lifted to a host (methods._lift_to_host) is
            # that class's code: it reads the class's members as the class does.
            _check_member_read(
                entry.node,
                resolved_types,
                tables,
                template_uses.home_module(c, current_module),
                getattr(owner, "member_of", None) or c.name,
                member_name(c, owner),
            )
        except RecoverableError:
            stopped.append(owner)
    stopped = []
    for entry, owner, c in owned(index, "AssignStmt"):
        if any(o is owner for o in stopped):
            continue
        try:
            _check_assign_visibility(
                entry.node,
                tables,
                template_uses.home_module(c, current_module),
                getattr(owner, "member_of", None) or c.name,
                member_name(c, owner),
                visible_locals(index, entry, owner),
            )
        except RecoverableError:
            stopped.append(owner)


def _check_member_read(
    expr, resolved_types: dict, tables, current_module, via_class, via_method
) -> None:
    """E6009 / E6088 / E6034 on one `obj.field` or `obj->method()` read.
    `resolved_types` is the program's `expr_resolved_types` (node id ->
    ResolvedType).

    A SELF receiver may use its own class's members and its ancestors'
    PROTECTED ones; what it may not use is an ancestor's PRIVATE member, or an
    INTERNAL member of an ancestor declared in another module. Neither was
    checked here before (X14), because C++ access control refused the first
    and nothing refused the second; lens lowering Phase 3 removes the C++
    classes, so the walk judges both."""
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        _check_member_owner(
            via_class, expr.field, "field", tables, current_module, via_class, via_method, expr
        )
        return
    if isinstance(expr, MethodCallExpr) and isinstance(expr.obj, SelfRef):
        _check_member_owner(
            via_class, expr.method, "method", tables, current_module, via_class, via_method, expr
        )
        return
    if isinstance(expr, FieldAccess):
        if not isinstance(expr.obj, SelfRef):
            receiver = resolved_types.get(getattr(expr.obj, "nid", None))
            _check_read_unknown_struct_field(
                receiver, expr.field, tables, via_class, via_method, expr
            )
            _check_internal(
                receiver, expr.field, "field", tables, current_module, via_class, via_method, expr
            )
    elif isinstance(expr, MethodCallExpr):
        if not isinstance(expr.obj, SelfRef):
            receiver = resolved_types.get(getattr(expr.obj, "nid", None))
            _check_internal(
                receiver, expr.method, "method", tables, current_module, via_class, via_method, expr
            )


# ── WRITE-SIDE VISIBILITY (gh #196 / #205) ───────────────────────────────────
# E6009/E6034 above fire from `_check_internal`, which is reached ONLY when the
# expression walk meets a `MemberExpr`. On the LEFT of an assignment there is no
# MemberExpr to meet: `AssignStmt` carries `name: str` + `chain: list[str]`, so
# the LHS is a string and a list of strings. The check was therefore unreachable
# BY CONSTRUCTION for every write — not merely unvisited — which is why the
# behaviour was "visibility is checked on reads only".
#
# What that permitted, from ordinary code with no unsafe construct and no
# FOREIGN: `a._length = 100000` on a two-element `char8[]`, then `a[9999]` reads
# and `a[9999] = 90` WRITES outside the allocation, exit 0. The value-array
# bounds check compares the index against `.length`, so forging `.length` does
# not evade the check — it MOVES it. Same primitive one level up:
# `sv._length = 2000000` was line 3 of the #197 SIGBUS.
#
# This walk is deliberately SEPARATE from `_stmt_walk_for_internal` rather than
# threading a scope through it: that walker carries hard-won E6009
# false-positive rules (skip generics / arrays / unresolved), and a security fix
# should not risk them. It resolves only what it needs — the base name's class —
# and stays silent whenever it cannot.
def _assign_target_class(
    base_name: "str | None", locals_: dict, tables, via_class: str
) -> "str | None":
    """Class name that `base_name` refers to, or None when not resolvable.

    Silence on uncertainty is deliberate: an unresolvable base must not produce
    a diagnostic. A false E6009 blocks a legal build, and the kernel is full of
    generics that resolve to nothing here.
    """
    if not base_name:
        return None
    t = locals_.get(base_name)
    if t is None and via_class:
        decl = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
        for f in getattr(decl, "fields", None) or []:
            if getattr(f, "name", None) == base_name:
                t = getattr(f, "type", None)
                break
    if t is None:
        return None
    name = getattr(t, "name", None)
    # A generic parameter or an unresolved name resolves to no class — say
    # nothing rather than guess.
    if not name or name == "?":
        return None
    return name


def _is_array_type(t) -> bool:
    """True for every ARRAY spelling an AST `TypeRef` can carry: the dynamic
    `T[]` (`is_array`), the fixed `T[N]` and the SSO `T[N+]` (both `fixed_dims`).

    Exists because the obvious second test is wrong: `dims` is the **EvIR**
    field name and a `TypeRef` has none, so `getattr(t, "dims", None)` is
    unconditionally None and any guard written that way passes arrays straight
    through. Two checks here were written that way."""
    return bool(getattr(t, "is_array", False) or (getattr(t, "fixed_dims", None) or []))


def _lookup_record(name: "str | TypeKey | None", tables, via_class: "str | None" = None):
    """The declaration that owns named data fields: a CLASS, a module-level
    STRUCT, or a STRUCT nested inside `via_class`. None when `name` is none of
    those.

    STRUCTs are here for E6084 (unknown-field) alone, NOT for visibility: E6030
    forbids a visibility modifier on a STRUCT field at the DECLARATION, so a
    struct-field write cannot breach PRIVATE/INTERNAL and there is nothing for a
    use-site check to catch. What the class-only lookup did cost was typo
    detection — `spec.algn = 0` resolved to nothing, was skipped in silence, and
    reached clang as `no member named 'algn'` (the gh #203 family). The read
    path has resolved structs all along (`expr_typing._field_type` falls back to
    `tables.structs`); this brings the write path level with it.

    CLASS-NESTED structs are resolved ONLY through the class being compiled
    (`via_class`), which is both the fix and the privacy boundary. They are kept
    out of the flat `tables.structs` on purpose — that absence is what makes a
    PRIVATE nested type invisible to external code (symbols.py) — so a flat
    lookup would either miss them (leaving `s.algn = 4` to reach clang, measured)
    or resolve one class's private type from another's body. Keying on
    `via_class` gets the typo caught exactly where the type is legally visible
    and nowhere else.

    UNIONs stay out: a union-typed hop resolves to nothing here and the walk
    stops without a diagnostic, which is what keeps `Number`'s `.store.i` quiet.
    """
    if not name:
        return None
    if isinstance(name, tuple):
        # An EXTENDS parent's `(name, module)` key (`parent_key`): only a class has
        # a parent, so only the class table can answer it.
        return tables.lookup_class(name) if hasattr(tables, "lookup_class") else None
    decl = tables.lookup_class(name) if hasattr(tables, "lookup_class") else None
    if decl is not None:
        return decl
    decl = (getattr(tables, "structs", None) or {}).get(name)
    if decl is not None:
        return decl
    if via_class:
        nested = getattr(tables, "class_nested_structs", None) or {}
        return (nested.get(via_class) or {}).get(name)
    return None


def _field_owner(
    cls: "str | TypeKey | None", member: str, tables, via_class: "str | None" = None
) -> "tuple[str | None, object | None]":
    """(owning class, field decl) for `member`, walking EXTENDS. (None, None)
    when the class resolves but has no such field — which is the unknown-member
    case, distinct from `cls` itself being unresolvable.

    A STRUCT has no `extends`, so the walk terminates on its first pass."""
    seen = set()
    while cls and cls not in seen:
        seen.add(cls)
        decl = _lookup_record(cls, tables, via_class)
        if decl is None:
            return (None, None)
        for mb in getattr(decl, "fields", None) or []:
            if getattr(mb, "name", None) == member:
                # The owner as the walk spells it — a key reached through EXTENDS
                # reads as the joined spelling messages always carried.
                return (display_key(cls, tables), mb)
        cls = parent_key(decl, tables)
    return (None, None)


def _check_assign_visibility(stmt, tables, current_module, via_class, via_method, locals_) -> None:
    """Visibility + existence on the WRITE side of an assignment.

    Three rules, in the order that closes the most:

    1. E6084 — the member does not exist. This is what the gh #205 exploit
       actually used: `sv._length = 2000000` names no Envzn field (the field is
       `length`; the emitter renames it to `_length` because the class ALSO has
       a `length()` method), so nothing recognised it as a field write and it
       passed through to clang, where it hit a `public:` C++ member exactly.
       Rejecting the unknown name is what makes the attack unrepresentable.
    2. E6009 — the member is PRIVATE and we are outside its declaring class.
    3. E6034 — the member is INTERNAL and we are outside its declaring module.

    Silence on uncertainty is deliberate throughout: an unresolvable base or an
    unresolvable class yields NO diagnostic. A false positive here blocks a legal
    build, and the kernel is full of generics that resolve to nothing.
    """
    chain = getattr(stmt, "chain", None) or []
    if not chain:
        return  # `x = ...` touches no member
    _caller0 = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
    _src0 = getattr(_caller0, "source_file", "") or ""
    # A `T[]` HAS NO ASSIGNABLE MEMBER. I.J.ii(e) puts `.length` and `.capacity`
    # on the value/object-array surface as READ-ONLY fields, and nothing else is
    # on it. So any `arr.member = ...` is invalid by the surface rule — and this
    # is the gh #205 forge: `a._length = 100000` on a two-element `char8[]` made
    # the bounds check compare against a number the attacker chose, so the check
    # still ran, still passed, and authorised an access outside the allocation.
    # `_is_array_type` covers the fixed `T[N]` / SSO `T[N+]` forms too. This test
    # used to read `dims`, the EvIR field name, which a TypeRef does not carry —
    # so a fixed array fell past this guard. It was inert while the base then
    # failed to resolve at all; once STRUCTs resolve, `Vec3[3] vs` would reach
    # the field walk and report E6084 ("no field `length`") where the array-
    # surface rule E6085 is the accurate answer.
    _bt = locals_.get(getattr(stmt, "name", None))
    if _bt is not None and _is_array_type(_bt):
        if ces._ces:
            ces._ces.report_fatal(6085, _src0, 0, 0, at=stmt)
        raise ValueError(
            f"`{getattr(stmt, 'name', None)}` is an array — `.length` and "
            f"`.capacity` are READ-ONLY (I.J.ii(e)) and the surface has no other "
            f"member, so `{'.'.join([str(getattr(stmt, 'name', None))] + list(chain))}` "
            f"cannot be assigned (at {via_class}.{via_method}). See E6085."
        )
    cls = _assign_target_class(getattr(stmt, "name", None), locals_, tables, via_class)
    if cls is None:
        return
    _caller = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
    _src = getattr(_caller, "source_file", "") or ""
    for member in chain:
        decl = _lookup_record(cls, tables, via_class)
        if decl is None:
            return
        owner, mb = _field_owner(cls, member, tables, via_class)
        if mb is None:
            # The class resolved and has a field list, but not this name.
            if ces._ces:
                ces._ces.report_fatal(6084, _src, 0, 0, at=stmt)
            raise ValueError(
                f"`{cls}` has no field `{member}` — an assignment cannot name a "
                f"member that does not exist (at {via_class}.{via_method}). "
                f"See E6084."
            )
        mods = getattr(mb, "modifiers", None) or []
        if "PRIVATE" in mods and owner != via_class:
            if ces._ces:
                ces._ces.report_fatal(6009, _src, 0, 0, at=stmt)
            raise ValueError(
                f"`{owner}.{member}` is PRIVATE — it cannot be ASSIGNED from "
                f"outside class `{owner}` (at {via_class}.{via_method}). "
                f"See E6009."
            )
        if "PROTECTED" in mods and owner and not _is_class_or_subclass(via_class, owner, tables):
            if ces._ces:
                ces._ces.report_fatal(6095, _src, 0, 0, at=stmt)
            raise ValueError(
                f"`{owner}.{member}` is PROTECTED — it cannot be ASSIGNED from "
                f"`{via_class}`, which is neither `{owner}` nor a subclass of it "
                f"(at {via_class}.{via_method}). See E6095."
            )
        if getattr(mb, "is_internal", False):
            decl_module = tables.declared_in.get(owner) if hasattr(tables, "declared_in") else None
            # An instance's field is its TEMPLATE's home module's (D-a), wherever
            # it was instantiated — `Set[V].clone()` writing `result.data`.
            owner_decl = tables.lookup_class(owner) if hasattr(tables, "lookup_class") else None
            if decl_module is not None and owner_decl is not None:
                decl_module = template_uses.home_module(owner_decl, decl_module)
            if decl_module is not None and decl_module != current_module:
                if ces._ces:
                    ces._ces.report_fatal(6034, _src, 0, 0, at=stmt)
                raise ValueError(
                    f"`{owner}.{member}` is INTERNAL — assignable only within "
                    f"the {decl_module} module, not from {current_module} "
                    f"(at {via_class}.{via_method}). "
                    f"See ENVZN_CONSTITUTION.md §17 Visibility."
                )
        nxt = getattr(getattr(mb, "type", None), "name", None)
        if not nxt or nxt == "?":
            return
        cls = nxt


def _check_read_unknown_struct_field(
    receiver, member: str, tables, via_class: str, via_method: str, node=None
) -> None:
    """E6086 — a READ of a member a STRUCT does not declare.

    The read twin of E6084. Reading `spec.algn` used to reach the emitter with
    an UNKNOWN type and surface as **E9039** (`could not lower this construct`),
    the catch-all for a construct the compiler does not recognise. That is the
    wrong code by a category: the type IS known, the field simply is not on it,
    and E9039 is reserved for genuine unknowns.

    Restricted to STRUCTs on purpose, and that restriction is what makes the
    check TOTAL rather than heuristic. A `StructDecl` carries `fields` and
    nothing else — no methods, no EXTENDS, no dynamic dispatch — so a name that
    is not in the field list cannot be resolved by any later step, and saying so
    is safe. A CLASS receiver has methods, inheritance and interface dispatch in
    play, so the same inference would not hold and no claim is made here.

    Resolution mirrors the write side, `via_class` and all: a class-nested
    PRIVATE struct is reachable only through the class being compiled.
    """
    # The receiver's resolved type (Phase 8 of 11, step 9): its head names the
    # struct, looked up in the module that declares it.
    name = head_name(receiver)
    if not name or name == "?":
        return
    module = head_module(receiver)
    # An ARRAY of structs is not a struct — `.length`/`.capacity` live on the
    # array surface (I.J.ii(e)), and the element type must not answer for it.
    # `fixed_dims` is the AST spelling and covers BOTH bracket forms, `T[N]` and
    # the SSO `T[N+]`; `dims` is the EvIR spelling and does not exist on a
    # TypeRef, so testing it here silently matches nothing (which is how
    # `Vec3[3] vs` reached this check as a bare struct and made `vs.length` a
    # false E6086).
    if is_array_like(receiver):
        return
    # CLASS first: if the name is a class, this is not our case at all.
    if (
        hasattr(tables, "lookup_class")
        and tables.lookup_class(table_key(receiver, tables)) is not None
    ):
        return
    struct = (
        tables.declaration("structs", name, shadowing_module(name, module, tables))
        if hasattr(tables, "declaration")
        else (getattr(tables, "structs", None) or {}).get(name)
    )
    if struct is None and via_class:
        nested = getattr(tables, "class_nested_structs", None) or {}
        struct = (nested.get(via_class) or {}).get(name)
    if struct is None:
        return
    for f in getattr(struct, "fields", None) or []:
        if getattr(f, "name", None) == member:
            return
    if ces._ces:
        _caller = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
        _src = getattr(_caller, "source_file", "") or ""
        ces._ces.report_fatal(6086, _src, 0, 0, at=node)
    raise ValueError(
        f"`{name}` has no field `{member}` — a STRUCT declares only its listed "
        f"fields (at {via_class}.{via_method}). See E6086."
    )


def _is_class_or_subclass(via_class: "str | None", owner: str, tables) -> bool:
    """True when `via_class` is `owner` or inherits from it (any depth).
    An unresolvable link answers True — silence on uncertainty, as the
    other visibility checks here do; a false positive blocks a legal build."""
    target = _bare_type_name(owner)
    cur: "str | TypeKey | None" = via_class
    seen: set = set()
    while cur:
        # A parent reached through EXTENDS is a `(name, module)` key: compare its
        # spelling, resolve the key itself.
        bare = _bare_type_name(display_key(cur, tables))
        if bare == target:
            return True
        if bare in seen:
            return False
        seen.add(bare)
        decl = (
            tables.lookup_class(cur if isinstance(cur, tuple) else bare)
            if hasattr(tables, "lookup_class")
            else None
        )
        if decl is None:
            return True
        cur = parent_key(decl, tables)
    return False


def _method_owner(cls: str | TypeKey | None, member: str, tables) -> tuple[str | None, list]:
    """(declaring class, its methods named `member`), walking EXTENDS from `cls`;
    the NEAREST class declaring a method of that name decides, as a call binds
    to it. (None, []) when no class on the chain declares one."""
    cur: str | TypeKey | None = cls
    seen: set = set()
    while cur:
        bare = _bare_type_name(display_key(cur, tables))
        if bare in seen:
            return (None, [])
        seen.add(bare)
        decl = (
            tables.lookup_class(cur if isinstance(cur, tuple) else bare)
            if hasattr(tables, "lookup_class")
            else None
        )
        if decl is None:
            return (None, [])
        named = [
            m for m in (getattr(decl, "methods", None) or []) if getattr(m, "name", None) == member
        ]
        if named:
            return (display_key(cur, tables), named)
        cur = parent_key(decl, tables)
    return (None, [])


def _owner_module(owner: str, tables) -> str | None:
    """The module that declares `owner`: for an instance, its template's home
    module (D-a), wherever it was instantiated."""
    module = (
        tables.declared_in.get(_bare_type_name(owner)) if hasattr(tables, "declared_in") else None
    )
    decl = tables.lookup_class(owner) if hasattr(tables, "lookup_class") else None
    if module is not None and decl is not None:
        module = template_uses.home_module(decl, module)
    return module


def _check_inherited_access(
    owner: str | None,
    member: str,
    kind: str,
    is_private: bool,
    is_internal: bool,
    tables,
    current_module: str,
    via_class: str,
    via_method: str,
    node=None,
) -> None:
    """PRIVATE and INTERNAL on a member reached by a walk up EXTENDS: judged
    against the class that DECLARES it, never the receiver's class (X14: a
    parent's PRIVATE member read through a subclass, from outside or from the
    subclass itself, was refused by nothing but C++ access control, and lens
    lowering Phase 3 removes that). PROTECTED is judged by its own branch."""
    if owner is None:
        return
    _caller = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
    _src = getattr(_caller, "source_file", "") or ""
    if is_private and _bare_type_name(owner) != _bare_type_name(via_class):
        if kind == "field":
            if ces._ces:
                ces._ces.report_fatal(6009, _src, 0, 0, at=node)
            raise ValueError(
                f"`{owner}.{member}` is PRIVATE — it cannot be accessed from "
                f"outside class `{owner}` (at {via_class}.{via_method}). See E6009."
            )
        if ces._ces:
            ces._ces.report_fatal(6088, _src, 0, 0, at=node)
        raise ValueError(
            f"`{owner}.{member}` is a PRIVATE method — it cannot be called "
            f"from outside class `{owner}` (at {via_class}.{via_method}). "
            f"See E6088."
        )
    if is_internal:
        decl_module = _owner_module(owner, tables)
        if decl_module is not None and decl_module != current_module:
            sep = "->" if kind == "method" else "."
            if ces._ces:
                ces._ces.report_fatal(6034, _src, 0, 0, at=node)
            raise ValueError(
                f"`{owner}{sep}{member}` is INTERNAL — accessible only "
                f"within the {decl_module} module, not from {current_module} "
                f"(at {via_class}.{via_method}). See E6034."
            )


def _check_member_owner(
    start: str | TypeKey | None,
    member: str,
    kind: str,
    tables,
    current_module: str,
    via_class: str,
    via_method: str,
    node=None,
) -> None:
    """Find the class that declares `member` (walking EXTENDS from `start`) and
    judge PRIVATE and INTERNAL against it."""
    if kind == "field":
        owner, mb = _field_owner(start, member, tables, via_class)
        if mb is None:
            return
        mods = getattr(mb, "modifiers", None) or []
        _check_inherited_access(
            owner,
            member,
            kind,
            "PRIVATE" in mods,
            bool(getattr(mb, "is_internal", False)),
            tables,
            current_module,
            via_class,
            via_method,
            node,
        )
    else:
        owner, named = _method_owner(start, member, tables)
        if not named:
            return
        _check_inherited_access(
            owner,
            member,
            kind,
            any(getattr(m, "is_private", False) for m in named),
            any(getattr(m, "is_internal", False) for m in named),
            tables,
            current_module,
            via_class,
            via_method,
            node,
        )


def _protected_method_owner(cls: "str | TypeKey", member: str, tables) -> "str | None":
    """The class declaring `member` as a PROTECTED method, walking EXTENDS from
    `cls`; the NEAREST class declaring any method of that name decides. None
    when that method is not PROTECTED or cannot be found."""
    cur: "str | TypeKey | None" = cls
    seen: set = set()
    while cur:
        # A parent reached through EXTENDS is a `(name, module)` key: compare its
        # spelling, resolve the key itself.
        bare = _bare_type_name(display_key(cur, tables))
        if bare in seen:
            return None
        seen.add(bare)
        decl = (
            tables.lookup_class(cur if isinstance(cur, tuple) else bare)
            if hasattr(tables, "lookup_class")
            else None
        )
        if decl is None:
            return None
        named = [
            m for m in (getattr(decl, "methods", None) or []) if getattr(m, "name", None) == member
        ]
        if named:
            return bare if any(getattr(m, "is_protected", False) for m in named) else None
        cur = parent_key(decl, tables)
    return None


def _check_internal(
    receiver,
    member: str,
    kind: str,
    tables,
    current_module: str,
    via_class: str,
    via_method: str,
    node=None,
) -> None:
    """Fire E6034 (oop:module-private-access) when the receiver's
    class lives in a different module and the member is INTERNAL.
    Skips when receiver type is unknown or non-class. `receiver` is the
    receiver's resolved type (Phase 8 of 11, step 9)."""
    name = head_name(receiver)
    if not name or name == "?":
        return
    # An ARRAY receiver's members are the array's (`length`, `swap`, …), not its
    # element class's: `.data->length()` on a `JsonFrame[]` asks nothing of
    # `JsonFrame`. The TypeRef carries the element's name, so without this the
    # element's INTERNAL marker fired E6034 on kernel code once a template
    # instance put a consumer's INTERNAL class behind `T[]` (#76).
    if is_array_like(receiver):
        return
    # The receiver's class in the module that declares it (Phase 8 of 11, step
    # 9: the resolved type knows the module; a written qualifier no longer has to
    # be present). The checks below compare and report its spelling — `module::
    # name` when a same-named local class shadows it (`display_key`).
    module = head_module(receiver)
    bare_name = name
    namespace = shadowing_module(name, module, tables)
    receiver_key = table_key(receiver, tables)
    decl = tables.lookup_class(receiver_key) if hasattr(tables, "lookup_class") else None
    name = display_key(receiver_key, tables)
    if decl is None:
        return
    # PRIVATE and INTERNAL, judged against the class that DECLARES the member,
    # found by walking EXTENDS from the receiver's class (lens lowering Phase 3,
    # step 1; X14). The two receiver-only branches below looked in the
    # receiver's own class and missed every inherited member.
    _check_member_owner(
        receiver_key, member, kind, tables, current_module, via_class, via_method, node
    )
    # DEAD-CANDIDATE 2026-11-10 — superseded by _check_member_owner above, which
    # covers the receiver's own class as the first step of its walk; remove after
    # a clean full-suite run.
    # # E6009 — a class-PRIVATE field read from OUTSIDE its declaring class.
    # # PRIVATE is class-scoped (not instance-scoped): reading ANOTHER class's
    # # PRIVATE field is the violation — even within the same module — while
    # # reading it from the same class (another instance, `via_class == name`)
    # # is allowed. Checked BEFORE the same-module early-return below (which is
    # # E6034's cross-module gate). Without this the access slips to a raw clang
    # # reject ('private member of ...'); fire a clean located diagnostic instead.
    # if kind == "field" and via_class != name:
    #     for mb in decl.fields:
    #         if (getattr(mb, "name", None) == member
    #                 and "PRIVATE" in (getattr(mb, "modifiers", None) or [])):
    #             if ces._ces:
    #                 _caller = (tables.lookup_class(via_class)
    #                            if hasattr(tables, "lookup_class") else None)
    #                 _src = getattr(_caller, "source_file", "") or ""
    #                 ces._ces.report_fatal(6009, _src, 0, 0, at=node)
    #             raise ValueError(
    #                 f"`{name}.{member}` is PRIVATE — it cannot be accessed from "
    #                 f"outside class `{name}` (at {via_class}.{via_method}). See E6009."
    #             )
    # # E6088 — a class-PRIVATE METHOD called from OUTSIDE its declaring class.
    # # The exact mirror of the field branch above, and it was missing: E6009 is
    # # `oop:private-field` and nothing inspected a method, so the call walked past
    # # analysis, was emitted against a `private:` C++ member, and came back as a
    # # raw clang reject wrapped in E9028 — a C++ member name and a generated-source
    # # line where a located Envzn diagnostic belongs (gh #213).
    # #
    # # A SEPARATE CODE from E6009 because the situation differs and so does the
    # # remedy: a private FIELD is reached for its value (expose an accessor, or
    # # read it from inside the class), a private METHOD is reached to CALL it
    # # (make it non-PRIVATE, or call it through a public method that does). Firing
    # # `oop:private-field` on a method call would name the wrong kind of member.
    # #
    # # PRIVATE is CLASS-scoped, not instance-scoped (I.K.iii.b: "PRIVATE confines
    # # a member to its declaring class"), so `via_class != name` is the whole test
    # # — another instance of the SAME class may call it, a different class may not,
    # # even in the same module. Checked BEFORE the same-module early-return below,
    # # which is E6034's cross-module gate.
    # #
    # # Modifier access differs from the field branch by node shape, not by rule: a
    # # field carries "PRIVATE" in `modifiers`, a method carries `is_private`.
    # if kind == "method" and via_class != name:
    #     for mb in (getattr(decl, "methods", None) or []):
    #         if (getattr(mb, "name", None) == member
    #                 and getattr(mb, "is_private", False)):
    #             if ces._ces:
    #                 _caller = (tables.lookup_class(via_class)
    #                            if hasattr(tables, "lookup_class") else None)
    #                 _src = getattr(_caller, "source_file", "") or ""
    #                 ces._ces.report_fatal(6088, _src, 0, 0, at=node)
    #             raise ValueError(
    #                 f"`{name}.{member}` is a PRIVATE method — it cannot be called "
    #                 f"from outside class `{name}` (at {via_class}.{via_method}). "
    #                 f"See E6088.")
    # E6095 / E6096 — PROTECTED (I.K.i(b)). Like PRIVATE, class-scoped rather
    # than instance-scoped, widened to the declaring class's subclasses: a
    # subclass may reach the member through any instance of the declaring
    # class. Every other class is refused, same module or not. Checked BEFORE
    # the same-module early-return below (E6034's cross-module gate).
    if kind == "field":
        _owner, _fd = _field_owner(receiver_key, member, tables, via_class)
        if (
            _fd is not None
            and _owner
            and "PROTECTED" in (getattr(_fd, "modifiers", None) or [])
            and not _is_class_or_subclass(via_class, _owner, tables)
        ):
            if ces._ces:
                _caller = (
                    tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
                )
                _src = getattr(_caller, "source_file", "") or ""
                ces._ces.report_fatal(
                    6095,
                    _src,
                    0,
                    0,
                    at=node,
                    detail=f"`{_owner}.{member}` is PROTECTED — "
                    f"`{via_class}` is not `{_owner}` or a "
                    f"subclass of it",
                )
            raise ValueError(
                f"`{_owner}.{member}` is PROTECTED — it cannot be accessed from "
                f"`{via_class}`, which is neither `{_owner}` nor a subclass of it "
                f"(at {via_class}.{via_method}). See E6095."
            )
    if kind == "method":
        _mowner = _protected_method_owner(receiver_key, member, tables)
        if _mowner and not _is_class_or_subclass(via_class, _mowner, tables):
            if ces._ces:
                _caller = (
                    tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
                )
                _src = getattr(_caller, "source_file", "") or ""
                ces._ces.report_fatal(
                    6096,
                    _src,
                    0,
                    0,
                    at=node,
                    detail=f"`{_mowner}->{member}()` is PROTECTED — "
                    f"`{via_class}` is not `{_mowner}` or a "
                    f"subclass of it",
                )
            raise ValueError(
                f"`{_mowner}->{member}()` is a PROTECTED method — it cannot be "
                f"called from `{via_class}`, which is neither `{_mowner}` nor a "
                f"subclass of it (at {via_class}.{via_method}). See E6096."
            )
    # A QUALIFIED receiver (`lib::Secret`) is declared in the module its qualifier
    # names; `declared_in` keys the bare name, which may be a local shadow's.
    declared_in = tables.declared_in if hasattr(tables, "declared_in") else {}
    decl_module = namespace or declared_in.get(bare_name)
    # An instance is recorded as declared where it was instantiated; its members
    # are its TEMPLATE's home module's (D-a).
    if decl_module is not None:
        decl_module = template_uses.home_module(decl, decl_module)
    if decl_module is None or decl_module == current_module:
        return
    # An INTERNAL CLASS or NAMESPACE (#76 Phase 4, D-b): published with its marker,
    # so another module's call RESOLVES now — and a member reached through an
    # INTERNAL class is exactly as private as an INTERNAL member.
    if decl.is_internal:
        sep = "->" if kind == "method" else "."
        if ces._ces:
            _caller = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
            _src = getattr(_caller, "source_file", "") or ""
            ces._ces.report_fatal(
                6034,
                _src,
                0,
                0,
                at=node,
                detail=f"`{template_names.shown(name)}` is INTERNAL to module `{decl_module}`",
            )
        raise ValueError(
            f"`{name}{sep}{member}` reaches an INTERNAL class — accessible only "
            f"within the {decl_module} module, not from {current_module} "
            f"(at {via_class}.{via_method}). See E6034."
        )
    members = decl.methods if kind == "method" else decl.fields
    for mb in members:
        if getattr(mb, "name", None) == member and getattr(mb, "is_internal", False):
            sep = "->" if kind == "method" else "."
            if ces._ces:
                # Bug #152: attribute to the calling class's file (via_class)
                # + the offending access node's line, instead of `:0:0`.
                _caller = (
                    tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
                )
                _src = getattr(_caller, "source_file", "") or ""
                ces._ces.report_fatal(6034, _src, 0, 0, at=node)
            raise ValueError(
                f"`{name}{sep}{member}` is INTERNAL — accessible only "
                f"within the {decl_module} module, not from {current_module} "
                f"(at {via_class}.{via_method}). "
                f"See ENVZN_CONSTITUTION.md §17 Visibility."
            )


# ── L-10.2: receiver-class-aware Condition-3 dispatch ─────────────────────


def build_ref_returning_methods_by_class(
    program: "Program", dep_programs=None
) -> dict[tuple[str, str], bool]:
    """L-10.2. Build a `(class_name, method_name) → True` registry of
    every method declared `RETURNS REFERENCE T`. Replaces the flat
    name-set in `_collect_reference_returning_methods` for callers
    that have receiver-class info.

    Key shape: bare class name only — qualified `ns::Class` keys would
    duplicate. The receiver-side lookup handles cross-module dispatch
    via the `lookup_class` resolution.
    """
    registry: dict[tuple[str, str], bool] = {}
    for c in program.classes:
        for m in c.methods:
            if getattr(m, "returns_is_reference", False):
                registry[(c.name, m.name)] = True
    if dep_programs:
        for dp in dep_programs:
            for c in getattr(dp, "classes", []):
                for m in c.methods:
                    if getattr(m, "returns_is_reference", False):
                        registry[(c.name, m.name)] = True
    # Bug #51 / #52: implicit REFERENCE-returning methods on
    # `_cxx*` reserved parametric iterator types. `value()` and
    # `key()` return raw pointers into the source storage, modeled
    # in Envzn as REFERENCE T / REFERENCE K. Seeding here lets the
    # structural validator's Condition-3 check (REFERENCE-returning
    # method-call source for `=@`) accept the cursor methods.
    registry[("_cxxsetiter", "value")] = True
    registry[("_cxxmapiter", "key")] = True
    return registry


def is_ref_returning_call(
    method_call: "MethodCallExpr", expr_types: dict, registry: dict[tuple[str, str], bool]
) -> bool:
    """Return True iff the call resolves to a method declared `RETURNS
    REFERENCE T` on the receiver's class. Receiver class is looked up
    via `expr_types` (the resolved table). Returns False (Condition 3 declined) when the
    receiver's class can't be resolved — keeps the old name-only fallback
    available to the caller, which sees the False and probes the legacy
    flat set."""
    recv_t = resolved_of(expr_types, method_call.obj)
    if recv_t is None:
        return False
    name = head_name(recv_t)
    if not name or name == "?":
        return False
    return registry.get((name, method_call.method), False)


# ── L-14: Cloneable inheritance enforcement ───────────────────────────────


def diagnose_cloneable_inheritance(program: "Program") -> None:
    """L-14 (revised 2026-04-30). Three rules across the Cloneable
    inheritance surface:

    Forward (E2039): when a parent class IMPLEMENTS Cloneable, every
    direct child must declare its own `clone()` method (AUTO or
    hand-written). Without that override, the inherited clone() copies
    only the parent's fields and silently drops the subclass's state.
    The previous version of L-14 required the child to redeclare
    `IMPLEMENTS Cloneable` — that produced a C++ diamond inheritance
    ambiguity at emit. The new rule enforces the safety property
    directly (subclass declares its own clone) without forcing the
    redundant interface redeclaration.

    Redundancy (E2038): a subclass cannot redeclare any interface its
    parent already provides. The Cloneable case is the immediate
    motivation — `Dog EXTENDS Animal IMPLEMENTS Cloneable` when Animal
    already implements Cloneable is rejected, since the contract is
    inherited transitively. Mainstream OO convention.

    Reverse: a class that declares clone() but isn't transitively
    Cloneable (no parent IMPLEMENTS Cloneable, no own IMPLEMENTS) is
    rejected — the override has no contract to dispatch through.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    cloneable: set[str] = getattr(tables, "cloneable_classes", set())
    # The same closure by `(name, module)` key, for an ancestor reached by its key.
    cloneable_keys: set = getattr(tables, "cloneable_keys", set())
    classes_by_name = {cc.name: cc for cc in program.classes}
    interfaces_by_name = {ii.name: ii for ii in (getattr(program, "interfaces", None) or [])}

    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — the interface walk below reads
    # each parent's name from its ref (`qualified_edge_name`), so nothing strips a
    # fused spelling any more; remove after a clean full-suite run.
    # def _bare(name: str) -> str:
    #     return name.split("<", 1)[0] if "<" in name else name

    def _bare_implements(cls) -> set[str]:
        # Each interface without its arguments (a qualifier kept, an instance whole).
        return {qualified_edge_name(i) for i in class_interface_refs(cls)}

    def _iface_extends_closure(iface_name: str) -> set[str]:
        """Transitive `EXTENDS` closure of an interface (interface →
        parent interface → …). Used to credit Cloneable that a class
        gains transitively by implementing an interface which itself
        EXTENDS Cloneable (e.g. `Dictionary EXTENDS Cloneable`)."""
        seen: set[str] = set()
        stack = [iface_name]
        while stack:
            nm = stack.pop()
            iface = interfaces_by_name.get(nm)
            if iface is None:
                continue
            # A LIST since 2026-09-14 (I.K.ii(a): one or more parents). The
            # `seen` guard already made this diamond-safe, so widening the walk
            # needed nothing else — `Dictionary EXTENDS Cloneable, Comparable`
            # credits Cloneable once however many paths reach it.
            for parent in interface_parent_refs(iface):
                base = qualified_edge_name(parent)
                if base not in seen:
                    seen.add(base)
                    stack.append(base)
        return seen

    def _cloneable_via_implemented_iface(cls) -> bool:
        """True when the class implements an interface that is — directly
        or transitively — `Cloneable`. This is the contract source the
        bare EXTENDS-chain walk (`_interfaces_inherited_from_parents`)
        misses: a HIDDEN impl like `ChainedHashDictionary IMPLEMENTS
        Dictionary[K,V,H]` is Cloneable because `Dictionary EXTENDS
        Cloneable`, with no need for a redundant explicit `Cloneable`
        (which would create an ambiguous double base in C++)."""
        for i in _bare_implements(cls):
            if i == "Cloneable" or "Cloneable" in _iface_extends_closure(i):
                return True
        return False

    chain_seen_whole: dict = {}  # class nid -> its EXTENDS walk reached the root

    def _interfaces_inherited_from_parents(cls) -> set[str]:
        """Walk the EXTENDS chain; return every interface name any
        ancestor declares directly. Stops at the first ancestor we
        can't resolve (cross-module classes whose dep program isn't
        loaded for this compilation unit fall through silently)."""
        seen: set[str] = set()
        # Each ancestor as a `(name, module)` key, resolved through the symbol
        # tables (Phase 8 of 11, step 6b) — a key, so its type arguments never
        # reach a lookup (the 2026-09-15 `Array<T>` miss cannot recur).
        ancestor_key = parent_key(cls, tables)
        visited: set = set()
        chain_seen_whole[cls.nid] = True
        while ancestor_key and ancestor_key not in visited:
            visited.add(ancestor_key)
            ancestor = tables.lookup_class(ancestor_key)
            if ancestor is None or classes_by_name.get(ancestor.name) is not ancestor:
                # Cross-module ancestor — fall through to the
                # symbol-table cloneable closure for the Cloneable
                # case, but we can't resolve other interfaces.
                if ancestor_key in cloneable_keys:
                    seen.add("Cloneable")
                if ancestor is None:
                    # Unresolved: the walk stopped short. A resolved one from another
                    # module is answered for Cloneable — all the clone checks ask —
                    # by the symbol tables' closure above.
                    chain_seen_whole[cls.nid] = False
                break
            seen |= _bare_implements(ancestor)
            ancestor_key = parent_key(ancestor, tables)
        return seen

    for c in program.classes:
        parent_ref = class_parent_ref(c)
        own_implements = _bare_implements(c)
        inherited_implements = _interfaces_inherited_from_parents(c)

        # Redundancy (E2038): own implements ∩ inherited implements ≠ ∅.
        redundant = own_implements & inherited_implements
        if redundant:
            iface = sorted(redundant)[0]
            if ces._ces:
                ces._ces.report_fatal(
                    2038, getattr(c, "source_file", "") or "", getattr(c, "line", 0) or 0, 0
                )
            raise ValueError(
                f"class '{c.name}' redeclares `IMPLEMENTS {iface}` "
                f"which is already provided by its parent "
                f"`{render_edge(parent_ref) if parent_ref is not None else ''}` (directly or transitively). Drop the "
                f"redundant `IMPLEMENTS {iface}` from `{c.name}` — "
                f"the contract is inherited automatically. "
                f"See ENVZN_CONSTITUTION.md §Memory Model > Inheritance."
            )

        # Forward (E2039): subclass of a Cloneable parent must declare
        # its own clone() method.
        # A PRIMITIVE is never a superclass, so it is never a "Cloneable
        # parent" either — but primitives ARE in `cloneable`, so
        # `CLASS MyClass EXTENDS int32` matched here and reported E2039
        # ("Cloneable subclass must declare its own clone()"), sending the
        # developer after a missing method instead of an impossible base. The
        # real diagnosis is E6089, which cannot be reached while this fires
        # first — report_fatal ends the pass. (2026-09-03.)
        if (
            parent_ref is not None
            and parent_key(c, tables) in cloneable_keys
            and not primitives.is_builtin_type_name(qualified_edge_name(parent_ref))
        ):
            has_clone = any(getattr(m, "name", None) == "clone" for m in (c.methods or []))
            if not has_clone:
                if ces._ces:
                    ces._ces.report_fatal(
                        2039, getattr(c, "source_file", "") or "", getattr(c, "line", 0) or 0, 0
                    )
                raise ValueError(
                    f"class '{c.name}' extends '{render_edge(parent_ref)}' which "
                    f"IMPLEMENTS Cloneable, but does not declare its "
                    f"own clone() method. Subclasses of a Cloneable "
                    f"parent must override clone() (AUTO or hand-"
                    f"written) so their added fields are copied — the "
                    f"inherited clone() copies only the parent's "
                    f"fields. "
                    f"See ENVZN_CONSTITUTION.md §Memory Model > Cloneable."
                )

        # Reverse: clone() override on a non-Cloneable class.
        has_clone_method = any(getattr(m, "name", None) == "clone" for m in (c.methods or []))
        # A PRIMITIVE's `clone()` is its own surface (I.D.v: `opaque`'s `clone()` is
        # its only copy), not the Cloneable contract — `opaque` stays Inoperative
        # and move-only, so its backing PRIMITIVE does not claim Cloneable.
        if (
            has_clone_method
            and not getattr(c, "is_primitive", False)
            and "Cloneable" not in own_implements
            and "Cloneable" not in inherited_implements
            and c.name not in cloneable
            and not _cloneable_via_implemented_iface(c)
        ):
            if ces._ces:
                ces._ces.report_fatal(
                    2068, getattr(c, "source_file", "") or "", getattr(c, "line", 0) or 0, 0
                )
            raise ValueError(
                f"class '{c.name}' declares a clone() method but does "
                f"not declare `IMPLEMENTS Cloneable` (and no parent "
                f"provides it). Add `IMPLEMENTS Cloneable` so the "
                f"contract is visible to call sites, or rename clone() "
                f"if it is unrelated to deep-copy. "
                f"See ENVZN_CONSTITUTION.md §Memory Model > Cloneable."
            )
        # The positive branch (Phase 9 of 11, step 4): the three checks passed over a
        # parent chain this walk saw whole.
        _ledger = getattr(program, "verdict_ledger", None)
        if (
            chain_seen_whole.get(getattr(c, "nid", None))
            and _ledger is not None
            and _ledger.has_entry(c)
        ):
            from compiler.analyze.acceptance.obligations import CLONE_DECLARATION_CONSISTENT
            from compiler.analyze.acceptance.proof import vouch

            vouch(program, c, CLONE_DECLARATION_CONSISTENT, "receiver")


# ── F7: implicit-self method-call resolution + Bug #24 INTERNAL access ──
# Extracted from module_driver.py (analyzer-pass / diagnostic-module
# split). These are the typed-VarRef-receiver validators; the
# expr_types-driven `diagnose_internal_access` above covers the richer
# receiver shapes.

_EV_KERNEL_FREE_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Phase 8.10 P1 (2026-05-26): legacy std::string helpers retired
        # (`ev_indexOf`, `ev_lastIndexOf`, `ev_startsWith`, `ev_endsWith`,
        # `ev_trim*`, `ev_toUpperCase`, `ev_toLowerCase`, `charAt`,
        # `appendChar`). The four-form `class String` (Phase 8.5) exposes
        # equivalent methods natively; whitelist entries removed.
        "ev_format",
        "ev_matches",
        "ev_capture",
        "ev_captureNamed",
        # Hash helpers
        "ev_hash_combine",
        # Array helpers (Bug #25 era — emitter-driven, retained for any
        # stale emitted artifacts that still reference them; pruned from
        # the active emit path during the kernel demagic).
        "ev_append",
        "ev_appendCopy",
        # STATUS constructors
        "STATUS_SUCCESS",
        "STATUS_FAILURE",
        "STATUS_PARTIAL",
    }
)


# ── E6065: method-existence on an explicitly-typed receiver ───────────────
# The explicit-receiver analog of F7's `_validate_self_method_calls`:
# expr_types-driven, so it covers `recv->method()` for any receiver shape
# (typed local, param, field, chained call result), not just implicit self.

# Built-in receiver type names whose method surface is NOT modeled as a
# walkable ClassDecl — String / Binary live as four-form primitives and
# resolve their methods in the emitter. `_resolve_method_return_type` in
# expr_typing.py carries the matching special-cases. Calls on these are
# skipped rather than risk a false positive.
_BUILTIN_RECEIVER_SKIP: "frozenset[str]" = frozenset(
    {
        "String",
        "Binary",
        "opaque",
        "dynamic",
    }
)


def _extends_targets(decl) -> list:
    """EXTENDS targets as a list of names (a qualifier kept, arguments dropped, an
    instance whole), read from the edge refs: an interface's one or more parents
    (I.K.ii(a)), a class's one."""
    return [qualified_edge_name(parent) for parent in parent_refs(decl)]


def _bare_type_name(raw: str) -> str:
    """Bare type name from a TypeRef name or an EXTENDS string that may
    be module-qualified (`mod::Name`), templated (`Name<T>` / `Name[T]`),
    or carry an `OF T` generic tail."""
    if template_names.is_instance_name(raw):
        return raw  # M1 (§6.3.1): an instance keeps its whole name — declaration_key
    s = raw.split("::")[-1]
    for sep in ("<", "[", " "):
        s = s.split(sep, 1)[0]
    return s.strip()


def _resolve_type_method_names(name: str, lookup, index=None) -> "set[str] | None":
    """Every method name callable on a receiver typed `name` — the type's
    own methods unioned up its EXTENDS chain (class parents or parent
    interfaces). `lookup(bare)` resolves a bare type name to its decl.
    Returns None when any link in the chain can't be resolved
    (cross-module ancestor whose dep isn't loaded, etc.), signalling the
    caller to skip the check rather than risk a false positive."""
    names: set[str] = set()
    seen: set[str] = set()
    # A WORKLIST, not a cursor: an interface may EXTENDS several parents
    # (I.K.ii(a), 2026-09-14), so the ancestor set is a DAG. `seen` already
    # guarded cycles and now also collapses the diamond.
    _todo: list = []
    current: "str | None" = name
    while current:
        bare = _bare_type_name(current)
        if not bare or bare in seen:
            break
        seen.add(bare)
        # `System` is a real `SINGLETON CLASS System` (System.ev) — resolve it
        # through its actual class→method relationship like any other class,
        # not a hand-maintained list (which had drifted: it claimed log/print/
        # logError/readLine that the real class doesn't declare, so the analyzer
        # passed `System->log()` that build_ir then couldn't lower — Bug #200).
        decl = lookup(bare)
        # M5: the universal callee index is the second source. `lookup` only
        # sees decls this module loaded, which is why String / Binary / opaque /
        # dynamic had to be skip-listed wholesale — their surfaces were not
        # modelled here. The index carries kernel classes, PRIMITIVE blocks and
        # dependencies, so those receivers now have a real answer instead of a
        # blanket pass, and `_BUILTIN_RECEIVER_SKIP` loses its reason to exist.
        idx_names = set((index or {}).get(bare, {}) or {})
        if decl is None:
            # Unknown to both — the ancestor chain is genuinely unresolvable and
            # declining is still right. Known to the index alone — answer from it.
            return (names | idx_names) if idx_names else None
        names |= idx_names
        for m in getattr(decl, "methods", None) or []:
            mn = getattr(m, "name", None)
            if mn:
                names.add(mn)
        # EVERY parent, not the first. An interface may EXTENDS several
        # (I.K.ii(a), 2026-09-14), and a method inherited from ANY of them is
        # visible on the receiver — following one parent would make E6065
        # reject a call that is perfectly legal through another.
        _todo.extend(_extends_targets(decl))
        current = _todo.pop(0) if _todo else None
    return names


def _report_type_name_not_value(c, holder, program, recv, member: str, is_call: bool) -> None:
    """E6093 (gh #314) — a bare CLASS name used as a value receiver. Envzn has
    no class-level storage, so `Widget.size` / `Widget->get()` name nothing;
    without this the type name reached clang as `Widget->size`."""
    _src = getattr(c, "source_file", "") or getattr(program, "source_file", "") or ""
    _line = getattr(recv, "line", 0) or getattr(holder, "line", 0)
    form = f"->{member}()" if is_call else f".{member}"
    detail = (
        f"`{recv.name}` is a class, not a value — Envzn has no "
        f"class-level storage; create an instance "
        f"(`{recv.name} w := CREATE {recv.name}(...)`) and write "
        f"`w{form}`"
    )
    if ces._ces:
        ces._ces.report_fatal(6093, _src, _line, 0, detail=detail, at=recv)
    raise ValueError(f"E6093: {detail}")


def _class_constant_names(name: str, tables, qualifier: "str | None" = None) -> set:
    """CONSTANT field names on class `name` (that module's when `qualifier` is
    set) and its EXTENDS ancestors — `Widget.MAX` is legal (a compile-time
    constant), so E6093 exempts it. Each ancestor is a `(name, module)` key, read
    through `constants_of` (Phase 8 of 11, step 6b)."""
    if not hasattr(tables, "constants_of"):
        return set()
    out: set = set(tables.constants_of(name, qualifier).keys())
    h = getattr(tables, "hierarchy", None)
    own = (name, qualifier) if qualifier else name
    for ancestor_name, ancestor_module in h.class_ancestors(own) if h is not None else []:
        out |= set(tables.constants_of(ancestor_name, ancestor_module).keys())
    return out


def diagnose_method_existence(program: "Program", index=None) -> None:
    """E6065. Reject `var->method(...)` when `method` is not declared on
    the receiver variable's resolved class/interface, nor inherited from
    any ancestor in its EXTENDS chain.

    Motivating case: `iter->next()` where `iter` is typed `Iterator OF T`
    but `next()` is declared on the `ReferenceIterator` sub-interface,
    not on `Iterator` itself — previously slipped past the analyzer
    (`expr_typing` returns its permissive UNKNOWN_TYPE for the call) and
    surfaced only as a clang E9028.

    MVP scope: plain `VarRef` receivers only — typed locals, parameters,
    captured class fields referenced bare. FieldAccess / chained-call /
    indexed receivers are deliberately skipped: the `{T}` / `{K:V}` /
    `T[]` storage-shorthand fields (e.g. `Set.data`) expose a C++ stdlib
    method surface (`insert` / `count` / `erase`) that is not modeled as
    Envzn methods, and `_substitute_type_params` drops the `is_storage`
    marker when a parametric field type is read — so a FieldAccess
    receiver can't be safely distinguished from a real handle here.
    Restricting to VarRef sidesteps that entirely while still covering
    the motivating bug (the Iterator consumers all declare a typed local
    `iter`). Mirrors the typed-VarRef MVP scoping of F7 /
    `_validate_internal_access`.

    Otherwise deliberately conservative — fires only when the receiver
    resolves to a fully-known class or interface whose entire ancestor
    chain is resolvable. Any unresolved link (cross-module ancestor,
    built-in / opaque / array / storage receiver, type-parameter
    receiver) skips the call, so the pass never produces a false
    positive. Self receivers are skipped: implicit-self calls are F7's
    (`_validate_self_method_calls`) territory. No-op in single-file mode
    (no expr_types / symbols)."""
    # M1 side-table: the universal callee index (may be None off-pipeline).
    _callee_index = getattr(program, "callee_index", None)
    expr_types = getattr(program, "expr_types", None) or {}
    tables = getattr(program, "symbols", None)
    if not expr_types or tables is None:
        return
    # Each receiver's resolved type (Phase 8 of 11, step 9).
    resolved_types = ensure_expression_types_resolved(
        program, index_for(program, index, getattr(program, "source_file", "") or "")
    )
    # Local declarations shadow same-named dep / kernel declarations — a
    # module may define its own `Box` or `DynamicString`. Resolve
    # local-first, falling back to the cross-module symbol table.
    local_classes = {c.name: c for c in program.classes}
    local_interfaces = {i.name: i for i in program.interfaces}

    def _lookup(bare: str, qualifier: "str | None" = None):
        """The class or interface a receiver VarRef names: that module's when
        qualified (Phase 8 of 11, step 6b), else local-first."""
        if qualifier:
            return tables.lookup_class((bare, qualifier)) or tables.lookup_interface(
                (bare, qualifier)
            )
        return (
            local_classes.get(bare)
            or local_interfaces.get(bare)
            or tables.lookup_class(bare)
            or tables.lookup_interface(bare)
        )

    # Per-method recovery (Bug #98 follow-up) — wrap each method's
    # call-site walk so one bad receiver doesn't hide errors in
    # sibling methods.
    from compiler.common.ces import RecoverableError

    _bodies = executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    )
    for c in program.classes:
        # Every executable body of the class off the node index (Phase 7 step
        # 5): METHOD, INIT, CONVERSIONS operator and CLEANUP. The list this
        # replaces stopped at INIT + METHOD. `holder` is the owner (the class
        # itself for CLEANUP); the walk runs over the body.
        bodies = [(member_name(c, h), h, b) for h, cls_, b in _bodies if cls_ is c]
        for via_method, holder, body in bodies:
            try:
                for mc in _iter_method_calls(body):
                    # Plain VarRef receivers only — a typed local/param, or a bare
                    # singleton/namespace class name used as a static receiver.
                    if not isinstance(mc.obj, VarRef):
                        continue
                    # `SUPER->method(...)` (Bug #331 follow-up): the receiver is the
                    # SUPER pseudo-var, which carries no expr_types entry. Resolve it to
                    # the enclosing class's DIRECT parent and run the same existence
                    # check against the parent's EXTENDS chain — so a non-existent
                    # parent method is rejected here (E6065) rather than reaching emit.
                    if mc.obj.name == "__super__":
                        parent = parent_name(c)
                        if not parent:
                            continue
                        name = _bare_type_name(parent)
                        kind = "class"
                        methods = _resolve_type_method_names(name, _lookup, _callee_index)
                        if methods is None or mc.method in methods:
                            continue
                        _src = (
                            getattr(c, "source_file", "")
                            or getattr(program, "source_file", "")
                            or ""
                        )
                        _line = getattr(mc.obj, "line", 0) or getattr(holder, "line", 0)
                        if ces._ces:
                            # `mc` is the call whose method does not resolve.
                            ces._ces.report_fatal(
                                6065, file_of(mc) or _src, _line, getattr(mc, "col", 0) or 0, at=mc
                            )
                        raise ValueError(
                            f"E6065: method `{mc.method}(...)` is not declared on "
                            f"parent class `{name}` — reached via SUPER — nor inherited "
                            f"from any ancestor in its EXTENDS chain (at {c.name}."
                            f"{via_method}). See ENVZN_CONSTITUTION.md §Interfaces."
                        )
                    # Bug #200: a bare singleton / namespace receiver is a STATIC
                    # call — expr_types has no value type for it, so it fell through
                    # to a raw build_ir IrBuildError. Detect it the way
                    # build_ir._static_call_owner does — a VarRef whose name
                    # resolves to a class flagged `is_singleton` / `is_namespace`.
                    # Detection is fully generic (any dev-declared singleton, not a
                    # hardcoded set); the legacy compiler-inlined `System` (which is
                    # not a walkable ClassDecl) is backstopped by the emitter
                    # catch-all rather than special-cased here.
                    _sdecl = _lookup(mc.obj.name, mc.obj.qualifier)
                    _is_singleton_recv = _sdecl is not None and (
                        getattr(_sdecl, "is_singleton", False)
                        or getattr(_sdecl, "is_namespace", False)
                    )
                    if _is_singleton_recv:
                        name = mc.obj.qualified_name
                        kind = "singleton"
                    else:
                        if getattr(mc.obj, "nid", None) in tables.type_name_varrefs:
                            _report_type_name_not_value(
                                c, holder, program, mc.obj, mc.method, is_call=True
                            )
                        # The receiver's resolved type (Phase 8 of 11, step 9).
                        receiver = resolved_types.get(mc.obj.nid)
                        if receiver is None:
                            continue
                        # A receiver whose bare name a same-named local declaration
                        # shadows names a specific dep class — defer (conservative):
                        # the name-keyed method lookup below would read the local one.
                        if shadowing_module(
                            head_name(receiver) or "", head_module(receiver), tables
                        ):
                            continue
                        name = head_name(receiver) or ""
                        # Primitives / `_cxx*` reserved types are lowercase- or
                        # underscore-led; `?` is the unknown sentinel.
                        if not name or not name[0].isupper():
                            continue
                        # `is_storage` is a written-form fact the resolved type does
                        # not carry, so the TypeRef still answers it (reported, Phase 8
                        # step 9 — a ResolvedType field would change the EvIR schema).
                        written = type_by_nid(expr_types, mc.obj)
                        if is_array_like(receiver) or getattr(written, "is_storage", False):
                            # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
                            #   or getattr(recv_t, "is_brace", False)):
                            continue
                        kind = (
                            "interface"
                            if (
                                name in local_interfaces
                                or (name not in local_classes and tables.lookup_interface(name))
                            )
                            else "class"
                        )
                    methods = _resolve_type_method_names(name, _lookup, _callee_index)
                    if methods is None:
                        continue  # ancestor chain not fully resolvable — skip
                    if mc.method in methods:
                        continue
                    # Bug #149: report a real location instead of `:0:0`. The
                    # receiver is a VarRef (guarded above), so its parser-set
                    # `.line` is the call site; the file is the enclosing class's
                    # source. Mirrors the Bug #143 remedy on the move-checker.
                    _src = (
                        getattr(c, "source_file", "") or getattr(program, "source_file", "") or ""
                    )
                    _line = getattr(mc.obj, "line", 0) or getattr(holder, "line", 0)
                    if ces._ces:
                        # `mc` is the call whose method does not resolve.
                        ces._ces.report_fatal(
                            6065, file_of(mc) or _src, _line, getattr(mc, "col", 0) or 0, at=mc
                        )
                    raise ValueError(
                        f"E6065: method `{mc.method}(...)` is not declared on "
                        f"{kind} `{name}` — the receiver's static type — nor "
                        f"inherited from any ancestor in its EXTENDS chain "
                        f"(at {c.name}.{via_method}). If `{mc.method}` is "
                        f"declared on a sub-interface or subclass of `{name}`, "
                        f"retype the receiver to that type. "
                        f"See ENVZN_CONSTITUTION.md §Interfaces."
                    )
            except RecoverableError:
                pass


def _resolve_type_field_names(name: str, lookup) -> "set[str] | None":
    """Every DATA FIELD name declared on a receiver typed `name` — the class's
    own fields unioned up its EXTENDS chain. The field sibling of
    `_resolve_type_method_names`. Returns None when any link in the chain can't
    be resolved (skip rather than risk a false positive)."""
    names: set[str] = set()
    seen: set[str] = set()
    # A WORKLIST, not a cursor: an interface may EXTENDS several parents
    # (I.K.ii(a), 2026-09-14), so the ancestor set is a DAG. `seen` already
    # guarded cycles and now also collapses the diamond.
    _todo: list = []
    current: "str | None" = name
    while current:
        bare = _bare_type_name(current)
        if not bare or bare in seen:
            break
        seen.add(bare)
        decl = lookup(bare)
        if decl is None:
            return None
        for fld in getattr(decl, "fields", None) or []:
            fn = getattr(fld, "name", None)
            if fn:
                names.add(fn)
        # See the method walker above — every parent, or E6076 rejects a field
        # reachable through a parent this walk never visited.
        _todo.extend(_extends_targets(decl))
        current = _todo.pop(0) if _todo else None
    return names


# The value-class-backed primitives, by surface name, and the kernel class each
# one's fields and methods are declared on.
_VALUE_CLASS_BACKING: dict[str, str] = {
    "number": "Number",
    "complex": "Complex",
    "decimal128": "Decimal128",
}


def diagnose_field_existence(program: "Program", index=None) -> None:
    """E6076 (I.C.c.i — no phantom computed fields). Reject `.name` when `name`
    is not a declared data field of the receiver's resolved class, nor inherited
    up its EXTENDS chain. A quantity a class exposes through behaviour — a
    length / size / count computed from its contents — is a METHOD with no
    backing field, read `->name()`; the compiler synthesizes no computed field,
    so `.name` field-syntax on it is an error (never a silent method dispatch).

    Conservative, mirroring E6065: fires only on a plain `VarRef` receiver that
    resolves to a fully-known walkable CLASS. Skipped — their non-declared
    `.field` reads are MODELED builtins that `expr_typing` already resolves:
    a BUILTIN array (`.length`/`.capacity` off `_ValueArray`), storage-shorthand
    fields, `STATUS` (`.kind`/`.message`), an N-D array (`.rank`/`.count`), a
    value-class-backed primitive (`number`→`Number`), an interface handle, and
    any receiver whose type or ancestor chain can't be resolved. No-op in
    single-file mode (no expr_types / symbols)."""
    # M1 side-table: the universal callee index (may be None off-pipeline).
    _callee_index = getattr(program, "callee_index", None)
    expr_types = getattr(program, "expr_types", None) or {}
    tables = getattr(program, "symbols", None)
    if not expr_types or tables is None:
        return
    # Each receiver's resolved type (Phase 8 of 11, step 9).
    resolved_types = ensure_expression_types_resolved(
        program, index_for(program, index, getattr(program, "source_file", "") or "")
    )
    local_classes = {c.name: c for c in program.classes}
    local_interfaces = {i.name: i for i in program.interfaces}

    def _lookup(bare: str, qualifier: "str | None" = None):
        """The class or interface a receiver VarRef names: that module's when
        qualified (Phase 8 of 11, step 6b), else local-first."""
        if qualifier:
            return tables.lookup_class((bare, qualifier)) or tables.lookup_interface(
                (bare, qualifier)
            )
        return (
            local_classes.get(bare)
            or local_interfaces.get(bare)
            or tables.lookup_class(bare)
            or tables.lookup_interface(bare)
        )

    from compiler.common.ces import RecoverableError

    _bodies = executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    )
    for c in program.classes:
        # Every executable body of the class off the node index (Phase 7 step
        # 5): METHOD, INIT, CONVERSIONS operator and CLEANUP. The list this
        # replaces stopped at INIT + METHOD. `holder` is the owner (the class
        # itself for CLEANUP); the walk runs over the body.
        bodies = [(member_name(c, h), h, b) for h, cls_, b in _bodies if cls_ is c]
        for via_method, holder, body in bodies:
            try:
                for fa in _iter_field_accesses(body):
                    # Any receiver whose type resolves to a walkable class is checked
                    # (a local/param VarRef, a self- or chained-field `.ds.length`,
                    # etc.) — unlike E6065's VarRef-only method scope, a FieldAccess
                    # receiver is safe here because the type guards below (array /
                    # storage / brace / non-walkable) already exclude the shapes that
                    # confuse method resolution. A singleton/namespace bare-name
                    # receiver is a STATIC access, not a value with data fields — skip.
                    if isinstance(fa.obj, VarRef):
                        _sdecl = _lookup(fa.obj.name, fa.obj.qualifier)
                        if _sdecl is not None and (
                            getattr(_sdecl, "is_singleton", False)
                            or getattr(_sdecl, "is_namespace", False)
                        ):
                            continue
                        if getattr(fa.obj, "nid", None) in tables.type_name_varrefs:
                            if fa.field in _class_constant_names(
                                fa.obj.name, tables, fa.obj.qualifier
                            ):
                                continue
                            _report_type_name_not_value(
                                c, holder, program, fa.obj, fa.field, is_call=False
                            )
                    # The receiver's resolved type (Phase 8 of 11, step 9).
                    receiver = resolved_types.get(fa.obj.nid)
                    if receiver is None:
                        continue
                    # Shadowed by a same-named local declaration: defer, as the
                    # name-keyed field lookup below would read the local one.
                    if shadowing_module(head_name(receiver) or "", head_module(receiver), tables):
                        continue
                    name = head_name(receiver)
                    # A value-class-backed primitive is checked against its backing
                    # class, so `z.real` on a `complex` names the method (`->real()`)
                    # here instead of reaching the emitter as E9039.
                    name = _VALUE_CLASS_BACKING.get(name or "", name)
                    # Primitives / `_cxx*` are lowercase- or underscore-led; `?` is the
                    # unknown sentinel.
                    if not name or not name[0].isupper():
                        continue
                    # NB: _BUILTIN_RECEIVER_SKIP (which lists String) is the METHOD
                    # check's skip — String's C++ method surface isn't modeled. But
                    # String's FIELD surface IS (`.data`), and String/ByteBuffer/
                    # Dynamic* are exactly the phantom-`.length`/`.size` offenders we
                    # must catch, so it is deliberately NOT applied here. Genuinely
                    # field-less builtins (opaque/dynamic) are lowercase → skipped
                    # above; anything non-walkable → _resolve_type_field_names None.
                    # Skip every BUILTIN sequence receiver: a dynamic array (T[]),
                    # a fixed array (T[N] → fixed_dims), an SSO array, or an N-D
                    # array (`.rank`/`.count`) — their non-declared `.length`/
                    # `.capacity`/`.count`/`.rank` are modeled builtins (resolved in
                    # expr_typing / build_ir), not class fields, so they must not be
                    # flagged. Also skip storage-shorthand / brace receivers.
                    # `is_storage` is a written-form fact the resolved type does not
                    # carry; the TypeRef still answers it (reported, Phase 8 step 9).
                    written = type_by_nid(expr_types, fa.obj)
                    if is_array_like(receiver) or getattr(written, "is_storage", False):
                        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set (the `{T}` shorthand left in #16):
                        #   or getattr(recv_t, "is_brace", False)):
                        continue
                    # Interface handles declare no data fields (I.C.c); a field read
                    # on one is a different error class — skip.
                    if name in local_interfaces or (
                        name not in local_classes and tables.lookup_interface(name)
                    ):
                        continue
                    from compiler.common.resolved_type import TypeKind as _TK

                    fields: "set[str] | None"
                    if getattr(receiver, "kind", None) is _TK.ENUM:
                        # An enum carries one readable thing, its backing integer
                        # (`.value`, I.K.viii(a)); it has no fields and no methods.
                        fields = {"value"}
                    else:
                        fields = _resolve_type_field_names(name, _lookup)
                    if fields is None:
                        continue  # ancestor chain not fully resolvable — skip
                    if fa.field in fields:
                        continue
                    # Not a declared data field. Hint at the method form if one exists.
                    methods = _resolve_type_method_names(name, _lookup, _callee_index) or set()
                    _src = (
                        getattr(c, "source_file", "") or getattr(program, "source_file", "") or ""
                    )
                    # The FIELD ACCESS's own line first, not its object's: in a
                    # chain like `arr.items.length` the object is `arr.items` and
                    # begins a line earlier than the `.length` that is actually
                    # wrong. `holder` stays as the last resort for a node that
                    # carries no position at all.
                    _line = (
                        getattr(fa, "line", 0)
                        or getattr(fa.obj, "line", 0)
                        or getattr(holder, "line", 0)
                    )
                    # `detail` names the specific field + class + the method fix on
                    # its own line beneath the location, so the diagnostic reads
                    # concretely rather than only the generic catalog header.
                    if fa.field in methods:
                        detail = (
                            f"`.{fa.field}` is not a data field of `{name}` — "
                            f"`{fa.field}` is a method; read it `->{fa.field}()`"
                        )
                    else:
                        detail = (
                            f"`.{fa.field}` is not a data field of `{name}` — the "
                            f"compiler synthesizes no computed fields (I.C.c.i)"
                        )
                    if ces._ces:
                        # `at=fa` is the span protocol (#15 Phase 3): the node
                        # supplies the COLUMN and the source frame, which this site
                        # never did — it passed a literal `0` for col, so E6076
                        # rendered as a point at column 0 with no caret. The
                        # developer got the right sentence aimed at the start of the
                        # line instead of at the `.field` that is wrong, and
                        # `run_span_census.sh` CHECK A counted this among its
                        # `at=`-less reporter sites. `report_fatal` forwards `at=`
                        # for exactly this, and `span_of` never raises — an
                        # unpositioned node yields zeros and renders as the old
                        # point form — so adding it cannot regress any site.
                        ces._ces.report_fatal(6076, _src, _line, 0, detail=detail, at=fa)
                    raise ValueError(f"E6076: {detail} (at {c.name}.{via_method})")
            except RecoverableError:
                pass


def _validate_self_method_calls(
    program: "Program", dep_programs: "dict[str, Program] | None", index=None
) -> None:
    """F7 — reject implicit-self method calls that can't be resolved on the
    current class or any parent / implemented interface. This catches the
    legacy bare-identifier FFI pattern (`ev_net_tcp_connect(...)` etc.) at
    analyzer time and points the dev at `FOREIGN::` or a valid method.

    Permissive when the parent chain can't be fully resolved (e.g. parent
    class or interface lives in an un-parsed module) — in that case we skip
    the check for the whole class rather than risk a false positive."""
    deps = dep_programs or {}
    class_by_name_local = {c.name: c for c in program.classes}
    iface_by_name_local = {i.name: i for i in program.interfaces}
    # A bare TYPE constructor (`SPlain(1, 2)` — a STRUCT value-ctor) parses as an
    # implicit-self call with the type name as the "method", but it is NOT a self-
    # method: struct construction is a legal bare-name call form. Collect every
    # visible struct name (local declarations + the cross-module symbol table:
    # kernel + deps) so F7 skips them instead of flagging E6065. Without this, a
    # struct constructed inside a non-entry class was mis-reported as a missing
    # self-method — the entry class only escaped because an unresolvable kernel
    # interface (`IMPLEMENTS TaskStarter`) makes `_visible_methods` return None and
    # skips the whole class.
    _tables = getattr(program, "symbols", None)
    _struct_names = {s.name for s in getattr(program, "structs", []) or []}
    if _tables is not None:
        _struct_names |= set(getattr(_tables, "structs", {}) or {})

    def _lookup_class(qualified: str) -> "ClassDecl | None":
        if "::" in qualified:
            ns, _, name = qualified.partition("::")
            for c in deps.get(ns, Program([], [])).classes:
                if c.name == name:
                    return c
            return None
        return class_by_name_local.get(qualified)

    def _lookup_iface(qualified: str):
        if "::" in qualified:
            ns, _, name = qualified.partition("::")
            for i in deps.get(ns, Program([], [])).interfaces:
                if i.name == name:
                    return i
            return None
        return iface_by_name_local.get(qualified)

    def _written_parent(cls: "ClassDecl") -> "str | None":
        """The class's EXTENDS parent as `_lookup_class` keys it: `mod::Name` or
        the bare name (an instance whole), or None when it declares none."""
        parent = class_parent_ref(cls)
        return qualified_edge_name(parent) if parent is not None else None

    def _visible_methods(cls: "ClassDecl"):
        """All method names that may appear as an implicit-self call from
        inside `cls`. Returns None when the parent chain or an implemented
        interface can't be resolved — the caller then skips the check."""
        names: set[str] = {m.name for m in cls.methods}
        # Each hop by the parent's name as written (a qualifier kept, no arguments).
        parent = _written_parent(cls)
        seen: set[str] = set()
        while parent and parent not in seen:
            seen.add(parent)
            p = _lookup_class(parent)
            if p is None:
                return None
            names |= {m.name for m in p.methods}
            parent = _written_parent(p)
        for impl in class_interface_refs(cls):
            iface = _lookup_iface(qualified_edge_name(impl))
            if iface is None:
                return None
            names |= {m.name for m in iface.methods}
        return names

    _bodies = executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    )
    for c in program.classes:
        visible = _visible_methods(c)
        if visible is None:
            continue
        # Iterate per method/INIT holder (same holder set as
        # `diagnose_method_existence`) so a LAMBDA-typed parameter invoked in a
        # body — `f(x)` where `f` is that holder's LAMBDA param — is recognized
        # as a lambda call, not a missing self-method (Bug #59 / I.F.v). The
        # typing side already does this (`_lambda_param_names`); F7 lacked the
        # matching guard, so a *defined-and-invoked* lambda param drew a spurious
        # E6065 in any class not accidentally skipped above by an unresolved
        # (templated) interface.
        # Every executable body off the node index (Phase 7 step 5) — the list
        # this replaces stopped at INIT + METHOD.
        for holder, body in [(h, b) for h, cls_, b in _bodies if cls_ is c]:
            lam_params = {
                p.name
                for p in owner_params(holder)
                if getattr(getattr(p, "type", None), "name", None) == "LAMBDA"
            }

            def _bare_call_resolves(name: str) -> bool:
                """A bare implicit-self / free-function call `name(...)` is legal
                when it resolves to a visible method (self / parent / interface),
                a LAMBDA parameter of this holder, a STRUCT constructor (a type
                name, not a method), or an ENVZN kernel free function (resolved at
                C++ level via `using namespace ENVZN;`)."""
                return (
                    name in visible  # noqa: B023 — called only within this iteration
                    or name in lam_params  # noqa: B023 — called only within this iteration
                    or name in _struct_names
                    or name in _EV_KERNEL_FREE_FUNCTIONS
                )

            def _raise_unresolved(name: str, line: int, node=None) -> None:
                if ces._ces:
                    # `node` is the implicit-self call. Optional so the one
                    # caller that has no node still reports as before.
                    ces._ces.report_fatal(
                        6065,
                        (file_of(node) if node is not None else "")
                        or getattr(c, "source_file", "")  # noqa: B023 — called only within this iteration
                        or "",
                        line or 0,
                        (getattr(node, "col", 0) or 0) if node is not None else 0,
                        at=node,
                    )
                raise ValueError(
                    f"E6065: class '{c.name}': implicit-self call `{name}(...)` "  # noqa: B023 — called only within this iteration
                    f"does not resolve to a method on '{c.name}' or any parent "  # noqa: B023 — called only within this iteration
                    f"class / implemented interface, a STRUCT constructor, nor an "
                    f"ENVZN kernel helper. Options: "
                    f"(1) check for a typo; "
                    f"(2) if it's a C/C++ function, declare `FOREIGN "
                    f"{name}(...)` at the top of the .ev file and call it "
                    f"as `FOREIGN::{name}(...)` (requires "
                    f'`"allows-foreign": true` in <ModuleName>.json); '
                    f"(3) if it's a method on another class, get a handle from "
                    f"`CREATE` and call `handle->{name}(...)`. "
                    f"See ENVZN_CONSTITUTION.md §17 Name Resolution and §17 FOREIGN."
                )

            # Expression-position implicit-self calls (`x := foo(...)`).
            for mc in _iter_method_calls(body):
                if not isinstance(mc.obj, SelfRef):
                    continue
                if _bare_call_resolves(mc.method):
                    continue
                _raise_unresolved(mc.method, getattr(mc, "line", 0), node=mc)
            # Statement-position bare calls (`foo(...)` discarded) are covered by
            # the loop ABOVE: they now parse to the same `MethodCallExpr(SelfRef,
            # ...)` node as the expression form, so one rule serves both. The
            # separate CallStmt walk that used to live here is gone with the node.


def _validate_internal_access(
    program: "Program", module_name: str, dep_programs: "dict[str, Program] | None", index=None
) -> None:
    """Bug #24 — reject cross-module access of INTERNAL fields and methods.

    For each method body, walks every FieldAccess (`obj.field`) and
    MethodCallExpr (`obj->method()`) whose receiver is a typed VarRef. If the
    receiver's type is a class declared in another module and the accessed
    member is marked INTERNAL, the access is rejected with a §17-anchored
    diagnostic.

    MVP scope: typed VarRef receivers only (parameters, class fields, local
    var decls). Chained accesses (`a.b.c`) and complex receivers (call
    results, indexing) fall through to the C++ "no such member" error from
    headers omission. Same-module access is always allowed; SELF/this access
    is same-module by definition and skipped.
    """
    deps = dep_programs or {}
    if not deps:
        return  # nothing cross-module to validate

    # Build a per-(namespace, class_name) lookup for dep classes.
    dep_class: dict[tuple[str, str], "ClassDecl"] = {}
    for ns, dp in deps.items():
        for c in dp.classes:
            dep_class[(ns, c.name)] = c

    def _check(
        ns: str,
        class_name: str,
        member: str,
        kind: str,
        via_class: str,
        via_method: str,
        src: str = "",
        line: int = 0,
    ) -> None:
        if ns == module_name:
            return  # same module, no INTERNAL barrier
        cls = dep_class.get((ns, class_name))
        if cls is None:
            return  # unresolved (dep parsing variance) — defer to headers omission
        sep = "->" if kind == "method" else "."
        members = cls.methods if kind == "method" else cls.fields
        member_attr = "name"
        for mb in members:
            if getattr(mb, member_attr) == member and getattr(mb, "is_internal", False):
                if ces._ces:
                    ces._ces.report_fatal(6034, src, line, 0)
                raise ValueError(
                    f"`{class_name}{sep}{member}` is INTERNAL — accessible only "
                    f"within the {ns} module, not from {module_name} "
                    f"(at {via_class}.{via_method}). "
                    f"See ENVZN_CONSTITUTION.md §17 Visibility."
                )

    # Every executable body off the node index (Phase 7 step 5) — the loop
    # this replaces walked METHOD bodies only, so INIT, CONVERSIONS operators
    # and CLEANUP could reach a dependency's INTERNAL member unchecked.
    for m, c, body in executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    ):
        # Build var_type map: class fields + params + local VarDecls.
        # Loop/match-introduced binds are not tracked (out of MVP scope).
        var_types: dict[str, "TypeRef"] = {}
        for f in c.fields:
            var_types[f.name] = f.type
        for p in owner_params(m):
            var_types[p.name] = p.type
        for vd in _iter_vardecls(body):
            if vd.type is not None:
                var_types[vd.name] = vd.type

        # Field-access checks
        for fa in _iter_field_accesses(body):
            if not isinstance(fa.obj, VarRef):
                continue
            vt = var_types.get(fa.obj.name)
            if vt is None or vt.namespace is None or vt.is_array:
                continue
            _check(
                vt.namespace,
                vt.name,
                fa.field,
                "field",
                c.name,
                member_name(c, m),
                getattr(c, "source_file", "") or "",
                getattr(fa, "line", 0) or 0,
            )

        # Method-call checks
        for mc in _iter_method_calls(body):
            if not isinstance(mc.obj, VarRef):
                continue
            vt = var_types.get(mc.obj.name)
            if vt is None or vt.namespace is None or vt.is_array:
                continue
            _check(
                vt.namespace,
                vt.name,
                mc.method,
                "method",
                c.name,
                member_name(c, m),
                getattr(c, "source_file", "") or "",
                getattr(mc, "line", 0) or 0,
            )


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walkers the receiver checks used before
# the node index (Phase 7 step 5): INTERNAL read/write (E6009/E6034, gh #196), and the
# INIT+METHOD body lists of method/field existence and implicit-self calls. Replaced by
# `control_flow_scope.owned` / `executable_bodies`; remove after a clean full-suite run.
# from compiler.common.ces import RecoverableError
# for c in program.classes:
#     all_inits = []
#     if c.init is not None:
#         all_inits.append(c.init)
#     all_inits.extend(getattr(c, "extra_inits", []) or [])
#     for ii in all_inits:
#         try:
#             _walk_for_internal(ii.body, expr_types, tables, current_module,
#                                 c.name, "INIT")
#         except RecoverableError:
#             pass
#     for m in c.methods:
#         try:
#             _walk_for_internal(m.body, expr_types, tables, current_module,
#                                 c.name, m.name)
#         except RecoverableError:
#             pass
#         # gh #196/#205 — the WRITE side. Seeded with the method's params so
#         # `p._field = x` on a parameter resolves; locals are picked up as
#         # their declarations are walked.
#         try:
#             _seed = {getattr(pm, "name", None): getattr(pm, "type", None)
#                      for pm in (getattr(m, "params", None) or [])}
#             _walk_assign_targets(m.body, tables, current_module,
#                                  c.name, m.name, _seed)
#         except RecoverableError:
#             pass
#
# def _walk_assign_targets(stmts, tables, current_module, via_class, via_method,
#                          locals_) -> None:
#     """Walk a body, tracking local declarations, checking assignment targets."""
#     for s in stmts:
#         if isinstance(s, VarDecl):
#             locals_[s.name] = getattr(s, "type", None)
#         elif isinstance(s, AssignStmt):
#             _check_assign_visibility(s, tables, current_module, via_class,
#                                      via_method, locals_)
#         # Nested blocks: a write inside an IF body is the same violation. The
#         # names are enumerated rather than discovered so this stays predictable;
#         # a missed block costs a MISSED diagnostic, never a false one.
#         for attr in ("body", "else_body", "none_body", "finally_body",
#                      "then_body"):
#             blk = getattr(s, attr, None)
#             if isinstance(blk, list):
#                 _walk_assign_targets(blk, tables, current_module, via_class,
#                                      via_method, dict(locals_))
#         for attr in ("if_clause", "elif_clauses", "when_clauses",
#                      "catch_clauses", "arms"):
#             cl = getattr(s, attr, None)
#             if cl is None:
#                 continue
#             for c in (cl if isinstance(cl, list) else [cl]):
#                 blk = getattr(c, "body", None)
#                 if isinstance(blk, list):
#                     _walk_assign_targets(blk, tables, current_module, via_class,
#                                          via_method, dict(locals_))
#
# def _walk_for_internal(stmts, expr_types, tables, current_module,
#                         via_class, via_method) -> None:
#     for s in stmts:
#         _stmt_walk_for_internal(s, expr_types, tables, current_module,
#                                   via_class, via_method)
#
# def _stmt_walk_for_internal(stmt, expr_types, tables, current_module,
#                               via_class, via_method) -> None:
#     """Recurse through a single statement; visit every embedded expr."""
#     for attr in ("expr", "init", "cond", "from_expr", "to_expr", "step",
#                  "iterable", "rhs", "scrutinee", "message"):
#         e = getattr(stmt, attr, None)
#         if e is not None and not isinstance(e, list):
#             _expr_walk_for_internal(e, expr_types, tables, current_module,
#                                        via_class, via_method)
#     for attr in ("args", "values", "exprs"):
#         items = getattr(stmt, attr, None)
#         if items:
#             for e in items:
#                 _expr_walk_for_internal(e, expr_types, tables,
#                                            current_module, via_class,
#                                            via_method)
#     for attr in ("body", "else_body", "none_body", "finally_body"):
#         block = getattr(stmt, attr, None)
#         if isinstance(block, list):
#             _walk_for_internal(block, expr_types, tables, current_module,
#                                   via_class, via_method)
#     for attr in ("if_clause",):
#         clause = getattr(stmt, attr, None)
#         if clause is not None:
#             cond = getattr(clause, "cond", None)
#             if cond is not None:
#                 _expr_walk_for_internal(cond, expr_types, tables,
#                                            current_module, via_class,
#                                            via_method)
#             inner = getattr(clause, "body", None)
#             if inner:
#                 _walk_for_internal(inner, expr_types, tables,
#                                       current_module, via_class, via_method)
#     for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#         clauses = getattr(stmt, attr, None)
#         if clauses:
#             for cl in clauses:
#                 cond = getattr(cl, "cond", None)
#                 if cond is not None:
#                     _expr_walk_for_internal(cond, expr_types, tables,
#                                                current_module, via_class,
#                                                via_method)
#                 inner = getattr(cl, "body", None)
#                 if inner:
#                     _walk_for_internal(inner, expr_types, tables,
#                                           current_module, via_class,
#                                           via_method)
#
# def _expr_walk_for_internal(expr, expr_types, tables, current_module,
#                               via_class, via_method) -> None:
#     """Recurse into an expression tree; check every FieldAccess and
#     MethodCallExpr for cross-module INTERNAL access."""
#     if expr is None:
#         return
#     if isinstance(expr, FieldAccess):
#         # Skip self-field accesses — same-module by construction.
#         if not isinstance(expr.obj, SelfRef):
#             recv_t = type_by_nid(expr_types, expr.obj)
#             _check_read_unknown_struct_field(recv_t, expr.field, tables,
#                                              via_class, via_method, expr)
#             _check_internal(recv_t, expr.field, "field", tables,
#                               current_module, via_class, via_method, expr)
#         _expr_walk_for_internal(expr.obj, expr_types, tables,
#                                    current_module, via_class, via_method)
#         return
#     if isinstance(expr, MethodCallExpr):
#         if not isinstance(expr.obj, SelfRef):
#             recv_t = type_by_nid(expr_types, expr.obj)
#             _check_internal(recv_t, expr.method, "method", tables,
#                               current_module, via_class, via_method, expr)
#         _expr_walk_for_internal(expr.obj, expr_types, tables,
#                                    current_module, via_class, via_method)
#         for a in (expr.args or []):
#             _expr_walk_for_internal(a, expr_types, tables,
#                                        current_module, via_class, via_method)
#         return
#     # Recurse into common child-bearing nodes.
#     for attr in ("obj", "expr", "left", "right", "index"):
#         child = getattr(expr, attr, None)
#         if child is not None:
#             _expr_walk_for_internal(child, expr_types, tables,
#                                        current_module, via_class, via_method)
#     for attr in ("args", "elements"):
#         items = getattr(expr, attr, None)
#         if items:
#             for e in items:
#                 _expr_walk_for_internal(e, expr_types, tables,
#                                            current_module, via_class,
#                                            via_method)
#
# bodies: "list[tuple[str, object]]" = []
# if c.init is not None:
#     bodies.append(("INIT", c.init))
# bodies.extend(("INIT", ii) for ii in (getattr(c, "extra_inits", []) or []))
# bodies.extend((m.name, m) for m in c.methods)
# for via_method, holder in bodies:
#
# bodies: list = []
# if c.init is not None:
#     bodies.append(c.init)
# bodies.extend(getattr(c, "extra_inits", []) or [])
# bodies.extend(c.methods)
# for holder in bodies:
#     lam_params = {
#         p.name for p in (getattr(holder, "params", []) or [])
#
# (xmodule INTERNAL, E6034) the METHOD-only head of the loop, before `executable_bodies`:
# for c in program.classes:
#     for m in c.methods:
#         # Build var_type map: class fields + method params + local VarDecls.
#         # Loop/match-introduced binds are not tracked (out of MVP scope).
#         var_types: dict[str, "TypeRef"] = {}
#         for f in c.fields:
#             var_types[f.name] = f.type
#         for p in m.params:
#             var_types[p.name] = p.type
#         for vd in _iter_vardecls(m.body):
#             if vd.type is not None:
#                 var_types[vd.name] = vd.type
