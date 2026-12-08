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
#   The typing side-table (`program.expr_types`) resolves the receiver class at every
#   FieldAccess / MethodCallExpr / IndexExpr; this file collects the
#   diagnostics that become practical once that information is available:
#   cross-module INTERNAL access (L-7), Cloneable inheritance enforcement
#   (L-14), receiver-class-aware Condition-3 dispatch for the structural
#   REFERENCE validator (L-10.2), and method-existence checks on explicitly-
#   typed receivers (E6065). Also hosts the legacy typed-VarRef F7
#   implicit-self and INTERNAL-access validators retained for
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
#   `(class_name, method_name) → True` registry consumed by the
#   structural REFERENCE validator (L-10.2) — also seeds the implicit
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
#     _check_member_read, _assign_target_class, _check_assign_visibility,
#     _check_read_unknown_struct_field, _check_inherited_access,
#     _check_member_owner     — the per-site checks, off the node index
#     _lookup_record, _field_owner, _method_owner, _owner_module,
#     _protected_method_owner, _is_class_or_subclass, _is_array_type — lookups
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
#     _extends_targets(decl)
#     _bare_type_name(raw)
#     _resolve_type_method_names(name, lookup)
#     _report_type_name_not_value, _class_constant_names
#     diagnose_method_existence(program)
#     _resolve_type_field_names(name, lookup)
#     diagnose_field_existence(program)
#
#   F7 — legacy typed-VarRef validators
#     _validate_self_method_calls(program, dep_programs)
#     _validate_internal_access(program, module_name, dep_programs)
#
#   Module constants
#     _SYSTEM_METHODS / _EV_KERNEL_FREE_FUNCTIONS / _BUILTIN_RECEIVER_SKIP
# ─────────────────────────────────────────────────────────────────────────────
"""Receiver-aware analyzer diagnostics.

Now that `program.expr_types` resolves the receiver class at every
FieldAccess / MethodCallExpr / IndexExpr, three independent checks become
practical with one walk:

  L-7  — cross-module INTERNAL access. The pre-existing
         `_validate_internal_access` (below) only handled
         typed-VarRef receivers; this version walks every FieldAccess /
         MethodCallExpr regardless of receiver shape and reads the
         receiver's class from `expr_types`. Chained accesses
         (`a.b.c.someInternal()`), loop binds, match binds, indexed
         receivers, and call-result receivers are all covered.

  L-10.2 — receiver-class-aware Condition-3 dispatch. The
           structural REFERENCE validator currently uses a flat set of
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

from compiler.analyze.control_flow_scope import (
    executable_bodies,
    index_for,
    member_name,
    owned,
    owner_params,
    visible_locals,
)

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
    """Does:    checks visibility and existence at every member read and every member write in
             every executable body (L-7): PRIVATE, PROTECTED and cross-module INTERNAL
             members, unknown STRUCT fields, and array-surface writes.
    When:    the analyzer pipeline's `internal_access_receiver` pass (pipeline_definition);
             tests/test_internal_class_access.py, tests/test_templates_home_module.py.
    Expects: program: the analyzed Program, with `expr_types` and `symbols`. index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the program's expression types, through ensure_expression_types_resolved.
    Fails:   does nothing with no `expr_types` or no symbol tables (single-file mode). After
             one report in a body, the rest of that body is skipped: per-body
             recovery.
    Errors:  none of its own; E6009, E6034, E6084, E6085, E6086, E6088, E6095 and E6096
             are reported fatal by the helpers, so the build fails; each RecoverableError is
             caught here and SystemExit at the --max-errors cap propagates.

    The receiver's class comes from its resolved type, so chained (`a.b.c.someInternal()`),
    loop-bound, match-bound, indexed and call-result receivers are all covered, beyond the
    typed-VarRef-only _validate_internal_access, which still runs. Reads and writes come off
    the shared node index: the walks this replaced missed lambdas, VALUE
    MATCH arms and most expression kinds, and judged writes in METHOD bodies alone, so
    `p._length = 100000`, a forged length, went unchecked in an INIT, a CONVERSIONS
    operator or CLEANUP. An instance's body belongs to its template's home module (D-a).
    """
    expr_types = getattr(program, "expr_types", None) or {}
    tables = getattr(program, "symbols", None)
    if not expr_types or tables is None:
        return
    current_module = tables.current_module
    # Per-method recovery — see expr_diagnostics for the rationale.
    from compiler.common.ces import RecoverableError

    index = index_for(program, index, getattr(program, "source_file", "") or "")
    # Each receiver's resolved type, read in place of its TypeRef.
    resolved_types = ensure_expression_types_resolved(program, index)
    # Every member read and every assignment in every executable body, off the
    # shared node index. The walks this replaces visited INIT
    # and METHOD bodies for reads (through a list of statement and expression
    # fields that missed lambdas, VALUE MATCH arms and most expression kinds)
    # and METHOD bodies alone for writes — so `p._length = 100000`, a forged
    # length, was unchecked in an INIT, a CONVERSIONS operator or CLEANUP. One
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
    """Does:    checks one `obj.field` or `obj->method()` read for visibility and existence.
    When:    diagnose_internal_access, for each FieldAccess and MethodCallExpr.
    Expects: expr: the read. resolved_types: node id -> ResolvedType (the program's
             `expr_resolved_types`). tables: the symbol tables. current_module: the reading
             module. via_class, via_method: the class and member doing the read.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own: a SELF read goes to _check_member_owner (E6009 / E6088 /
             E6034); any other read to _check_read_unknown_struct_field (E6086, fields only)
             and _check_internal (E6009 / E6034 / E6088 / E6095 / E6096).

    A SELF receiver may use its own class's members and its ancestors' PROTECTED ones; what it
    may not use is an ancestor's PRIVATE member, or an INTERNAL member of an ancestor
    declared in another module. C++ access control does not refuse the first once lens
    lowering removes the C++ classes, and nothing else refuses the second, so this check does.
    """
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


# ── WRITE-SIDE VISIBILITY ───────────────────────────────────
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
# `sv._length = 2000000` would otherwise end in a SIGBUS.
#
# This walk is deliberately SEPARATE from `_stmt_walk_for_internal` rather than
# threading a scope through it: that walker carries hard-won E6009
# false-positive rules (skip generics / arrays / unresolved), and a security fix
# should not risk them. It resolves only what it needs — the base name's class —
# and stays silent whenever it cannot.
def _assign_target_class(
    base_name: "str | None", locals_: dict, tables, via_class: str
) -> "str | None":
    """Does:    names the class an assignment's base name refers to.
    When:    _check_assign_visibility, before walking the written chain.
    Expects: base_name: the assigned name, or None. locals_: the visible locals' types.
             tables: the symbol tables. via_class: the class being compiled.
    Returns: the type name of the local, or else of the class's field of that name; None when
             it cannot be resolved, or names a type parameter or `?`.
    Mutates: nothing.
    Fails:   returns None on uncertainty, deliberately: a false E6009 blocks a legal build,
             and the kernel is full of generics that resolve to nothing here.
    Errors:  never.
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
    """Does:    tests whether a TypeRef is an array: the dynamic `T[]`, or the fixed `T[N]` /
             SSO `T[N+]`.
    When:    _check_assign_visibility, for the E6085 array-surface rule.
    Expects: t: a TypeRef.
    Returns: True for `is_array` or a non-empty `fixed_dims`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The obvious second test is wrong: `dims` is the EvIR field name and a TypeRef has none,
    so a guard written that way passes arrays straight through. Two checks here were written
    that way.
    """
    return bool(getattr(t, "is_array", False) or (getattr(t, "fixed_dims", None) or []))


def _lookup_record(name: "str | TypeKey | None", tables, via_class: "str | None" = None):
    """Does:    finds the declaration that owns named data fields: a CLASS, a module-level
             STRUCT, or a STRUCT nested inside `via_class`.
    When:    _field_owner and _check_assign_visibility.
    Expects: name: a type name, a `(name, module)` key, or None. tables: the symbol tables.
             via_class: the class being compiled, or None.
    Returns: the declaration; for a key, the class it names. None for anything else, a UNION
             included.
    Mutates: nothing.
    Fails:   returns None when the name is none of those.
    Errors:  never.

    STRUCTs are here for E6084 alone, not visibility: E6030 forbids a visibility modifier on
    a STRUCT field, so a struct-field write cannot breach one. The class-only lookup cost
    typo detection: `spec.algn = 0` was skipped in silence and reached clang as `no member
    named 'algn'` . A class-nested STRUCT is found ONLY through
    `via_class`: it is kept out of the flat `tables.structs` on purpose, which is what makes
    a PRIVATE nested type invisible outside. UNIONs stay out, which keeps `Number`'s
    `.store.i` quiet.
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
    """Does:    finds the class that declares a field, walking EXTENDS from `cls`.
    When:    _check_assign_visibility, _check_member_owner and _check_internal.
    Expects: cls: a class name or `(name, module)` key, or None. member: the field name.
             tables: the symbol tables. via_class: the class being compiled, or None.
    Returns: (owner as messages spell it, field declaration); (None, None) when a class on
             the chain does not resolve, or none declares the field (the unknown-member
             case).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A STRUCT has no EXTENDS, so the walk ends on its first step.
    """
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
    """Does:    checks visibility and existence on the WRITE side of a chained assignment
             (`x.f = …`, `x.a.b = …`), member by member.
    When:    diagnose_internal_access, for each AssignStmt.
    Expects: stmt: the AssignStmt. tables: the symbol tables. current_module: the writing
             module. via_class, via_method: the class and member doing the write. locals_:
             the visible locals' types.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unchained write, and stops silently at any base, class or
             field type it cannot resolve: a false positive blocks a legal build.
    Errors:  E6085 for any member write on an array; E6084 for a member that does not exist;
             E6009 for a PRIVATE member outside its class; E6095 for a PROTECTED member
             outside its class and subclasses; E6034 for an INTERNAL member outside its
             module. Each is fatal, so the build fails; with no CES engine, a ValueError.

    On the left of an assignment there is no member expression to meet (AssignStmt carries a
    name and a list of strings), so the read-side check was unreachable for every write by
    construction. That allowed `a._length = 100000` on a two-element `char8[]`, then reads and
    writes outside the allocation: forging `.length` does not evade the bounds check, it
    MOVES it (`sv._length = 2000000` ends in a SIGBUS). E6084 makes that forge
    unrepresentable: `_length` names no Envzn field. A `T[]` has no assignable
    member at all (I.J.ii(e)). This walk is deliberately separate from the read walk, so a
    security fix does not risk its E6009 false-positive rules.
    """
    chain = getattr(stmt, "chain", None) or []
    if not chain:
        return  # `x = ...` touches no member
    _caller0 = tables.lookup_class(via_class) if hasattr(tables, "lookup_class") else None
    _src0 = getattr(_caller0, "source_file", "") or ""
    # A `T[]` HAS NO ASSIGNABLE MEMBER. I.J.ii(e) puts `.length` and `.capacity`
    # on the value/object-array surface as READ-ONLY fields, and nothing else is
    # on it. So any `arr.member = ...` is invalid by the surface rule — and this
    # is the length forge: `a._length = 100000` on a two-element `char8[]` made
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
                    f"See ENVZN_CONSTITUTION.md §I.N.f."
                )
        nxt = getattr(getattr(mb, "type", None), "name", None)
        if not nxt or nxt == "?":
            return
        cls = nxt


def _check_read_unknown_struct_field(
    receiver, member: str, tables, via_class: str, via_method: str, node=None
) -> None:
    """Does:    reports E6086 for a READ of a member a STRUCT does not declare, the read twin of
             E6084.
    When:    _check_member_read, for each non-SELF field read.
    Expects: receiver: the receiver's resolved type. member: the field read. tables: the
             symbol tables. via_class, via_method: the reader. node: the read, for the span.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unknown type, an array (its `.length` / `.capacity` are the
             array's, I.J.ii(e)), a class, a type that is no STRUCT, or a declared field.
    Errors:  E6086, fatal, so the build fails; with no CES engine, a ValueError naming E6086.

    Reading `spec.algn` used to reach the emitter with an UNKNOWN type and surface as E9039,
    the wrong code by a category. Restricted to STRUCTs on purpose, which makes the check
    TOTAL rather than heuristic: a STRUCT has fields and nothing else, so a name not in the
    list cannot be resolved by any later step. A CLASS has methods, inheritance and dispatch
    in play, so no claim is made there. A class-nested PRIVATE struct is reachable only
    through the class being compiled.
    """
    # The receiver's resolved type: its head names the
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
    """Does:    tests whether a class is `owner` or inherits from it at any depth.
    When:    _check_assign_visibility and _check_internal, for PROTECTED.
    Expects: via_class: the class being compiled, or None. owner: the declaring class.
             tables: the symbol tables.
    Returns: True when the EXTENDS chain reaches owner, or when a link does not resolve;
             False when the chain ends or loops without reaching it.
    Mutates: nothing.
    Fails:   answers True on an unresolvable link: silence on uncertainty, since a false
             positive blocks a legal build.
    Errors:  never.
    """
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
    """Does:    finds the nearest class on the EXTENDS chain from `cls` that declares a method
             of a given name, as a call binds to it.
    When:    _check_member_owner, for a method.
    Expects: cls: a class name or `(name, module)` key, or None. member: the method name.
             tables: the symbol tables.
    Returns: (declaring class, its methods of that name); (None, []) when no class on the
             chain declares one, or a link does not resolve.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    names the module that declares a class: for an instance, its template's home
             module (D-a), wherever it was instantiated.
    When:    _check_inherited_access, for INTERNAL.
    Expects: owner: the class's name. tables: the symbol tables.
    Returns: the module's name, or None when it is not recorded.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    judges PRIVATE and INTERNAL on a member reached by a walk up EXTENDS, against
             the class that DECLARES it, never the receiver's class.
    When:    _check_member_owner.
    Expects: owner: the declaring class, or None. member: the member name. kind: "field" or
             "method". is_private, is_internal: its modifiers. tables: the symbol tables.
             current_module: the reading module. via_class, via_method: the reader. node: the
             read, for the span.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when owner is None. PROTECTED is judged elsewhere.
    Errors:  E6009 for a PRIVATE field, E6088 for a PRIVATE method, read outside its
             declaring class; E6034 for an INTERNAL member outside its declaring module.
             Each is fatal, so the build fails; with no CES engine, a ValueError.

    A parent's PRIVATE member read through a subclass, from outside or from the subclass
    itself, is refused here: C++ access control does not see it once lens lowering removes
    the C++ classes.
    """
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
    """Does:    finds the class that declares a member, walking EXTENDS from `start`, and
             judges PRIVATE and INTERNAL against it.
    When:    _check_member_read, for a SELF read; _check_internal, for any other receiver.
    Expects: start: the class name or key to start from. member, kind, tables,
             current_module, via_class, via_method, node: as for _check_inherited_access.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no class on the chain declares the member.
    Errors:  none of its own; E6009 / E6088 / E6034 propagate from _check_inherited_access.
    """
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
    """Does:    finds the class declaring a member as a PROTECTED method, walking EXTENDS from
             `cls`; the nearest class declaring any method of that name decides.
    When:    _check_internal, for E6096.
    Expects: cls: a class name or key. member: the method name. tables: the symbol tables.
    Returns: that class's bare name; None when the nearest method of that name is not
             PROTECTED, or none is found.
    Mutates: nothing.
    Fails:   returns None when a link does not resolve.
    Errors:  never.
    """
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
    """Does:    checks a member read on a non-SELF receiver: PRIVATE and INTERNAL against the
             declaring class, PROTECTED against the reader's class, and INTERNAL against the
             receiver's class and module.
    When:    _check_member_read, for each non-SELF field read and method call.
    Expects: receiver: the receiver's resolved type. member: the
             member name. kind: "field" or "method". tables, current_module, via_class,
             via_method, node: as for _check_member_owner.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for an unknown type, an array receiver (its members are the
             array's, not its element class's), a type that is no known class, or a
             same-module receiver past the PROTECTED checks.
    Errors:  E6009 / E6088 / E6034 through _check_member_owner; E6095 for a PROTECTED field
             and E6096 for a PROTECTED method outside the declaring class and its
             subclasses (I.K.i(b)); E6034 for any member of an INTERNAL class (D-b) or an
             INTERNAL member, from another module. Each is fatal, so the build
             fails; with no CES engine, a ValueError.

    PROTECTED, like PRIVATE, is class-scoped rather than instance-scoped, widened to the
    declaring class's subclasses, and is checked before the same-module return. A qualified
    receiver (`lib::Secret`) is declared in the module its qualifier names; an instance's
    members are its TEMPLATE's home module's (D-a). The report is attributed to the calling
    class's file and the access node.
    """
    name = head_name(receiver)
    if not name or name == "?":
        return
    # An ARRAY receiver's members are the array's (`length`, `swap`, …), not its
    # element class's: `.data->length()` on a `JsonFrame[]` asks nothing of
    # `JsonFrame`. The TypeRef carries the element's name, so without this the
    # element's INTERNAL marker fired E6034 on kernel code once a template
    # instance put a consumer's INTERNAL class behind `T[]`.
    if is_array_like(receiver):
        return
    # The receiver's class in the module that declares it (the resolved type
    # knows the module; a written qualifier no longer has to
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
    # found by walking EXTENDS from the receiver's class. The two receiver-only
    # branches below look in the receiver's own class and would miss every
    # inherited member.
    _check_member_owner(
        receiver_key, member, kind, tables, current_module, via_class, via_method, node
    )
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
    # An INTERNAL CLASS or NAMESPACE (D-b): published with its marker,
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
                # Attribute to the calling class's file (via_class)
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
                f"See ENVZN_CONSTITUTION.md §I.N.f."
            )


# ── L-10.2: receiver-class-aware Condition-3 dispatch ─────────────────────


def build_ref_returning_methods_by_class(
    program: "Program", dep_programs=None
) -> dict[tuple[str, str], bool]:
    """Does:    builds the `(class_name, method_name) -> True` registry of every method
             declared `RETURNS REFERENCE T` (L-10.2).
    When:    the analyzer pipeline's prepare that sets `program.ref_returning_by_class`
             (pipeline_definition._collect_ref_by_class).
    Expects: program: the analyzed Program. dep_programs: a list of the dependencies'
             Programs, or None.
    Returns: the registry, keyed by bare class name; it always holds
             `("_cxxsetiter", "value")` and `("_cxxmapiter", "key")`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    It replaces the flat name set in `_collect_reference_returning_methods` for callers that
    know the receiver's class, so a same-named method on a class that does not return a
    reference no longer passes Condition 3 of the structural REFERENCE validator. The two
    iterator entries model the cursor methods of the `_cxx*` iterator types,
    whose `value()` and `key()` return pointers into the source storage.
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
    # Implicit REFERENCE-returning methods on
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
    """Does:    tests whether a call resolves to a method declared `RETURNS REFERENCE T` on its
             receiver's class.
    When:    reference_field_diagnostics, Condition 3 of the structural REFERENCE validator.
    Expects: method_call: the MethodCallExpr. expr_types: the resolved-type table. registry:
             build_ref_returning_methods_by_class's map.
    Returns: True when the registry holds the receiver's class and method; False otherwise.
    Mutates: nothing.
    Fails:   returns False when the receiver's class cannot be resolved, leaving the caller
             to probe the legacy flat name set.
    Errors:  never.
    """
    recv_t = resolved_of(expr_types, method_call.obj)
    if recv_t is None:
        return False
    name = head_name(recv_t)
    if not name or name == "?":
        return False
    return registry.get((name, method_call.method), False)


# ── L-14: Cloneable inheritance enforcement ───────────────────────────────


def diagnose_cloneable_inheritance(program: "Program") -> None:
    """Does:    enforces three Cloneable inheritance rules on every class (L-14), and
             vouches CLONE_DECLARATION_CONSISTENT for a class that passes.
    When:    the analyzer pipeline's `cloneable_inheritance` pass (pipeline_definition).
    Expects: program: the analyzed Program, with `symbols`.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing with no symbol tables. A class whose EXTENDS chain was not seen
             whole is checked but not vouched.
    Errors:  E2038 for a redundant IMPLEMENTS; E2039 for a Cloneable parent's subclass with
             no clone(); E2068 for a clone() on a class that is not Cloneable. Each is fatal,
             so the build fails; with no CES engine, a ValueError.

    Forward (E2039): a direct child of a Cloneable parent declares its own clone(), AUTO or
    hand-written, or the inherited one silently drops the child's fields. (Requiring it to
    redeclare `IMPLEMENTS Cloneable` produced a C++ diamond at emit.) A PRIMITIVE parent is
    exempt, so `EXTENDS int32` reaches its real diagnosis, E6089. Redundancy
    (E2038): a subclass cannot redeclare an interface its parent already provides. Reverse
    (E2068): a clone() with no Cloneable contract, own, inherited or through an implemented
    interface, has nothing to dispatch through; a PRIMITIVE's clone() is its own surface
    (I.D.v).
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    cloneable: set[str] = getattr(tables, "cloneable_classes", set())
    # The same closure by `(name, module)` key, for an ancestor reached by its key.
    cloneable_keys: set = getattr(tables, "cloneable_keys", set())
    classes_by_name = {cc.name: cc for cc in program.classes}
    interfaces_by_name = {ii.name: ii for ii in (getattr(program, "interfaces", None) or [])}

    def _bare_implements(cls) -> set[str]:
        # Each interface without its arguments (a qualifier kept, an instance whole).
        """Does:    names the interfaces a class IMPLEMENTS, each without its type arguments.
        When:    the Cloneable rules and the inherited-interface walk.
        Expects: cls: a ClassDecl.
        Returns: the set of names, a qualifier kept and an instance whole.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return {qualified_edge_name(i) for i in class_interface_refs(cls)}

    def _iface_extends_closure(iface_name: str) -> set[str]:
        """Does:    collects every interface an interface EXTENDS, transitively.
        When:    _cloneable_via_implemented_iface.
        Expects: iface_name: an interface's name.
        Returns: the set of ancestor interface names, not including iface_name itself; empty for
                 an interface this program does not declare.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        It credits Cloneable a class gains by implementing an interface that EXTENDS it
        (`Dictionary EXTENDS Cloneable`). An interface may have several parents
        (I.K.ii(a)); the `seen` guard keeps a diamond to one visit.
        """
        seen: set[str] = set()
        stack = [iface_name]
        while stack:
            nm = stack.pop()
            iface = interfaces_by_name.get(nm)
            if iface is None:
                continue
            # A LIST (I.K.ii(a): one or more parents). The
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
        """Does:    tests whether a class implements an interface that is, or EXTENDS, Cloneable.
        When:    the reverse rule (E2068).
        Expects: cls: a ClassDecl.
        Returns: True when it does.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The contract source the EXTENDS-chain walk misses: a HIDDEN impl like
        `ChainedHashDictionary IMPLEMENTS Dictionary[K,V,H]` is Cloneable because `Dictionary
        EXTENDS Cloneable`, with no redundant explicit `Cloneable`, which would make an ambiguous
        double base in C++.
        """
        for i in _bare_implements(cls):
            if i == "Cloneable" or "Cloneable" in _iface_extends_closure(i):
                return True
        return False

    chain_seen_whole: dict = {}  # class nid -> its EXTENDS walk reached the root

    def _interfaces_inherited_from_parents(cls) -> set[str]:
        """Does:    collects every interface any ancestor of a class declares directly, walking
                 EXTENDS.
        When:    the redundancy (E2038) and reverse (E2068) rules, once per class.
        Expects: cls: a ClassDecl.
        Returns: the set of interface names; `Cloneable` is added for an ancestor from another
                 module that the symbol tables' closure marks Cloneable.
        Mutates: `chain_seen_whole`, recording whether the walk reached the root without an
                 unresolved ancestor.
        Fails:   stops at the first ancestor from another module or one that does not resolve;
                 only Cloneable is answered past that point.
        Errors:  never.

        Each ancestor is a `(name, module)` key resolved through the symbol tables, so its type
        arguments never reach a lookup (an `Array<T>` key would miss).
        """
        seen: set[str] = set()
        # Each ancestor as a `(name, module)` key, resolved through the symbol
        # tables — a key, so its type arguments never reach a lookup (an
        # `Array<T>` key would miss).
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
        # first — report_fatal ends the pass.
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
        # The positive branch: the three checks passed over a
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


# ── F7: implicit-self method-call resolution + INTERNAL access ─────────
# These are the typed-VarRef-receiver validators; the
# expr_types-driven `diagnose_internal_access` above covers the richer
# receiver shapes.

_EV_KERNEL_FREE_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Legacy std::string helpers retired
        # (`ev_indexOf`, `ev_lastIndexOf`, `ev_startsWith`, `ev_endsWith`,
        # `ev_trim*`, `ev_toUpperCase`, `ev_toLowerCase`, `charAt`,
        # `appendChar`). The four-form `class String` exposes
        # equivalent methods natively; whitelist entries removed.
        "ev_format",
        "ev_matches",
        "ev_capture",
        "ev_captureNamed",
        # Hash helpers
        "ev_hash_combine",
        # Array helpers (emitter-driven, retained for any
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
    """Does:    lists a declaration's EXTENDS targets as names: a qualifier kept, arguments
             dropped, an instance whole.
    When:    _resolve_type_method_names and _resolve_type_field_names, to queue each parent.
    Expects: decl: a class or interface declaration.
    Returns: an interface's one or more parents (I.K.ii(a)), a class's one; empty when it
             extends nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [qualified_edge_name(parent) for parent in parent_refs(decl)]


def _bare_type_name(raw: str) -> str:
    """Does:    strips a type name to its bare form: no module qualifier (`mod::Name`), no
             template tail (`Name<T>` / `Name[T]`), no `OF T` tail.
    When:    the EXTENDS walks in this module, and diagnose_method_existence for a SUPER
             call's parent.
    Expects: raw: a TypeRef name or EXTENDS string.
    Returns: the bare name; a template instance's generated name unchanged, since an instance
             keeps its whole name (declaration_key).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if template_names.is_instance_name(raw):
        return raw  # an instance keeps its whole name — declaration_key
    s = raw.split("::")[-1]
    for sep in ("<", "[", " "):
        s = s.split(sep, 1)[0]
    return s.strip()


def _resolve_type_method_names(name: str, lookup, index=None) -> "set[str] | None":
    """Does:    collects every method name callable on a receiver of a type: its own methods
             unioned up its EXTENDS chain, through every parent.
    When:    diagnose_method_existence; diagnose_field_existence, for the `->name()` hint.
    Expects: name: the type's name. lookup: resolves a bare name to its declaration.
             index: the universal callee index (bare name -> method names), or None.
    Returns: the set of names; None when a link is unknown to both lookup and the index, so
             the caller skips rather than risk a false positive.
    Mutates: nothing.
    Fails:   returns None for an unresolvable chain.
    Errors:  never.

    The callee index carries kernel classes, PRIMITIVE blocks and dependencies, so
    String / Binary / opaque / dynamic receivers have a real answer instead of a blanket
    pass. A worklist, not a cursor: an interface may EXTENDS several parents (I.K.ii(a)),
    and a method from ANY of them is visible. `System` resolves through its real
    class, not a hand-kept list, which had drifted and passed `System->log()` that build_ir
    could not lower.
    """
    names: set[str] = set()
    seen: set[str] = set()
    # A WORKLIST, not a cursor: an interface may EXTENDS several parents
    # (I.K.ii(a)), so the ancestor set is a DAG. `seen` already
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
        # passed `System->log()` that build_ir then couldn't lower).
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
        # (I.K.ii(a)), and a method inherited from ANY of them is
        # visible on the receiver — following one parent would make E6065
        # reject a call that is perfectly legal through another.
        _todo.extend(_extends_targets(decl))
        current = _todo.pop(0) if _todo else None
    return names


def _report_type_name_not_value(c, holder, program, recv, member: str, is_call: bool) -> None:
    """Does:    reports E6093: a bare CLASS name used as a value receiver.
    When:    diagnose_method_existence and diagnose_field_existence, for a receiver the
             symbol tables mark as a type name.
    Expects: c: the class being compiled. holder: the body's owner. program: the analyzed
             Program. recv: the VarRef. member: the member named. is_call: whether it is a
             call.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E6093, fatal, so the build fails. A ValueError naming E6093 always follows the
             report.

    Envzn has no class-level storage, so `Widget.size` / `Widget->get()` name nothing;
    without this the type name reached clang as `Widget->size`.
    """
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
    """Does:    names the CONSTANT fields of a class and its EXTENDS ancestors.
    When:    diagnose_field_existence, so a CONSTANT read through its class (`Widget.MAX`,
             a compile-time constant) is no E6093.
    Expects: name: the class's name. tables: the symbol tables. qualifier: its module, or
             None.
    Returns: the set of constant names; empty when the tables have no `constants_of`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Each ancestor is a `(name, module)` key read through `constants_of`.
    """
    if not hasattr(tables, "constants_of"):
        return set()
    out: set = set(tables.constants_of(name, qualifier).keys())
    h = getattr(tables, "hierarchy", None)
    own = (name, qualifier) if qualifier else name
    for ancestor_name, ancestor_module in h.class_ancestors(own) if h is not None else []:
        out |= set(tables.constants_of(ancestor_name, ancestor_module).keys())
    return out


def diagnose_method_existence(program: "Program", index=None) -> None:
    """Does:    reports E6065 for `var->method(...)` when the method is declared neither on the
             receiver's resolved class or interface nor up its EXTENDS chain; also a SUPER
             call missing on the parent, and E6093 for a class name used as a receiver.
    When:    the analyzer pipeline's `method_existence` pass (pipeline_definition).
    Expects: program: the analyzed Program, with `expr_types` and `symbols`. index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the program's expression types, through ensure_expression_types_resolved.
    Fails:   does nothing with no `expr_types` or no symbol tables (single-file mode). Skips a
             receiver that is not a plain VarRef, a SELF receiver (F7's), an untyped or
             shadowed one, a lowercase or `_`-led type, an array or storage receiver, and any
             type whose chain does not resolve. After one report, the rest of that body is
             skipped.
    Errors:  E6065 and E6093, fatal, so the build fails; each RecoverableError is caught per
             body and SystemExit at the --max-errors cap propagates. With no CES engine, a
             ValueError.

    Motivating case: `iter->next()` where `iter` is typed `Iterator OF T` but `next()` is on
    the `ReferenceIterator` sub-interface; it surfaced only as a clang E9028. VarRef only: a
    storage-shorthand field (`Set.data`) exposes a C++ method surface not modelled as Envzn
    methods. `SUPER->method()` resolves to the direct parent. A bare
    singleton or namespace receiver is a static call, judged against that class.
    Every executable body is walked; a report carries a real location.
    """
    # The universal callee index side-table (may be None off-pipeline).
    _callee_index = getattr(program, "callee_index", None)
    expr_types = getattr(program, "expr_types", None) or {}
    tables = getattr(program, "symbols", None)
    if not expr_types or tables is None:
        return
    # Each receiver's resolved type.
    resolved_types = ensure_expression_types_resolved(
        program, index_for(program, index, getattr(program, "source_file", "") or "")
    )
    # Local declarations shadow same-named dep / kernel declarations — a
    # module may define its own `Box` or `DynamicString`. Resolve
    # local-first, falling back to the cross-module symbol table.
    local_classes = {c.name: c for c in program.classes}
    local_interfaces = {i.name: i for i in program.interfaces}

    def _lookup(bare: str, qualifier: "str | None" = None):
        """Does:    finds the class or interface a receiver name names.
        When:    diagnose_method_existence and _resolve_type_method_names.
        Expects: bare: the name. qualifier: its module, or None.
        Returns: that module's class or interface when qualified; else
                 a local class, a local interface, then the symbol tables'; None when none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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

    # Per-method recovery — wrap each method's
    # call-site walk so one bad receiver doesn't hide errors in
    # sibling methods.
    from compiler.common.ces import RecoverableError

    _bodies = executable_bodies(
        index_for(program, index, getattr(program, "source_file", "") or "")
    )
    for c in program.classes:
        # Every executable body of the class off the node index: METHOD, INIT,
        # CONVERSIONS operator and CLEANUP. The list this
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
                    # `SUPER->method(...)`: the receiver is the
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
                    # A bare singleton / namespace receiver is a STATIC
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
                        # The receiver's resolved type.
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
                        # not carry, so the TypeRef still answers it (a ResolvedType
                        # field would change the EvIR schema).
                        written = type_by_nid(expr_types, mc.obj)
                        if is_array_like(receiver) or getattr(written, "is_storage", False):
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
                    # Report a real location instead of `:0:0`. The
                    # receiver is a VarRef (guarded above), so its parser-set
                    # `.line` is the call site; the file is the enclosing class's
                    # source, as the move-checker does.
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
    """Does:    collects every data field name declared on a type and up its EXTENDS chain,
             through every parent.
    When:    diagnose_field_existence.
    Expects: name: the type's name. lookup: resolves a bare name to its declaration.
    Returns: the set of names; None when any link does not resolve, so the caller skips.
    Mutates: nothing.
    Fails:   returns None for an unresolvable chain.
    Errors:  never.

    Every parent, or E6076 rejects a field reachable through a parent the walk never
    visited.
    """
    names: set[str] = set()
    seen: set[str] = set()
    # A WORKLIST, not a cursor: an interface may EXTENDS several parents
    # (I.K.ii(a)), so the ancestor set is a DAG. `seen` already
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
    """Does:    reports E6076 for `.name` when `name` is no declared data field of the
             receiver's resolved class or its ancestors (I.C.c.i: no phantom computed
             fields), and E6093 for a class name used as a value receiver.
    When:    the analyzer pipeline's `field_existence` pass (pipeline_definition).
    Expects: program: the analyzed Program, with `expr_types` and `symbols`. index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the program's expression types, through ensure_expression_types_resolved.
    Fails:   does nothing with no `expr_types` or no symbol tables (single-file mode). Skips a
             singleton or namespace receiver, a class CONSTANT read through its class, an
             untyped or shadowed receiver, a lowercase or `_`-led type, any array or storage
             receiver, an interface, and a chain that does not resolve. After one report, the
             rest of that body is skipped.
    Errors:  E6076 and E6093, fatal, so the build fails; each RecoverableError is caught per
             body and SystemExit at the --max-errors cap propagates. With no CES engine, a
             ValueError.

    A quantity a class exposes through behaviour (a length, size or count) is a METHOD, read
    `->name()`; the compiler synthesizes no computed field, so `.name` on it is an error,
    never a silent method dispatch, and the detail names the method form when one exists.
    Any receiver shape is checked, not only a VarRef. A value-class-backed primitive is
    checked against its backing class (`z.real` on a `complex`); an enum carries only
    `.value` (I.K.viii(a)). String is not skipped: String / ByteBuffer / Dynamic* are exactly
    the phantom-`.length` offenders. `at=fa` gives the report its column.
    """
    # The universal callee index side-table (may be None off-pipeline).
    _callee_index = getattr(program, "callee_index", None)
    expr_types = getattr(program, "expr_types", None) or {}
    tables = getattr(program, "symbols", None)
    if not expr_types or tables is None:
        return
    # Each receiver's resolved type.
    resolved_types = ensure_expression_types_resolved(
        program, index_for(program, index, getattr(program, "source_file", "") or "")
    )
    local_classes = {c.name: c for c in program.classes}
    local_interfaces = {i.name: i for i in program.interfaces}

    def _lookup(bare: str, qualifier: "str | None" = None):
        """Does:    finds the class or interface a receiver name names.
        When:    diagnose_field_existence, _resolve_type_field_names and
                 _resolve_type_method_names.
        Expects: bare: the name. qualifier: its module, or None.
        Returns: that module's class or interface when qualified; else
                 a local class, a local interface, then the symbol tables'; None when none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
        # Every executable body of the class off the node index: METHOD, INIT,
        # CONVERSIONS operator and CLEANUP. The list this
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
                    # The receiver's resolved type.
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
                    # carry; the TypeRef still answers it.
                    written = type_by_nid(expr_types, fa.obj)
                    if is_array_like(receiver) or getattr(written, "is_storage", False):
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
                        # `at=fa` is the span protocol: the node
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
    """Does:    reports E6065 for an implicit-self call (`foo(...)`) that resolves to no method
             of the class, its parents or its implemented interfaces, no LAMBDA parameter, no
             STRUCT constructor and no kernel free function (F7).
    When:    the analyzer pipeline's `self_method_calls` pass (pipeline_definition);
             tests/test_passes.py.
    Expects: program: the analyzed Program. dep_programs: the dependencies' Programs by
             module name, or None. index: the pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   skips a whole class whose parent chain or an implemented interface cannot be
             resolved (one in an unparsed module), rather than risk a false positive.
    Errors:  E6065 at the first unresolved call, fatal, so the build fails; with no CES
             engine, a ValueError listing the remedies.

    It catches the legacy bare-identifier FFI pattern (`ev_net_tcp_connect(...)`) at analyzer
    time and points at `FOREIGN::` or a valid method. A bare STRUCT constructor (`SPlain(1,
    2)`) parses as an implicit-self call but is legal. A LAMBDA parameter invoked in a body is
    a lambda call (I.F.v). Statement-position bare calls now parse to the same
    MethodCallExpr as the expression form, so one rule covers both. Every executable body is
    walked.
    """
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
        """Does:    finds a class by name: in the named dependency for `mod::Name`, else among the
                 program's own.
        When:    _visible_methods, walking EXTENDS.
        Expects: qualified: `mod::Name` or a bare name.
        Returns: the ClassDecl, or None.
        Mutates: nothing.
        Fails:   returns None for an unknown module or class.
        Errors:  never.
        """
        if "::" in qualified:
            ns, _, name = qualified.partition("::")
            for c in deps.get(ns, Program([], [])).classes:
                if c.name == name:
                    return c
            return None
        return class_by_name_local.get(qualified)

    def _lookup_iface(qualified: str):
        """Does:    finds an interface by name: in the named dependency for `mod::Name`, else
                 among the program's own.
        When:    _visible_methods, for each implemented interface.
        Expects: qualified: `mod::Name` or a bare name.
        Returns: the interface declaration, or None.
        Mutates: nothing.
        Fails:   returns None for an unknown module or interface.
        Errors:  never.
        """
        if "::" in qualified:
            ns, _, name = qualified.partition("::")
            for i in deps.get(ns, Program([], [])).interfaces:
                if i.name == name:
                    return i
            return None
        return iface_by_name_local.get(qualified)

    def _written_parent(cls: "ClassDecl") -> "str | None":
        """Does:    names a class's EXTENDS parent as _lookup_class keys it.
        When:    _visible_methods, for each hop.
        Expects: cls: a ClassDecl.
        Returns: `mod::Name` or the bare name (an instance whole); None when it extends nothing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        parent = class_parent_ref(cls)
        return qualified_edge_name(parent) if parent is not None else None

    def _visible_methods(cls: "ClassDecl"):
        """Does:    collects every method name an implicit-self call may name from inside a
                 class: its own, its EXTENDS chain's, and its implemented interfaces'.
        When:    _validate_self_method_calls, once per class.
        Expects: cls: a ClassDecl.
        Returns: the set of names; None when a parent or an implemented interface cannot be
                 resolved, so the class is skipped.
        Mutates: nothing.
        Fails:   returns None for an unresolvable link.
        Errors:  never.
        """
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
        # as a lambda call, not a missing self-method (I.F.v). The
        # typing side already does this (`_lambda_param_names`); F7 lacked the
        # matching guard, so a *defined-and-invoked* lambda param drew a spurious
        # E6065 in any class not accidentally skipped above by an unresolved
        # (templated) interface.
        # Every executable body off the node index — the list
        # this replaces stopped at INIT + METHOD.
        for holder, body in [(h, b) for h, cls_, b in _bodies if cls_ is c]:
            lam_params = {
                p.name
                for p in owner_params(holder)
                if getattr(getattr(p, "type", None), "name", None) == "LAMBDA"
            }

            def _bare_call_resolves(name: str) -> bool:
                """Does:    tests whether a bare implicit-self call name is legal.
                When:    _validate_self_method_calls, for each implicit-self call in the body.
                Expects: name: the called name.
                Returns: True for a visible method (self, parent, interface), a LAMBDA
                         parameter of this body's owner, a STRUCT constructor, or an ENVZN
                         kernel free function (resolved in C++ through
                         `using namespace ENVZN;`).
                Mutates: nothing.
                Fails:   never.
                Errors:  never.
                """
                return (
                    name in visible  # noqa: B023 — called only within this iteration
                    or name in lam_params  # noqa: B023 — called only within this iteration
                    or name in _struct_names
                    or name in _EV_KERNEL_FREE_FUNCTIONS
                )

            def _raise_unresolved(name: str, line: int, node=None) -> None:
                """Does:    reports E6065 for one implicit-self call that resolves to nothing.
                When:    _validate_self_method_calls.
                Expects: name: the called name. line: its line. node: the call, or None.
                Returns: never.
                Mutates: nothing.
                Fails:   never returns.
                Errors:  E6065, fatal, so the build fails. A ValueError listing the remedies (fix a
                         typo, declare and call a FOREIGN function, call through a handle) always
                         follows the report.
                """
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
                    f"See ENVZN_CONSTITUTION.md §I.N.d and §I.N.h."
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
    """Does:    reports E6034 for cross-module access of an INTERNAL field or method through a
             typed VarRef receiver.
    When:    the analyzer pipeline's `internal_access_xmodule` pass (pipeline_definition);
             tests/test_passes.py.
    Expects: program: the analyzed Program. module_name: the current module. dep_programs:
             the dependencies' Programs by module name, or None. index: the pipeline's node
             index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no dependencies. Skips a receiver that is not a VarRef, has no
             known or qualified type, or is an array; a class the dependency does not
             declare is left to the headers' omission.
    Errors:  E6034, through `_check`, fatal, so the build fails; with no CES engine, a
             ValueError.

    MVP scope: typed VarRef receivers only (parameters, class fields, local declarations);
    chained and complex receivers are diagnose_internal_access's. A receiver's type comes from
    the class's fields, the owner's parameters and the body's declarations; loop and match
    binds are not tracked. Every executable body is walked: the METHOD-only
    loop let INIT, CONVERSIONS operators and CLEANUP reach a dependency's INTERNAL member
    unchecked.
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
        """Does:    reports E6034 when a dependency class's member is INTERNAL.
        When:    _validate_internal_access, for each field read and method call on a typed
                 VarRef.
        Expects: ns: the receiver type's module. class_name: its class. member: the member
                 name. kind: "field" or "method". via_class, via_method: the reader. src, line:
                 the location.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing for the current module, an unknown dependency class, or a member
                 that is not INTERNAL.
        Errors:  E6034, fatal, so the build fails; with no CES engine, a ValueError.
        """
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
                    f"See ENVZN_CONSTITUTION.md §I.N.f."
                )

    # Every executable body off the node index — the loop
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
