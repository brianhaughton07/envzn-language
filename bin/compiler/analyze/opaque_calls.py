# ────────────────────────────────────────────────────────────────────────────
# compiler/analyze/opaque_calls.py — the UNSAFE handle conversions, written as calls.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Inside an UNSAFE block the language converts between an `opaque` and a typed C
# handle for the developer (I.I.viii (c.i), (d)):
#
#   .db = handle                        →  .db := opaque[H]->wrap(handle)
#   opaque o = handle                   →  opaque o := opaque[H]->wrap(handle)
#   FOREIGN::f(.db)      (an H param)   →  FOREIGN::f(opaque[H]->peek(.db))
#   FOREIGN::f(.db)      (a LOAD H)     →  H _ev_load_<n>
#                                          FOREIGN::f(_ev_load_<n>)
#                                          .db := opaque[H]->wrap(_ev_load_<n>)
#   (and `o := opaque[H]->wrap(_ev_load_<n>)` for an opaque local `o`)
#
# These were the emitter's to write (`_opq_wrap` / `_opq_peek`), as C++ text no
# EvIR node carried. Written here, between run 1 (which typed the values) and the
# method instancer, they are `opaque[T]->…` calls like any the developer writes:
# the instancer routes each to its instance of `opaque`'s backing generic
# (`wrap[T]`, `unwrap[T]`, `peek[H]` — analyze/templates/methods.py), and run
# 2 analyzes ordinary calls (Formatter/opaque plan Phase 5).
#
# The LOAD form is rewritten where the call is a statement's own expression (an
# assignment, a declaration, a call statement), into an opaque field or local —
# every LOAD into an opaque the repo has. One deeper in an expression (an IF
# condition) is left as written.
from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING, Any, cast

from compiler.common.ast_nodes import (
    AssignStmt,
    ExprStmt,
    FieldAccess,
    MethodCallExpr,
    OpaqueReceiver,
    SelfAssignStmt,
    SelfRef,
    TypeRef,
    UnsafeStmt,
    VarDecl,
    VarRef,
    restamp_nids,
    type_by_nid,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

OPAQUE = "opaque"


def _span_like(node, src):
    """Does:    copies the source position (file, line, column, end line and end column) from one
             node to another.
    When:    _opaque_call and the nested helpers of rewrite_opaque_boundaries, for every node they
             build.
    Expects: node: the new node. src: the node it stands in for.
    Returns: `node`.
    Mutates: node: each position attribute both nodes carry.
    Fails:   skips an attribute either node lacks.
    Errors:  never.
    """
    for f in ("source_file", "col", "end_line", "end_col", "line"):
        if hasattr(src, f) and hasattr(node, f):
            setattr(node, f, getattr(src, f))
    return node


def _opaque_call(method: str, handle, arg, at):
    """Does:    builds the call `opaque[H]->method(arg)`.
    When:    rewrite_opaque_boundaries' helpers: rewrite_args (`peek`), wrap_value and walk_list
             (`wrap`).
    Expects: method: `wrap` or `peek`. handle: H's TypeRef as the program already resolved it (a
             FOREIGN parameter's type, a value's recorded type) — a fresh bare name would carry no
             module, and the instancer refuses such an argument. arg: the argument expression. at:
             the node whose position the call takes.
    Returns: the new MethodCallExpr on an OpaqueReceiver holding a deep copy of handle, with
             fresh nids; a `peek` call also carries `opaque_type_arg`.
    Mutates: nothing outside the new nodes.
    Fails:   never.
    Errors:  never.

    Only a marked `peek` is routed (methods._opaque_route), so the developer's surface stays `wrap`
    / `unwrap`.
    """
    # A copy gets nids of its own: an inherited nid would be a second node under the
    # same identity, which the verdict ledger refuses.
    recv = _span_like(OpaqueReceiver(type_arg=restamp_nids(copy.deepcopy(handle))), at)
    call = _span_like(MethodCallExpr(obj=recv, method=method, args=[arg], used_arrow=True), at)
    if method == "peek":
        # Marked as the compiler's own: only a marked `peek` is routed, so the
        # developer's surface stays `wrap` / `unwrap` (methods._opaque_route).
        call.opaque_type_arg = recv.type_arg
    return call


def rewrite_opaque_boundaries(program: "Program") -> None:
    """Does:    rewrites each UNSAFE conversion between an `opaque` and a typed C handle into an
             `opaque[H]->wrap` / `->peek` call, and each LOAD of a C handle into an opaque through a
             typed local (see the file header).
    When:    analyze/driver.analyze_program and analyze_single_file, after run 1 typed the values
             and before the method instancer.
    Expects: program: the Program run 1 analyzed, carrying `symbols`, `expr_types` and `foreigns`.
    Returns: nothing.
    Mutates: program: the bodies of every class's INITs, methods and CLEANUP are rewritten in place,
             with compiler-named `_ev_load_<n>` locals inserted around a LOAD call.
    Fails:   does nothing when the program declares no typed C handle. A LOAD deeper than a
             statement's own expression (an IF condition) gets no typed local or wrap back:
             peek_everywhere discards the record, though rewrite_args still renames the argument.
    Errors:  never.

    The expression-type table read is the TypeRef one, not the resolved one (Phase 8 of 11): this is
    a tree REWRITE, and the handle's TypeRef is copied into the node it builds — a writer's read, as
    `expr_typing`'s are.
    """
    tables = getattr(program, "symbols", None)
    # The TypeRef table, not the resolved one (Phase 8 of 11): this is a tree
    # REWRITE, and the handle's TypeRef is copied into the node it builds
    # (`opaque[T]->wrap`) — a writer's read, as `expr_typing`'s are.
    expr_types = getattr(program, "expr_types", None) or {}
    handles = set(getattr(tables, "foreign_type_names", None) or ())
    if not handles:
        return
    binds = {f.name: f for f in (getattr(program, "foreigns", None) or ())}
    counter = [0]

    def type_name(e) -> str | None:
        """Does:    reads the name of an expression's recorded type.
        When:    is_opaque.
        Expects: e: an expression node.
        Returns: the type's name; None when the expression has no recorded type.
        Mutates: nothing.
        Fails:   returns None for an untyped expression.
        Errors:  never.
        """
        t = type_by_nid(expr_types, e)
        return getattr(t, "name", None) if t is not None else None

    def handle_of(e):
        """Does:    finds the typed C handle an expression's value is: its recorded type, or a
                 FOREIGN call's BIND return type.
        When:    wrap_value.
        Expects: e: an expression node.
        Returns: the handle's TypeRef; None when the value is not one of the program's typed C
                 handles.
        Mutates: nothing.
        Fails:   returns None for any other value.
        Errors:  never.
        """
        t = type_by_nid(expr_types, e)
        fd = foreign_call(e)
        if fd is not None:
            t = fd.return_type  # a FOREIGN call's result: its BIND says
        return t if getattr(t, "name", None) in handles else None

    def is_opaque(e) -> bool:
        """Does:    tells whether an expression's recorded type is `opaque`.
        When:    rewrite_args, for each argument of a FOREIGN call.
        Expects: e: an expression node.
        Returns: True for an opaque value.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return type_name(e) == OPAQUE

    def foreign_call(e):
        """Does:    finds the BIND behind a `FOREIGN::f(...)` call.
        When:    handle_of and rewrite_args.
        Expects: e: any node.
        Returns: the program's foreign declaration named by the call; None for anything else, or a
                 name the program does not BIND.
        Mutates: nothing.
        Fails:   returns None for a node that is not a FOREIGN call.
        Errors:  never.
        """
        if isinstance(e, MethodCallExpr) and isinstance(e.obj, VarRef) and e.obj.name == "FOREIGN":
            return binds.get(e.method)
        return None

    def rewrite_args(call, after: list) -> None:
        """Does:    peeks an opaque passed to a C handle parameter, and LOADs into an opaque field
                 or local through a typed local.
        When:    walk_list, on a statement's own call; peek_everywhere, on a call deeper in an
                 expression.
        Expects: call: a MethodCallExpr. after: the list the LOAD temporaries are recorded in.
        Returns: nothing.
        Mutates: call.args: an opaque argument becomes `opaque[H]->peek(arg)`, or for a LOAD
                 parameter a VarRef to a new `_ev_load_<n>`; after: one ("decl", name, H, target)
                 per LOAD; the shared counter.
        Fails:   does nothing for a call that is not FOREIGN; skips an argument that is not opaque,
                 a parameter that is not a handle, and a LOAD from anything but an opaque field or
                 local.
        Errors:  never.
        """
        fd = foreign_call(call)
        if fd is None:
            return
        params = list(fd.params or [])
        for i, a in enumerate(list(call.args or [])):
            if i >= len(params) or not is_opaque(a):
                continue
            h = params[i].type
            if getattr(h, "name", None) not in handles:
                continue
            if not params[i].is_load:
                call.args[i] = _opaque_call("peek", h, a, a)
                continue
            if not (
                isinstance(a, FieldAccess) and isinstance(a.obj, SelfRef) or isinstance(a, VarRef)
            ):
                continue  # an opaque field or local is LOADed into
            counter[0] += 1
            tmp = f"_ev_load_{counter[0]}"
            after.append(("decl", tmp, h, a))
            call.args[i] = _span_like(VarRef(name=tmp), a)

    def peek_everywhere(node, after: list) -> None:
        """Does:    gives every FOREIGN call inside an expression, at any depth (`(FOREIGN::f(.db)
                 == 0)`), its opaque arguments read for it.
        When:    walk_list, over each statement's fields (all but `type`) inside UNSAFE; itself,
                 recursively.
        Expects: node: an AST value: a node, a list, or anything else. after: the list rewrite_args
                 records LOADs in (walk_list passes a fresh one it does not read).
        Returns: nothing.
        Mutates: the arguments of each FOREIGN call it reaches, through rewrite_args.
        Fails:   stops at a statement list (walk_list reaches those with their own UNSAFE state), a
                 TypeRef, a non-dataclass value, and a field holding a statement or clause.
        Errors:  never.
        """
        if isinstance(node, list):
            if is_stmt_list(node):
                return
            for x in node:
                peek_everywhere(x, after)
            return
        if not dataclasses.is_dataclass(node) or isinstance(node, (TypeRef, type)):
            return
        if isinstance(node, MethodCallExpr):
            rewrite_args(node, after)
        for f in dataclasses.fields(node):
            v = getattr(node, f.name, None)
            if isinstance(v, list) or (
                dataclasses.is_dataclass(v) and not type(v).__name__.endswith(("Stmt", "Clause"))
            ):
                peek_everywhere(v, after)

    def wrap_value(value, target_is_opaque: bool):
        """Does:    wraps a typed C handle stored into an opaque.
        When:    walk_list, for a VarDecl's initializer, a field assignment and a local assignment.
        Expects: value: the stored expression. target_is_opaque: whether the target is declared
                 `opaque`.
        Returns: `opaque[H]->wrap(value)`; None when the target is not opaque or the value is not a
                 handle.
        Mutates: nothing.
        Fails:   returns None when no wrap is needed.
        Errors:  never.
        """
        h = handle_of(value)
        if target_is_opaque and h is not None:
            return _opaque_call("wrap", h, value, value)
        return None

    def is_stmt_list(v) -> bool:
        """Does:    tells whether a value is a non-empty list of statements or declarations.
        When:    peek_everywhere and descend.
        Expects: v: any value.
        Returns: True for a list whose first item is a dataclass whose class name ends in Stmt or
                 Decl.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            isinstance(v, list)
            and bool(v)
            and dataclasses.is_dataclass(v[0])
            and type(v[0]).__name__.endswith(("Stmt", "Decl"))
        )

    def descend(node, field_types: dict, local_types: dict, in_unsafe: bool) -> None:
        """Does:    rewrites every statement list a statement holds: directly (a loop's body, an
                 ELSE), or inside a clause node (`IfStmt.if_clause`, the ELIF and WHEN / MATCH arms,
                 which are `…Clause` nodes holding a `body`).
        When:    walk_list, after each statement; itself, for clause nodes.
        Expects: node: a statement or clause. field_types: the class's field name -> type name.
                 local_types: the method's local name -> type name. in_unsafe: whether the enclosing
                 code is UNSAFE.
        Returns: nothing.
        Mutates: node: each nested statement list is replaced by its rewritten copy.
        Fails:   does nothing for a node with no statement list.
        Errors:  never.
        """
        for f in dataclasses.fields(node) if dataclasses.is_dataclass(node) else ():
            v = getattr(node, f.name, None)
            if is_stmt_list(v):
                setattr(node, f.name, walk_list(v, field_types, local_types, in_unsafe))
            elif dataclasses.is_dataclass(v) and type(v).__name__.endswith("Clause"):
                descend(v, field_types, local_types, in_unsafe)
            elif (
                isinstance(v, list)
                and v
                and dataclasses.is_dataclass(v[0])
                and type(v[0]).__name__.endswith("Clause")
            ):
                for cl in v:
                    descend(cl, field_types, local_types, in_unsafe)

    def walk_list(stmts, field_types: dict, local_types: dict, in_unsafe: bool) -> list:
        """Does:    rewrites one statement list: inside UNSAFE, wraps handles stored into opaques,
                 peeks opaques passed to C handles, and surrounds a LOAD call with its typed local
                 and the wrap back.
        When:    rewrite_opaque_boundaries, for each body; descend, for nested lists; itself, for an
                 UNSAFE block's body.
        Expects: stmts: the statement list, or None. field_types: the class's field name -> type
                 name. local_types: the method's local name -> type name. in_unsafe: whether the
                 list sits inside UNSAFE.
        Returns: the new statement list; a LOAD statement becomes `H _ev_load_<n>` (H a copy
                 with fresh nids), the statement, then `target := opaque[H]->wrap(_ev_load_<n>)`.
        Mutates: the statements in place (their values, arguments and `op`); local_types: each
                 VarDecl's type; the shared counter.
        Fails:   outside UNSAFE only nested lists are visited; a chained assignment is not
                 rewritten.
        Errors:  never.
        """
        out: list = []
        for st in stmts or []:
            loads: list = []
            if isinstance(st, UnsafeStmt):
                st.body = walk_list(st.body, field_types, local_types, True)
                out.append(st)
                continue
            if isinstance(st, VarDecl):
                local_types[st.name] = getattr(st.type, "name", None)
            if in_unsafe:
                # The value's own arguments first (a FOREIGN call reading an opaque
                # field), then the value itself (a typed handle into an opaque).
                if isinstance(st, VarDecl) and st.init is not None:
                    if isinstance(st.init, MethodCallExpr):
                        rewrite_args(st.init, loads)
                    w = wrap_value(st.init, getattr(st.type, "name", None) == OPAQUE)
                    if w is not None:
                        st.init, st.op = w, ":="
                elif isinstance(st, SelfAssignStmt) and not (st.chain or []):
                    if isinstance(st.expr, MethodCallExpr):
                        rewrite_args(st.expr, loads)
                    w = wrap_value(st.expr, field_types.get(st.field) == OPAQUE)
                    if w is not None:
                        st.expr, st.op = w, ":="
                elif isinstance(st, AssignStmt) and not (st.chain or []):
                    if isinstance(st.expr, MethodCallExpr):
                        rewrite_args(st.expr, loads)
                    w = wrap_value(st.expr, local_types.get(st.name) == OPAQUE)
                    if w is not None:
                        st.expr, st.op = w, ":="
                elif isinstance(st, ExprStmt) and isinstance(st.expr, MethodCallExpr):
                    rewrite_args(st.expr, loads)
                # Then any FOREIGN call deeper in the statement's expressions (an
                # IF / WHILE condition, an operand) — a LOAD is only rewritten at the
                # top, where the statement around it can carry the typed local.
                peek_everywhere(
                    [
                        getattr(st, f.name, None)
                        for f in dataclasses.fields(st)
                        if f.name not in ("type",)
                    ],
                    [],
                )
            # Nested statement lists (IF / loop bodies) carry their own UNSAFE state.
            descend(st, field_types, local_types, in_unsafe)
            for kind, tmp, h, target in loads:
                # No initializer: the LOAD call fills it (`init` is None, as the
                # parser leaves it for `CFile f`).
                out.append(
                    _span_like(
                        VarDecl(
                            type=restamp_nids(copy.deepcopy(h)),
                            name=tmp,
                            init=cast(Any, None),
                            op="=",
                            compiler_named=True,
                        ),
                        target,
                    )
                )
            out.append(st)
            for kind, tmp, h, target in loads:
                wrapped = _opaque_call("wrap", h, _span_like(VarRef(name=tmp), target), target)
                if isinstance(target, VarRef):
                    out.append(
                        _span_like(
                            AssignStmt(name=target.name, op=":=", chain=[], expr=wrapped), target
                        )
                    )
                else:
                    out.append(
                        _span_like(
                            SelfAssignStmt(field=target.field, op=":=", chain=[], expr=wrapped),
                            target,
                        )
                    )
        return out

    for c in list(getattr(program, "classes", None) or []):
        field_types = {f.name: getattr(f.type, "name", None) for f in (c.fields or [])}
        members = [c.init] + list(c.extra_inits or []) + list(c.methods or [])
        for m in members:
            if m is None or not getattr(m, "body", None):
                continue
            local_types = {p.name: getattr(p.type, "name", None) for p in (m.params or [])}
            m.body = walk_list(m.body, field_types, local_types, False)
        if getattr(c, "cleanup", None):
            # A CLEANUP releases its C handles (`FOREIGN::pcre2_code_free_8(.code)`).
            c.cleanup = walk_list(c.cleanup, field_types, {}, False)
