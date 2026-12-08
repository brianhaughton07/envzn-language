# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/format_calls.py — the arguments of a format call, made explicit
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A format call takes its arguments as `FormatArgument...` (kernel
# FormatArgument.ev; format-argument-design.md). A developer writes the values —
# `("$1 of $2")->format(n, name)` — and this pass, between run 1 (which typed the
# receivers) and run 2 (the analysis), writes the construction the call means:
#
#   n                 →  CREATE FormatArgument(n)                (INIT chosen by run 2)
#   7  /  -1  /  2.5  →  CREATE FormatArgument(7)                (a literal's kind is its
#                         default — int64, float64 — never the narrowest INIT it fits:
#                         the CREATE check resolves a format argument's literal by its
#                         type alone, expr_diagnostics._check_create_args)
#   a value class     →  CREATE FormatArgument(v->toString()) when it implements
#                         Formattable, else CREATE FormatArgument(FormatKind.UNKNOWN)
#   an object, a FOREIGN_TYPE pointer, EMPTY
#                     →  CREATE FormatArgument(x), which run 2's call-site checker
#                         marks `format_object`; build_ir lowers it to IrFormatObject
#
# Every CREATE it writes carries `format_arg`: it is built inside the call's own
# expression, so what it borrows outlives the call. A `String.format` call is
# pointed at `Formatter.format`, the one renderer (format-argument-design Q2);
# String cannot depend on Formatter in the kernel's header order, so the call is
# what moves, not the body.
#
# A template body is rewritten as written: an argument typed by a type parameter
# becomes `CREATE FormatArgument(x)` like any other, and run 2 decides it per
# instance, where the type is concrete.
#
# Two diagnostics: E8023, a tenth argument (only `$1`–`$9` can be reached), and —
# in run 2, `diagnose_format_argument_confinement` — E8024, a FormatArgument named
# anywhere but as the element of a format parameter.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common.ast_nodes import CreateExpr, MethodCallExpr, SelfRef, StringLit, TypeRef
from compiler.analyze.resolve_names import BetweenRunsTypes, resolved_of, resolved_table
from compiler.common.type_reading import (
    array_dims,
    head_name,
    is_dynamic_array,
    is_fixed_array,
    is_ndarray,
    is_sso_array,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program

FORMAT_ARGUMENT = "FormatArgument"
MAX_ARGUMENTS = 9  # `$1` … `$9`


def _span_like(node, src):
    """Give a synthesized node the span of the source node it stands for."""
    for f in ("source_file", "col", "end_line", "end_col", "line"):
        if hasattr(src, f) and hasattr(node, f):
            setattr(node, f, getattr(src, f))
    return node


def _wrap(a, replaced=None):
    """One `FormatArgument...` argument as the CREATE that builds it."""
    c = _span_like(CreateExpr(class_name=FORMAT_ARGUMENT, args=[a]), a)
    c.format_arg = True
    c.format_replaced = replaced
    return c


def _format_tail(method_decls, call) -> int | None:
    """The index where the `FormatArgument...` tail starts, when one of these
    overloads ends in it and takes this call's fixed arguments; else None."""
    n = len(call.args or [])
    for m in method_decls:
        ps = list(getattr(m, "params", None) or [])
        if not ps or not getattr(ps[-1], "variadic", False):
            continue
        if getattr(getattr(ps[-1], "type", None), "name", None) != FORMAT_ARGUMENT:
            continue
        if n >= len(ps) - 1:
            return len(ps) - 1
    return None


def _receiver_class(call, enclosing, expr_types) -> str | None:
    obj = call.obj
    if isinstance(obj, SelfRef):
        return enclosing
    if isinstance(obj, StringLit):
        return "String"  # typed or not: a dependency's template
    t = resolved_of(expr_types, obj)
    name = head_name(t) if t is not None else None
    if name is None and type(obj).__name__ == "VarRef":
        name = obj.name  # a singleton or namespace by name
    return name


FORMATTABLE = "Formattable"


_CHAR_ARRAY_HEADS = ("char", "char32")  # the arrays with an `INTO String` (CharConverter)


def _call_site_argument(a, expr_types, tables, src):
    """(the argument to build the FormatArgument from, the one it replaced or None).
    Two kinds of argument are decided here, where run 1's types are in view: a
    character array (an error's `message` / `cause`) is formatted as the String
    `INTO String` makes of it, and a value class as `_value_class_argument` says."""
    t = resolved_of(expr_types, a)
    if t is not None and is_dynamic_array(t) and head_name(t) in _CHAR_ARRAY_HEADS:
        from compiler.common.ast_nodes import ConvertExpr

        return _span_like(ConvertExpr("INTO", a, _span_like(TypeRef(name="String"), a)), a), None
    return _value_class_argument(a, expr_types, tables, src)


def _value_class_argument(a, expr_types, tables, src):
    """A VALUE CLASS argument, decided here (Brian, 2026-10-29: option 1). A value
    class's static type is its exact type, so no run-time test is needed: one
    that implements Formattable is formatted as the text its `toString()` makes
    (a STRING over a temporary that lives for the call), and one that does not
    is UNKNOWN — `[??]` — with W10090, and the argument it replaces is returned
    beside it for the CREATE to keep (`format_replaced`). It is not borrowed as `REFERENCE
    Formattable`: a value class does not bind to a REFERENCE interface parameter
    (gh #496). Anything else is returned unchanged, with None."""
    from compiler.common import primitives
    from compiler.common.ast_nodes import ClassKind, FieldAccess, VarRef

    t = resolved_of(expr_types, a)
    name = head_name(t) if t is not None else None
    if (
        not name
        or primitives.is_primitive(name)
        or is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_ndarray(t)
    ):
        return a, None
    d = tables.lookup_class(name)
    if d is None or getattr(d, "class_kind", None) is not ClassKind.VALUE_CLASS:
        return a, None
    if implements_formattable(name, tables):
        return _span_like(
            MethodCallExpr(obj=a, method="toString", args=[], used_arrow=True), a
        ), None
    report_not_formattable(a, name, src)
    unknown = _span_like(
        FieldAccess(obj=_span_like(VarRef(name="FormatKind"), a), field="UNKNOWN"), a
    )
    return unknown, a


def implements_formattable(class_name: str, tables) -> bool:
    from compiler.analyze.type_hierarchy import build_type_hierarchy

    h = getattr(tables, "hierarchy", None) or build_type_hierarchy(tables)
    return bool(h.class_implements_interface(class_name, FORMATTABLE))


def report_not_formattable(arg, type_name: str, src: str) -> None:
    detail = f"`{type_name}` does not implement Formattable, so this argument prints `[??]`"
    if ces._ces:
        ces._ces.report_warning(
            10090,
            getattr(arg, "source_file", "") or src,
            getattr(arg, "line", 0) or 0,
            getattr(arg, "col", 0) or 0,
            at=arg,
            detail=detail,
        )


def _report_too_many(call, n: int, src: str) -> None:
    detail = (
        f"this format call passes {n} arguments; a template reaches `$1` to "
        f"`$9`, so the tenth and every one after it could never print"
    )
    if ces._ces:
        ces._ces.report_error(
            8023,
            getattr(call, "source_file", "") or src,
            getattr(call, "line", 0) or 0,
            getattr(call, "col", 0) or 0,
            at=call,
            stop_compilation=False,
            detail=detail,
        )
    else:
        raise ValueError(f"E8023: {detail}")


def _to_formatter(call, receiver_class, args, tail) -> None:
    """`s->format(…)` → `CREATE Formatter()->format(s, …)` and
    `s->formatWith(mode, …)` → `CREATE Formatter(mode)->format(s, …)`: a format
    call on a String or a DynamicString (whose text is read with `toString()`) is
    compiled against the one renderer. Their own bodies are unreachable: neither
    class may depend on Formatter in the kernel's header order."""
    if receiver_class not in ("String", "DynamicString") or call.method not in (
        "format",
        "formatWith",
    ):
        return
    recv = call.obj
    if receiver_class == "DynamicString":
        recv = _span_like(
            MethodCallExpr(obj=recv, method="toString", args=[], used_arrow=True), call
        )
    fixed, pack = list(args[:tail]), list(args[tail:])
    call.obj = _span_like(CreateExpr(class_name="Formatter", args=fixed), call)
    call.method = "format"
    call.args = [recv] + pack


def rewrite_format_calls(program: "Program", dependency_templates=()) -> None:
    """Rewrite every `FormatArgument...` call's tail in place (see the header).

    `dependency_templates`: the generics a dependency publishes, re-parsed from
    its source and instantiated here, so their format calls are rewritten here
    too. Run 1 typed none of their nodes; a receiver in one is found only by
    its shape (a string literal), which is every receiver a published template
    has today. Their node ids are fresh (restamp_nids), so this program's
    expr_types answers nothing about them rather than something wrong."""
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    # Between the runs: run 1's types, resolved node by node (`BetweenRunsTypes`).
    expr_types = BetweenRunsTypes(program)
    src = getattr(program, "source_file", "") or ""
    decls: dict = {}

    def methods_of(name):
        if name not in decls:
            d = tables.lookup_class(name) if name else None
            decls[name] = list(getattr(d, "methods", None) or []) if d is not None else []
        return decls[name]

    def rewrite(call, enclosing):
        rc = _receiver_class(call, enclosing, expr_types)
        if not rc:
            return
        tail = _format_tail([m for m in methods_of(rc) if m.name == call.method], call)
        if tail is None:
            return
        args = list(call.args or [])
        if any(isinstance(a, CreateExpr) and a.format_arg for a in args[tail:]):
            return  # already rewritten (an instance copy)
        if len(args) - tail == 1:
            ft = resolved_of(expr_types, args[tail])
            if head_name(ft) == FORMAT_ARGUMENT:
                # A forwarded pack: a `FormatArgument...` parameter passed on whole
                # (`f->format(tmpl, args)` inside Stdio.formatPrint).
                _to_formatter(call, rc, args, tail)
                return
        if len(args) - tail > MAX_ARGUMENTS:
            _report_too_many(call, len(args) - tail, src)
        call.args = args[:tail] + [
            _wrap(*_call_site_argument(a, expr_types, tables, src)) for a in args[tail:]
        ]
        _to_formatter(call, rc, call.args, tail)

    # Fields that hold types or metadata, never code: a walk into them finds
    # nothing to rewrite (and `origin` / `template_args` share nodes with others).
    skip = {
        "type",
        "return_type",
        "resolved_init_params",
        "origin",
        "template_args",
        "instantiated_from",
        "qualifier",
        "implements_refs",
        "extends_ref",
        "type_args",
        "target",
    }

    def walk(node, enclosing):
        if node is None or isinstance(node, (str, bytes, int, float, bool)):
            return
        if isinstance(node, (list, tuple)):
            for x in node:
                walk(x, enclosing)
            return
        if not dataclasses.is_dataclass(node) or isinstance(node, TypeRef):
            return
        if isinstance(node, MethodCallExpr):
            for a in node.args or []:
                walk(a, enclosing)
            walk(node.obj, enclosing)
            rewrite(node, enclosing)
            return
        for f in dataclasses.fields(node):
            if f.name not in skip:
                walk(getattr(node, f.name, None), enclosing)

    for c in list(getattr(program, "classes", None) or []):
        walk(
            [c.init]
            + list(c.extra_inits or [])
            + list(c.methods or [])
            + list(getattr(c, "operators", None) or [])
            + [getattr(c, "cleanup", None)],
            c.name,
        )
    for d in dependency_templates:
        walk(
            [getattr(d, "init", None)]
            + list(getattr(d, "extra_inits", None) or [])
            + list(getattr(d, "methods", None) or [])
            + list(getattr(d, "operators", None) or [])
            + [getattr(d, "cleanup", None)],
            d.name,
        )
    for cv in list(getattr(program, "conversions", None) or []):
        # A CONVERSIONS host may arrive as a ConversionsDecl (operators + helpers)
        # or as the ClassDecl it lowers to (operators + methods).
        walk(
            list(getattr(cv, "operators", None) or [])
            + list(getattr(cv, "helpers", None) or [])
            + list(getattr(cv, "methods", None) or []),
            cv.name,
        )


# ── E8024 — a FormatArgument outside a format call (format-argument-design §7.5) ─
# A FormatArgument may borrow, so it is confined to the format call that built it:
# the element of a `FormatArgument...` parameter, or a `REFERENCE FormatArgument[]`
# or `REFERENCE FormatArgument` parameter of a renderer. A field, a local, a return, any other parameter, an
# array or a dictionary of it could outlive what it borrows. The kernel's own
# FormatArgument class (its INITs and accessors) is the one place it is the type
# of SELF.
def _names_format_argument(t) -> bool:
    if t is None:
        return False
    if getattr(t, "name", None) == FORMAT_ARGUMENT:
        return True
    return any(_names_format_argument(p) for p in (getattr(t, "params", None) or []))


def _confine_report(node, src, detail) -> None:
    if ces._ces:
        ces._ces.report_error(
            8024,
            getattr(node, "source_file", "") or src,
            getattr(node, "line", 0) or 0,
            getattr(node, "col", 0) or 0,
            at=node,
            stop_compilation=False,
            detail=detail,
        )
    else:
        raise ValueError(f"E8024: {detail}")


def diagnose_format_argument_confinement(program: "Program", index=None) -> None:
    from compiler.analyze.acceptance.obligations import FORMAT_ARGUMENT_CONFINED
    from compiler.analyze.acceptance.proof import vouch

    src = getattr(program, "source_file", "") or ""
    for c in list(getattr(program, "classes", None) or []):
        if c.name == FORMAT_ARGUMENT:
            continue
        if getattr(c, "template_id", None) == "ENVZN:NativeArray" and getattr(
            c, "is_primitive", False
        ):
            # The carrier of a `FormatArgument...` pack itself: behind the switch
            # gate the pack IS `NativeArray[FormatArgument]` (§19.2), whose generic
            # bodies (remove, clone, …) are the array's, not a developer's escape.
            # The confinement holds at every use of the pack, checked above, so
            # the carrier's own FormatArgument locals are proven confined.
            for m in [c.init] + list(c.extra_inits or []) + list(c.methods or []):
                for local in _format_argument_locals(m):
                    vouch(program, local, FORMAT_ARGUMENT_CONFINED, "format_pack_carrier")
            continue
        for f in c.fields or []:
            if _names_format_argument(f.type):
                _confine_report(
                    f,
                    src,
                    f"field `{f.name}` holds a FormatArgument, which "
                    f"may borrow and must not outlive its format call",
                )
        bodies = [c.init] + list(c.extra_inits or []) + list(c.methods or [])
        for m in bodies:
            if m is None:
                continue
            for p in getattr(m, "params", None) or []:
                t = p.type
                if not _names_format_argument(t):
                    continue
                borrowed = getattr(p, "is_reference", False) or getattr(t, "is_reference", False)
                ok = (getattr(p, "variadic", False) and t.name == FORMAT_ARGUMENT) or (
                    borrowed and t.name == FORMAT_ARGUMENT and not t.params
                )
                if not ok:
                    _confine_report(
                        p,
                        src,
                        f"parameter `{p.name}`: a FormatArgument is "
                        f"taken only as `FormatArgument...`, "
                        f"`REFERENCE FormatArgument[]` or "
                        f"`REFERENCE FormatArgument`",
                    )
            rt = getattr(m, "return_type", None)
            if _names_format_argument(rt):
                _confine_report(
                    m,
                    src,
                    f"`{getattr(m, 'name', '?')}` returns a FormatArgument, "
                    f"which could outlive what it borrows",
                )
            for local in _format_argument_locals(m):
                _confine_report(
                    local,
                    src,
                    f"local `{local.name}` holds a FormatArgument, which "
                    f"may borrow and must not outlive its format call",
                )


def _format_argument_locals(method):
    """Every local declared with a FormatArgument in its type, in `method`'s body."""
    from compiler.common.ast_nodes import VarDecl

    if method is None:
        return
    stack = list(getattr(method, "body", None) or [])
    while stack:
        n = stack.pop()
        if isinstance(n, VarDecl) and _names_format_argument(n.type):
            yield n
        if isinstance(n, (list, tuple)):
            stack.extend(n)
        elif dataclasses.is_dataclass(n) and not isinstance(n, TypeRef):
            for f in dataclasses.fields(n):
                v = getattr(n, f.name, None)
                if isinstance(v, (list, tuple)) or (
                    dataclasses.is_dataclass(v) and not isinstance(v, TypeRef)
                ):
                    stack.append(v)


# ── run 2: which format arguments are HANDLES (format-argument-design §4) ────
# A format argument that is a class or interface object, a FOREIGN_TYPE pointer,
# an array, or EMPTY is a handle no FormatArgument INIT takes. It is marked
# `format_object`, the call-site checker leaves it alone, and build_ir lowers it
# to IrFormatObject: ABSENT for a null handle, FORMATTABLE when the object
# implements Formattable (a run-time test on the object), UNKNOWN otherwise.
TEXT_TYPES = frozenset({"String", "DynamicString", "ByteBuffer", "DynamicByteBuffer"})


def is_format_handle(arg, expr_types, tables) -> bool:
    from compiler.common import primitives

    if type(arg).__name__ == "NoneLit":
        return True
    t = resolved_of(expr_types, arg)
    if t is None:
        return False
    if (
        is_dynamic_array(t)
        or (array_dims(t) if is_fixed_array(t) else None)
        or is_ndarray(t)
        or is_sso_array(t)
    ):
        return True
    name = head_name(t) or ""
    if name in TEXT_TYPES or primitives.is_primitive(name):
        return False
    if name in (getattr(tables, "foreign_type_names", None) or set()):
        return True
    if tables.lookup_interface(name) is not None:
        return True
    d = tables.lookup_class(name)
    if d is None:
        return False
    from compiler.common.ast_nodes import ClassKind

    return not (
        getattr(d, "is_primitive", False) or getattr(d, "class_kind", None) is ClassKind.VALUE_CLASS
    )


def _warn_if_not_formattable(arg, expr_types, tables, src) -> None:
    """W10090 on a class or interface handle whose static type does not
    implement Formattable: its object may still (the run-time test), so this
    is a warning that it may print `[??]` (format-argument-design §4)."""
    t = resolved_of(expr_types, arg)
    name = head_name(t) if t is not None else None
    if not name or name == FORMATTABLE or is_dynamic_array(t):
        return
    if tables.lookup_interface(name) is not None:
        from compiler.analyze.type_hierarchy import build_type_hierarchy

        h = getattr(tables, "hierarchy", None) or build_type_hierarchy(tables)
        if h.interface_is_or_extends(name, FORMATTABLE):
            return
    elif tables.lookup_class(name) is None or implements_formattable(name, tables):
        return
    report_not_formattable(arg, name, src)


def classify_format_arguments(program: "Program", index=None) -> None:
    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program, index)
    if tables is None or expr_types is None:
        return
    stack: list = list(getattr(program, "classes", None) or [])
    stack += list(getattr(program, "conversions", None) or [])
    while stack:
        n = stack.pop()
        if isinstance(n, (list, tuple)):
            stack.extend(n)
            continue
        if not dataclasses.is_dataclass(n) or isinstance(n, TypeRef):
            continue
        if isinstance(n, CreateExpr) and n.format_arg and n.args:
            n.format_object = is_format_handle(n.args[0], expr_types, tables)
            if n.format_object:
                _warn_if_not_formattable(
                    n.args[0], expr_types, tables, getattr(program, "source_file", "") or ""
                )
        for f in dataclasses.fields(n):
            if f.name in (
                "type",
                "return_type",
                "resolved_init_params",
                "origin",
                "template_args",
                "instantiated_from",
                "type_args",
                "target",
            ):
                continue
            v = getattr(n, f.name, None)
            if isinstance(v, (list, tuple)) or (
                dataclasses.is_dataclass(v) and not isinstance(v, (TypeRef, type))
            ):
                stack.append(v)
