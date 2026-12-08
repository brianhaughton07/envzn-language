# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/arg_ownership_diagnostics.py — borrow-into-owning-param check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.arg_ownership_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire E3038 when a borrowed value (a `REFERENCE T` — e.g. an `Array[T]`
#   element read `arr[i]`, a REFERENCE local/field/param, …) is passed to a
#   parameter that takes ownership of a heap class by value. A borrow points at
#   storage owned elsewhere, so it cannot be moved or copied into an owning
#   parameter (`_ev_unique<T>` is always-owning — wrapping a borrow would
#   double-free). Without this pass the mismatch reaches codegen and dies as an
#   opaque clang error (E9028); here it becomes a located Envzn diagnostic that
#   names the fix: clone the element (`arr[i]->clone()`), deep-copy it
#   (`arr[i]->clone()`), or change the parameter to `REFERENCE T`.
#
#   Bug #150 case (a). Depends on expr_typing marking an `Array[T]` /
#   operator[]-`RETURNS REFERENCE T` subscript result `is_reference=True`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_arg_ownership(program)          — pass entry
#   _param_takes_owned_class(param, tables)  — owning-heap-class param predicate
#   _arg_is_borrow(arg, expr_types)          — borrow-expression predicate
#   _callee_params(call, current, tables, expr_types) — resolve callee signature
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.arg_ownership_diagnostics — E3038 borrow→owning-param check."""

from __future__ import annotations
from typing import TYPE_CHECKING
from compiler.analyze.resolve_names import is_read_only_borrow, resolved_of, resolved_table
from compiler.common.type_reading import (
    head_args,
    head_name,
    is_dynamic_array,
    is_mutable_reference,
    is_reference,
)

from compiler.common import ces
from compiler.analyze.control_flow_scope import executable_bodies, index_for
from compiler.common import primitives
from compiler.common.ast_nodes import (
    MethodCallExpr,
    CreateExpr,
    SelfRef,
    VarRef,
    FieldAccess,
    UnsafeStmt,
)
from compiler.analyze.support import _all_inits

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


# Value classes (Bug #55) emit as bare VALUES, not owning handles, so a borrow
# binds — exclude them so the check targets only the owning-handle param.
#
# PER-TYPE, for the text family, below. A by-value `String` / `ByteBuffer` /
#     `Dynamic*` parameter lowers to a borrow *by its own ABI*, in any method,
#     override or not.
#
# The prose that stood here until 2026-08-13 asserted (1) was the ONLY axis and
# that "there is only ONE String param ABI — `const _ev_unique<String>&`". That
# was true when written and is now false: the borrow-ABI unification (#292,
# 2026-08-10) flipped String/ByteBuffer to `const T*`, which
# `docs/ir_spec_appendix.md:22` records as "a plain, read-only borrow" and I.I(c.i)
# states as the language rule. With only (1) in force the check rejected the
# constitution's own example — the one whose comment reads "no copy, no E3038"
# (gh #207) — and blocked the Data module.
#
# READ the shared set, never redeclare it: a name list encoding an ABI fact goes
# stale silently the moment the ABI moves, which is exactly what happened here.
# See type_lowering._ALWAYS_PRESENT — a function, not an import-time snapshot.
def _NON_OWNING_CLASS_NAMES() -> frozenset:
    return primitives.borrow_param_class_names()


def diagnose_arg_ownership(program: "Program", index=None) -> None:
    """Walk every executable body; for each call, fire E3038 on any
    argument that is a borrow bound to a by-value owning-class parameter."""
    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program, index)
    if tables is None or expr_types is None:
        return
    source_file = getattr(program, "source_file", "")
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP — off the node index. The loop this replaces read a nonexistent
    # `additional_inits` (the field is `extra_inits`), so a call in a second INIT
    # was never checked, and it skipped operators and CLEANUP (Phase 7 of 11,
    # step 11). `may_mutate_self`: an INIT, a MODIFY or AUTO method and CLEANUP
    # may change SELF's fields; an operator has none to move; any other METHOD
    # may not (E1098), which the field-move check below needs (param-modes G4).
    index = index_for(program, index, source_file)
    for owner, cls, body in executable_bodies(index):
        may_mutate = type(owner).__name__ != "MethodDecl" or bool(
            getattr(owner, "is_modify", False) or getattr(owner, "is_auto", False)
        )
        _walk(body, getattr(cls, "name", None), tables, expr_types, source_file, may_mutate)
    # E2102 — a FOREIGN BIND LOAD call-arg must be a named variable (the C function
    # writes through the buffer's storage; a temporary's storage isn't observable
    # after the call). RELOCATED from the first-gen emitter
    # (_emit_foreign_bind_call, emit/emitter.py:2593; the evir emitter is
    # error-code-free). Fires at analysis time for both backends.
    _check_foreign_load_args(program, source_file, index)


def _check_foreign_load_args(program, source_file, index) -> None:
    foreigns = {getattr(fd, "name", None): fd for fd in (getattr(program, "foreigns", None) or [])}
    if not foreigns:
        return
    # Typed C handles (`FOREIGN_TYPE BIND (sqlite3 *) SQLITE3`). A LOAD of one
    # may land straight in an `opaque` self-field inside UNSAFE (I.I.viii (c.i)):
    # the emitter fills a typed temporary through `&temp`, then wraps it into
    # the field — the out-param form of the `.db = handle` auto-wrap.
    handle_names = frozenset(
        tb.name
        for tb in getattr(program, "foreign_type_binds", [])
        if getattr(tb, "kind", None) == "concrete"
    )

    def opaque_field(arg, cls) -> bool:
        if not (isinstance(arg, FieldAccess) and isinstance(arg.obj, SelfRef)):
            return False
        for f in getattr(cls, "fields", None) or []:
            if getattr(f, "name", None) == arg.field:
                return getattr(getattr(f, "type", None), "name", None) == "opaque"
        return False

    def walk(node, cls, in_unsafe) -> None:
        if node is None or isinstance(node, (str, int, float, bool)):
            return
        if isinstance(node, (list, tuple)):
            for x in node:
                walk(x, cls, in_unsafe)
            return
        if isinstance(node, UnsafeStmt):
            walk(node.body, cls, True)
            return
        # FOREIGN call sentinel: MethodCallExpr(obj=VarRef("FOREIGN"), method=name).
        _n_obj = getattr(node, "obj", None)
        # BIND then test — see pipe_caller_diagnostics for the same shape.
        if (
            isinstance(node, MethodCallExpr)
            and isinstance(_n_obj, VarRef)
            and _n_obj.name == "FOREIGN"
        ):
            decl = foreigns.get(node.method)
            if decl is not None:
                params = getattr(decl, "params", None) or []
                for i, arg in enumerate(node.args or []):
                    param = params[i] if i < len(params) else None
                    if param is None or not getattr(param, "is_load", False):
                        continue
                    if isinstance(arg, VarRef):
                        # The C function WRITES a LOAD argument: a read-only borrow
                        # would be written through (gh #556) — E6067, as for a
                        # MUTABLE REFERENCE parameter.
                        if _arg_is_readonly_borrow(arg, resolved_table(program) or {}):
                            _report_load_through_borrow(node, arg, param, source_file)
                        continue
                    is_handle = getattr(getattr(param, "type", None), "name", None) in handle_names
                    if is_handle and in_unsafe and opaque_field(arg, cls):
                        continue
                    if ces._ces:
                        if is_handle and opaque_field(arg, cls):
                            detail = (
                                f"`.{arg.field}` is an `opaque` field; "
                                f"a LOAD lands in it only inside UNSAFE"
                            )
                        else:
                            detail = (
                                f"argument {i + 1} of `{node.method}` is not a "
                                f"named variable; the callee's write would be lost"
                            )
                        # Reported AT the argument, with its span: the call
                        # may carry several, and only one is wrong.
                        ces._ces.report_fatal(
                            2102,
                            getattr(node, "source_file", source_file) or source_file,
                            getattr(arg, "line", 0) or getattr(node, "line", 0) or 0,
                            getattr(arg, "col", 0) or 0,
                            detail=detail,
                            at=arg,
                        )
        if hasattr(node, "__dict__"):
            for v in vars(node).values():
                walk(v, cls, in_unsafe)

    for _owner, cls, body in executable_bodies(index):
        walk(body, cls, False)


# DEAD-CANDIDATE 2026-10-08 — the class-by-class loops replaced by `executable_bodies`
# (Phase 7 of 11, step 11). Both read `additional_inits`, a field no class has.
#     source_file = getattr(program, "source_file", "")
#     for c in program.classes:
#         # (body, may_mutate_self) — an INIT and a MODIFY method may change the
#         # fields of `self`; any other method may not (E1098), which is what the
#         # field-move check below needs to know (param-modes G4).
#         bodies = []
#         # BIND then test — `getattr(...) is not None` narrows the temporary,
#         # not `c.init`. Same shape as over_retention_diagnostics.
#         _init = getattr(c, "init", None)
#         if _init is not None:
#             bodies.append((_init.body, True))
#         for ii in (getattr(c, "additional_inits", None) or []):
#             bodies.append((ii.body, True))
#         for m in c.methods:
#             bodies.append((getattr(m, "body", None) or [],
#                            bool(getattr(m, "is_modify", False) or getattr(m, "is_auto", False))))
#         for body, may_mutate in bodies:
#             _walk(body, c.name, tables, expr_types, source_file, may_mutate)
#     for c in program.classes:
#         bodies = []
#         # BIND then test — `getattr(...) is not None` narrows the temporary,
#         # not `c.init`. Same shape as over_retention_diagnostics.
#         _init = getattr(c, "init", None)
#         if _init is not None:
#             bodies.append(_init.body)
#         for ii in (getattr(c, "additional_inits", None) or []):
#             bodies.append(ii.body)
#         for m in c.methods:
#             bodies.append(getattr(m, "body", None) or [])
#         for b in bodies:
#             walk(b)


def _walk(node, current_class, tables, expr_types, source_file, may_mutate_self=True) -> None:
    """Generic recursive AST walk — visits every node, checks each call
    expression, and recurses into all child fields (so nested-call args are
    checked too)."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for x in node:
            _walk(x, current_class, tables, expr_types, source_file, may_mutate_self)
        return
    if isinstance(node, (MethodCallExpr, CreateExpr)):
        _check_call(node, current_class, tables, expr_types, source_file, may_mutate_self)
    if hasattr(node, "__dict__"):
        for v in vars(node).values():
            _walk(v, current_class, tables, expr_types, source_file, may_mutate_self)


def _check_call(call, current_class, tables, expr_types, source_file, may_mutate_self=True) -> None:
    params, args, cls_name, mname = _callee_params(call, current_class, tables, expr_types)
    if not params or not args:
        return
    for i, (param, arg) in enumerate(zip(params, args)):
        if getattr(param, "variadic", False):
            continue
        if getattr(param, "is_mutable_reference", False) and _arg_is_readonly_borrow(
            arg, expr_types
        ):
            _report_loosening(call, arg, param, current_class, tables, source_file)
        if (
            not may_mutate_self
            and _param_consumes(param)
            and _self_owned_field(arg, current_class, tables)
        ):
            _report_field_move(call, arg, param, current_class, tables, source_file)
        if _arg_is_borrow(arg, expr_types) and (
            _param_takes_owned_class(param, tables)
            or _type_param_borrow_into_move(param, arg, current_class, tables, expr_types)
            or _instantiated_move_takes_object(param, call, cls_name, tables, expr_types)
            or _method_type_arg_move_takes_object(param, call, cls_name, mname, tables)
        ):
            line = getattr(call, "line", 0) or getattr(arg, "line", 0)
            pname = getattr(param, "name", "?")
            tname = getattr(getattr(param, "type", None), "name", "?")
            if ces._ces:
                # gh #208. `source_file` is the PROGRAM's, which is EMPTY on a
                # merged multi-file module (driver/module_build.py merges one Program from
                # many files), so this reported `at :284:0` — a line and column
                # against no file at all, precise and unnavigable. Worse, the
                # interactive-override hint is built from the same string, so
                # `add ':284:0 = A' to .evrc` names no site.
                #
                # Ask the NODE first (`ces.file_of` exists for exactly this), then
                # fall back to the enclosing class's own `source_file`, which every
                # declaration carries, and only then to the program's.
                _owner = (
                    tables.lookup_class(current_class)
                    if (current_class and hasattr(tables, "lookup_class"))
                    else None
                )
                _src = (
                    ces.file_of(arg)
                    or ces.file_of(call)
                    or getattr(_owner, "source_file", "")
                    or source_file
                )
                # `at=` so the caret sizes to the offending ARGUMENT rather than
                # rendering the bare point this site produced before (#15).
                ces._ces.report_fatal(3038, _src, line, 0, at=arg)
            # CES-unset (pass-unit-test) path — surface the code as a
            # ValueError so the harness sees it (mirrors the family
            # convention; report_fatal raises first when CES is live).
            raise ValueError(
                f"[E3038] line {line}: borrowed `REFERENCE {tname}` passed to "
                f"owning parameter `{pname}` — clone it (`->clone()`) "
                f"or make the parameter `REFERENCE {tname}`"
            )


def _arg_is_readonly_borrow(arg, expr_types) -> bool:
    """True when `arg` is a READ-ONLY borrow: expr_typing marks a `REFERENCE`
    binding `is_reference` and a `MUTABLE REFERENCE` one `is_mutable_reference`,
    never both, so the first flag alone identifies the read-only case. An element
    of a read-only array (`frozen[0]`) is read through the array's borrow and is
    read-only too."""
    return is_read_only_borrow(expr_types, arg)


def _report_load_through_borrow(call, arg, param, source_file) -> None:
    """E6067 (situation `argument`) for a FOREIGN `LOAD` parameter: the C function
    writes the buffer and the call resets its filled length, so a read-only
    `REFERENCE` argument would be written through (gh #556)."""
    line = getattr(call, "line", 0) or getattr(arg, "line", 0)
    pname = getattr(param, "name", "?")
    if ces._ces:
        ces._ces.report_fatal(
            6067,
            ces.file_of(arg) or ces.file_of(call) or source_file,
            line,
            0,
            at=arg,
            situation="argument",
            detail=(
                f"parameter `{pname}` of `{getattr(call, 'method', '?')}` is a LOAD the C "
                f"function writes, but the argument is a read-only `REFERENCE` — take "
                f"it as `MUTABLE REFERENCE`, or pass an owned buffer"
            ),
        )
    raise ValueError(f"[E6067] line {line}: read-only `REFERENCE` passed to LOAD `{pname}`")


def _report_loosening(call, arg, param, current_class, tables, source_file) -> None:
    """E6067 (situation `argument`) — param-modes G2, I.I.vi(a.ii). A read-only
    `REFERENCE` handed to a `MUTABLE REFERENCE` parameter WIDENS the borrow: the
    callee could write what the caller was only allowed to read. `=@` already
    rejected this (I.I.ix(c)); the call boundary did not, and the value reached
    C++ as a `const T*` passed where `T*` was expected."""
    line = getattr(call, "line", 0) or getattr(arg, "line", 0)
    pname = getattr(param, "name", "?")
    tname = getattr(getattr(param, "type", None), "name", "?")
    if ces._ces:
        _owner = (
            tables.lookup_class(current_class)
            if (current_class and hasattr(tables, "lookup_class"))
            else None
        )
        _src = (
            ces.file_of(arg)
            or ces.file_of(call)
            or getattr(_owner, "source_file", "")
            or source_file
        )
        ces._ces.report_fatal(
            6067,
            _src,
            line,
            0,
            at=arg,
            situation="argument",
            detail=(
                f"parameter `{pname}` is `MUTABLE REFERENCE {tname}`, but the argument "
                f"is a read-only `REFERENCE` — take the caller's value as "
                f"`MUTABLE REFERENCE` too, or pass an owned value"
            ),
        )
    raise ValueError(
        f"[E6067] line {line}: read-only `REFERENCE {tname}` passed to "
        f"`MUTABLE REFERENCE` parameter `{pname}` — loosening a borrow"
    )


def _param_consumes(param) -> bool:
    """True when the parameter takes ownership of its argument, so a field
    handed to it is moved OUT of the object: a plain non-blittable parameter
    (param-modes Phase 2)."""
    return bool(getattr(param, "owns", False))


def _self_owned_field(arg, current_class, tables):
    """The field name when `arg` is `.f` — a field of `self` that `self` OWNS:
    not a REFERENCE field (moving a borrow is E3038's business) and not a
    blittable value (moving one is a copy that leaves the field untouched)."""
    if not (isinstance(arg, FieldAccess) and isinstance(getattr(arg, "obj", None), SelfRef)):
        return None
    owner = (
        tables.lookup_class(current_class)
        if (current_class and hasattr(tables, "lookup_class"))
        else None
    )
    f = next(
        (
            f
            for f in (getattr(owner, "fields", None) or [])
            if getattr(f, "name", None) == arg.field
        ),
        None,
    )
    if f is None:
        return None
    # A CONSTANT is never moved, it is copied: the one legal answer at an owning
    # parameter is a copy, which build_ir's `normalize_constant_args` makes (as it
    # does for the namespace form `Names.NAME`). Nothing leaves the field.
    if getattr(f, "is_constant", False):
        return None
    if getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False):
        return None
    t = getattr(f, "type", None)
    if t is None:
        return None
    if (
        getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
    ):
        return arg.field
    name = getattr(t, "name", "") or ""
    if name in (getattr(tables, "interfaces", None) or {}):
        return arg.field
    decl = tables.lookup_class(name) if hasattr(tables, "lookup_class") else None
    if decl is None:
        return None
    # An ordinary CLASS always lives behind an owning handle, whatever its fields:
    # `blittable_types` also lists a class whose fields are all blittable, but the
    # class itself is still a heap object, so moving it out empties the field. Only
    # a VALUE CLASS is held inline, and only a blittable one moves by a copy.
    if getattr(decl, "is_value_class", False):
        return None if name in (getattr(tables, "blittable_types", None) or set()) else arg.field
    return arg.field


def _report_field_move(call, arg, param, current_class, tables, source_file) -> None:
    """E1098 (situation `field_move`) — param-modes G4, I.I.vi(a.ii). Handing an
    owned field to a parameter that consumes it leaves the field `EMPTY`: a change
    to `self`, which only an INIT or a `MODIFY` method may make."""
    line = getattr(call, "line", 0) or getattr(arg, "line", 0)
    fname = getattr(arg, "field", "?")
    pname = getattr(param, "name", "?")
    if ces._ces:
        _owner = (
            tables.lookup_class(current_class)
            if (current_class and hasattr(tables, "lookup_class"))
            else None
        )
        _src = (
            ces.file_of(arg)
            or ces.file_of(call)
            or getattr(_owner, "source_file", "")
            or source_file
        )
        ces._ces.report_fatal(
            1098,
            _src,
            line,
            0,
            at=arg,
            situation="field_move",
            detail=(
                f"`.{fname}` is moved into `{pname}`, which takes ownership, leaving "
                f"the field EMPTY — mark the method MODIFY, or pass "
                f"`DUPLICATE .{fname}` to keep the field"
            ),
        )
    raise ValueError(
        f"[E1098] line {line}: `.{fname}` moved into owning parameter `{pname}` "
        f"from a non-MODIFY method"
    )


def _param_takes_owned_class(param, tables) -> bool:
    """True when `param` takes ownership of a heap class by value — the one
    shape a borrow cannot satisfy. Excludes REFERENCE / MUTABLE REFERENCE
    params (they accept a borrow), arrays / optionals, primitives, and the
    non-owning class set (String + the value classes)."""
    t = getattr(param, "type", None)
    if t is None or getattr(t, "is_array", False) or getattr(t, "is_optional", False):
        return False
    if getattr(param, "is_reference", False) or getattr(param, "is_mutable_reference", False):
        return False
    name = getattr(t, "name", None)
    if not name:
        return False
    # The text family binds a read-only borrow — but ONLY when the param does
    # not own. Owning is an ownership TRANSFER and the ABI says so: type_lowering
    # gates the borrow form on `is_handle_abi_class(t) and not p.is_move`. The
    # shapes, measured, not inferred:
    #
    #     METHOD byref(REFERENCE String s)  ->  const String*          (borrow)
    #     METHOD owned(String s)            ->  _ev_unique<String>     (owning handle)
    #
    # A `String` never lowers by VALUE; an owning parameter takes the owning HANDLE by value,
    # which is the ownership transfer. A borrow is a `const String*` and cannot
    # produce an owning handle, so E3038 is right to fire on that one shape.
    #
    # Exempting the type without the owning condition is too broad by exactly this
    # case, and it errs in the dangerous direction: it SILENCES E3038 on a real
    # ownership violation, which then reaches emit as the E9039 catch-all. Measured
    # — PROD reports E3038 on `consume(String)` given a borrow; a type-only
    # exemption reported E9039.
    if name in _NON_OWNING_CLASS_NAMES() and not getattr(param, "owns", False):
        return False
    return tables.is_class(name)


def _type_param_borrow_into_move(param, arg, current_class, tables, expr_types) -> bool:
    """True when a generic body passes a borrow typed as one of its OWN type
    parameters into an owning slot of that same type parameter.

    `_param_takes_owned_class` asks `tables.is_class`, which is False for a
    type parameter, so `T` never counted as owning and this reached clang
    only when someone instantiated with an object: `ProHashDictionary.insertCopy`
    passed its borrowed `value` to `insertSlice(…, V value)`, which built
    for every `V` the smokes used (`int64`) and failed at the first `String`.
    The body does not know its instantiation, so it is checked against the
    stricter case — an object, where the borrow cannot become an owner
    (param-modes-design §7 risk 3). At a blittable instantiation the copy would
    have been free; the remedy, `DUPLICATE`, costs nothing there either."""
    if not getattr(param, "owns", False):
        return False
    pt = getattr(param, "type", None)
    if pt is None or getattr(pt, "is_array", False):
        return False
    at = resolved_of(expr_types, arg)
    aname = head_name(at)
    if not aname or aname != getattr(pt, "name", None) or is_dynamic_array(at):
        return False
    cls = (
        tables.lookup_class(current_class)
        if current_class and hasattr(tables, "lookup_class")
        else None
    )
    return aname in (getattr(cls, "type_params", None) or ())


def _instantiated_move_takes_object(param, call, cls_name, tables, expr_types) -> bool:
    """True when a `T` slot of an INSTANTIATED generic receives an object.

    `.members->append(p)` on `Array[Person]`: the slot is `T`, and T is only
    `Person` through the receiver's type argument. `_param_takes_owned_class`
    sees the bare `T` and answers no, so a borrowed `Person` reached clang
    (cloneSmoke, param-modes Phase 1). Before Phase 1 the same call compiled
    because a plain borrowed parameter was silently cloned into the slot; spec
    §4.3 makes that copy the developer's to write — `append(DUPLICATE p)`."""
    if not getattr(param, "owns", False) or not cls_name:
        return False
    pt = getattr(param, "type", None)
    if pt is None or getattr(pt, "is_array", False):
        return False
    base = cls_name.split("[", 1)[0].split("<", 1)[0]
    decl = tables.lookup_class(base) if hasattr(tables, "lookup_class") else None
    tps = list(getattr(decl, "type_params", None) or [])
    if getattr(pt, "name", None) not in tps:
        return False
    recv = getattr(call, "obj", None)
    rt = resolved_of(expr_types, recv) if recv is not None else None
    targs = list(head_args(rt) or [])
    i = tps.index(pt.name)
    if i >= len(targs):
        return False
    return _type_arg_is_object(targs[i], tables)


def _type_arg_is_object(targ, tables) -> bool:
    """Is this type argument an object — something a borrow cannot become the
    owner of? An array, an interface, a class, a non-blittable value class.
    `targ` is the receiver's resolved type argument."""
    tname = head_name(targ)
    if not tname or is_dynamic_array(targ):
        return is_dynamic_array(targ)
    if tables.is_interface(tname):
        return True
    cd = tables.lookup_class(tname)
    if cd is None:
        return False
    vc = getattr(cd, "is_value_class", False)
    vc = vc() if callable(vc) else vc
    if vc:
        return tname not in (getattr(tables, "blittable_types", None) or set())
    return True  # an ordinary class is always an object


def _method_type_arg_move_takes_object(param, call, cls_name, mname, tables) -> bool:
    """True when a slot typed by the CALLED METHOD's own type parameter receives an
    object through an explicit call-site type argument: `b->put[Dot](r)` into
    `METHOD put[T](T value)`. The two checks above ask about the CLASS's type
    parameters (the enclosing one, or the receiver's), so this slot was never
    checked; the borrow went on to move analysis, which reported the wrong code
    (E3026, "left invalidated through a REFERENCE parameter")."""
    if not getattr(param, "owns", False) or not cls_name or not mname:
        return False
    targs = list(getattr(call, "type_args", None) or [])
    pt = getattr(param, "type", None)
    if not targs or pt is None or getattr(pt, "is_array", False):
        return False
    base = cls_name.split("[", 1)[0].split("<", 1)[0]
    decl = tables.lookup_class(base) if hasattr(tables, "lookup_class") else None
    for m in getattr(decl, "methods", None) or []:
        if getattr(m, "name", None) != mname:
            continue
        tps = list(getattr(m, "type_params", None) or [])
        if pt.name in tps and tps.index(pt.name) < len(targs):
            # The call's written type argument, resolved in the run's universe.
            from compiler.common.type_resolution import resolve_typeref

            universe = getattr(tables, "type_universe", None)
            if universe is None:
                return False
            return _type_arg_is_object(resolve_typeref(targs[tps.index(pt.name)], universe), tables)
    return False


def _arg_is_borrow(arg, expr_types) -> bool:
    """True when `arg`'s resolved type is a borrow — an `Array[T]` / operator[]
    element read, a REFERENCE or MUTABLE REFERENCE local / field / param, etc.
    A MUTABLE REFERENCE is a borrow too: until 2026-11-30 only the read-only
    shape counted, so `store(w)` with `MUTABLE REFERENCE Widget w` reached the
    emitter and crashed as E9039 instead of E3038."""
    t = resolved_of(expr_types, arg)
    return t is not None and (is_reference(t) or is_mutable_reference(t))


def _select_create_init(decl, args, expr_types):
    """Pick the INIT overload a `CREATE` binds to, from `[init] + extra_inits`.
    Filter by arity; when arity alone is ambiguous, prefer the overload whose
    param type names best match the args' resolved types — mirroring the
    overload the rest of the compiler resolves. Returns an InitDecl, or None
    when the class declares no arity-matching constructor."""
    cands = [i for i in _all_inits(decl) if len(getattr(i, "params", None) or []) == len(args)]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]

    def _score(init):
        s = 0
        for p, a in zip(init.params, args):
            pt = getattr(getattr(p, "type", None), "name", None)
            at = head_name(resolved_of(expr_types, a))
            if pt is not None and pt == at:
                s += 1
        return s

    return max(cands, key=_score)


def _callee_params(call, current_class, tables, expr_types):
    """Resolve the callee's parameter list and the call's argument list.
    Returns (params, args, class_name, method_name) — the last two so the caller
    can look up the interface-override const-ref exemption by position. All None
    when the callee can't be resolved (FOREIGN calls, built-in receivers,
    unresolved receiver types)."""
    if isinstance(call, CreateExpr):
        # The target in the module its qualifier names (Phase 8 of 11, step 6b).
        decl = tables.lookup_class(
            (call.class_name, call.class_namespace) if call.class_namespace else call.class_name
        )
        if decl is None:
            return None, None, None, None
        # Overloaded constructors: ClassDecl keeps the primary INIT in `init`
        # and the rest in `extra_inits`. Resolve the overload THIS call binds to
        # (arity + arg-type names) — reading only `decl.init` missed every
        # non-primary overload (e.g. DynamicString's INIT(String) sitting behind
        # the no-arg INIT()), which silently skipped the borrow check so
        # `CREATE DynamicString(<borrow>)` slipped through to a bad emit (#326).
        init = _select_create_init(decl, call.args, expr_types)
        if init is None:
            return None, None, None, None
        # An INIT is never an interface override, so no exemption applies.
        return getattr(init, "params", None), call.args, None, None
    # MethodCallExpr — resolve the receiver's class.
    obj = call.obj
    if isinstance(obj, SelfRef):
        cls_name = current_class
    else:
        recv_t = resolved_of(expr_types, obj)
        cls_name = head_name(recv_t) if recv_t is not None else None
    if not cls_name:
        return None, None, None, None
    decl = tables.lookup_class(cls_name) or tables.lookup_interface(cls_name)
    if decl is None:
        return None, None, None, None
    for m in getattr(decl, "methods", None) or []:
        if getattr(m, "name", None) == call.method:
            return getattr(m, "params", None), call.args, cls_name, call.method
    return None, None, None, None
