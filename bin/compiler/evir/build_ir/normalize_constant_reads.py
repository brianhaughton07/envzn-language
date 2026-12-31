# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/normalize_constant_reads.py — a CONSTANT read that
# lands in an OWNING position duplicates implicitly.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A post-lowering NORMALIZATION pass (sibling of normalize_reference_sources.py).
#
# WHY THIS IS THE COMPILER'S JOB, NOT THE DEVELOPER'S. An explicit ownership
# annotation earns its keep by carrying information the compiler does not already
# have. For an ordinary binding it does: `x` could legitimately be moved OR
# copied, so `DUPLICATE` / `:=` records which the author meant. For a CONSTANT
# there is exactly ONE legal answer — a copy — because a move would gut a shared,
# immutable binding that every later reader still depends on. The annotation
# conveys nothing, so demanding it is pure ceremony (Constitution I.A: relocate
# the cost inward — the compiler knows, so the compiler acts).
#
# AND THE OLD FAILURE MODE WAS THE WORST KIND. Omitting `DUPLICATE` did not
# produce a diagnostic. `RETURN (someConstant)` and `.slot := someConstant`
# lowered to `std::move(<const lvalue>)`, which yields `const T&&`, binds to no
# move-assignment operator, and dies in CLANG — a C++ error naming a C++ type,
# from Envzn source that reads perfectly well. Data/CsvSource.ev hit it twice.
#
# THE FOUR OWNING STATEMENT EDGES (the owning counterparts of the three
# normalize_reference_sources walks, plus the cell store — they are where a
# value's ownership is decided):
#   • IrLet(DEEP).init         — `T x := someConstant`
#   • IrAssign(DEEP).value     — `x := someConstant` / `.field := someConstant`
#   • IrIndexAssign(DEEP).value — `arr[i] := someConstant` (the CELL store; a
#     FieldAccess-terminated target lowers to IrAssign above, not to this node)
#   • IrReturn.value           — returning a CONSTANT by value
#
# An IDENTITY STATIC is the same case: `IDENTITY(…)` lowers
# to an `IrStaticValue`, one read-only instance every use shares, so a read of it —
# or of a field or element inside it — that lands on an owning edge is a copy:
# `Identity id := IDENTITY(P)`, `String n := IDENTITY(P).name`. A move would gut the
# instance for every later reader (and in C++ it is `std::move` of a `const&`).
#
# THE ARGUMENT EDGE — AN OWNING ARGUMENT. A call or CREATE argument at a
# parameter that OWNS (plain mode, I.K param modes) takes ownership exactly as the
# statement edges do: `takeString(IDENTITY(P).name)`, `CREATE Holder(K)`,
# `h->keep(Names.NAME)`. Left unduplicated, the argument would be the shared
# instance's own handle — a copy of `_ev_unique<String>` from a `const&`, which
# clang rejects (a CLASS constant is stopped earlier, by the analyzer's
# field-move check). It needs the callee's resolved parameters, and so the
# dependencies' lowered methods: `normalize_constant_args` runs after the deps are
# lowered and before the shape passes, which then see its IrDuplicate as they see
# one an explicit `DUPLICATE` produced.
#
# A BORROW position is untouched: passing a CONSTANT to a `REFERENCE T` / bare
# type-param parameter hands over a pointer and copies nothing, which is already
# correct and must stay free. Only the edges above take ownership.
#
# An EXPLICIT `DUPLICATE` stays valid and is not double-wrapped — the operand is
# already an IrDuplicate, which is not an IrVarRef, so it never matches.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import dataclasses as dc
import hashlib
from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.evir import shape_queries as sq
from compiler.evir.ir_walker import map_exprs
from compiler.evir.value_shape import classify_value_shape
from compiler.common.resolved_type import RefShape, TypeKind
from .drop_insertion import _rebuild_nested
from .stamp_symbols import _is_string

if TYPE_CHECKING:
    from ..module import IrModule
    from compiler.common.type_universe import TypeUniverse

# The kinds whose values are OWNED and therefore have something to move. A
# primitive "move" is a copy already, so wrapping one would be noise; an ARRAY
# constant is not expressible.
_OWNING_KINDS = (
    TypeKind.CLASS,
    TypeKind.INTERFACE,
    TypeKind.VALUE_CLASS,
    TypeKind.TYPE_PARAM,
    TypeKind.GROUP,
)


def _is_owned_constant(e) -> bool:
    """Does:    tests whether `e` is a bare read of a CONSTANT binding whose type is owned.
    When:    _is_shared_read, for every candidate value on an owning edge.
    Expects: e: an IR expression, or None.
    Returns: True for an IrVarRef with binding CONSTANT whose type is a bare (not wrapper)
             CLASS, INTERFACE, VALUE_CLASS, TYPE_PARAM or GROUP; False otherwise, including
             for None and for a read with no type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(e, ir.IrVarRef):
        return False
    if getattr(e, "binding", None) is not ir.Binding.CONSTANT:
        return False
    t = getattr(e, "type", None)
    return t is not None and not getattr(t, "is_wrapper", False) and t.kind in _OWNING_KINDS


# The kinds a read of an IDENTITY static can have that are a bare copy already:
# taking a primitive or an enum out of the static needs nothing.
_VALUE_COPY_KINDS = (TypeKind.PRIMITIVE, TypeKind.ENUM)


def _is_static_read(e) -> bool:
    """Does:    tests whether `e` reads an `IrStaticValue`: the static itself, or a
             field / element path into it, whose value is owned, so taking it would MOVE.
    When:    _is_shared_read, for every candidate value on an owning edge.
    Expects: e: an IR expression, or None.
    Returns: True when `e` has a type that is not PRIMITIVE or ENUM and, after peeling any
             IrFieldRead / IrIndex / IrProvenReadAt chain, roots at an IrStaticValue;
             False otherwise, including for None and for a read with no type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The static is a read-only instance every later `IDENTITY(…)` shares: like a
    CONSTANT, the one legal answer in an owning position is a copy.
    """
    t = getattr(e, "type", None)
    if t is None or t.kind in _VALUE_COPY_KINDS:
        return False
    cur = e
    while isinstance(cur, (ir.IrFieldRead, ir.IrIndex, ir.IrProvenReadAt)):
        cur = cur.obj
    return isinstance(cur, ir.IrStaticValue)


def _is_shared_read(e) -> bool:
    """Does:    tests whether `e` is a read of shared, read-only storage that an owning edge
             must copy: an owned CONSTANT or an IDENTITY static.
    When:    _walk_body, on each owning statement edge, and _dup_args, on each argument at
             an owning parameter.
    Expects: e: an IR expression, or None.
    Returns: True when _is_owned_constant or _is_static_read is True; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _is_owned_constant(e) or _is_static_read(e)


def constant_borrow_bridge(e):
    """Does:    builds the VALUE_REF->BORROW bridge for a value-stored CLASS constant: the
             constant's address.
    When:    _dup, for an implicit duplicate; _dup_args, for a CLASS constant at a
             borrowing parameter; and lower_expr's EXPLICIT `DUPLICATE` lowering, so both
             spellings get the same answer.
    Expects: e: an IR expression, or None.
    Returns: an IrAddressOf over `e`, with `e`'s type and span, when `e` is an IrVarRef
             with binding CONSTANT whose type is a CLASS or INTERFACE; otherwise `e`
             unchanged.
    Mutates: nothing.
    Fails:   returns `e` unchanged when no bridge is needed.
    Errors:  never.
    """
    t = getattr(e, "type", None)
    if (
        isinstance(e, ir.IrVarRef)
        and getattr(e, "binding", None) is ir.Binding.CONSTANT
        and t is not None
        and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
    ):
        return ir.IrAddressOf(inner=e, type=t, span=getattr(e, "span", None))
    return e


def literal_borrow_static(e, p):
    """Does:    lends a String literal at a borrowing parameter as one shared static: the
             literal becomes an IrStaticValue keyed by its text, bridged to the borrow by
             IrGetPointee.
    When:    _dup_args, for each argument at a parameter that does not own.
    Expects: e: the argument expression. p: the IrParam it binds to.
    Returns: IrGetPointee(IrStaticValue(...)) when e is a kernel-String IrStringLit and p is
             a non-MUTABLE parameter whose referent is String or a type parameter; otherwise
             e unchanged.
    Mutates: nothing.
    Fails:   returns e unchanged for any other argument or parameter.
    Errors:  never.

    A String is immutable, so every borrow of the same text can share one instance, built
    once and never rebuilt (#706). The key is a hash of the text alone, as an IDENTITY
    static's is a hash of its facts (identity_facts.static_key), so equal literals anywhere
    in an image name one instance. The bridge is `.get()`, not `&`: an IrStaticValue of a
    class is stored as its owning handle, and the parameter takes the `const String*` the
    handle holds. How long the language lets a reference into the literal live is the
    reference checker's question, not this one's: verify still judges the literal as the
    temporary it was (Option A, literal-string-borrow-static-design.md §5).
    """
    if not isinstance(e, ir.IrStringLit) or not _is_string(getattr(e, "type", None)):
        return e
    if getattr(p, "ref_shape", None) is RefShape.MUTABLE:
        return e
    pt = getattr(p, "type", None)
    if pt is not None and pt.kind is TypeKind.REFERENCE and pt.args:
        pt = pt.args[0]
    if pt is None or not (_is_string(pt) or pt.kind is TypeKind.TYPE_PARAM):
        return e
    key = "str_" + hashlib.sha1(e.value.encode("utf-8")).hexdigest()[:16]
    static = ir.IrStaticValue(key=key, value=e, type=e.type, span=e.span)
    return ir.IrGetPointee(inner=static, type=e.type, span=e.span)


def _dup(e):
    """Does:    wraps a shared read in the IrDuplicate the explicit `DUPLICATE` operator
             builds, plus the VALUE_REF->BORROW bridge a value-stored CLASS constant needs.
    When:    _walk_body, on an owning statement edge, and _dup_args, on an argument at an
             owning parameter.
    Expects: e: a read that _is_shared_read accepts.
    Returns: a new IrDuplicate carrying `e`'s type and span, whose value is `e` or, for a
             CLASS / INTERFACE constant, the address of `e` (constant_borrow_bridge). Its
             value_shape is not stamped here.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A class-level `CONSTANT String` is emitted as a lazy accessor returning
    `const String&` — a bare VALUE — while every other String binding is the owning handle
    `_ev_unique<String>`. `_ev_duplicate(v)` deduces T from its argument, so at
    T = String it takes the NON-handle branch and `return v`s: a shallow bit
    copy of a heap class, handed to a destination that wants a handle. That is
    two bugs at once — the shape mismatch clang catches ("no member named
    'release' in 'ENVZN::String'"), and a silent shallow copy of heap storage
    wherever the shapes happen to line up.

    Taking the constant's ADDRESS routes it to the existing `_ev_duplicate_ref<
    Storage>` branch instead, which is handed the storage type explicitly rather
    than deducing it, and deep-clones through the pointee. No emitter change is
    needed: IrAddressOf already carries `value_shape = BORROW`, which is the
    branch's own trigger. Only a heap CLASS/INTERFACE needs it — a VALUE_CLASS,
    type-param or GROUP constant IS a value, and copying it is already the deep
    copy, so those keep the plain by-value form.
    """
    return ir.IrDuplicate(
        value=constant_borrow_bridge(e),
        type=getattr(e, "type", None),
        span=getattr(e, "span", None),
    )


def _walk_body(body):
    """Does:    wraps each shared read on an owning statement edge of a body in an
             IrDuplicate: a DEEP IrLet's init, a DEEP IrAssign's or IrIndexAssign's value,
             and an IrReturn's value, then recurses into every nested body.
    When:    normalize_constant_reads and _map_method, for every INIT, extra INIT, method
             and cleanup body; and itself, through _rebuild_nested, for nested scopes.
    Expects: body: a tuple of IR statements, or None / empty.
    Returns: the rewritten body as a new tuple; `body` itself when it is None or empty.
    Mutates: nothing; changed statements are rebuilt with dataclasses.replace.
    Fails:   never.
    Errors:  never.
    """
    if not body:
        return body
    out = []
    for s in body:
        if isinstance(s, ir.IrLet) and s.kind is ir.AssignKind.DEEP and _is_shared_read(s.init):
            s = dc.replace(s, init=_dup(s.init))
        elif (
            isinstance(s, ir.IrAssign) and s.kind is ir.AssignKind.DEEP and _is_shared_read(s.value)
        ):
            s = dc.replace(s, value=_dup(s.value))
        elif (
            isinstance(s, ir.IrIndexAssign)
            and s.kind is ir.AssignKind.DEEP
            and _is_shared_read(s.value)
        ):
            s = dc.replace(s, value=_dup(s.value))
        elif isinstance(s, ir.IrReturn) and _is_shared_read(s.value):
            s = dc.replace(s, value=_dup(s.value))
        out.append(_rebuild_nested(s, lambda b, _r: _walk_body(b)))
    return tuple(out)


def _map_method(m):
    """Does:    runs _walk_body over one method's body.
    When:    normalize_constant_reads, for each class, namespace and CONVERSIONS helper method.
    Expects: m: an IrMethod.
    Returns: `m` unchanged when it has no body; otherwise a copy carrying the rewritten body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    body = getattr(m, "body", None)
    return m if body is None else dc.replace(m, body=_walk_body(body))


def normalize_constant_reads(root: "IrModule") -> "IrModule":
    """Does:    wraps every CONSTANT or IDENTITY-static read on an owning statement edge in
             an IrDuplicate, across every class and namespace method, INIT, extra INIT,
             cleanup body and CONVERSIONS operator and helper.
    When:    build_ir (evir/build_ir/driver.py), immediately after the root module is
             lowered and before every stamping and normalization pass, so the IrDuplicate
             it inserts is treated exactly like one an explicit `DUPLICATE` produced.
    Expects: root: the lowered root IrModule.
    Returns: a new IrModule with the rewritten classes, and the rewritten namespaces and
             CONVERSIONS blocks when the module has any.
    Mutates: nothing; the module is rebuilt with dataclasses.replace.
    Fails:   never.
    Errors:  never.
    """
    new_classes = tuple(
        dc.replace(
            c,
            init=(dc.replace(c.init, body=_walk_body(c.init.body)) if c.init is not None else None),
            extra_inits=tuple(dc.replace(ii, body=_walk_body(ii.body)) for ii in c.extra_inits),
            methods=tuple(_map_method(m) for m in c.methods),
            cleanup=_walk_body(c.cleanup),
        )
        for c in root.classes
    )
    root = dc.replace(root, classes=new_classes)
    if getattr(root, "namespaces", None):
        root = dc.replace(
            root,
            namespaces=tuple(
                dc.replace(ns, methods=tuple(_map_method(m) for m in ns.methods))
                for ns in root.namespaces
            ),
        )
    # CONVERSIONS bodies too. Left out, `String s := Fields.K` in an OPERATOR INTO
    # emitted `_ev_unique<String> s = Fields::K();`, which clang rejects (#707).
    if getattr(root, "conversions", None):
        root = dc.replace(
            root,
            conversions=tuple(
                dc.replace(
                    cv,
                    operators=tuple(
                        dc.replace(op, body=_walk_body(op.body)) for op in cv.operators
                    ),
                    helpers=tuple(_map_method(m) for m in cv.helpers),
                )
                for cv in root.conversions
            ),
        )
    return root


# ── the owning-ARGUMENT edge ─────────────────────────────────────────────────


def _param_at(params, i: int):
    """Does:    finds the declared parameter an argument at position `i` binds to.
    When:    _dup_args, for each argument of a call or CREATE.
    Expects: params: the callee's declared IrParams. i: the argument's index.
    Returns: params[i] when it exists; else the last parameter when it is variadic; else
             None.
    Mutates: nothing.
    Fails:   returns None for an argument past the last non-variadic parameter.
    Errors:  never.
    """
    if i < len(params):
        return params[i]
    if params and getattr(params[-1], "variadic", False):
        return params[-1]
    return None


def _dup_args(node, params, u):
    """Does:    duplicates each shared read passed at an OWNING parameter, passes each
             CLASS constant at a borrowing parameter by address, and lends each String
             literal at a borrowing parameter as a shared static (literal_borrow_static).
    When:    normalize_constant_args, for each IrCall and IrCreate.
    Expects: node: an IrCall or IrCreate. params: its callee's declared IrParams, or None
             when unresolved. u: the TypeUniverse, for stamping the new IrDuplicate's
             value_shape.
    Returns: `node` itself when there are no params, no arguments, or no argument changed;
             otherwise a copy with the new arguments.
    Mutates: nothing.
    Fails:   returns `node` unchanged for an unresolved callee (params None); an argument
             with no matching parameter is left as it is.
    Errors:  never.
    """
    if not params or not node.args:
        return node
    new = []
    for i, a in enumerate(node.args):
        p = _param_at(params, i)
        if p is not None and getattr(p, "owns", False) and _is_shared_read(a):
            d = _dup(a)
            a = dc.replace(d, value_shape=classify_value_shape(d, u))
        elif p is not None and not getattr(p, "owns", False):
            # A BORROWING parameter takes a pointer. A CLASS constant is stored by
            # value (`static const String K`), not as an owning handle, so the borrow
            # is its address: the same bridge an explicit DUPLICATE uses. Without it
            # the emitter's handle fallthrough wrote `Names::K.get()`.
            a = constant_borrow_bridge(a)
            # A String literal there is the same kind of value: lend one shared static
            # rather than build and free a new String on every call (#706).
            a = literal_borrow_static(a, p)
        new.append(a)
    new_t = tuple(new)
    return node if all(x is y for x, y in zip(new_t, node.args)) else dc.replace(node, args=new_t)


def normalize_constant_args(root: "IrModule", deps, u: "TypeUniverse") -> "IrModule":
    """Does:    duplicates every CONSTANT / IDENTITY-static read passed to an OWNING
             parameter of a method call or a CREATE, passes a CLASS constant at a
             borrowing parameter by address, and lends a String literal at a borrowing
             parameter as a shared static, across every class, namespace and CONVERSIONS body.
    When:    build_ir (evir/build_ir/driver.py), after the deps are lowered and
             stamp_pipe_subscripts has run, before normalize_borrow_transitions and the
             other shape passes.
    Expects: root: the root IrModule. deps: the lowered dependency IrModules, or None.
             u: the TypeUniverse.
    Returns: the rewritten IrModule; an unchanged method or body keeps its identity.
    Mutates: nothing; changed nodes are rebuilt with dataclasses.replace.
    Fails:   an unresolved callee is left as it is.
    Errors:  never.

    The callee's parameters are resolved as `normalize_arg_ops` resolves them
    (shape_queries.resolve_params / resolve_init_params).
    """
    idx = sq.index_methods((root, *(deps or ())))

    def fn(node):
        """Does:    rewrites the arguments of one IrCreate or IrCall against its callee's
                 resolved parameters.
        When:    map_exprs, bottom-up over every expression in a body walk visits.
        Expects: node: an IR expression.
        Returns: _dup_args's result for an IrCreate or IrCall; any other node unchanged.
        Mutates: nothing.
        Fails:   an unresolved callee comes back unchanged.
        Errors:  never.
        """
        if isinstance(node, ir.IrCreate):
            return _dup_args(node, sq.resolve_init_params(node, idx), u)
        if isinstance(node, ir.IrCall):
            return _dup_args(node, sq.resolve_params(node.callee, idx), u)
        return node

    def walk(body):
        """Does:    applies fn to every expression of every statement in a body.
        When:    method, for each body, and normalize_constant_args for each cleanup body
                 and each CONVERSIONS operator body.
        Expects: body: a tuple of IR statements, or None / empty.
        Returns: `body` itself when it is None, empty, or no statement changed; otherwise
                 the new tuple.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if not body:
            return body
        out = tuple(map_exprs(s, fn) for s in body)
        return body if all(x is y for x, y in zip(out, body)) else out

    def method(m):
        """Does:    runs walk over one method's (or INIT's) body.
        When:    normalize_constant_args, for each INIT, extra INIT, class method,
                 namespace method and CONVERSIONS helper.
        Expects: m: an IrMethod.
        Returns: `m` itself when it has no body or its body is unchanged; otherwise a copy
                 carrying the new body.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        body = getattr(m, "body", None)
        if body is None:
            return m
        nb = walk(body)
        return m if nb is body else dc.replace(m, body=nb)

    new_classes = tuple(
        dc.replace(
            c,
            init=(method(c.init) if c.init is not None else None),
            extra_inits=tuple(method(ii) for ii in c.extra_inits),
            methods=tuple(method(m) for m in c.methods),
            cleanup=walk(c.cleanup),
        )
        for c in root.classes
    )
    root = dc.replace(root, classes=new_classes)
    if getattr(root, "namespaces", None):
        root = dc.replace(
            root,
            namespaces=tuple(
                dc.replace(ns, methods=tuple(method(m) for m in ns.methods))
                for ns in root.namespaces
            ),
        )
    # CONVERSIONS bodies too: an operator's body and a helper are method bodies, and
    # left out, a literal lent there was still built on every call and a CONSTANT
    # passed to an owning parameter there got no IrDuplicate (#707).
    if getattr(root, "conversions", None):
        root = dc.replace(
            root,
            conversions=tuple(
                dc.replace(
                    cv,
                    operators=tuple(
                        op if (nb := walk(op.body)) is op.body else dc.replace(op, body=nb)
                        for op in cv.operators
                    ),
                    helpers=tuple(method(m) for m in cv.helpers),
                )
                for cv in root.conversions
            ),
        )
    return root
