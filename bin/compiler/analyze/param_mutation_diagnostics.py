# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/param_mutation_diagnostics.py — MODIFY-on-class-param lint
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.param_mutation_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Fire W10070 when a method body calls a MODIFY (mutating) method on a
#   class-typed VALUE parameter. A class BORROW param is a raw pointer at the
#   C++ ABI — `T*`, or `const T*` for the text family, so a mutating call
#   on it is the latent "can fail to emit" bug the cheat-sheet warns about. The
#   readable intent is either a `MUTABLE REFERENCE` param (mutate the caller's
#   object) or a local copy (`:=`). Lint-only advisory.
#
#   Conservative — only fires when the receiver is a bare `param->method()`
#   whose param is a class-typed value param (NOT owning / `REFERENCE` /
#   `MUTABLE REFERENCE`) AND the called method resolves to a MODIFY method on
#   that param's class (walking the EXTENDS chain). Anything it can't resolve
#   it leaves alone.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.param_mutation_diagnostics — fire W10070 when a MODIFY
method is called on a class-typed value parameter. Lint-only advisory."""

from __future__ import annotations

from compiler.analyze.control_flow_scope import executable_bodies, index_for, owner_params
from compiler.common.ast_node_index import group_by_node
from compiler.common import ces
from typing import Any
from compiler.analyze.support import _iter_method_calls, _iter_method_stmts_in_order
from compiler.common.ast_nodes import (
    VarRef,
    VarDecl,
    IndexedAssignStmt,
    IndexExpr,
    MultiIndexExpr,
    AssignStmt,
)

from compiler.common.mutation import STRUCTURAL_MUTATION_METHODS
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.common.supertype_edges import edge_table_key, interface_parent_refs

_W_PARAM_MUTATION = 10070


class _Body:
    """One executable body as these passes read it: the parameters it opens
    with and its statements."""

    __slots__ = ("params", "body")

    def __init__(self, params, body):
        """Does:    holds one executable body as these passes read it.
        When:    _bodies_by_class, once per body.
        Expects: params: the parameters the body opens with (none for CLEANUP). body: its
                 statements.
        Returns: nothing.
        Mutates: the new instance's slots.
        Fails:   never.
        Errors:  never.
        """
        self.params = params
        self.body = body


def _bodies_by_class(program, index):
    """Does:    groups every executable body by its class, in source order.
    When:    each of the four passes in this module.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: a generator of `(class, [_Body, ...])`, covering METHOD, INIT, extra INIT,
             CONVERSIONS operator and CLEANUP.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The METHOD-and-INIT walk this replaced never saw an operator or CLEANUP, where a
    `REFERENCE` local is as read-only as anywhere.
    """
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for cls, bodies in group_by_node(executable_bodies(index), key=lambda b: b[1]):
        yield cls, [_Body(owner_params(owner), body) for owner, _cls, body in bodies]


def _method_is_modify(class_name: str, method_name: str, h) -> bool:
    """Does:    tests whether a method name resolves to a MODIFY method on a class or an
             ancestor.
    When:    diagnose_param_mutation and diagnose_readonly_ref_mutation.
    Expects: class_name: the receiver's class. method_name: the called method. h: the type
             hierarchy, or None.
    Returns: True when the resolved method is MODIFY; False when it is not, or does not
             resolve.
    Mutates: nothing.
    Fails:   returns False for an unresolved class or method, so nothing fires on a call it
             cannot prove mutating; and with no hierarchy.
    Errors:  never.

    Self-inclusive resolution through the owned hierarchy.
    """
    if h is None:
        return False
    m = h.resolve_method(class_name, method_name)
    return bool(getattr(m, "is_modify", False)) if m is not None else False


def _interface_method_is_modify(iface_name: str, method_name: str, symbols) -> bool:
    """Does:    tests whether a method name resolves to a MODIFY method on an interface or
             one it EXTENDS.
    When:    diagnose_readonly_ref_mutation, after _method_is_modify, which resolves CLASS
             methods only.
    Expects: iface_name: the receiver's interface. method_name: the called method. symbols:
             the symbol tables, or None.
    Returns: the first same-named method's MODIFY flag; False when no interface declares it.
    Mutates: nothing.
    Fails:   returns False for an unknown interface or no symbol tables.
    Errors:  never.

    Without it a `REFERENCE Shuffler rng` receiver calling the interface's
    `MODIFY METHOD nextInt` would go unflagged and reach clang as a const violation
    (Array.shuffle). Parents are found by their `(name, module)` table key.
    """
    seen: set = set()
    # Bare names, then each parent's `(name, module)` key.
    todo: list = [iface_name]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        i = symbols.lookup_interface(n) if symbols is not None else None
        if i is None:
            continue
        for m in getattr(i, "methods", None) or []:
            if getattr(m, "name", None) == method_name:
                return bool(getattr(m, "is_modify", False))
        # Each parent interface by its table key, read from its edge ref.
        todo.extend(edge_table_key(i, parent, symbols) for parent in interface_parent_refs(i))
    return False


def diagnose_param_mutation(program: "object", src: str = "", index=None) -> None:
    """Does:    warns W10070 on every `classParam->modifyMethod()` call on a class-typed value
             parameter.
    When:    the `param_mutation` lint pass, only under `envzn lint` (pipeline_definition);
             tests/test_lint_detectors.py.
    Expects: program: the analyzed Program. src: its source file, or "". index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a parameter that owns, is a REFERENCE or MUTABLE REFERENCE, is
             an array or a VALUE CLASS, or whose class is unknown; nor for a call whose
             method does not resolve to MODIFY.
    Errors:  W10070 per finding, a warning. With no CES engine (the pass-unit harness), a
             ValueError naming every fired code.

    A VALUE CLASS parameter (DynamicString, DynamicByteBuffer, …) is value-semantic, so
    mutating one is idiomatic (an accumulator parameter), not the "can fail to emit" bug.
    """
    source = src or getattr(program, "source_file", "") or ""
    symbols = getattr(program, "symbols", None)
    classes = symbols.classes if symbols is not None else {}  # direct decl lookups (is_value_class)
    h = (symbols.hierarchy or build_type_hierarchy(symbols)) if symbols is not None else None
    findings: list = []

    for c, members in _bodies_by_class(program, index):
        c_src = getattr(c, "source_file", "") or source
        for m in members:
            # Class-typed VALUE params only — skip owning params, REFERENCE
            # (immutable borrow — a separate error tier), and MUTABLE
            # REFERENCE (legitimately mutable).
            param_class: dict = {}
            for p in getattr(m, "params", None) or []:
                if getattr(p, "owns", False):
                    continue
                if getattr(p, "is_reference", False):
                    continue
                if getattr(p, "is_mutable_reference", False):
                    continue
                pt = getattr(p, "type", None)
                tn = getattr(pt, "name", "") if pt is not None else ""
                if not tn or getattr(pt, "is_array", False):
                    continue
                decl = classes.get(tn)
                if decl is None:
                    continue
                # VALUE CLASS params (DynamicString, DynamicByteBuffer, …) are
                # value-semantic, not the `const _ev_unique<T>&` regular-class
                # shape — mutating them is idiomatic (an accumulator param), not
                # the "can fail to emit" const-ref bug. Skip them.
                if getattr(decl, "is_value_class", False):
                    continue
                param_class[p.name] = tn
            if not param_class:
                continue
            for call in _iter_method_calls(getattr(m, "body", None) or []):
                if not getattr(call, "used_arrow", False):
                    continue
                obj = getattr(call, "obj", None)
                if not isinstance(obj, VarRef):
                    continue
                cls_name = param_class.get(obj.name)
                if cls_name is None:
                    continue
                if _method_is_modify(cls_name, call.method, h):
                    f = getattr(call, "source_file", "") or c_src
                    findings.append((f, getattr(obj, "line", 0) or 0, obj.name, call.method))

    if not findings:
        return
    if ces._ces is None:
        codes = " ".join(f"W{_W_PARAM_MUTATION}" for _ in findings)
        raise ValueError(f"param-mutation [{codes}]")
    for f, line, _pname, _mname in findings:
        ces._ces.report_warning(
            _W_PARAM_MUTATION,
            f,
            line,
            0,
            situation=None,
        )


def _root_name(expr) -> "str | None":
    """Does:    names the variable a receiver is reached through: `x` for `x`, `x.f`,
             `x[i].g`.
    When:    diagnose_readonly_ref_mutation, testing whether a call's receiver is reached
             through a read-only REFERENCE.
    Expects: expr: a receiver expression, or None.
    Returns: the root VarRef's name; None when the root is not a VarRef.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    while type(expr).__name__ in ("FieldAccess", "IndexExpr", "MultiIndexExpr"):
        expr = getattr(expr, "obj", None)
    return getattr(expr, "name", None) if isinstance(expr, VarRef) else None


def _vouch_not_read_only(program, call) -> None:
    """Does:    vouches RECEIVER_NOT_READ_ONLY for a call whose receiver is no read-only
             REFERENCE binding.
    When:    diagnose_readonly_ref_mutation, on its positive branch.
    Expects: program: the analyzed Program. call: the MethodCallExpr.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing when no ledger is open or the call has no entry.
    Errors:  never.
    """
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import RECEIVER_NOT_READ_ONLY
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, call, RECEIVER_NOT_READ_ONLY, "param_mutation")


def diagnose_readonly_ref_mutation(program: "object", src: str = "", index=None) -> None:
    """Does:    reports E6071 on a MODIFY-method call through a read-only receiver: a
             `REFERENCE T` parameter or local, or an element of a read-only array
             (I.I.vi.a).
    When:    the analyzer pipeline's `readonly_ref_mutation` pass (pipeline_definition);
             tests/test_param_modes_phase1_checks.py, tests/test_ownership_proofs.py.
    Expects: program: the analyzed Program. src: its source file, or "". index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: the program's verdict ledger, through _vouch_not_read_only.
    Fails:   does nothing with no symbol tables. A MUTABLE REFERENCE is legitimately
             writable and never judged; a field or cell of a read-only REFERENCE is a
             follow-up tier this rule does not judge.
    Errors:  E6071 per site; the RecoverableError is caught so every site is reported, and
             SystemExit at the --max-errors cap propagates. With no CES engine, a ValueError
             for the first.

    Before this rule the call had no located diagnostic: it rode the const-pointer lowering
    (type_lowering.py) into a raw clang const violation (E9028). A fatal on the first site
    made a module with N read-only receivers take N builds to learn about them. An element of
    a read-only array is read through the array's borrow, so it is read-only too
    (`frozen[0]->bump()`, I.I.ix (c)).
    """
    symbols = getattr(program, "symbols", None)
    if symbols is None:
        return
    h = symbols.hierarchy or build_type_hierarchy(symbols)
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []
    for c, members in _bodies_by_class(program, index):
        c_src = getattr(c, "source_file", "") or source
        for m in members:
            # read-only REFERENCE bindings in scope: params + locals (NOT mutable).
            ro_refs: dict = {}
            for p in getattr(m, "params", None) or []:
                if getattr(p, "is_reference", False) and not getattr(
                    p, "is_mutable_reference", False
                ):
                    pt = getattr(p, "type", None)
                    tn = getattr(pt, "name", "") if pt is not None else ""
                    if tn:
                        ro_refs[p.name] = tn
            for stmt in _iter_method_stmts_in_order(getattr(m, "body", None) or []):
                # A `REFERENCE T x =@ place` LOCAL is a VarDecl with op='=@' whose
                # TYPE carries the reference kind (is_reference / is_mutable_reference);
                # the VarDecl itself has no is_reference flag (that's params only).
                if isinstance(stmt, VarDecl) and getattr(stmt, "op", None) == "=@":
                    st = getattr(stmt, "type", None)
                    if (
                        st is not None
                        and getattr(st, "is_reference", False)
                        and not getattr(st, "is_mutable_reference", False)
                    ):
                        tn = getattr(st, "name", "")
                        if tn:
                            ro_refs[stmt.name] = tn
            ro_arrays = _readonly_array_elements(m)
            for call in _iter_method_calls(getattr(m, "body", None) or []):
                obj = getattr(call, "obj", None)
                cls_name = ro_refs.get(obj.name) if isinstance(obj, VarRef) else None
                if cls_name is None and isinstance(obj, (IndexExpr, MultiIndexExpr)):
                    # `frozen[0]->bump()`: an element of a read-only array is read
                    # through the array's borrow, so it is read-only too (I.I.ix (c)).
                    root = _index_root(obj)
                    if isinstance(root, VarRef) and root.name in ro_arrays:
                        cls_name, obj = ro_arrays[root.name], root
                if (not getattr(call, "used_arrow", False) or cls_name is None) and _root_name(
                    obj
                ) not in ro_refs:
                    # The positive branch: the receiver is no
                    # read-only REFERENCE binding, nor reached through one (a field or
                    # cell of one is the follow-up tier this rule does not judge).
                    _vouch_not_read_only(program, call)
                    continue
                if cls_name is None or not isinstance(obj, VarRef):
                    continue
                if _method_is_modify(cls_name, call.method, h) or _interface_method_is_modify(
                    cls_name, call.method, symbols
                ):
                    f = getattr(call, "source_file", "") or c_src
                    findings.append(
                        (
                            f,
                            getattr(obj, "line", 0) or getattr(call, "line", 0) or 0,
                            obj.name,
                            call.method,
                            cls_name,
                            call,
                        )
                    )
    if not findings:
        return
    f, line, pname, mname, cls, call = findings[0]
    if ces._ces:
        # EVERY site, like the array tier below: a fatal on the first one made a
        # module with N read-only receivers take N builds to learn about them.
        from compiler.common.ces import RecoverableError

        for f, line, _p, _m, _c, call in findings:
            try:
                ces._ces.report_error(6071, f, line, getattr(call, "col", 0) or 0, at=call)
            except RecoverableError:
                pass
        return
    raise ValueError(
        f"[E6071] `{pname}->{mname}()` calls a MODIFY method through a read-only "
        f"REFERENCE `{cls}` — a REFERENCE is read-only (I.I.vi.a). Take a MUTABLE "
        f"REFERENCE, or call on an owned / mutable receiver."
    )


def _readonly_array_elements(m) -> dict:
    """Does:    maps the read-only REFERENCE array bindings in a body to their element types.
    When:    diagnose_readonly_ref_mutation, per body.
    Expects: m: a _Body.
    Returns: name -> element type name, for each `REFERENCE T[]` parameter and each
             `REFERENCE T[] x =@ …` local; never a MUTABLE REFERENCE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: dict = {}
    for p in getattr(m, "params", None) or []:
        param_type: Any = getattr(p, "type", None)
        element: str = getattr(param_type, "name", None) or ""
        if (
            _is_array_type(param_type)
            and getattr(p, "is_reference", False)
            and not getattr(p, "is_mutable_reference", False)
            and element
        ):
            out[p.name] = element
    for st in _iter_method_stmts_in_order(getattr(m, "body", None) or []):
        local_type: Any = getattr(st, "type", None) if isinstance(st, VarDecl) else None
        element = getattr(local_type, "name", None) or ""
        if (
            getattr(st, "op", None) == "=@"
            and _is_array_type(local_type)
            and getattr(local_type, "is_reference", False)
            and not getattr(local_type, "is_mutable_reference", False)
            and element
        ):
            out[st.name] = element
    return out


# ── writes THROUGH a read-only ARRAY (the "cell writes" tier) ─────
# A read-only array is a plain array PARAMETER (it lowers to `const EvArray&` —
# the caller's array, borrowed for reading), a `REFERENCE T[]` parameter, or a
# `REFERENCE T[]` local. Writing one of its elements, or calling a mutating
# substrate method on it, had no diagnostic: it rode the const lowering into a
# clang const-violation (E9028). Owned and `MUTABLE REFERENCE` arrays
# are writable and are not in the set.
_ARRAY_MUTATORS = STRUCTURAL_MUTATION_METHODS | frozenset({"fill", "reshapeTo"})


def _is_array_type(t) -> bool:
    """Does:    tests whether a written type is an array: dynamic, fixed or N-D.
    When:    _readonly_array_elements and diagnose_readonly_array_write.
    Expects: t: a TypeRef, or None.
    Returns: True for `is_array`, `fixed_dims` or `is_ndarray`; False for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(
        t is not None
        and (
            getattr(t, "is_array", False)
            or getattr(t, "fixed_dims", None)
            or getattr(t, "is_ndarray", False)
        )
    )


def _index_root(e):
    """Does:    peels subscripts off an expression to reach the array it indexes.
    When:    diagnose_readonly_ref_mutation and diagnose_readonly_array_write.
    Expects: e: an expression.
    Returns: the first object that is not an IndexExpr or MultiIndexExpr.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    while isinstance(e, (IndexExpr, MultiIndexExpr)):
        e = e.obj
    return e


def diagnose_readonly_array_write(program: "object", src: str = "", index=None) -> None:
    """Does:    reports E6071 on every element write, and every mutating substrate call,
             through a read-only array binding.
    When:    the analyzer pipeline's `readonly_array_write` pass (pipeline_definition).
    Expects: program: the analyzed Program. src: its source file, or "". index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for a body with no read-only array.
    Errors:  E6071 per site (situation `element_write` or `array_mutation`); the
             RecoverableError is caught so every site is reported, and SystemExit at the
             --max-errors cap propagates. With no CES engine, a ValueError for the first.

    A read-only array is a plain array parameter that does not own (it lowers to `const
    EvArray&`), a `REFERENCE T[]` parameter, or a `REFERENCE T[]` local; an owned or MUTABLE
    REFERENCE array is writable. The mutators are STRUCTURAL_MUTATION_METHODS plus `fill` and
    `reshapeTo`. These writes rode the const lowering into a clang const violation (E9028)
    until the cell-writes tier.
    """
    source = src or getattr(program, "source_file", "") or ""
    sites: list = []
    for c, members in _bodies_by_class(program, index):
        c_src = getattr(c, "source_file", "") or source
        for m in members:
            ro: set = set()
            for p in getattr(m, "params", None) or []:
                if (
                    _is_array_type(getattr(p, "type", None))
                    and not getattr(p, "owns", False)
                    and not getattr(p, "is_mutable_reference", False)
                    and not getattr(getattr(p, "type", None), "is_mutable_reference", False)
                ):
                    ro.add(p.name)
            stmts = list(_iter_method_stmts_in_order(getattr(m, "body", None) or []))
            for st in stmts:
                if isinstance(st, VarDecl) and getattr(st, "op", None) == "=@":
                    t = getattr(st, "type", None)
                    if (
                        _is_array_type(t)
                        and getattr(t, "is_reference", False)
                        and not getattr(t, "is_mutable_reference", False)
                    ):
                        ro.add(st.name)
            if not ro:
                continue
            for st in stmts:
                if isinstance(st, IndexedAssignStmt):
                    root = _index_root(getattr(st, "target", None))
                    if isinstance(root, VarRef) and root.name in ro:
                        sites.append(
                            (
                                getattr(st, "source_file", "") or c_src,
                                getattr(st, "line", 0) or 0,
                                # a MultiIndexExpr target carries no
                                # column; the statement's span does
                                (st.target if getattr(st.target, "col", 0) else st),
                                "element_write",
                                root.name,
                                None,
                            )
                        )
            for call in _iter_method_calls(getattr(m, "body", None) or []):
                obj = getattr(call, "obj", None)
                if (
                    isinstance(obj, VarRef)
                    and obj.name in ro
                    and getattr(call, "method", None) in _ARRAY_MUTATORS
                ):
                    sites.append(
                        (
                            getattr(call, "source_file", "") or c_src,
                            getattr(call, "line", 0) or 0,
                            call,
                            "array_mutation",
                            obj.name,
                            call.method,
                        )
                    )
    if not sites:
        return
    if not ces._ces:
        f, line, _at, _sit, name, meth = sites[0]
        raise ValueError(
            f"[E6071] `{name}` is a read-only array — "
            + (f"`{meth}()` mutates it" if meth else "an element is written through it")
            + ". Take it as `MUTABLE REFERENCE`, or plain to own it."
        )
    from compiler.common.ces import RecoverableError

    for f, line, at, situation, name, meth in sites:
        detail = (
            f"`{name}` is read-only here — take it as `MUTABLE REFERENCE` "
            f"to change the caller's array, or plain to own it"
        )
        try:
            ces._ces.report_error(
                6071, f, line, getattr(at, "col", 0) or 0, detail=detail, situation=situation, at=at
            )
        except RecoverableError:
            pass


# ── field writes THROUGH a read-only REFERENCE ─────────────────────────────────
# `REFERENCE Tally t` is a read: I.I.vi(a) makes calling a MODIFY method through
# it an error (E6071, above) and says the same of writing one of its fields —
# but nothing enforced the second half. `t.n = 5` compiled, and emitted a write
# through a `const Tally*` that clang rejected (E9028) or, where the lowering
# happened to be a mutable pointer, succeeded silently. The rule is the mode, not
# the type: a blittable `REFERENCE Point p` is a `const Point&`, so `p.x = 1` is
# the same violation. Arrays have no fields; their element writes are the tier
# above (`diagnose_readonly_array_write`).
def _readonly_refs(m) -> set:
    """Does:    names the read-only REFERENCE bindings in a body.
    When:    diagnose_readonly_field_write, per body.
    Expects: m: a _Body.
    Returns: the names of its `REFERENCE T` parameters and `REFERENCE T x =@ …` locals; never
             a MUTABLE REFERENCE.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ro: set = set()
    for p in getattr(m, "params", None) or []:
        if getattr(p, "is_reference", False) and not getattr(p, "is_mutable_reference", False):
            ro.add(p.name)
    for st in _iter_method_stmts_in_order(getattr(m, "body", None) or []):
        if isinstance(st, VarDecl) and getattr(st, "op", None) == "=@":
            t = getattr(st, "type", None)
            if (
                t is not None
                and getattr(t, "is_reference", False)
                and not getattr(t, "is_mutable_reference", False)
            ):
                ro.add(st.name)
    return ro


def diagnose_readonly_field_write(program: "object", src: str = "", index=None) -> None:
    """Does:    reports E6071 on every write through a read-only REFERENCE binding: a field
             assignment (`r.f = v`, `r.f := v`, `r.a.b = v`) or a write of the whole value
             (`v = 99`), and any write to a lambda's parameter.
    When:    the analyzer pipeline's `readonly_field_write` pass (pipeline_definition);
             tests/test_readonly_field_write.py.
    Expects: program: the analyzed Program. src: its source file, or "". index: the
             pipeline's node index, or None to build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when nothing writes through a read-only binding; an `=@` rebind of
             the whole value is legal.
    Errors:  E6071 per site (situation `field_write` or `value_write`); the RecoverableError
             is caught so every site is reported, and SystemExit at the --max-errors cap
             propagates. With no CES engine, a ValueError for the first.

    `REFERENCE Tally t` is a read: I.I.vi(a) makes writing one of its fields an error, but
    nothing enforced it. `t.n = 5` compiled and emitted a write through a `const Tally*` that
    clang rejected (E9028) or, where the lowering happened to be a mutable pointer, succeeded
    silently. The rule is the mode, not the type: a blittable `REFERENCE Point p` is a `const
    Point&`. A lambda's parameters are REFERENCE: a write would reach the caller's element
    through the `auto&&` it is lowered to.
    """
    source = src or getattr(program, "source_file", "") or ""
    sites: list = []
    for c, members in _bodies_by_class(program, index):
        c_src = getattr(c, "source_file", "") or source
        for m in members:
            ro = _readonly_refs(m)
            if not ro:
                continue
            for st in _iter_method_stmts_in_order(getattr(m, "body", None) or []):
                if isinstance(st, AssignStmt) and st.name in ro and getattr(st, "chain", None):
                    sites.append(
                        (
                            getattr(st, "source_file", "") or c_src,
                            getattr(st, "line", 0) or 0,
                            st,
                            st.name,
                            ".".join(st.chain),
                        )
                    )
                elif (
                    isinstance(st, AssignStmt)
                    and st.name in ro
                    and not getattr(st, "chain", None)
                    and st.op != "=@"
                ):
                    # The whole value (`v = 99`): a REFERENCE parameter or local is
                    # re-bound with `=@`, never written.
                    sites.append(
                        (
                            getattr(st, "source_file", "") or c_src,
                            getattr(st, "line", 0) or 0,
                            st,
                            st.name,
                            None,
                        )
                    )
    # A lambda's parameters are REFERENCE: the lambda
    # is handed the caller's value to read, and a write would reach the caller's
    # element through the `auto&&` it is lowered to.
    index = index_for(program, index, source)
    for entry in index.nodes_of_kind("AssignStmt"):
        st = entry.node
        if st.op == "=@":
            continue
        lam = next(
            (a.node for a in index.ancestors(entry) if type(a.node).__name__ == "LambdaExpr"), None
        )
        if lam is not None and st.name in (lam.params or []):
            sites.append(
                (
                    entry.source_file or source,
                    getattr(st, "line", 0) or 0,
                    st,
                    st.name,
                    ".".join(st.chain) if st.chain else None,
                )
            )
    if not sites:
        return
    if not ces._ces:
        _f, _line, _at, name, path = sites[0]
        written = f"{name}.{path}" if path else name
        raise ValueError(
            f"[E6071] `{written}` is written through the read-only "
            f"REFERENCE `{name}`. Take it as `MUTABLE REFERENCE`."
        )
    from compiler.common.ces import RecoverableError

    for f, line, at, name, path in sites:
        written = f"{name}.{path}" if path else name
        detail = (
            f"`{name}` is a read-only REFERENCE, so `{written}` cannot be "
            f"written — take it as `MUTABLE REFERENCE` to change the caller's value, "
            f"or copy it into a local"
        )
        try:
            ces._ces.report_error(
                6071,
                f,
                line,
                getattr(at, "col", 0) or 0,
                detail=detail,
                situation="field_write" if path else "value_write",
                at=at,
            )
        except RecoverableError:
            pass
