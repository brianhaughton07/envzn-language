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
#   C++ ABI — `T*`, or `const T*` for the text family (memory
#   `project_param_abi_borrow_pointer`, LOCKED 2026-08-10), so a mutating call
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

# DEAD-CANDIDATE 2026-09-24 — ruff F401: imported by 617b966e, never referenced
# in this module, and no caller imports them through it (module_driver and
# tests/test_lint_detectors.py take only the diagnose_* functions). Remove
# after a clean full-suite run.
#                               MethodCallExpr, ExprStmt
from compiler.common.mutation import STRUCTURAL_MUTATION_METHODS
from compiler.analyze.type_hierarchy import build_type_hierarchy
from compiler.common.supertype_edges import edge_table_key, interface_parent_refs

_W_PARAM_MUTATION = 10070


class _Body:
    """One executable body as these passes read it: the parameters it opens
    with and its statements."""

    __slots__ = ("params", "body")

    def __init__(self, params, body):
        self.params = params
        self.body = body


def _bodies_by_class(program, index):
    """`(class, [_Body, ...])` for every class with an executable body — METHOD,
    INIT, extra INIT, CONVERSIONS operator and CLEANUP — in source order. The
    METHOD-and-INIT walk this replaces never saw an operator or CLEANUP, where a
    `REFERENCE` local is as read-only as anywhere (Phase 7 of 11, step 11)."""
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    for cls, bodies in group_by_node(executable_bodies(index), key=lambda b: b[1]):
        yield cls, [_Body(owner_params(owner), body) for owner, _cls, body in bodies]


# DEAD-CANDIDATE 2026-10-08 — replaced by `_bodies_by_class` above.
# def _methods_and_inits(cls):
#     init = getattr(cls, "init", None)
#     if init is not None:
#         yield init
#     for ei in getattr(cls, "extra_inits", None) or []:
#         yield ei
#     for m in getattr(cls, "methods", None) or []:
#         yield m


def _method_is_modify(class_name: str, method_name: str, h) -> bool:
    """True if `method_name` resolves to a MODIFY method on `class_name` or an
    ancestor. Conservative: an unresolved class/method returns False (so the
    advisory never fires on something it can't prove is mutating). Phase 2b:
    self-inclusive resolution via the owned hierarchy."""
    if h is None:
        return False
    m = h.resolve_method(class_name, method_name)
    return bool(getattr(m, "is_modify", False)) if m is not None else False


def _interface_method_is_modify(iface_name: str, method_name: str, symbols) -> bool:
    """The interface half of `_method_is_modify`: the hierarchy resolves CLASS
    methods only, so a `REFERENCE Shuffler rng` receiver calling the interface's
    `MODIFY METHOD nextInt` was never flagged and reached clang as a const
    violation (param-modes Phase 1, Array.shuffle). Walks EXTENDS."""
    seen: set = set()
    # Bare names, then each parent's `(name, module)` key (Phase 8 of 11, step 6b).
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
    """Fire W10070 on every `classParam->modifyMethod()` call.

    Two run contexts: a real compile routes each finding through
    `ces._ces.report_warning`; the pass-unit harness (`ces._ces is None`)
    RAISES a `ValueError` naming the fired codes."""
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
    """The name a receiver is reached through: `x` for `x`, `x.f`, `x[i].g`."""
    while type(expr).__name__ in ("FieldAccess", "IndexExpr", "MultiIndexExpr"):
        expr = getattr(expr, "obj", None)
    return getattr(expr, "name", None) if isinstance(expr, VarRef) else None


def _vouch_not_read_only(program, call) -> None:
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import RECEIVER_NOT_READ_ONLY
    from compiler.analyze.acceptance.proof import vouch

    vouch(program, call, RECEIVER_NOT_READ_ONLY, "param_mutation")


def diagnose_readonly_ref_mutation(program: "object", src: str = "", index=None) -> None:
    """Bug #309: calling a MODIFY method through a READ-ONLY `REFERENCE` receiver
    is illegal (I.I.vi.a — a REFERENCE is read-only observation) but had NO located
    diagnostic — it rode the const-pointer lowering (type_lowering.py) into a raw
    clang const-violation (E9028). Fire E6071 on a MODIFY-method call whose receiver
    is a read-only reference binding: a `REFERENCE T` PARAMETER or a `REFERENCE T`
    LOCAL (never a MUTABLE REFERENCE, which is legitimately writable). Field / cell
    writes through a read-only reference are a follow-up tier."""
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
                    # The positive branch (Phase 9 of 11, step 4): the receiver is no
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
    """The read-only REFERENCE ARRAY bindings in `m` — `REFERENCE T[]` params and
    `REFERENCE T[] x =@ …` locals — mapped to their element type's name."""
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


# ── writes THROUGH a read-only ARRAY (the "cell writes" tier, 2026-09-23) ─────
# A read-only array is a plain array PARAMETER (it lowers to `const EvArray&` —
# the caller's array, borrowed for reading), a `REFERENCE T[]` parameter, or a
# `REFERENCE T[]` local. Writing one of its elements, or calling a mutating
# substrate method on it, had no diagnostic: it rode the const lowering into a
# clang const-violation (E9028). Owned and `MUTABLE REFERENCE` arrays
# are writable and are not in the set.
_ARRAY_MUTATORS = STRUCTURAL_MUTATION_METHODS | frozenset({"fill", "reshapeTo"})


def _is_array_type(t) -> bool:
    return bool(
        t is not None
        and (
            getattr(t, "is_array", False)
            or getattr(t, "fixed_dims", None)
            or getattr(t, "is_ndarray", False)
        )
    )


def _index_root(e):
    while isinstance(e, (IndexExpr, MultiIndexExpr)):
        e = e.obj
    return e


def diagnose_readonly_array_write(program: "object", src: str = "", index=None) -> None:
    """E6071 on every element write / mutating substrate call through a
    read-only array binding. Every site is reported."""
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


# ── field writes THROUGH a read-only REFERENCE (param-modes G1, 2026-09-26) ───
# `REFERENCE Tally t` is a read: I.I.vi(a) makes calling a MODIFY method through
# it an error (E6071, above) and says the same of writing one of its fields —
# but nothing enforced the second half. `t.n = 5` compiled, and emitted a write
# through a `const Tally*` that clang rejected (E9028) or, where the lowering
# happened to be a mutable pointer, succeeded silently. The rule is the mode, not
# the type: a blittable `REFERENCE Point p` is a `const Point&`, so `p.x = 1` is
# the same violation. Arrays have no fields; their element writes are the tier
# above (`diagnose_readonly_array_write`).
def _readonly_refs(m) -> set:
    """Names of the read-only REFERENCE bindings in `m`: `REFERENCE T` params
    and `REFERENCE T x =@ …` locals (never MUTABLE REFERENCE)."""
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
    """E6071 (`field_write`) on every field assignment rooted at a read-only
    REFERENCE binding — `r.f = v`, `r.f := v`, `r.a.b = v`. Every site is
    reported."""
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
                    # re-bound with `=@`, never written (gh #568).
                    sites.append(
                        (
                            getattr(st, "source_file", "") or c_src,
                            getattr(st, "line", 0) or 0,
                            st,
                            st.name,
                            None,
                        )
                    )
    # A lambda's parameters are REFERENCE (Brian, 2026-11-21, gh #568): the lambda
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
