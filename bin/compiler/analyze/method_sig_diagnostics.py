# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/method_sig_diagnostics.py — method-signature correctness checks
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.method_sig_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   CES gate cohort C4 — method-signature and scope-shadowing checks
#   that need `program.symbols.classes` for ancestor lookups + the
#   class's own field / param tables. Each check fires as a raw
#   `raise ValueError(f"... E{code} ...")` so `bin/tests/harness.py`
#   can extract the code via `_CODE_RE`.
#
# ── Codes wired ──────────────────────────────────────────────────────────────
#   E7007  OVERRIDE method parameter types do not match parent method
#          signature. Fires when a child class declares an OVERRIDE
#          METHOD whose params (by name + type) don't match the
#          method of the same name on any ancestor (resolved via
#          `symbols.classes` EXTENDS chain).
#   E7008  OVERRIDE method return type does not match parent method
#          return type. Same ancestor-walk; fires when return-type
#          names disagree.
#   E7011  Method parameter name shadows a class field. Fires when
#          any param's name appears in the enclosing class's
#          `fields` list (or any ancestor's fields).
#   E7015  Local variable name shadows a method parameter. Fires when
#          a VarDecl inside a method body uses a name that's already
#          in the method's `params` list.
#
# ── Detection-site layout ────────────────────────────────────────────────────
#   `diagnose_method_sigs(program)` is the single public entry. It
#   walks every method on every class. The ancestor-method lookup
#   uses an EXTENDS-chain walk with a visited-set (cycle-safe).
#
#   Per-method recovery (Bug #98 follow-up): each method walk is
#   wrapped in try/except RecoverableError so one bad method
#   doesn't hide errors in sibling methods.
# ─────────────────────────────────────────────────────────────────────────────
"""Method-signature + scope-shadowing diagnostics (C4)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.ces import CompilerInvariantError
from compiler.common import ces
from compiler.analyze.control_flow_scope import index_for, owned
from compiler.common.ast_node_index import group_by_node
from compiler.analyze.type_hierarchy import build_type_hierarchy

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl, MethodDecl


def diagnose_method_sigs(program: "Program", index=None) -> None:
    """Public entry for cohort C4 method-signature diagnostics. No-op
    when the symbol table is missing."""
    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    classes_by_name = tables.classes
    if not classes_by_name:
        return
    h = tables.hierarchy or build_type_hierarchy(tables)  # L1 hierarchy (Phase 2b)
    from compiler.common.ces import RecoverableError

    index = index_for(program, index, getattr(program, "source_file", "") or "")
    locals_by_owner = group_by_node(owned(index, "VarDecl"), key=lambda t: t[1])
    for c in program.classes:
        for m in c.methods:
            try:
                _check_param_shadows_field(c, m, h)
                _check_local_shadows_param(
                    m,
                    next((rows for owner, rows in locals_by_owner if owner is m), []),
                    getattr(c, "source_file", "") or "",
                )
                if getattr(m, "is_override", False):
                    if _check_override_signature(c, m, h):
                        _vouch_override_signature(program, m)
                else:
                    _vouch_override_signature(program, m)  # no OVERRIDE, nothing to match
            except RecoverableError:
                pass
    _check_lambda_positions(program, index)
    _check_lambda_param_modes(program, index)
    _prove_parameters(program, index, h)


def _prove_parameters(program, index, h) -> None:
    """The parameter claims, proven where they hold (Phase 9 of 11, step 4).

    PARAM_NAME_FRESH: the name is no field the enclosing class inherits (E7011 —
    its own fields are the idiomatic `.count = count`) and does not take the
    leading `_` reserved for the compiler (E1020). PARAM_TYPE_LEGAL: the written
    type is proven resolved, and it is neither a C-ABI type outside a FOREIGN
    declaration (E2143) nor a `_cxx*` type in a shape C++ cannot hold (E2054). A
    fixed-size array parameter never gets this far (E2040 is the parser's), and a
    parameter is exactly where LAMBDA belongs (E7031)."""
    from compiler.analyze.acceptance.obligations import (
        PARAM_NAME_FRESH,
        PARAM_TYPE_LEGAL,
        TYPE_RESOLVED,
    )
    from compiler.analyze.acceptance.proof import vouch
    from compiler.analyze.cxx_wrapper_diagnostics import _has_disallowed_shape
    from compiler.analyze.foreign_bind_diagnostics import _C_ABI_BOUNDARY

    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    for entry in index.nodes_of_kind("Param"):
        parameter = entry.node
        chain_kinds = {type(d).__name__ for d in entry.declaration_chain}
        enclosing = next(
            (d for d in reversed(entry.declaration_chain) if type(d).__name__ == "ClassDecl"), None
        )
        inherited: set = set()
        if enclosing is not None and h is not None:
            own = {f.name for f in (enclosing.fields or [])}
            inherited = {f.name for f in h.inherited_fields(enclosing.name)} - own
        name = parameter.name or ""
        if name not in inherited and not name.startswith("_"):
            vouch(program, parameter, PARAM_NAME_FRESH, "method_sig_diagnostics")
        written = getattr(parameter, "type", None)
        if written is None:
            continue
        resolved_here = ledger.has_entry(written) and ledger.entry_of(written).discharged_by.get(
            TYPE_RESOLVED.name
        )
        if not resolved_here:
            # An instance's substituted parameter type (`T value` with T an array)
            # resolves whole though no TYPE_RESOLVED was recorded on its TypeRef.
            from compiler.analyze.acceptance.proof import written_type

            written_entry = index.entry_of(written)
            if written_entry is None or written_type(program, written_entry) is None:
                continue
        if written.name in _C_ABI_BOUNDARY and "ForeignDecl" not in chain_kinds:
            # A native array's instance over a C-ABI element is the sanctioned
            # exception (I.D.x): its `T value` was substituted, never written as C.
            from compiler.analyze.array_proofs import _inside_native_array

            if not _inside_native_array(entry):
                continue
        if _has_disallowed_shape(written):
            continue
        # E7033: a LAMBDA parameter is always plain.
        if written.name == "LAMBDA" and (
            getattr(parameter, "is_reference", False)
            or getattr(parameter, "is_mutable_reference", False)
        ):
            continue
        vouch(program, parameter, PARAM_TYPE_LEGAL, "method_sig_diagnostics")


def _check_lambda_param_modes(program, index=None) -> None:
    """E7033 (param-modes G5, Constitution I.I.vi(a.iv)) — a `LAMBDA`-typed
    parameter is always plain: the callee owns the closure it is handed.
    `REFERENCE LAMBDA` / `MUTABLE REFERENCE LAMBDA` parsed and meant nothing —
    a closure is invoked, never read through or written through its caller —
    so they are rejected rather than silently accepted as a second spelling.

    Every parameter in the program, read off the node index (Phase 7 step 5):
    the scan this replaces visited class METHOD/INIT and interface signatures,
    and missed a lambda's own parameters."""
    from compiler.common.ces import RecoverableError

    src = getattr(program, "source_file", "") or ""
    index = index_for(program, index, src)
    sites: list = []
    for entry in index.nodes_of_kind("Param", not_within=("ForeignDecl",)):
        p = entry.node
        if getattr(getattr(p, "type", None), "name", None) != "LAMBDA":
            continue
        mode = (
            "MUTABLE REFERENCE"
            if getattr(p, "is_mutable_reference", False)
            else "REFERENCE"
            if getattr(p, "is_reference", False)
            else None
        )
        if mode is not None:
            holder = entry.parent
            name = getattr(holder, "name", None) or (
                "INIT" if type(holder).__name__ == "InitDecl" else "LAMBDA"
            )
            sites.append((entry.source_file or src, p, mode, name))
    if not sites:
        return
    if not ces._ces:
        _f, p, mode, mname = sites[0]
        raise ValueError(
            f"[E7033] `{mode} LAMBDA {p.name}` in {mname} — a LAMBDA parameter is always plain"
        )
    for f, p, mode, mname in sites:
        try:
            ces._ces.report_fatal(
                7033,
                f,
                getattr(p, "line", 0) or 0,
                getattr(p, "col", 0) or 0,
                at=p,
                detail=(
                    f"`{p.name}` in `{mname}` is declared `{mode} LAMBDA` — a lambda "
                    f"parameter is always plain (the callee owns the closure); "
                    f"write `LAMBDA {p.name}`"
                ),
            )
        except RecoverableError:
            pass


def _check_lambda_positions(program, index=None) -> None:
    """E7031 (Bug #59 / I.F.v) — `LAMBDA` is valid ONLY as a parameter type of a
    METHOD, an INIT or an interface METHOD signature. Every other LAMBDA TypeRef
    fires — a return type or return slot, a field, a local declaration, an
    array element, a lambda's own parameter.

    Read off the node index (Phase 7 step 5). The legal set used to hold class
    METHOD and INIT parameters only, so a LAMBDA parameter on an INTERFACE
    method signature was rejected, and every report named the program's first
    file at line 0 whichever file held the type."""
    from compiler.common.ces import RecoverableError

    src = getattr(program, "source_file", "") or ""
    index = index_for(program, index, src)
    for entry in index.nodes_of_kind("TypeRef"):
        if getattr(entry.node, "name", None) != "LAMBDA":
            continue
        if type(entry.parent).__name__ == "Param" and entry.field_name == "type":
            param_entry = index.entry_of(entry.parent)
            if (
                param_entry is not None
                and param_entry.field_name == "params"
                and type(param_entry.parent).__name__ in _LAMBDA_PARAM_HOLDERS
            ):
                continue
        if ces._ces:
            try:
                ces._ces.report_fatal(
                    7031,
                    entry.source_file or src,
                    getattr(entry.node, "line", 0) or 0,
                    getattr(entry.node, "col", 0) or 0,
                    at=entry.node,
                )
            except RecoverableError:
                pass


# The declarations whose parameters may be typed LAMBDA.
_LAMBDA_PARAM_HOLDERS = ("MethodDecl", "InitDecl", "MethodSig")


# ── E7007 / E7008 — OVERRIDE method signature match ──────────────────


def _return_is_covariant(own: "str | None", parent: "str | None", h) -> bool:
    """Is `own` a legal COVARIANT stand-in for `parent` as a return type?

    True when `own` is the same type, a descendant class of `parent`, or a
    class that implements `parent` when `parent` is an interface — the three
    shapes under which a caller holding the parent's contract can still use the
    value. Cross-module / unresolved names answer False and the caller falls
    back to the exact-name comparison, which is the pre-existing behaviour.
    """
    if not own or not parent:
        return False
    try:
        if h.class_is_or_extends(own, parent):
            return True
        if h.class_implements_interface(own, parent):
            return True
        if h.interface_is_or_extends(own, parent):
            return True
    except CompilerInvariantError:
        raise  # a compiler defect (a joined name, Phase 8 step 6b) is never a verdict
    except Exception:  # noqa: BLE001 — a hierarchy gap is not a verdict
        return False
    return False


def _vouch_override_signature(program, method) -> None:
    from compiler.analyze.acceptance.obligations import OVERRIDE_SIGNATURE_MATCHES
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    if ledger is not None and ledger.has_entry(method):
        vouch(program, method, OVERRIDE_SIGNATURE_MATCHES, "method_sig")


def _check_override_signature(c: "ClassDecl", m: "MethodDecl", h) -> bool:
    """E7007 + E7008: an OVERRIDE method must match the ancestor's
    signature on parameter count + types (E7007) and on return type
    (E7008). Cross-module ancestor / unresolved parent passes
    through (no symbol-table entry to compare against).

    True when the signature was judged whole and matched (the positive branch,
    Phase 9 of 11, step 4); False when something passed through unjudged."""
    parent_m = h.first_ancestor_with_method(c.name, m.name)
    if parent_m is None:
        return False
    # E7007 — param count + per-position type names match.
    judged = True
    own_params = getattr(m, "params", []) or []
    parent_params = getattr(parent_m, "params", []) or []
    if len(own_params) != len(parent_params):
        if ces._ces:
            ces._ces.report_fatal(
                7007, getattr(c, "source_file", "") or "", getattr(m, "line", 0) or 0, 0
            )
        raise ValueError(
            f"[E7007] OVERRIDE `{c.name}.{m.name}` declares "
            f"{len(own_params)} parameter(s); parent declares "
            f"{len(parent_params)}."
        )
    for i, (pa, pp) in enumerate(zip(own_params, parent_params)):
        ptype = getattr(pa.type, "name", None)
        ttype = getattr(pp.type, "name", None)
        if ptype in (None, "?") or ttype in (None, "?"):
            judged = False
            continue
        if ptype != ttype:
            if ces._ces:
                ces._ces.report_fatal(
                    7007, getattr(c, "source_file", "") or "", getattr(m, "line", 0) or 0, 0
                )
            raise ValueError(
                f"[E7007] OVERRIDE `{c.name}.{m.name}` parameter "
                f"#{i + 1} (`{pa.name}`) has type `{ptype}`; parent "
                f"declares `{ttype}`."
            )
    # E7008 — return-type name match.
    own_rt = getattr(m, "return_type", None)
    parent_rt = getattr(parent_m, "return_type", None)
    if own_rt is None or parent_rt is None:
        return judged and own_rt is None and parent_rt is None  # both void: they match
    own_name = getattr(own_rt, "name", None)
    parent_name = getattr(parent_rt, "name", None)
    if own_name in (None, "?") or parent_name in (None, "?"):
        return False
    # A COVARIANT RETURN IS LEGAL, and requiring exact equality rejected the
    # kernel's own idiom (2026-09-15). `Cloneable` is defined in terms of it —
    # "covariant return; an impl returns its own concrete type" — so
    # `OrderedArray[T] EXTENDS Array[T]` overriding `clone() RETURNS Array[T]`
    # with `clone() RETURNS OrderedArray[T]` is not merely allowed, it is the
    # required shape. Exact-name matching fired E7008 on three correct kernel
    # classes (OrderedArray, Stack, Queue) and blocked the build.
    #
    # NARROWING ONLY, and only downward: the override's return must BE the
    # parent's return type or a descendant of it. `Array` returned where
    # `OrderedArray` is declared stays an error — a caller holding the parent's
    # contract must still be able to use the result.
    #
    # PARAMETERS ARE NOT COVARIANT and E7007 above is right to demand equality:
    # widening a parameter breaks the caller, and C++ would not treat it as an
    # override at all.
    if own_name != parent_name and not _return_is_covariant(own_name, parent_name, h):
        if ces._ces:
            ces._ces.report_fatal(
                7008,
                getattr(c, "source_file", "") or "",
                getattr(m, "line", 0) or 0,
                getattr(m, "col", 0) or 0,
                detail=(
                    f"`{c.name}.{m.name}` returns `{own_name}`; "
                    f"the parent declares `{parent_name}`, and "
                    f"`{own_name}` is not a `{parent_name}`"
                ),
                at=m,
            )
        raise ValueError(
            f"[E7008] OVERRIDE `{c.name}.{m.name}` returns "
            f"`{own_name}`; parent declares `{parent_name}`."
        )
    return judged


# ── E7011 — param shadows class field ────────────────────────────────


def _check_param_shadows_field(c: "ClassDecl", m: "MethodDecl", h) -> None:
    """E7011: a method parameter whose name collides with an
    **inherited** field name.

    The class's own fields are explicitly *not* a shadow — the
    canonical Envzn pattern `INIT(int32 count) { .count = count }`
    and `METHOD set(int32 count) { .count = count }` is idiomatic
    (the param's role is to initialize / reassign the same-named
    field, with explicit `.<name>` disambiguating field access).
    Inherited-field shadowing is more suspicious because the
    subclass author may not realize the name is in use upstream;
    that's the only case E7011 fires on.
    """
    own_field_names: set[str] = {f.name for f in (c.fields or [])}
    # Phase 2b: ancestor fields via the owned hierarchy. `inherited_fields`
    # returns ancestors + own; subtracting own_field_names leaves the inherited
    # names not shadowed by an own field — exactly the old chain-walk's result.
    inherited_field_names: set[str] = {f.name for f in h.inherited_fields(c.name)} - own_field_names
    if not inherited_field_names:
        return
    for p in getattr(m, "params", []) or []:
        if p.name in inherited_field_names:
            if ces._ces:
                ces._ces.report_fatal(
                    7011, getattr(c, "source_file", "") or "", getattr(m, "line", 0) or 0, 0
                )
            raise ValueError(
                f"[E7011] Method parameter `{p.name}` in "
                f"`{c.name}.{m.name}` shadows an inherited field — "
                f"rename the parameter to disambiguate."
            )


# ── E7015 — local shadows method parameter ───────────────────────────


def _check_local_shadows_param(m: "MethodDecl", local_rows: list, source_file: str = "") -> None:
    """E7015: a local VarDecl whose name collides with a method
    parameter name. Reading `<name>` inside the method body would be
    ambiguous between the local and the param.

    `local_rows` is every local of the method, off the node index (Phase 7
    step 5) — the walk this replaces missed VALUE MATCH arms and every block
    statement it did not name."""
    param_names = {p.name for p in (getattr(m, "params", []) or [])}
    if not param_names:
        return
    for entry, _owner, _cls in local_rows:
        s = entry.node
        if s.name in param_names:
            if ces._ces:
                ces._ces.report_fatal(
                    7015, entry.source_file or source_file, getattr(s, "line", 0) or 0, 0, at=s
                )
            raise ValueError(
                f"[E7015] Local variable `{s.name}` in method "
                f"`{m.name}` shadows a method parameter — rename "
                f"the local."
            )


# ── DEAD-CANDIDATE 2026-10-07 — the hand-rolled walkers E7015 / E7031 / E7033 used before
# the node index (Phase 7 step 5); remove after a clean full-suite run.
# def _check_lambda_param_modes(program) -> None:
#     """E7033 (param-modes G5, Constitution I.I.vi(a.iv)) — a `LAMBDA`-typed
#     parameter is always plain: the callee owns the closure it is handed.
#     `REFERENCE LAMBDA` / `MUTABLE REFERENCE LAMBDA` parsed and meant nothing —
#     a closure is invoked, never read through or written through its caller —
#     so they are rejected rather than silently accepted as a second spelling."""
#     from compiler.analyze.support import _all_inits
#     from compiler.common.ces import RecoverableError
#     src = getattr(program, "source_file", "") or ""
#     sites: list = []
#
#     def _scan(owner, decl) -> None:
#         for p in (getattr(decl, "params", []) or []):
#             t = getattr(p, "type", None)
#             if getattr(t, "name", None) != "LAMBDA":
#                 continue
#             mode = ("MUTABLE REFERENCE" if getattr(p, "is_mutable_reference", False)
#                     else "REFERENCE" if getattr(p, "is_reference", False) else None)
#             if mode is not None:
#                 sites.append((getattr(owner, "source_file", "") or src, p, mode,
#                               getattr(decl, "name", "INIT")))
#
#     for c in program.classes:
#         for ii in _all_inits(c):
#             _scan(c, ii)
#         for m in (c.methods or []):
#             _scan(c, m)
#     for i in (getattr(program, "interfaces", None) or []):
#         for m in (getattr(i, "methods", None) or []):
#             _scan(i, m)
#     if not sites:
#         return
#     if not ces._ces:
#         _f, p, mode, mname = sites[0]
#         raise ValueError(f"[E7033] `{mode} LAMBDA {p.name}` in {mname} — a LAMBDA "
#                          f"parameter is always plain")
#     for f, p, mode, mname in sites:
#         try:
#             ces._ces.report_fatal(
#                 7033, f, getattr(p, "line", 0) or 0, getattr(p, "col", 0) or 0, at=p,
#                 detail=(f"`{p.name}` in `{mname}` is declared `{mode} LAMBDA` — a lambda "
#                         f"parameter is always plain (the callee owns the closure); "
#                         f"write `LAMBDA {p.name}`"))
#         except RecoverableError:
#             pass
#
# def _check_lambda_positions(program) -> None:
#     """E7031 (Bug #59 / I.F.v) — `LAMBDA` is valid ONLY as a method/INIT parameter
#     type. Collect every parameter-position LAMBDA TypeRef by identity (the legal
#     sites), then fire on any other LAMBDA TypeRef — return type, field, local
#     declaration, or array-element position."""
#     from compiler.analyze.support import _iter_type_refs, _all_inits
#     from compiler.common.ces import RecoverableError
#     legal = set()
#     for c in program.classes:
#         for ii in _all_inits(c):
#             for p in (getattr(ii, "params", []) or []):
#                 if getattr(p, "type", None) is not None:
#                     legal.add(id(p.type))
#         for m in (c.methods or []):
#             for p in (getattr(m, "params", []) or []):
#                 if getattr(p, "type", None) is not None:
#                     legal.add(id(p.type))
#     src = getattr(program, "source_file", "") or ""
#     for tr in _iter_type_refs(program):
#         if getattr(tr, "name", None) == "LAMBDA" and id(tr) not in legal:
#             if ces._ces:
#                 try:
#                     ces._ces.report_fatal(7031, src, 0, 0, at=tr)
#                 except RecoverableError:
#                     pass
#
# def _check_local_shadows_param(m: "MethodDecl", source_file: str = "") -> None:
#     """E7015: a local VarDecl whose name collides with a method
#     parameter name. Reading `<name>` inside the method body would be
#     ambiguous between the local and the param."""
#     param_names = {p.name for p in (getattr(m, "params", []) or [])}
#     if not param_names:
#         return
#     _walk_for_local_shadow(getattr(m, "body", []) or [], m,
#                              param_names, source_file)
#
#
# def _walk_for_local_shadow(stmts: list, m: "MethodDecl",
#                               param_names: set, source_file: str = "") -> None:
#     for s in stmts:
#         if isinstance(s, VarDecl) and s.name in param_names:
#             if ces._ces:
#                 ces._ces.report_fatal(7015, source_file,
#                                         getattr(s, "line", 0) or 0, 0)
#             raise ValueError(
#                 f"[E7015] Local variable `{s.name}` in method "
#                 f"`{m.name}` shadows a method parameter — rename "
#                 f"the local."
#             )
#         # Recurse into nested blocks.
#         for attr in ("body", "else_body", "none_body", "finally_body"):
#             block = getattr(s, attr, None)
#             if isinstance(block, list):
#                 _walk_for_local_shadow(block, m, param_names, source_file)
#         for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#             clauses = getattr(s, attr, None)
#             if clauses:
#                 for cl in clauses:
#                     inner = getattr(cl, "body", None)
#                     if inner:
#                         _walk_for_local_shadow(inner, m, param_names, source_file)
#         if_clause = getattr(s, "if_clause", None)
#         if if_clause is not None:
#             inner = getattr(if_clause, "body", None)
#             if inner:
#                 _walk_for_local_shadow(inner, m, param_names, source_file)
