# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/usage_scan_diagnostics.py — method-body + class usage scan
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.usage_scan_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   CES gate cohort C10a — usage-tracking style warnings. Walks every
#   method/INIT body collecting local declarations, parameter names,
#   and variable references; fires W-codes when a declared name is
#   never used.
#
# ── Codes wired ──────────────────────────────────────────────────────────────
#   W10002  Local variable declared but never used.
#   W10005  Method parameter is never used in the method body.
#   W10025  Class field is initialized in INIT but never written
#            after that — consider making it FINAL.
#   W10039  Class field is written in INIT but never read anywhere —
#            might be dead state.
#
# ── Dispatch convention (warnings) ───────────────────────────────────────────
#   Warnings dual-dispatch:
#     * production (`ces._ces` is set): `_ces.report_warning(NNNN, …)`
#       and continue. The compiler keeps running; the warning is
#       collected by the CES diagnostic engine.
#     * test mode (`ces._ces is None`): `raise ValueError(f"[WNNNN] …")`
#       so `bin/tests/harness.py` can extract the code via `_CODE_RE`.
#   This is the same convention `array_bool_diagnostics.py` uses for
#   E-codes, parameterised on severity.
# ─────────────────────────────────────────────────────────────────────────────
"""Usage-scan style warnings (W10002 / W10005 / W10025 / W10039)."""

from __future__ import annotations

from dataclasses import fields as dc_fields, is_dataclass
from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import (
    executable_bodies,
    expression_children,
    index_for,
    owner_params,
    statement_blocks,
)
from compiler.common import ces
from compiler.analyze.support import _iter_var_refs, is_injected_codec
from compiler.common.ast_nodes import (
    VarDecl,
    AssignStmt,
    SelfAssignStmt,
    FieldAccess,
    SelfRef,
    MethodCallExpr,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


def diagnose_usage_scans(program: "Program", index=None) -> None:
    """Public entry for cohort C10a usage-tracking warnings. Two
    passes: a per-method scan (W10002 + W10005) and a per-class
    scan (W10025 + W10039).

    In production (`ces._ces` set), each warning fires through
    `_ces.report_warning` and the scan continues. In test mode
    (`ces._ces is None`), warnings are accumulated into a module-
    local buffer and a single `ValueError` is raised at the end
    with every W-code concatenated into the message — so the
    harness can extract them all via `_CODE_RE.findall`.
    """
    global _CURRENT_SRC
    _PENDING_WARNINGS.clear()
    prog_src = getattr(program, "source_file", "") or ""
    from compiler.common.ces import RecoverableError

    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP (Phase 7 of 11, step 16); operators and CLEANUP were never scanned,
    # so an unused local there, or an operator's unused FROM parameter, went
    # unreported. The per-class field scan follows each class's bodies.
    index = index_for(program, index, prog_src)
    last_class = None
    for owner, c, body in executable_bodies(index):
        # An instance is checked in full (Brian, 2026-10-15, superseding §6.4's
        # skip); CES reports a finding once per place. An archetype is a stand-in.
        if getattr(c, "is_archetype", False):
            continue
        # The previous class's field scan FIRST: it sets the file to that class's,
        # so running it after the line below sent this class's first warning to
        # the previous class's file.
        if last_class is not None and c is not last_class:
            _scan_fields_of(last_class, prog_src)
        last_class = c
        # Per-class source so module-mode warnings point at the actual .ev
        # file (the merged program.source_file is empty in module builds).
        _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
        if is_injected_codec(owner):
            continue  # a codec signature: no body of the developer's yet
        try:
            # W10005 is for a METHOD's or an operator's parameters; an INIT's are
            # boilerplate, and CLEANUP has none.
            _scan_method_body(
                owner, body=body, is_init=type(owner).__name__ in ("InitDecl", "ClassDecl")
            )
        except RecoverableError:
            pass
    if last_class is not None:
        _scan_fields_of(last_class, prog_src)
    # A class with no executable body at all still has fields to scan.
    scanned = [c for _o, c, _b in executable_bodies(index)]
    for c in program.classes:
        if not any(c is seen for seen in scanned):
            _scan_fields_of(c, prog_src)
    # DEAD-CANDIDATE 2026-10-10 — the class-by-class loop replaced above.
    # for c in program.classes:
    #     # Per-class source so module-mode warnings point at the actual .ev
    #     # file (the merged program.source_file is empty in module builds).
    #     _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
    #     all_inits = []
    #     if c.init is not None:
    #         all_inits.append(c.init)
    #     all_inits.extend(getattr(c, "extra_inits", []) or [])
    #     for ii in all_inits:
    #         try:
    #             _scan_method_body(ii, is_init=True)
    #         except RecoverableError:
    #             pass
    #     for m in c.methods:
    #         if is_injected_codec(m):
    #             continue            # a codec signature: no body of the developer's yet
    #         try:
    #             _scan_method_body(m, is_init=False)
    #         except RecoverableError:
    #             pass
    #     try:
    #         _scan_class_field_usage(c)
    #     except RecoverableError:
    #         pass
    # Test-mode batch: raise a single ValueError carrying every
    # accumulated W-code so the harness sees all of them.
    if _PENDING_WARNINGS:
        raise ValueError(" / ".join(_PENDING_WARNINGS))


def _scan_fields_of(c, prog_src: str) -> None:
    """W10025 / W10039 for one class, in its own file."""
    global _CURRENT_SRC
    from compiler.common.ces import RecoverableError

    _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
    try:
        _scan_class_field_usage(c)
    except RecoverableError:
        pass


# ── W10002 / W10005 — per-method usage scan ──────────────────────────


def _scan_method_body(method_or_init, *, is_init: bool, body=None) -> None:
    """Walk a method/INIT body, collect locals + reads, fire W10002
    on unused locals and W10005 on unused params. INIT bodies skip
    W10005 — an INIT's `String[] argv` etc. is commonly unused in
    practice (boilerplate) and flagging it would spam every entry
    class."""
    if body is None:
        body = getattr(method_or_init, "body", None) or []

    # Collect local VarDecl names + their declaration sites.
    locals_declared: dict[str, object] = {}
    _collect_local_decls(body, locals_declared)

    # Collect every VarRef name read anywhere in the body.
    names_read: set[str] = set()
    _collect_reads(body, names_read)
    # Names appearing on the LHS of an AssignStmt aren't a "use" of
    # the local, but we treat self-assignment `x = x + 1` reads as
    # uses because the RHS sub-tree's VarRef(x) is collected.

    # W10002 — locals declared but never read.
    for name, decl in locals_declared.items():
        if name in names_read:
            continue
        # Underscore-prefixed locals are intentional-unused markers.
        if name.startswith("_"):
            continue
        _fire_warning(
            10002,
            f"[W10002] Local variable `{name}` is declared but never "
            f"read in `{method_or_init.__class__.__name__}` body.",
            getattr(decl, "line", 0) or 0,
            # The NAME, not the declaration. `decl`'s span runs to the end of
            # the initializer, so this drew a caret across the whole statement —
            # 47 columns of `CREATE MyClass(a,b,c)` for an unused `mc`. The
            # subject is the binding that is never read. Falls back to `decl`
            # for a VarDecl built outside `parse_var_decl`, which carries no
            # `name_ref`.
            at=(getattr(decl, "name_ref", None) or decl),
            # The catalog message is generic ("Local variable declared but
            # never used"); the detail carries WHICH one. Short by house
            # style — the corpus median for a detail is 6 words.
            detail=f"`{name}` is never read",
        )

    # A LAMBDA param is INVOKED, never "read": `func(.data[i])` parses as
    # MethodCallExpr(obj=SelfRef, method="func") — the callee name lives in a
    # plain `str` field, so the VarRef walk above cannot see it and every
    # LAMBDA param looked dead (Array.map/filter/reduce, and every module that
    # calls them). Fourth instance of the gh #45 wrong-attribute-name family;
    # collected by a generic dataclass walk, not an attribute list, so the next
    # node shape does not reopen it.
    invoked_names: set[str] = set(_iter_self_call_names(body))

    # W10005 — params never used. Skip INIT bodies and skip
    # `_`-prefixed param names (intentional discard).
    if not is_init:
        for p in owner_params(method_or_init):
            if p.name in names_read:
                continue
            if p.name.startswith("_"):
                continue
            # LAMBDA params only. An implicit-self METHOD call `.mode()` has the
            # identical AST shape, so counting every self-call name would mark an
            # ordinary param that merely shares a method's name as "used" and
            # silently kill true positives — `String.renderArg`'s genuinely
            # unused `mode` is exactly that case. The type check keeps the
            # exemption to the shape that cannot be read any other way.
            if (
                getattr(getattr(p, "type", None), "name", "") == "LAMBDA"
                and p.name in invoked_names
            ):
                continue
            _fire_warning(
                10005,
                f"[W10005] Method parameter `{p.name}` is never used in the method body.",
                getattr(method_or_init, "line", 0) or 0,
            )


def _iter_self_call_names(obj):
    """Recursively walk any AST value; yield the callee name of every
    implicit-self invocation — a `MethodCallExpr` whose receiver is `SelfRef`.

    That covers both `.someMethod()` and a bare `func(x)` LAMBDA-param call:
    the parser gives them the same shape, so the caller must narrow by the
    param's declared type. Deliberately a generic dataclass walk, mirroring
    `_iter_var_refs` — the enumerate-the-attribute-names form is what produced
    the gh #45 family of misses this exists to close."""
    if isinstance(obj, MethodCallExpr) and isinstance(obj.obj, SelfRef):
        yield obj.method
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_self_call_names(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_self_call_names(getattr(obj, f.name))


def _collect_local_decls(stmts: list, out: dict) -> None:
    """Walk `stmts` (a list of statements). Record every VarDecl
    bare-name into `out` (name → decl-node). Recurses into nested
    blocks via `_iter_nested_blocks`."""
    for s in stmts:
        if isinstance(s, VarDecl):
            out.setdefault(s.name, s)
        for inner in _iter_nested_blocks(s):
            _collect_local_decls(inner, out)


def _collect_reads(stmts: list, out: set) -> None:
    """Walk `stmts`; collect every VarRef.name appearing in any
    expression-bearing attribute or sub-block."""
    for s in stmts:
        # Every Expr-typed attribute on the statement.
        # Bug #266 (follow-on): `target` is the LHS of an IndexedAssignStmt — an IndexExpr
        # like `slotState[i]`. The index sub-expression is a genuine READ of `i`, but the
        # LHS was never scanned (only `expr`, the RHS, was), so a local used ONLY as an
        # assignment-target index — `int32 target = s` … `slotState[target] = 1` — drew a
        # spurious W10002 "declared but never read". Scanning the IndexExpr collects the
        # index reads (and the base container, which an indexed write does legitimately
        # use). A bare-name assignment (`x = 5`) is unaffected: AssignStmt carries its LHS
        # in `name: str`, not `target`, so it is never counted as a read of `x`.
        # Every expression the statement holds, derived from its fields (Phase 7
        # of 11, step 16) — the named list this replaces had no SYNCHRONIZED
        # mutex, REPEAT count or AssignStmt `chain`, and four names no node has.
        for e in expression_children(s):
            _collect_reads_in_expr(e, out)
        # #31 ND runtime-form extents (`float64[cols, rows] out`) live on the
        # declaration's TypeRef (`type.nd_dim_exprs`), not on any Expr-typed
        # statement attr — so a local used ONLY as an ND extent was never counted
        # as a read and drew a spurious W10002 "declared but never used".
        _tref = getattr(s, "type", None)
        for _dim_expr in getattr(_tref, "nd_dim_exprs", None) or []:
            _collect_reads_in_expr(_dim_expr, out)
        # Bug #174: an IfStmt's condition lives on `if_clause.cond` /
        # `elif_clauses[*].cond` (and a WHEN/match clause on `when_clauses[*]`),
        # not a bare `cond` attribute — so a variable used ONLY in an IF /
        # ELSE-IF condition was never collected as a read and drew a spurious
        # W10002 "declared but never used" (most visible on a `$=`-bound local
        # consumed only in a following `IF <local> …`). Scan clause conditions.
        ic = getattr(s, "if_clause", None)
        if ic is not None:
            _collect_reads_in_expr(getattr(ic, "cond", None), out)
        for cl in getattr(s, "elif_clauses", None) or []:
            _collect_reads_in_expr(getattr(cl, "cond", None), out)
        # `when_clauses` was in this loop reading `cl.cond`, which no clause has
        # (WhenClause/WhenValueClause carry `pattern`) — so it collected nothing,
        # the third instance of the gh #45 wrong-attribute-name family. It is NOT
        # repaired by swapping in `pattern`: since the 2026-08-02 closed-set cut
        # a pattern is an enum case, a GROUP member, or a STATUS kind — a NAME
        # being matched, never an expression that reads a local. Scanning it
        # would count `WHEN NORTH:` as a read of a variable named `NORTH`. The
        # MATCH subject, which IS a read, is collected above via `expr`.
        for inner in _iter_nested_blocks(s):
            _collect_reads(inner, out)


def _collect_reads_in_expr(expr, out: set) -> None:
    """Collect every VarRef name read anywhere in `expr`.

    Delegates to the generic `_iter_var_refs` dataclass walk rather than a
    hand-maintained per-node-type recursion: the old form enumerated only a
    fixed set of node shapes (BinaryExpr / MethodCallExpr / CreateExpr / …) and
    silently missed reads buried in any shape it didn't list — most visibly a
    parameter used only inside a `FAILURE(...)` / `->format(...)` argument, which
    drew a spurious W10005 "never used" (and the W10002 local equivalent).
    Because an *expression* never contains an assignment target (assignments are
    statements), every VarRef reached here is genuinely a read, so the generic
    walk introduces no write-counted-as-read false negatives. (Bug #266)"""
    if expr is None:
        return
    for vr in _iter_var_refs(expr):
        out.add(vr.name)


def _iter_nested_blocks(stmt) -> list:
    """Every nested list-of-statements attached to `stmt`, derived from its
    fields (`control_flow_scope.statement_blocks`; Phase 7 of 11, step 16). The
    hand-kept list this replaces had no WHEN IMPLEMENTS `if_body`, so a local
    read only inside one drew a spurious W10002 / W10005."""
    return statement_blocks(stmt)


# DEAD-CANDIDATE 2026-10-10 — the hand-kept block list replaced above.
# def _iter_nested_blocks(stmt) -> list:
#     """Yield every nested list-of-statements attached to `stmt`.
#
#     Statement-block attrs (`body`, `else_body`, …) carry statement lists
#     directly; clause attrs (`catch_clauses`, `elif_clauses`, `when_clauses`,
#     `if_clause`) carry clause objects, each with its own `.body`. (Bug #266
#     follow-on: the old form used a heuristic — "block[0] isn't a VarDecl/
#     AssignStmt/ReturnStmt and has a `.body` ⇒ treat the block as clauses" —
#     which MISFIRED on any ordinary block whose first statement was a nested
#     WHILE/IF/FOR, silently dropping every read in that block and drawing
#     spurious W10002/W10005. The explicit split below removes the guesswork.)"""
#     out: list = []
#     # Plain statement-list blocks (TryStmt.body is the try-body).
#     # `then_body`, `stmts` and `block` were dropped 2026-08-03: NO AST node has
#     # any of them, so each probe could only ever return None. They were harmless
#     # here — the IF-then body arrives via `if_clause` below — but a dead name in
#     # a walker is what somebody copies next, and copying exactly this list is how
#     # loop_elision ended up unable to see an IF-THEN body (gh #155). Held to real
#     # fields by tests/test_stmt_walk_attrs.py.
#     for attr in ("body", "else_body", "none_body",
#                  "finally_body", "default_body"):
#         block = getattr(stmt, attr, None)
#         if isinstance(block, list):
#             out.append(block)
#     # Single clause carrying its own body.
#     clause = getattr(stmt, "if_clause", None)
#     if clause is not None:
#         inner = getattr(clause, "body", None)
#         if isinstance(inner, list):
#             out.append(inner)
#     # Clause lists — each clause carries its own body.
#     for attr in ("elif_clauses", "when_clauses", "catch_clauses"):
#         for cl in (getattr(stmt, attr, None) or []):
#             inner = getattr(cl, "body", None)
#             if isinstance(inner, list):
#                 out.append(inner)
#     return out


# ── W10025 / W10039 — per-class field usage scan ─────────────────────


def _scan_class_field_usage(c: "ClassDecl") -> None:
    """W10025 / W10039: per-class field-usage scan. Walks every
    INIT + method body collecting:
      - SelfAssignStmt(.field = …) writes
      - FieldAccess(SelfRef, .field) reads
    Fires W10025 for fields whose only writes are in INIT (or extra
    INITs), and W10039 for fields written in INIT but never read."""
    # Declaration order, not a set: W10025 / W10039 are reported in the order
    # this iterates, and a set of strings iterates in hash order — which
    # PYTHONHASHSEED changes from run to run, so the same program reported its
    # warnings in a different order on every build (Phase 7 step 5).
    field_names = list(dict.fromkeys(f.name for f in (c.fields or [])))
    if not field_names:
        return

    init_writes: set[str] = set()
    non_init_writes: set[str] = set()
    reads: set[str] = set()

    all_inits = []
    if c.init is not None:
        all_inits.append(c.init)
    all_inits.extend(getattr(c, "extra_inits", []) or [])
    for ii in all_inits:
        _collect_field_writes(ii.body, init_writes)
        _collect_field_reads(ii.body, reads)
    for m in c.methods:
        _collect_field_writes(m.body, non_init_writes)
        _collect_field_reads(m.body, reads)
    # CLEANUP block reads/writes count toward the regular method
    # bucket too — keep field-usage scoping simple.
    for cleanup_stmt in getattr(c, "cleanup", []) or []:
        _collect_field_writes([cleanup_stmt], non_init_writes)
        _collect_field_reads([cleanup_stmt], reads)

    # W10025 — field initialised in INIT but never written after.
    # Only fire for fields that ARE written somewhere; un-initialised
    # ones flow through other diagnostics.
    for name in field_names:
        if name not in init_writes:
            continue
        if name in non_init_writes:
            continue
        if name.startswith("_"):
            continue
        # Skip when the class declares FINAL on the field (modifier
        # would surface in the FieldDecl's modifiers list).
        decl = next((f for f in c.fields if f.name == name), None)
        if decl is None:
            continue
        if "FINAL" in (getattr(decl, "modifiers", []) or []):
            continue
        _fire_warning(
            10025,
            f"[W10025] Class `{c.name}` field `{name}` is "
            f"initialised in INIT but never written after — "
            f"consider declaring it FINAL.",
            getattr(decl, "line", 0) or 0,
        )

    # W10039 — field written but never read.
    for name in field_names:
        if name not in (init_writes | non_init_writes):
            continue
        if name in reads:
            continue
        if name.startswith("_"):
            continue
        decl = next((f for f in c.fields if f.name == name), None)
        if decl is None:
            continue
        _fire_warning(
            10039,
            f"[W10039] Class `{c.name}` field `{name}` is written "
            f"but never read — might be dead state.",
            getattr(decl, "line", 0) or 0,
        )


def _collect_field_writes(stmts: list, out: set) -> None:
    """Walk `stmts`, recording every SELF-targeted field write into
    `out` (just the field's bare name)."""
    for s in stmts:
        if isinstance(s, SelfAssignStmt):
            out.add(s.field)
        elif isinstance(s, AssignStmt):
            # Chained `name.chain[0]... = rhs` form — not a SELF field
            # write. Skip.
            pass
        for inner in _iter_nested_blocks(s):
            _collect_field_writes(inner, out)


def _iter_self_field_reads(obj):
    """Recursively walk any AST value; yield the field name of every
    SelfRef-rooted `FieldAccess` — i.e. every `.field` READ.

    Generic dataclass walk, deliberately, and safe against counting a WRITE as
    a read: a self-write is `SelfAssignStmt(field: str, ...)` and a chained one
    extends it with `chain: list[str]`, so an assignment TARGET is a plain
    string and is never a FieldAccess node. The one node whose target does hold
    field accesses is an indexed write (`.data[i] = v`), and that base container
    genuinely IS read in order to index it, so collecting it is correct.
    """
    if isinstance(obj, FieldAccess) and isinstance(obj.obj, SelfRef):
        yield obj.field
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_self_field_reads(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_self_field_reads(getattr(obj, f.name))


def _collect_field_reads(stmts: list, out: set) -> None:
    """Collect every SelfRef-rooted FieldAccess field name as a read.

    Was TWO hand-maintained walks — a statement pass enumerating attribute
    names and a per-node-type expression recursion — and each carried a
    separate instance of the gh #45 family the rest of this file documents:

      * the statement pass listed a bare `cond`, but an IfStmt's condition
        lives on `if_clause.cond` / `elif_clauses[*].cond`, so a field read
        ONLY inside an IF was invisible. That is Bug #174 exactly, fixed in
        `_collect_reads` for W10002/W10005 and never carried across to here —
        which is why `DataValueBuilder.hasRoot`, written in INIT and read at
        `IF .hasRoot THEN`, drew a spurious W10039 "never read";
      * the expression recursion enumerated BinaryExpr / UnaryExpr /
        MethodCallExpr / a few attrs, and silently dropped reads in any shape
        it did not list. That is the Bug #266 form that `_collect_reads_in_expr`
        already replaced with a generic walk.

    One generic walk closes both, and closes them for node shapes nobody has
    added yet — which is the only way this family stops recurring.
    """
    out.update(_iter_self_field_reads(stmts))


# ── Dual-dispatch helper ─────────────────────────────────────────────

# Test-mode warning accumulator. Cleared at the start of every
# `diagnose_usage_scans` call; flushed as a single ValueError at the
# end when populated. Production path never touches this buffer —
# warnings flow through `ces._ces.report_warning` directly.
_PENDING_WARNINGS: list[str] = []

# Source path of the class currently being scanned — set per-class in
# `diagnose_usage_scans` so every warning carries a real `file:line`
# (warnings used to emit with an empty file). Module-level, matching the
# existing `_PENDING_WARNINGS` test-accumulation pattern.
_CURRENT_SRC: str = ""


def _fire_warning(code: int, message: str, line: int, at=None, detail: str | None = None) -> None:
    """Dispatch a warning. In production, route through
    `_ces.report_warning` (non-fatal). In test mode (`ces._ces is
    None`), append to the pending buffer; `diagnose_usage_scans`
    raises once at the end with every accumulated W-code in the
    message.

    SPANS PROTOCOL (#15): `at` is the node the warning is ABOUT. Without it
    this passed `col=0` and no node, so every warning from this file rendered
    as a bare `file:line:0` — a line number and no caret, in a method that may
    declare a dozen locals. `report_warning` takes the same `at=` as
    `report_error`; it was simply never threaded through. (2026-09-03.)"""
    if ces._ces:
        col = (getattr(at, "col", 0) or 0) if at is not None else 0
        ces._ces.report_warning(code, _CURRENT_SRC, line, col, at=at, detail=detail)
    else:
        _PENDING_WARNINGS.append(message)
