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
    MultiAssignStmt,
    SelfAssignStmt,
    FieldAccess,
    SelfRef,
    MethodCallExpr,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program, ClassDecl


def diagnose_usage_scans(program: "Program", index=None) -> None:
    """Does:    runs the cohort C10a usage-tracking warnings: a per-body scan for unused locals and
             parameters, and a per-class scan for fields written only in INIT or never read.
    When:    the analyzer pipeline, through the pass pipeline_definition registers with
             ctx.node_index; tests/test_cohort_c10a_usage_scan.py,
             tests/test_templates_style_filter.py.
    Expects: program: the analyzed Program. index: the node index, or None to build one through
             index_for.
    Returns: nothing.
    Mutates: the module globals _PENDING_WARNINGS (cleared first) and _CURRENT_SRC, set to each
             class's file in turn.
    Fails:   skips archetype classes and injected codec signatures. A RecoverableError from one body
             or class is swallowed and the scan moves on.
    Errors:  W10002, W10005, W10025 and W10039, each a warning. With no CES engine they collect in
             _PENDING_WARNINGS and one ValueError carries them all at the end, so the harness can
             extract every code.

    Every executable body is scanned — METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP;
    operators and CLEANUP were never scanned before. An instance is checked in full, never
    skipped; CES reports a finding once per place. A class's field scan runs before the next
    class's bodies, so each warning goes to its own class's file; a class with no executable body
    still has its fields scanned.
    """
    global _CURRENT_SRC
    _PENDING_WARNINGS.clear()
    prog_src = getattr(program, "source_file", "") or ""
    from compiler.common.ces import RecoverableError

    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP; operators and CLEANUP were never scanned,
    # so an unused local there, or an operator's unused FROM parameter, went
    # unreported. The per-class field scan follows each class's bodies.
    index = index_for(program, index, prog_src)
    last_class = None
    for owner, c, body in executable_bodies(index):
        # An instance is checked in full; CES reports a finding once per place. An
        # archetype is a stand-in.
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
            # W10005 checks the parameters of a METHOD, an operator and an INIT;
            # CLEANUP (owned by the ClassDecl) has none.
            _scan_method_body(owner, body=body, skip_params=type(owner).__name__ == "ClassDecl")
        except RecoverableError:
            pass
    if last_class is not None:
        _scan_fields_of(last_class, prog_src)
    # A class with no executable body at all still has fields to scan.
    scanned = [c for _o, c, _b in executable_bodies(index)]
    for c in program.classes:
        if not any(c is seen for seen in scanned):
            _scan_fields_of(c, prog_src)
    # Test-mode batch: raise a single ValueError carrying every
    # accumulated W-code so the harness sees all of them.
    if _PENDING_WARNINGS:
        raise ValueError(" / ".join(_PENDING_WARNINGS))


def _scan_fields_of(c, prog_src: str) -> None:
    """Does:    runs the field-usage scan for one class, in its own file.
    When:    diagnose_usage_scans, after a class's last body and for a class with no body.
    Expects: c: a ClassDecl. prog_src: the program's source path, used when the class has none.
    Returns: nothing.
    Mutates: _CURRENT_SRC, set to the class's file.
    Fails:   swallows a RecoverableError from the scan.
    Errors:  W10025 and W10039 through _scan_class_field_usage.
    """
    global _CURRENT_SRC
    from compiler.common.ces import RecoverableError

    _CURRENT_SRC = getattr(c, "source_file", "") or prog_src
    try:
        _scan_class_field_usage(c)
    except RecoverableError:
        pass


# ── W10002 / W10005 — per-method usage scan ──────────────────────────


def _scan_method_body(method_or_init, *, skip_params: bool, body=None) -> None:
    """Does:    warns on unused locals and, outside CLEANUP, on unused parameters of one executable
             body.
    When:    diagnose_usage_scans, once per body.
    Expects: method_or_init: the body's owner (METHOD, INIT, operator or class for CLEANUP).
             skip_params: True for a CLEANUP owner, which has no parameters to check. body: the
             statement list, or None to read the owner's `body`.
    Returns: nothing.
    Mutates: _PENDING_WARNINGS, through _fire_warning, when no CES engine is active.
    Fails:   never warns on a name that starts with `_` (an intentional discard), nor on a LAMBDA
             parameter the body invokes.
    Errors:  W10002 for each local never read, spanning its name; W10005 for each parameter never
             used, spanning the parameter (a MUTABLE REFERENCE parameter the body writes is used).
             Both are warnings.

    INIT parameters are checked like any other: an INIT that ignores a parameter leaves its caller
    silently with the default. A parameter deliberately unused is written with a leading `_`
    (`_hint`). A LAMBDA param is INVOKED, never
    read: `func(.data[i])` parses as MethodCallExpr(obj=SelfRef, method="func"), so the VarRef walk
    cannot see it (a wrong-attribute-name miss). Only a param
    typed LAMBDA is exempted that way: `String.renderArg`'s genuinely unused `mode` shares a
    method's name.
    """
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
    # calls them). A wrong-attribute-name miss, so they are
    # collected by a generic dataclass walk, not an attribute list, so the next
    # node shape does not reopen it.
    invoked_names: set[str] = set(_iter_self_call_names(body))

    # A MUTABLE REFERENCE parameter is an out-parameter: the caller reads what
    # the body writes into it, so a write is its use.
    names_written: set[str] = set()
    _collect_bare_writes(body, names_written)

    # W10005 — params never used. Skip CLEANUP and skip
    # `_`-prefixed param names (intentional discard).
    if not skip_params:
        for p in owner_params(method_or_init):
            if p.name in names_read:
                continue
            if getattr(p, "is_mutable_reference", False) and p.name in names_written:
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
                f"[W10005] Parameter `{p.name}` is never used in the body.",
                getattr(p, "line", 0) or getattr(method_or_init, "line", 0) or 0,
                at=p,
                detail=f"`{p.name}` is never used",
            )


def _iter_self_call_names(obj):
    """Does:    yields the callee name of every implicit-self invocation, a MethodCallExpr whose
             receiver is SelfRef, anywhere under an AST value.
    When:    _scan_method_body, to find the LAMBDA parameters a body invokes.
    Expects: obj: any AST value, list or scalar.
    Returns: a generator of method names; nothing for a scalar or None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    That covers both `.someMethod()` and a bare `func(x)` LAMBDA-param call: the parser gives them
    the same shape, so the caller must narrow by the param's declared type. Deliberately a generic
    dataclass walk, mirroring `_iter_var_refs` — the enumerate-the-attribute-names form is what
    produces the wrong-attribute-name misses this exists to close.
    """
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
    """Does:    records every VarDecl in a statement list and its nested blocks, by name.
    When:    _scan_method_body.
    Expects: stmts: a statement list. out: the map to fill.
    Returns: nothing.
    Mutates: out: name -> the first VarDecl with that name.
    Fails:   never.
    Errors:  never.
    """
    for s in stmts:
        if isinstance(s, VarDecl):
            out.setdefault(s.name, s)
        for inner in _iter_nested_blocks(s):
            _collect_local_decls(inner, out)


def _collect_bare_writes(stmts: list, out: set) -> None:
    """Does:    collects every name a statement list assigns through a bare-name target: `x = e`,
             `x := e`, `x =@ e`, `x.f = e`, and the pre-declared extras of a multi-assign.
    When:    _scan_method_body, so a MUTABLE REFERENCE parameter the body only writes counts
             as used.
    Expects: stmts: a statement list. out: the set to fill.
    Returns: nothing.
    Mutates: out.
    Fails:   never.
    Errors:  never.

    An indexed write (`out[i] = e`) and a compound one (`out += 1`) carry their target as an
    expression, so _collect_reads already counts them.
    """
    for s in stmts:
        if isinstance(s, AssignStmt):
            out.add(s.name)
        elif isinstance(s, MultiAssignStmt) and not getattr(s, "extra_types", None):
            out.update(s.extra_names or ())
        for inner in _iter_nested_blocks(s):
            _collect_bare_writes(inner, out)


def _collect_reads(stmts: list, out: set) -> None:
    """Does:    collects every VarRef name read in a statement list: in each statement's
             expressions, its ND extents, its IF and ELSE-IF conditions, and its nested blocks.
    When:    _scan_method_body.
    Expects: stmts: a statement list. out: the set to fill.
    Returns: nothing.
    Mutates: out.
    Fails:   never.
    Errors:  never.

    A bare-name assignment (`x = 5`) carries its LHS in `name: str`, so it is never a read of `x`;
    an indexed write's target is scanned, since its index is a read. The ND extents of
    `float64[cols, rows] out` live on the TypeRef's `nd_dim_exprs`. An IF's condition lives on
    `if_clause.cond` / `elif_clauses[*].cond`. A WHEN pattern is a name being matched,
    never a read, so it is not scanned.
    """
    for s in stmts:
        # Every Expr-typed attribute on the statement. `target` is the LHS of an
        # IndexedAssignStmt — an IndexExpr like `slotState[i]`. The index sub-expression is a
        # genuine READ of `i`, but if the LHS were not scanned (only `expr`, the RHS), a
        # local used ONLY as an assignment-target index — `int32 target = s` …
        # `slotState[target] = 1` — would draw a spurious W10002 "declared but never read".
        # Scanning the IndexExpr collects the index reads (and the base container, which an
        # indexed write does legitimately use). A bare-name assignment (`x = 5`) is
        # unaffected: AssignStmt carries its LHS in `name: str`, not `target`, so it is never
        # counted as a read of `x`. Every expression the statement holds, derived from its
        # fields — the named list this replaces had no SYNCHRONIZED mutex, REPEAT count or
        # AssignStmt `chain`, and four names no node has.
        for e in expression_children(s):
            _collect_reads_in_expr(e, out)
        # ND runtime-form extents (`float64[cols, rows] out`) live on the
        # declaration's TypeRef (`type.nd_dim_exprs`), not on any Expr-typed
        # statement attr — so a local used ONLY as an ND extent was never counted
        # as a read and drew a spurious W10002 "declared but never used".
        _tref = getattr(s, "type", None)
        for _dim_expr in getattr(_tref, "nd_dim_exprs", None) or []:
            _collect_reads_in_expr(_dim_expr, out)
        # an IfStmt's condition lives on `if_clause.cond` /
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
        # a wrong-attribute-name miss. It is NOT repaired by swapping in
        # `pattern`: a pattern is an enum case, a GROUP member, or a STATUS kind
        # — a NAME being matched, never an expression that reads a local.
        # Scanning it would count `WHEN NORTH:` as a read of a variable named
        # `NORTH`. The MATCH subject, which IS a read, is collected above via
        # `expr`.
        for inner in _iter_nested_blocks(s):
            _collect_reads(inner, out)


def _collect_reads_in_expr(expr, out: set) -> None:
    """Does:    collects every VarRef name read anywhere in an expression.
    When:    _collect_reads.
    Expects: expr: an expression, or None.
    Returns: nothing.
    Mutates: out.
    Fails:   does nothing for None.
    Errors:  never.

    Delegates to the generic `_iter_var_refs` dataclass walk rather than a hand-maintained
    per-node-type recursion: the old form enumerated only a fixed set of node shapes and silently
    missed reads buried in any shape it didn't list — most visibly a parameter used only inside a
    `FAILURE(...)` / `->format(...)` argument, which drew a spurious W10005 "never used" (and the
    W10002 local equivalent). Because an expression never contains an assignment target (assignments
    are statements), every VarRef reached here is genuinely a read.
    """
    if expr is None:
        return
    for vr in _iter_var_refs(expr):
        out.add(vr.name)


def _iter_nested_blocks(stmt) -> list:
    """Does:    lists every nested statement list a statement carries, derived from its fields
             (`control_flow_scope.statement_blocks`).
    When:    _collect_local_decls, _collect_reads and _collect_field_writes;
             tests/test_stmt_walk_reach.py.
    Expects: stmt: a statement.
    Returns: the list of statement lists.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The hand-kept list this replaced had no WHEN IMPLEMENTS `if_body`, so a local read only inside
    one drew a spurious W10002 / W10005.
    """
    return statement_blocks(stmt)


# ── W10025 / W10039 — per-class field usage scan ─────────────────────


def _scan_class_field_usage(c: "ClassDecl") -> None:
    """Does:    warns on a field written in INIT but never after, and on a field written but never
             read.
    When:    _scan_fields_of.
    Expects: c: a ClassDecl.
    Returns: nothing.
    Mutates: _PENDING_WARNINGS, through _fire_warning, when no CES engine is active.
    Fails:   does nothing for a class with no fields. Skips a field whose name starts with `_`, and
             for W10025 a field declared FINAL or never written.
    Errors:  W10025 and W10039, warnings, in field declaration order.

    Writes and reads are collected from INIT and extra INIT bodies, METHOD bodies and CLEANUP;
    CLEANUP counts with the methods. Declaration order, not a set: a set of strings iterates in hash
    order, which PYTHONHASHSEED changes from run to run.
    """
    # Declaration order, not a set: W10025 / W10039 are reported in the order
    # this iterates, and a set of strings iterates in hash order — which
    # PYTHONHASHSEED changes from run to run, so the same program reported its
    # warnings in a different order on every build.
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
    """Does:    records the field name of every SELF-targeted write (`.field = ...`) in a statement
             list and its nested blocks.
    When:    _scan_class_field_usage.
    Expects: stmts: a statement list. out: the set to fill.
    Returns: nothing.
    Mutates: out.
    Fails:   never; a chained `name.chain = rhs` is not a SELF write and is skipped.
    Errors:  never.
    """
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
    """Does:    yields the field name of every SelfRef-rooted FieldAccess, every `.field` READ,
             anywhere under an AST value.
    When:    _collect_field_reads.
    Expects: obj: any AST value, list or scalar.
    Returns: a generator of field names; nothing for a scalar or None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Generic dataclass walk, deliberately, and safe against counting a WRITE as a read: a self-write
    is `SelfAssignStmt(field: str, ...)` and a chained one extends it with `chain: list[str]`, so an
    assignment TARGET is a plain string and is never a FieldAccess node. The one node whose target
    does hold field accesses is an indexed write (`.data[i] = v`), and that base container genuinely
    IS read in order to index it.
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
    """Does:    collects every SelfRef-rooted FieldAccess field name in a statement list as a read.
    When:    _scan_class_field_usage.
    Expects: stmts: a statement list. out: the set to fill.
    Returns: nothing.
    Mutates: out.
    Fails:   never.
    Errors:  never.

    One generic walk, not TWO hand-maintained ones: a statement pass that lists a bare `cond`
    misses a field read ONLY inside an IF (`DataValueBuilder.hasRoot` would draw a spurious
    W10039), and an expression recursion drops reads in any shape it does not list. One
    generic walk closes both, and closes them for node shapes nobody has added yet — which is the
    only way this family stops recurring.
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
    """Does:    dispatches one warning: through CES when it is live, else into the test-mode buffer.
    When:    _scan_method_body and _scan_class_field_usage.
    Expects: code: the warning number. message: the text the test-mode buffer keeps. line: the line.
             at: the node the warning is ABOUT, or None. detail: the per-site context, or None.
    Returns: nothing.
    Mutates: _PENDING_WARNINGS, when no CES engine is active.
    Fails:   never.
    Errors:  W<code> through CES at _CURRENT_SRC, a warning; it never raises here.

    SPANS PROTOCOL: without `at` every warning from this file rendered as a bare `file:line:0`
    — a line number and no caret, in a method that may declare a dozen locals. `report_warning`
    takes the same `at=` as `report_error`; it was simply never threaded through.
    """
    if ces._ces:
        col = (getattr(at, "col", 0) or 0) if at is not None else 0
        ces._ces.report_warning(code, _CURRENT_SRC, line, col, at=at, detail=detail)
    else:
        _PENDING_WARNINGS.append(message)
