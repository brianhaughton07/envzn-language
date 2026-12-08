# ────────────────────────────────────────────────────────────────────────────
# compiler/analyze/status_exhaustiveness_diagnostics.py — E4018 STATUS-exhaustiveness.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Fires E4018 "STATUS value assigned but never checked" (Constitution I.M) on a
# STATUS-typed local that is *bound* (STATUS s := f() / T v, STATUS s := f()) but
# then never referenced again — never inspected via `IF s IS FAILURE/SUCCESS`,
# never the subject of a `MATCH s`, never passed onward. The sanctioned opt-out
# is the discard form `$? := call()` (which never binds a STATUS local, so it is
# out of scope by construction).
#
# Scope boundary: this is the COMPLEMENT of the "unused / totally-discarded
# return value" case (E7021/E2029, a separate pass) — that one fires when a
# returned STATUS is never captured at all; this one fires when it is captured
# and then left unchecked.
#
# Landed as a hard error after a full-corpus migration cleaned every
# pre-existing site: the smoke corpus adopted `$? := call()` for setup ops, the
# 2.0 modules added real FAILURE handling, and the kernel's collection/format
# builders were `$?`-discarded (the migration also fixed two real latent bugs —
# Path.writeText and WorkerPoolCore's swallowed job STATUS). Reports via
# report_fatal (non-interactive, located; the first violation per body).
# ────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from compiler.common.ast_nodes import (
    VarDecl,
    VarRef,
)
from compiler.common import ces
from compiler.common.ast_node_index import group_by_node
from compiler.analyze.control_flow_scope import body_owner, index_for


def diagnose_status_exhaustiveness(program, index=None) -> None:
    """Does:    reports E4018 on a STATUS-typed local that is bound and then never referenced
             (never checked), then vouches STATUS_CHECKED for every method.
    When:    the analyzer pipeline's `status_exhaustiveness` pass (pipeline_definition);
             tests/test_control_flow_reach.py, tests/test_structural_proofs.py.
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   does nothing when every bound STATUS local is read.
    Errors:  E4018, through _fire, at the first unchecked local; fatal, so the build fails.

    Every executable body is covered (METHODs, INITs, CONVERSIONS operators, CLEANUP). Per
    body, the STATUS declarations (a VarDecl, or any slot of a
    MultiAssignStmt) and EVERY VarRef come from the node index — a VarRef of the name
    anywhere under the body counts as a check. A hand-listed set of expression fields would
    miss some, and a check it did not reach would read as "never checked".
    """
    source_file = getattr(program, "source_file", "")
    index = index_for(program, index, source_file)
    keyed = []
    for e in index.nodes_of_kind(("VarDecl", "MultiAssignStmt", "VarRef")):
        owner = body_owner(index, e)
        if owner is not None:
            keyed.append((owner, e.node))
    for _body_owner, items in group_by_node(keyed, key=lambda t: t[0]):
        decls: list = []
        refs: set = set()
        for _k, s in items:
            if isinstance(s, VarRef):
                refs.add(getattr(s, "name", None))
            elif isinstance(s, VarDecl):
                if _is_status_type(getattr(s, "type", None)):
                    decls.append((s.name, s))
            else:
                if _is_status_type(getattr(s, "first_type", None)):
                    decls.append((getattr(s, "first_name", None), s))
                ens = getattr(s, "extra_names", []) or []
                ets = getattr(s, "extra_types", []) or []
                for n, t in zip(ens, ets):
                    if _is_status_type(t):
                        decls.append((n, s))
        for name, decl in decls:
            if name not in refs:
                # The declaration's OWN file and span: the program's source_file
                # is empty on a multi-file module build, which would report E4018
                # with no file and no caret.
                _fire(
                    name,
                    getattr(decl, "source_file", "") or source_file,
                    getattr(decl, "line", 0),
                    at=decl,
                )

    # The positive branch. `_fire` raises on the first
    # unchecked STATUS, so reaching here means no body binds a STATUS it never reads.
    from compiler.analyze.acceptance.obligations import STATUS_CHECKED
    from compiler.analyze.acceptance.proof import vouch

    for entry in index.nodes_of_kind("MethodDecl"):
        vouch(program, entry.node, STATUS_CHECKED, "status_exhaustiveness")


def _is_status_type(t) -> bool:
    """Does:    tests whether a written type is a single STATUS.
    When:    diagnose_status_exhaustiveness, for each declared slot.
    Expects: t: a TypeRef, or None.
    Returns: True for `STATUS`; False for None, any other name, or a STATUS array.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None and getattr(t, "name", None) == "STATUS" and not getattr(t, "is_array", False)
    )


def _fire(name, source_file, line, at=None) -> None:
    # report_fatal (non-interactive, located) — mirrors is_valid_applicability.
    # Reports the first violation in a module body and raises; the pipeline
    # catches it and fails the build with the located E4018.
    """Does:    reports E4018 for one STATUS local assigned but never checked.
    When:    diagnose_status_exhaustiveness, at the first unchecked local.
    Expects: name: the local. source_file, line: its location. at: the declaring node, or
             None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E4018, fatal, so the build fails. A ValueError naming E4018 follows, which the
             pass-unit harness (no CES engine) captures.
    """
    if ces._ces is not None:
        ces._ces.report_fatal(4018, source_file, line, at=at)
    raise ValueError(f"line {line}: STATUS '{name}' assigned but never checked. See E4018.")


_STATUS_KINDS = ("SUCCESS", "PARTIAL_SUCCESS", "FAILURE")


def match_coverage(program, match) -> "tuple[str, list] | None":
    """Does:    lists the cases a MATCH over an ENUM or a STATUS leaves unnamed.
    When:    diagnose_match_exhaustive, for each value MATCH.
    Expects: program: the analyzed Program. match: a ValueMatchStmt.
    Returns: `(what, missing)`: the subject's name ("STATUS" or the enum's) and the cases no
             arm names, in declaration order, empty when all are named. None when the subject
             is no proven ENUM or STATUS, or its enum declaration cannot be found.
    Mutates: nothing.
    Fails:   returns None when it cannot judge; another rule owns that MATCH.
    Errors:  never.

    An arm names a case by a STATUS literal, a bare name, or a qualified `Enum.CASE`.
    """
    from compiler.analyze.acceptance.proof import is_proven, proven_type
    from compiler.common.resolved_type import TypeKind

    subject = proven_type(program, match.expr)
    if not is_proven(subject):
        return None
    named = set()
    for clause in match.when_clauses or []:
        pattern = clause.pattern
        kind = type(pattern).__name__
        if kind == "StatusLit":
            named.add(pattern.kind)
        elif kind == "VarRef":
            named.add(pattern.name)
        elif kind == "FieldAccess":
            named.add(pattern.field)
    if subject.kind is TypeKind.STATUS:
        return "STATUS", [k for k in _STATUS_KINDS if k not in named]
    if subject.kind is TypeKind.ENUM and subject.decl is not None:
        tables = getattr(program, "symbols", None)
        enum = (
            tables.declaration("enums", subject.decl.name, subject.decl.module)
            if tables is not None
            else None
        )
        if enum is None:
            return None
        return subject.decl.name, [c for c in enum.cases if c not in named]
    return None


def diagnose_match_exhaustive(program, index) -> None:
    """Does:    reports E4040 on a MATCH over an ENUM or a STATUS that does not name every
             case, and vouches STATUS_EXHAUSTIVE for one that does.
    When:    the analyzer pipeline's `match_exhaustive` pass (pipeline_definition).
    Expects: program: the analyzed Program. index: the pipeline's node index; never None
             (it is read directly).
    Returns: nothing.
    Mutates: the program's verdict ledger.
    Fails:   skips a MATCH match_coverage cannot judge.
    Errors:  E4040 per incomplete MATCH; the RecoverableError is caught so every MATCH is
             reported, and SystemExit at the --max-errors cap propagates. With no CES engine,
             a ValueError at the first.

    MATCH is exhaustive dispatch over a closed set (I.H(a)) and has no DEFAULT arm, so it
    names every case. One that covers every case owes nothing more (STATUS_EXHAUSTIVE).
    """
    from compiler.analyze.acceptance.obligations import STATUS_EXHAUSTIVE
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    src = getattr(program, "source_file", "") or ""
    for entry in index.nodes_of_kind("ValueMatchStmt"):
        match = entry.node
        coverage = match_coverage(program, match)
        if coverage is None:
            continue
        what, missing = coverage
        if missing:
            if ces._ces is None:
                raise ValueError(
                    f"line {match.line}: MATCH on {what} has no arm for "
                    f"{', '.join(missing)}. See E4040."
                )
            from compiler.common.ces import RecoverableError

            try:
                ces._ces.report_error(
                    4040,
                    entry.source_file or src,
                    getattr(match, "line", 0) or 0,
                    getattr(match, "col", 0) or 0,
                    at=match,
                    detail=f"{what} has no arm for {', '.join(missing)}",
                )
            except RecoverableError:
                pass
        elif (
            ledger is not None
            and ledger.has_entry(match)
            and STATUS_EXHAUSTIVE.name in ledger.entry_of(match).outstanding
        ):
            vouch(program, match, STATUS_EXHAUSTIVE, "status_exhaustiveness")


# ── E4113: a STATUS literal outside its three places (I.M.i (a.i)) ─────────────
# A STATUS literal is a value of exactly one type, so it lands only in a STATUS
# slot: the right side of a STATUS assignment (a declaration, a store, a RETURN
# from a STATUS or pipe method, an argument to a STATUS parameter), and a `WHEN`
# arm of a MATCH. The third place, `IF s IS FAILURE`, is an IsStatusExpr and holds
# no literal. Anywhere else — `int32 n = SUCCESS`, `1 + SUCCESS`, `IF SUCCESS`,
# `format(SUCCESS)` — it would read as an ordinary value, and the conversion
# algebra let it through as one.
_STATUS_SLOT_PARENTS = frozenset(
    {
        "VarDecl",
        "AssignStmt",
        "SelfAssignStmt",
        "ReturnStmt",
        "MethodCallExpr",
        "CreateExpr",
        "ArrayLit",
    }
)
_NOT_JUDGED_PARENTS = frozenset({"WhenValueClause", "WhenClause", "LambdaExpr"})


def _is_status_slot(resolved) -> bool | None:
    """Does:    tests whether a resolved slot type is a single STATUS.
    When:    _status_literal_slot, for a declaration or assignment target.
    Expects: resolved: a ResolvedType, or None.
    Returns: True for STATUS (a reference to one included); False for any other type or a
             STATUS array; None for None.
    Mutates: nothing.
    Fails:   returns None when the type is unknown.
    Errors:  never.
    """
    from compiler.common.type_reading import _unreferenced, head_name, is_array_like

    if resolved is None:
        return None
    resolved = _unreferenced(resolved)
    return head_name(resolved) == "STATUS" and not is_array_like(resolved)


def _status_literal_slot(program, entry, expr_types) -> bool | None:
    """Does:    decides whether a STATUS literal lands in a STATUS slot.
    When:    diagnose_status_literal_places, for a literal under a declaration, store,
             RETURN, call, CREATE or array literal.
    Expects: program: the analyzed Program. entry: the StatusLit's indexed node. expr_types:
             the resolved-type table.
    Returns: True when it does: a STATUS binding, a RETURN from a STATUS or pipe method, a
             STATUS array element, or an argument to a STATUS parameter. False when the slot
             is any other type, or the literal is a call's receiver. None when the slot
             cannot be read.
    Mutates: nothing.
    Fails:   returns None, leaving the literal to the other type rules, when the binding type
             or callee cannot be read (either raising is caught), or on an arity mismatch
             (E2057's).
    Errors:  never.
    """
    from compiler.analyze.pipe_caller_diagnostics import _binding_type
    from compiler.analyze.resolve_names import _scope_of, resolved_of
    from compiler.common.type_reading import _unreferenced, element_of, head_name

    parent, field = entry.parent, entry.field_name
    kind = type(parent).__name__
    holder = next(
        (
            d
            for d in reversed(entry.declaration_chain)
            if type(d).__name__ in ("ClassDecl", "NamespaceDecl", "PrimitiveDecl")
        ),
        None,
    )
    if kind in ("VarDecl", "AssignStmt", "SelfAssignStmt"):
        if field not in ("init", "expr"):
            return None
        try:
            return _is_status_slot(
                _binding_type(program, parent, frozenset(_scope_of(entry)), holder)
            )
        except Exception:  # an unreadable slot is the other rules' to judge
            return None
    if kind == "ReturnStmt":
        method = next(
            (d for d in reversed(entry.declaration_chain) if hasattr(d, "return_type")), None
        )
        if method is None:
            return None
        if getattr(method, "return_is_pipe", False):
            return True  # the STATUS side of a pipe
        written = getattr(method, "return_type", None)
        return (
            written is not None
            and getattr(written, "name", None) == "STATUS"
            and not getattr(written, "is_array", False)
            and not getattr(method, "extra_returns", None)
        )
    if kind == "ArrayLit":
        element = element_of(resolved_of(expr_types, parent))
        return None if element is None else head_name(_unreferenced(element)) == "STATUS"
    if kind in ("MethodCallExpr", "CreateExpr"):
        if field != "args":
            return False  # `SUCCESS->m()`: a literal is never a receiver
        from compiler.analyze.arg_ownership_diagnostics import _callee_params

        current = getattr(holder, "name", None)
        try:
            params, args, _c, _m = _callee_params(parent, current, program.symbols, expr_types)
        except Exception:
            return None
        if not params or not args:
            return None
        position = next((i for i, a in enumerate(args) if a is entry.node), None)
        if position is None:
            return None
        param = params[min(position, len(params) - 1)]
        if position >= len(params) and not getattr(param, "variadic", False):
            return None  # an arity mismatch is E2057's
        written = getattr(param, "type", None)
        return (
            written is not None
            and getattr(written, "name", None) == "STATUS"
            and not getattr(written, "is_array", False)
        )
    return None


def diagnose_status_literal_places(program, index=None) -> None:
    """Does:    reports E4113 on every STATUS literal that lands anywhere but a STATUS slot
             or a MATCH arm (I.M.i (a.i)).
    When:    the analyzer pipeline's `status_literal_places` pass (pipeline_definition).
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing with no CES engine. A literal in a WHEN arm or a lambda is not
             judged, nor one whose slot cannot be read.
    Errors:  E4113 per misplaced literal; the RecoverableError is caught so every site is
             reported, and SystemExit at the --max-errors cap propagates.
    """
    from compiler.analyze.resolve_names import resolved_table
    from compiler.common.ces import RecoverableError, file_of

    if ces._ces is None:
        return
    source_file = getattr(program, "source_file", "")
    index = index_for(program, index, source_file)
    expr_types = resolved_table(program, index)
    for entry in index.nodes_of_kind("StatusLit"):
        kind = type(entry.parent).__name__
        if kind in _NOT_JUDGED_PARENTS:
            continue
        verdict = (
            _status_literal_slot(program, entry, expr_types)
            if kind in _STATUS_SLOT_PARENTS
            else False
        )
        if verdict is not False:
            continue
        literal = entry.node
        try:
            ces._ces.report_error(
                4113,
                file_of(literal) or entry.source_file or source_file,
                getattr(literal, "line", 0) or 0,
                getattr(literal, "col", 0) or 0,
                at=literal,
                detail=f"`{literal.kind}` lands only in a STATUS slot or a MATCH arm",
            )
        except RecoverableError:
            pass
