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
# Landed as a hard error after a full-corpus migration (2026-07-01) cleaned every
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
    """Every executable body (METHODs, INITs, CONVERSIONS operators, CLEANUP);
    fire E4018 on each STATUS-typed local that is bound and then never referenced
    (never checked).

    Phase 7 of 11, step 3: per body, the STATUS declarations and EVERY VarRef
    come from the node index — a VarRef anywhere under the body counts as a
    check. The old walker read a hand-listed set of expression fields, so a
    check it did not reach read as "never checked"."""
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
                # is empty on a multi-file module build, which reported E4018 with
                # no file and no caret (Phase 7 step 3).
                _fire(
                    name,
                    getattr(decl, "source_file", "") or source_file,
                    getattr(decl, "line", 0),
                    at=decl,
                )

    # The positive branch (Phase 9 of 11, step 4). `_fire` raises on the first
    # unchecked STATUS, so reaching here means no body binds a STATUS it never reads.
    from compiler.analyze.acceptance.obligations import STATUS_CHECKED
    from compiler.analyze.acceptance.proof import vouch

    for entry in index.nodes_of_kind("MethodDecl"):
        vouch(program, entry.node, STATUS_CHECKED, "status_exhaustiveness")


def _is_status_type(t) -> bool:
    return (
        t is not None and getattr(t, "name", None) == "STATUS" and not getattr(t, "is_array", False)
    )


def _fire(name, source_file, line, at=None) -> None:
    # report_fatal (non-interactive, located) — mirrors is_valid_applicability.
    # Reports the first violation in a module body and raises; the pipeline
    # catches it and fails the build with the located E4018.
    if ces._ces is not None:
        ces._ces.report_fatal(4018, source_file, line, at=at)
    raise ValueError(f"line {line}: STATUS '{name}' assigned but never checked. See E4018.")


# ── DEAD-CANDIDATE 2026-10-06 — the hand-rolled walker this pass used before
# the node index (compiler stage restructure, Phase 7 of 11, step 3). Replaced,
# not merely unused: the pass now reads its statements from `ctx.node_index`
# (common/ast_node_index) scoped by `analyze/control_flow_scope`. Kept, commented
# out, until a clean full-suite run — then removed on Brian's call
# (comment-out-before-delete).
#
#     def _check_body(body, source_file) -> None:
#         # Per method body: EVERY STATUS-typed local declaration (name, line) and every
#         # name referenced anywhere as a value (VarRef). A declared STATUS whose name
#         # is never referenced again was assigned but never checked. `decls` is a list
#         # (not a dict) so multiple same-named decls in one body all get their own
#         # fire rather than the later one silently overwriting the earlier.
#         decls: list = []
#         refs: set = set()
#         _collect(body, decls, refs)
#         for name, line in decls:
#             if name not in refs:
#                 _fire(name, source_file, line)
#
#     def _collect(stmts, decls, refs) -> None:
#         for s in stmts or []:
#             _collect_stmt(s, decls, refs)
#
#     def _collect_stmt(s, decls, refs) -> None:
#         if isinstance(s, VarDecl) and _is_status_type(getattr(s, "type", None)):
#             decls.append((s.name, getattr(s, "line", 0)))
#         if isinstance(s, MultiAssignStmt):
#             if _is_status_type(getattr(s, "first_type", None)):
#                 decls.append((getattr(s, "first_name", None), getattr(s, "line", 0)))
#             ens = getattr(s, "extra_names", []) or []
#             ets = getattr(s, "extra_types", []) or []
#             for n, t in zip(ens, ets):
#                 if _is_status_type(t):
#                     decls.append((n, getattr(s, "line", 0)))
#         # value-bearing expression attributes
#         for attr in ("expr", "init", "cond", "rhs", "scrutinee", "message",
#                      "from_expr", "to_expr", "step", "iterable"):
#             e = getattr(s, attr, None)
#             if e is not None and not isinstance(e, list):
#                 _collect_expr(e, refs)
#         for attr in ("args", "values", "exprs"):
#             items = getattr(s, attr, None)
#             if items:
#                 for e in items:
#                     _collect_expr(e, refs)
#         # nested statement blocks
#         if isinstance(s, IfStmt):
#             ic = getattr(s, "if_clause", None)
#             if ic is not None:
#                 _collect_expr(getattr(ic, "cond", None), refs)
#                 _collect(getattr(ic, "body", None), decls, refs)
#             for ec in (getattr(s, "elif_clauses", None) or []):
#                 _collect_expr(getattr(ec, "cond", None), refs)
#                 _collect(getattr(ec, "body", None), decls, refs)
#             if getattr(s, "else_body", None):
#                 _collect(s.else_body, decls, refs)
#         if isinstance(s, MatchStmt):
#             _collect_expr(getattr(s, "expr", None), refs)   # MATCH subject = a check
#             for wc in (getattr(s, "when_clauses", None) or []):
#                 body = getattr(wc, "body", None)
#                 if isinstance(body, list):
#                     _collect(body, decls, refs)
#             if getattr(s, "none_body", None):
#                 _collect(s.none_body, decls, refs)
#         for attr in ("body", "then_body", "else_body", "stmts", "block", "finally_body"):
#             items = getattr(s, attr, None)
#             if isinstance(items, list):
#                 _collect(items, decls, refs)
#
#     def _collect_expr(e, refs) -> None:
#         if e is None:
#             return
#         if isinstance(e, VarRef):
#             refs.add(getattr(e, "name", None))
#             return
#         if isinstance(e, IsStatusExpr):
#             _collect_expr(getattr(e, "expr", None), refs)   # IS-check = a check ref
#             return
#         for attr in ("expr", "left", "right", "operand", "recv", "obj", "value",
#                      "index", "cond", "then_expr", "else_expr", "base", "scrutinee"):
#             sub = getattr(e, attr, None)
#             if sub is not None and not isinstance(sub, list):
#                 _collect_expr(sub, refs)
#         for attr in ("args", "elements", "values", "exprs", "operands"):
#             items = getattr(e, attr, None)
#             if items:
#                 for sub in items:
#                     _collect_expr(sub, refs)


_STATUS_KINDS = ("SUCCESS", "PARTIAL_SUCCESS", "FAILURE")


def match_coverage(program, match) -> "tuple[str, list] | None":
    """`(what, missing)` for a MATCH over an ENUM or a STATUS: the subject's name
    and the cases (kinds) no arm names, in declaration order; None when the subject
    is no proven ENUM or STATUS (another rule's MATCH, or not judged)."""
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
    """E4040 (gh #567, Brian 2026-11-21): MATCH is exhaustive dispatch over a closed
    set (I.H(a)), and it has no DEFAULT arm, so a MATCH over an ENUM or a STATUS
    names every case. One that covers every case owes nothing more
    (STATUS_EXHAUSTIVE, Phase 9 of 11, step 4)."""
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
    """True for a STATUS slot, False for any other proven type, None when unknown."""
    from compiler.common.type_reading import _unreferenced, head_name, is_array_like

    if resolved is None:
        return None
    resolved = _unreferenced(resolved)
    return head_name(resolved) == "STATUS" and not is_array_like(resolved)


def _status_literal_slot(program, entry, expr_types) -> bool | None:
    """Whether the StatusLit at `entry` lands in a STATUS slot: True, False, or None
    when the slot cannot be read (left to the other type rules)."""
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
    """E4113 on every STATUS literal that lands anywhere but a STATUS slot or a
    MATCH arm (I.M.i (a.i)). Every site is reported."""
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
