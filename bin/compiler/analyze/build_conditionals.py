# compiler/analyze/build_conditionals.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Build-mode conditional compilation (#5, build-mode-design.md / constitution
§8.6) — `WHEN Build IS DEBUG/RELEASE { … } ELSE { … }`.

This runs as a pre-analysis AST rewrite: the unmatched arm is removed *before*
semantic analysis, so it is never type-checked and never emitted (Go's
folded-constant model, not a textual preprocessor — the conditional lives inside
the type-checked grammar). The matching arm (by build posture) is spliced into
the enclosing statement list in place of the `WHEN`.

Build posture is the single axis here: **RELEASE** iff the build is `-prod`,
else **DEBUG**. Only the reserved `Build` enum subject triggers this — every
other `WHEN … IMPLEMENTS/IS` (type-parameter narrowing, §11.5) is left untouched.

`WHEN Build IS …` parses (via `parse_when_implements`) to a `WhenImplementsStmt`
with `type_param_name='Build'`, `interface_name in {'DEBUG','RELEASE'}`,
`predicate='IS'`. The mandatory ELSE and every algebra but `IS NOT` are
enforced by the parser; `IS NOT` is refused here (E4112), positive identity only.
"""

from __future__ import annotations

import dataclasses

from compiler.common.ast_node_index import EXCLUDED_FIELDS
from compiler.common.ast_nodes import Program, WhenImplementsStmt
# DEAD-CANDIDATE 2026-10-11 — used only by the retired walk(s) below: IfStmt, MatchStmt, ValueMatchStmt, TryStmt, WhileStmt, ForStmt, ForInStmt, ForEachStmt, LoopIterStmt, CStyleForStmt, UntilStmt, DoWhileStmt, RepeatStmt, ConcurrentStmt, ParallelStmt, SynchronizedStmt, UnsafeStmt, BlockStmt

_BUILD_VALUES = frozenset({"DEBUG", "RELEASE"})


def _is_build_conditional(s) -> bool:
    return (
        isinstance(s, WhenImplementsStmt)
        and s.predicate == "IS"
        and s.type_param_name == "Build"
        and s.qualified_interface_name in _BUILD_VALUES
    )


def _select_arm(s: WhenImplementsStmt, release: bool):
    """The live arm of a `WHEN Build IS <value>` for this posture."""
    posture = "RELEASE" if release else "DEBUG"
    matched = s.qualified_interface_name == posture
    if s.negated:
        matched = not matched
    return s.if_body if matched else s.else_body


def _refuse_negated_build_test(s: WhenImplementsStmt) -> None:
    """`WHEN Build IS NOT DEBUG` is E4112: the build test is positive identity
    only (I.H.vi (a.i)). The parser accepts `IS NOT` for a type-parameter test, so
    the refusal is the build test's own; every other algebra (`OR`, `AND`, a
    leading `NOT`) already fails to parse."""
    from compiler.common import ces
    from compiler.common.ces import file_of

    flipped = "RELEASE" if s.qualified_interface_name == "DEBUG" else "DEBUG"
    if ces._ces:
        ces._ces.report_fatal(
            4112,
            file_of(s),
            getattr(s, "line", 0),
            getattr(s, "col", 0),
            at=s,
            detail=f"write `WHEN Build IS {flipped}` and keep the arms",
        )
    raise SyntaxError("a build test names its mode; it never negates")


def _resolve_stmts(stmts, release: bool) -> list:
    """Return a new statement list with every `WHEN Build IS …` in it replaced by
    its live arm, spliced in place — and an arm that itself holds one, resolved
    the same way. Only THIS list: the lists nested below it are reached by
    `resolve_build_conditionals`' walk, not from here."""
    out: list = []
    for s in stmts:
        if _is_build_conditional(s):
            if s.negated:
                _refuse_negated_build_test(s)
            out.extend(_resolve_stmts(_select_arm(s, release) or [], release))
        else:
            out.append(s)
    return out


def _resolve_in(value, release: bool, pending: list) -> None:
    """Resolve every statement list held in `value` — a list at any depth, a
    tuple's items, a dict's values — IN PLACE, so a list a tuple holds is spliced
    too; queue every node found for `resolve_build_conditionals` to descend into."""
    if hasattr(type(value), "__dataclass_fields__") and not isinstance(value, type):
        pending.append(value)
    elif isinstance(value, list):
        if any(_is_build_conditional(item) for item in value):
            value[:] = _resolve_stmts(value, release)
        for item in value:
            _resolve_in(item, release, pending)
    elif isinstance(value, tuple):
        for item in value:
            _resolve_in(item, release, pending)
    elif isinstance(value, dict):
        for item in value.values():
            _resolve_in(item, release, pending)


def resolve_build_conditionals(program: Program, *, release: bool) -> None:
    """Splice every `WHEN Build IS …` block in the program to its live arm for
    this build posture, before analysis. Mutates `program` in place.

    Reached through every node's own fields (Phase 7 of 11, step 16b), the way
    the node index walks: a statement list anywhere — a METHOD, an INIT, CLEANUP,
    a CONVERSIONS operator, a lambda's body, a PRIMITIVE method — is resolved.
    This walked a class's METHODs, INITs and CLEANUP and a PRIMITIVE's methods,
    through a per-kind list of statement fields, so a `WHEN Build IS` in a
    CONVERSIONS operator or a lambda stayed in the tree and the analyzer
    rejected it as a type-parameter WHEN (E1104). A node reached twice (the
    index's aliases: `Program.conversions` re-lists a class) is walked once, by
    its nid; a node without one (a lexer `Token`, a `Span`) is a leaf."""
    seen: set = set()
    pending: list = [program]
    while pending:
        node = pending.pop()
        nid = getattr(node, "nid", None)
        if nid is None or nid in seen:
            continue
        seen.add(nid)
        kind = type(node).__name__
        for f in dataclasses.fields(node):
            if (kind, f.name) not in EXCLUDED_FIELDS:
                _resolve_in(getattr(node, f.name, None), release, pending)


# DEAD-CANDIDATE 2026-10-11 — Phase 7 of 11, step 16b: the per-kind walk below
# reached METHODs, INITs, CLEANUP and PRIMITIVE methods only, through a hand-kept
# list of statement fields; `resolve_build_conditionals` above now reaches every
# statement list through the nodes' own fields. Kept until a clean full-suite run.
# def _resolve_stmts(stmts, release: bool) -> list:
#     """Return a new statement list with every `WHEN Build IS …` resolved and
#     spliced, recursing into nested bodies. Non-list / None inputs pass through."""
#     if not stmts:
#         return stmts
#     out: list = []
#     for s in stmts:
#         if _is_build_conditional(s):
#             out.extend(_resolve_stmts(_select_arm(s, release) or [], release))
#             continue
#         _resolve_nested(s, release)
#         out.append(s)
#     return out
#
#
# def _resolve_nested(s, release: bool) -> None:
#     """Resolve `WHEN Build` blocks inside `s`'s body-bearing fields, in place."""
#     if isinstance(s, IfStmt):
#         s.if_clause.body = _resolve_stmts(s.if_clause.body, release)
#         for elif_c in (s.elif_clauses or []):
#             elif_c.body = _resolve_stmts(elif_c.body, release)
#         if s.else_body is not None:
#             s.else_body = _resolve_stmts(s.else_body, release)
#     elif isinstance(s, WhenImplementsStmt):   # a non-Build WHEN — recurse both arms
#         s.if_body = _resolve_stmts(s.if_body, release)
#         if s.else_body is not None:
#             s.else_body = _resolve_stmts(s.else_body, release)
#     elif isinstance(s, (MatchStmt, ValueMatchStmt)):
#         for wc in (s.when_clauses or []):
#             wc.body = _resolve_stmts(wc.body, release)
#         for fld in ("none_body", "default_body"):
#             if getattr(s, fld, None) is not None:
#                 setattr(s, fld, _resolve_stmts(getattr(s, fld), release))
#     elif isinstance(s, TryStmt):
#         s.body = _resolve_stmts(s.body, release)
#         for cc in (s.catch_clauses or []):
#             cc.body = _resolve_stmts(cc.body, release)
#         if s.finally_body is not None:
#             s.finally_body = _resolve_stmts(s.finally_body, release)
#     elif isinstance(s, (WhileStmt, ForStmt, ForInStmt, ForEachStmt, LoopIterStmt,
#                         CStyleForStmt, UntilStmt, DoWhileStmt, RepeatStmt,
#                         ConcurrentStmt, ParallelStmt, SynchronizedStmt,
#                         UnsafeStmt, BlockStmt)):
#         if getattr(s, "body", None):
#             s.body = _resolve_stmts(s.body, release)
#
#
# def _resolve_callable_bodies(method, release: bool) -> None:
#     if method is None:
#         return
#     if getattr(method, "body", None):
#         method.body = _resolve_stmts(method.body, release)
#
#
# def resolve_build_conditionals(program: Program, *, release: bool) -> None:
#     """Splice every `WHEN Build IS …` block in the program to its live arm for
#     this build posture, before analysis. Mutates `program` in place."""
#     for cls in program.classes:
#         for m in cls.methods:
#             _resolve_callable_bodies(m, release)
#         _resolve_callable_bodies(cls.init, release)
#         for ex in (cls.extra_inits or []):
#             _resolve_callable_bodies(ex, release)
#         if getattr(cls, "cleanup", None) is not None:
#             _resolve_callable_bodies(cls.cleanup, release)
#     for ns in getattr(program, "primitives", []) or []:
#         for m in getattr(ns, "methods", []) or []:
#             _resolve_callable_bodies(m, release)
