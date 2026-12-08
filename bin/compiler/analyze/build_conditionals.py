# compiler/analyze/build_conditionals.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Build-mode conditional compilation (Constitution I.H.vi) —
`WHEN Build IS DEBUG/RELEASE { … } ELSE { … }`.

This runs as a pre-analysis AST rewrite: the unmatched arm is removed *before*
semantic analysis, so it is never type-checked and never emitted (Go's
folded-constant model, not a textual preprocessor — the conditional lives inside
the type-checked grammar). The matching arm (by build posture) is spliced into
the enclosing statement list in place of the `WHEN`.

Build posture is the single axis here: **RELEASE** iff the build is `-prod`,
else **DEBUG**. Only the reserved `Build` enum subject triggers this — every
other `WHEN … IMPLEMENTS/IS` (type-parameter narrowing, I.K.iii) is left untouched.

`WHEN Build IS …` parses (via `parse_when_implements`) to a `WhenImplementsStmt`
with `type_param_name='Build'`, `interface_name in {'DEBUG','RELEASE'}`,
`predicate='IS'`. The mandatory ELSE and every algebra but `IS NOT` are
enforced by the parser; `IS NOT` is refused here (E4112), positive identity only.
"""

from __future__ import annotations

import dataclasses

from compiler.common.ast_node_index import EXCLUDED_FIELDS
from compiler.common.ast_nodes import Program, WhenImplementsStmt

_BUILD_VALUES = frozenset({"DEBUG", "RELEASE"})


def _is_build_conditional(s) -> bool:
    """Does:    tests whether a statement is a `WHEN Build IS DEBUG/RELEASE` build test, as opposed
             to a type-parameter WHEN.
    When:    _resolve_stmts and _resolve_in, deciding whether a statement list needs splicing.
    Expects: s: any statement or value.
    Returns: True for a WhenImplementsStmt with predicate `IS`, subject `Build` and a DEBUG or
             RELEASE value (negated or not); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        isinstance(s, WhenImplementsStmt)
        and s.predicate == "IS"
        and s.type_param_name == "Build"
        and s.qualified_interface_name in _BUILD_VALUES
    )


def _select_arm(s: WhenImplementsStmt, release: bool):
    """Does:    picks the live arm of a `WHEN Build IS <value>` for this build posture: RELEASE iff
             -prod, else DEBUG.
    When:    _resolve_stmts, splicing a build test.
    Expects: s: a build-test WhenImplementsStmt. release: True for a -prod build.
    Returns: the if_body when the value matches the posture, else the else_body (None when there is
             none); a negated test flips the match.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Its negation branch is unreachable from _resolve_stmts, which refuses `IS NOT` (E4112)
    before it asks for an arm.
    """
    posture = "RELEASE" if release else "DEBUG"
    matched = s.qualified_interface_name == posture
    if s.negated:
        matched = not matched
    return s.if_body if matched else s.else_body


def _refuse_negated_build_test(s: WhenImplementsStmt) -> None:
    """Does:    refuses `WHEN Build IS NOT DEBUG`: the build test is positive identity only (I.H.vi
             (a.i)).
    When:    _resolve_stmts, on a negated build test.
    Expects: s: the negated build-test WhenImplementsStmt.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E4112, fatal, so the build fails; its fix-it detail names the opposite mode. With no
             CES engine, a SyntaxError.

    The parser accepts `IS NOT` for a type-parameter test, so the refusal is the build
    test's own; every other algebra (`OR`, `AND`, a leading `NOT`) already fails to parse.
    """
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
    """Does:    builds a new statement list with every `WHEN Build IS ...` replaced by its live arm,
             spliced in place, and an arm that itself holds one resolved the same way.
    When:    _resolve_in, for a list that holds a build test; itself, for a live arm.
    Expects: stmts: a statement list. release: True for a -prod build.
    Returns: the new list; a build test with no live arm contributes nothing.
    Mutates: nothing; the input list is left as it was.
    Fails:   never.
    Errors:  E4112 from _refuse_negated_build_test, for `IS NOT`.

    Only THIS list: the lists nested below it are reached by
    `resolve_build_conditionals`' walk, not from here.
    """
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
    """Does:    resolves every statement list held in a field value, in place, and queues every node
             it finds for the walk to descend into.
    When:    resolve_build_conditionals, for each field of each node; itself, for the items of a
             list or tuple and the values of a dict.
    Expects: value: a field's value: a node, list, tuple, dict or leaf. release: True for a -prod
             build. pending: the walk's work queue.
    Returns: nothing.
    Mutates: value: a list holding a build test is replaced in place by its resolved form, so a list
             a tuple holds is spliced too. pending: every dataclass instance found is appended.
    Fails:   does nothing for a leaf (a string, number, None or class object).
    Errors:  E4112 from _resolve_stmts, for `IS NOT`.
    """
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
    """Does:    splices every `WHEN Build IS ...` block in the program to its live arm for this
             build posture (Constitution I.H.vi), so the dead arm is never analyzed or emitted.
    When:    driver/module_build.py, before analysis of a module build;
             analyze/driver.analyze_single_file; tests/test_build_mode.py and
             tests/test_walker_gaps_reach.py.
    Expects: program: the parsed Program. release: True for a -prod build.
    Returns: nothing.
    Mutates: program, in place: every statement list reachable through the nodes' fields (except
             EXCLUDED_FIELDS) has its build tests replaced by their live arms.
    Fails:   does nothing for a program with no build test.
    Errors:  E4112 for `WHEN Build IS NOT ...`, fatal, so the build fails.

    Reached through every node's own fields, the way
    the node index walks: a statement list anywhere — a METHOD, an INIT, CLEANUP,
    a CONVERSIONS operator, a lambda's body, a PRIMITIVE method — is resolved.
    This walked a class's METHODs, INITs and CLEANUP and a PRIMITIVE's methods,
    through a per-kind list of statement fields, so a `WHEN Build IS` in a
    CONVERSIONS operator or a lambda stayed in the tree and the analyzer
    rejected it as a type-parameter WHEN (E1104). A node reached twice (the
    index's aliases: `Program.conversions` re-lists a class) is walked once, by
    its nid; a node without one (a lexer `Token`, a `Span`) is a leaf.
    """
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
