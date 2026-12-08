# compiler/analyze/control_flow_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Control-flow statements, proven well-typed (Phase 9 of 11, step 4, control-flow).

A statement's parts carry its typing claims: a condition proven boolean, a range's
bounds and a REPEAT's count proven integers, a MATCH subject or a WHEN pattern with
a proven type, a FOR-IN's collection with a proven type, a TRY with a handler. Each
is read off the statement and vouched when it holds. A pipe-call condition is
legal and not boolean, so it stays owed here; the reachability, label and
exhaustiveness claims are the walkers' and stay owed too.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import is_proven, proven_type, vouch
from compiler.analyze.operator_proofs import category
# DEAD-CANDIDATE 2026-11-21 — used only by the STATUS_EXHAUSTIVE block moved to E4040's
# rule; each remaining reader imports it locally.
# from compiler.common.resolved_type import TypeKind

_RULE = "control_flow_proofs"
_CONDITIONED = ("IfClause", "WhileStmt", "AssertStmt", "DoWhileStmt", "UntilStmt")
_MATCHES = ("MatchStmt", "ValueMatchStmt")


def prove_control_flow(program, context) -> None:
    """Vouch for every statement whose parts are typed as the statement requires."""
    node_index = context.node_index

    def typed(expr) -> bool:
        return expr is not None and is_proven(proven_type(program, expr))

    def is_kind(expr, wanted: str) -> bool:
        return expr is not None and category(proven_type(program, expr)) == wanted

    for kind in _CONDITIONED:
        for entry in node_index.nodes_of_kind(kind):
            if is_kind(entry.node.cond, "boolean"):
                vouch(program, entry.node, owed.CONDITION_IS_BOOLEAN, _RULE)
    for entry in node_index.nodes_of_kind("ForStmt"):
        loop = entry.node
        parts = [loop.from_expr, loop.to_expr] + ([loop.step] if loop.step is not None else [])
        if all(is_kind(part, "integer") for part in parts):
            vouch(program, loop, owed.BOUNDS_ARE_INTEGERS, _RULE)
    for entry in node_index.nodes_of_kind("RepeatStmt"):
        # A bare `REPEAT { }` repeats indefinitely: it has no count to type.
        if entry.node.count is None or is_kind(entry.node.count, "integer"):
            vouch(program, entry.node, owed.COUNT_IS_INTEGER, _RULE)
    for entry in node_index.nodes_of_kind("UnreachableStmt"):
        message = entry.node.message
        if (
            type(message).__name__ == "StringLit"
            and not typed(message)
            and program.verdict_ledger.has_entry(message)
            and owed.LITERAL_TYPED.name in program.verdict_ledger.entry_of(message).outstanding
        ):
            # The typer does not walk an UNREACHABLE! message; a string literal is a
            # String by construction.
            vouch(program, message, owed.LITERAL_TYPED, _RULE)
        if message is None or type(message).__name__ == "StringLit" or typed(message):
            vouch(program, entry.node, owed.MESSAGE_TYPED, _RULE)
    for entry in node_index.nodes_of_kind("PanicStmt"):
        # The error's arguments — its message — are typed; the INIT they reach is
        # matched by the PANIC rules (E-codes on the error class and its INIT).
        if all(typed(arg) for arg in entry.node.args or []):
            vouch(program, entry.node, owed.MESSAGE_TYPED, _RULE)
    declared = getattr(program, "resolved_declared_types", None) or {}
    for entry in node_index.nodes_of_kind("CStyleForStmt"):
        loop = entry.node
        counter = loop.init
        counter_type = (
            declared.get(counter.type.nid)
            if type(counter).__name__ == "VarDecl" and counter.type is not None
            else None
        )
        step_value = getattr(loop.step, "expr", None)
        # An integer counter, a boolean condition, and a typed step (E2149 / E2144).
        if (
            counter_type is not None
            and category(counter_type) == "integer"
            and is_kind(loop.cond, "boolean")
            and (loop.step is None or step_value is None or typed(step_value))
        ):
            vouch(program, loop, owed.PARTS_WELLFORMED, _RULE)
    for entry in node_index.nodes_of_kind("IsStatusExpr"):
        if _status_operand(program, entry.node.expr):
            vouch(program, entry.node, owed.STATUS_OPERAND, _RULE)
    for entry in node_index.nodes_of_kind("BreakStmt"):
        if _break_target_encloses(node_index, entry):
            vouch(program, entry.node, owed.INSIDE_LOOP, _RULE)
    for entry in node_index.nodes_of_kind("TryStmt"):
        if entry.node.catch_clauses or entry.node.finally_body:
            vouch(program, entry.node, owed.TRY_HAS_HANDLER, _RULE)
    for kind in _MATCHES:
        for entry in node_index.nodes_of_kind(kind):
            if typed(entry.node.expr):
                vouch(program, entry.node, owed.SUBJECT_IS_VALUE, _RULE)
    # DEAD-CANDIDATE 2026-11-21 — STATUS_EXHAUSTIVE moved into its rule's positive
    # branch, E4040 (status_exhaustiveness_diagnostics.diagnose_match_exhaustive,
    # gh #567); remove after a clean full-suite run.
    # for entry in node_index.nodes_of_kind("ValueMatchStmt"):
    #     match = entry.node
    #     kinds = {c.pattern.kind for c in (match.when_clauses or [])
    #              if type(c.pattern).__name__ == "StatusLit"}
    #     subject = proven_type(program, match.expr)
    #     covered = (is_proven(subject) and (
    #         (subject.kind is TypeKind.STATUS and {"SUCCESS", "FAILURE", "PARTIAL_SUCCESS"} <= kinds)
    #         or (subject.kind is TypeKind.ENUM and _covers_every_case(program, match, subject))))
    #     if (covered
    #             and program.verdict_ledger.has_entry(match)
    #             and owed.STATUS_EXHAUSTIVE.name in program.verdict_ledger.entry_of(match).outstanding):
    #         # Every STATUS kind has its arm (I.H(a)); the refusal of a partial MATCH
    #         # is gh #567.
    #         vouch(program, match, owed.STATUS_EXHAUSTIVE, _RULE)
    for entry in node_index.nodes_of_kind("WhenValueClause"):
        pattern = entry.node.pattern
        if typed(pattern):
            vouch(program, entry.node, owed.PATTERN_TYPED, _RULE)
        elif type(pattern).__name__ == "StatusLit" and _subject_is_status(program, entry):
            # `WHEN FAILURE(msg):` over a STATUS: the literal is a STATUS kind, the
            # subject's own type (its binder is a name being bound, never read).
            vouch(program, entry.node, owed.PATTERN_TYPED, _RULE)
            if (
                program.verdict_ledger.has_entry(pattern)
                and owed.LITERAL_TYPED.name in program.verdict_ledger.entry_of(pattern).outstanding
            ):
                vouch(program, pattern, owed.LITERAL_TYPED, _RULE)
        elif _names_a_case_of_subject(program, entry):
            # A bare case name (`WHEN JNULL:`) over an ENUM subject: it is a case of
            # that enum, and E2051 refuses any name that is not one. The name is a
            # value, typed by the subject, and no REFERENCE waits on it.
            vouch(program, entry.node, owed.PATTERN_TYPED, _RULE)
            for claim in (owed.NAME_TYPED, owed.NAME_IS_VALUE, owed.REFERENCE_BOUND_BEFORE_READ):
                if program.verdict_ledger.has_entry(pattern) and program.verdict_ledger.entry_of(
                    pattern
                ).owes(claim.name):
                    vouch(program, pattern, claim, _RULE)
    for entry in node_index.nodes_of_kind("ForInStmt"):
        if typed(entry.node.iterable):
            vouch(program, entry.node, owed.LOOP_ITERABLE_TYPED, _RULE)
    # NO_UNREACHABLE_CODE: in every statement list of the method, a statement that
    # leaves the block (RETURN, PANIC, UNREACHABLE!, BREAK, CONTINUE) is the last one.
    for entry in node_index.nodes_of_kind("MethodDecl"):
        if all(_terminal_last(block) for block in _blocks(entry.node.body)):
            vouch(program, entry.node, owed.NO_UNREACHABLE_CODE, _RULE)


_LEAVES = frozenset(
    {"ReturnStmt", "MultiReturnStmt", "PanicStmt", "UnreachableStmt", "BreakStmt", "ContStmt"}
)


def _terminal_last(block) -> bool:
    for position, statement in enumerate(block):
        if type(statement).__name__ in _LEAVES and position != len(block) - 1:
            return False
    return True


def _blocks(body):
    """Every statement list in a body, the body included, at any depth."""
    import dataclasses

    stack = [body]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            if any(dataclasses.is_dataclass(x) and type(x).__name__.endswith("Stmt") for x in item):
                yield item
            stack.extend(item)
        elif isinstance(item, tuple):
            stack.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            stack.extend(getattr(item, f.name, None) for f in dataclasses.fields(item))


def prove_if_chains(program, context) -> None:
    """IF_CHAIN_PROVEN, derived: every clause of the chain owes nothing more. Runs
    after every other proof, just before the census reads the ledger."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    for entry in context.node_index.nodes_of_kind("IfStmt"):
        statement = entry.node
        clauses = [statement.if_clause, *(statement.elif_clauses or [])]
        if all(c is not None and not ledger.entry_of(c).outstanding for c in clauses):
            vouch(program, statement, owed.IF_CHAIN_PROVEN, _RULE)


_LOOPS = frozenset(
    {
        "WhileStmt",
        "ForStmt",
        "ForInStmt",
        "ForEachStmt",
        "LoopIterStmt",
        "CStyleForStmt",
        "RepeatStmt",
        "UntilStmt",
        "DoWhileStmt",
        "NdForEachStmt",
    }
)


def _break_target_encloses(node_index, entry) -> bool:
    """A bare BREAK has a loop around it, and a `BREAK <label>` a statement carrying
    that label — found by walking up the tree, never out of the enclosing method or
    LAMBDA (a BREAK cannot leave either)."""
    from compiler.common.ast_node_index import DECLARATION_KINDS

    label = entry.node.label
    parent = entry.parent
    while parent is not None and type(parent).__name__ not in DECLARATION_KINDS:
        kind = type(parent).__name__
        if label is None and kind in _LOOPS:
            return True
        if label is not None and getattr(parent, "label", None) == label:
            return True
        above = node_index.entry_of(parent)
        parent = above.parent if above is not None else None
    return False


def _names_a_case_of_subject(program, entry) -> bool:
    """The clause's pattern is a bare name that is a case of its MATCH subject's
    proven ENUM type."""
    from compiler.common.resolved_type import TypeKind

    pattern = entry.node.pattern
    match = entry.parent
    if type(pattern).__name__ != "VarRef" or pattern.qualifier or match is None:
        return False
    subject = proven_type(program, getattr(match, "expr", None))
    if not is_proven(subject) or subject.kind is not TypeKind.ENUM or subject.decl is None:
        return False
    tables = getattr(program, "symbols", None)
    enum = (
        tables.declaration("enums", subject.decl.name, subject.decl.module)
        if tables is not None
        else None
    )
    return enum is not None and pattern.name in enum.cases


def _status_operand(program, operand) -> bool:
    """The operand of `IS SUCCESS` / `IS FAILURE` produces a STATUS: it is typed
    STATUS, or it calls a method or BIND whose result carries a STATUS slot (a pipe)."""
    from compiler.common.resolved_type import TypeKind

    t = proven_type(program, operand)
    if is_proven(t) and t.kind is TypeKind.STATUS:
        return True
    if type(operand).__name__ != "MethodCallExpr":
        return False
    record = (program.call_resolutions or {}).get(operand.nid)
    decl = record.decl if record is not None else None
    slots = [getattr(decl, "return_type", None)] + [
        p.type for p in getattr(decl, "extra_returns", None) or []
    ]
    return any(getattr(s, "name", None) == "STATUS" for s in slots)


def _subject_is_status(program, entry) -> bool:
    from compiler.common.resolved_type import TypeKind

    match = entry.parent
    subject = proven_type(program, getattr(match, "expr", None)) if match is not None else None
    return is_proven(subject) and subject.kind is TypeKind.STATUS


# DEAD-CANDIDATE 2026-11-21 — its one caller moved into E4040's rule
# (status_exhaustiveness_diagnostics.match_coverage, gh #567); remove after a clean
# full-suite run.
# def _covers_every_case(program, match, subject) -> bool:
#     """An ENUM MATCH names every case of its subject's enum (bare or qualified)."""
#     tables = getattr(program, "symbols", None)
#     enum = (tables.declaration("enums", subject.decl.name, subject.decl.module)
#             if tables is not None and subject.decl is not None else None)
#     if enum is None:
#         return False
#     named = set()
#     for clause in match.when_clauses or []:
#         pattern = clause.pattern
#         if type(pattern).__name__ == "VarRef":
#             named.add(pattern.name)
#         elif type(pattern).__name__ == "FieldAccess":
#             named.add(pattern.field)
#     return set(enum.cases) <= named
