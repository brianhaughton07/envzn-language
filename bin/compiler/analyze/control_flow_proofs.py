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

_RULE = "control_flow_proofs"
_CONDITIONED = ("IfClause", "WhileStmt", "AssertStmt", "DoWhileStmt", "UntilStmt")
_MATCHES = ("MatchStmt", "ValueMatchStmt")


def prove_control_flow(program, context) -> None:
    """Does:    vouches every control-flow statement whose parts are typed as the statement
             requires: a boolean condition, integer FOR bounds and REPEAT count, a typed
             UNREACHABLE!/PANIC message, a well-formed C-style FOR, a STATUS operand of `IS
             SUCCESS`/`IS FAILURE`, a BREAK with its target around it, a TRY with a handler, a typed
             MATCH subject, WHEN pattern and FOR-IN collection, and a method with no statement after
             one that leaves its block.
    When:    the analyzer pipeline's control_flow_proofs pass (pipeline_definition), once the
             verdict ledger is open; tests/test_control_flow_proofs.py.
    Expects: program: the analyzed Program, carrying its verdict ledger, proven types,
             resolved_declared_types, call_resolutions and symbols. context: the analysis context,
             whose node_index lists the statements.
    Returns: nothing.
    Mutates: the program's verdict ledger: CONDITION_IS_BOOLEAN, BOUNDS_ARE_INTEGERS,
             COUNT_IS_INTEGER, MESSAGE_TYPED, PARTS_WELLFORMED, STATUS_OPERAND, INSIDE_LOOP,
             TRY_HAS_HANDLER, SUBJECT_IS_VALUE, PATTERN_TYPED, LOOP_ITERABLE_TYPED and
             NO_UNREACHABLE_CODE where they hold; also LITERAL_TYPED on an UNREACHABLE! string
             message or a STATUS pattern the typer did not walk, and NAME_TYPED, NAME_IS_VALUE and
             REFERENCE_BOUND_BEFORE_READ on a bare enum case pattern.
    Fails:   leaves owed every part it cannot prove: a pipe-call condition (legal, not boolean), and
             the reachability, label and exhaustiveness claims, which are the walkers'.
    Errors:  AttributeError when an UNREACHABLE! string message or a WHEN pattern needs the ledger
             and none is open (it reads `program.verdict_ledger` directly): the pipeline always
             opens one first.
    """
    node_index = context.node_index

    def typed(expr) -> bool:
        """Does:    tests whether an expression has a proven type.
        When:    prove_control_flow, for messages, PANIC arguments, C-style steps, MATCH subjects,
                 WHEN patterns and FOR-IN collections.
        Expects: expr: an expression, or None.
        Returns: True when it is present and its type is proven; False for None.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return expr is not None and is_proven(proven_type(program, expr))

    def is_kind(expr, wanted: str) -> bool:
        """Does:    tests whether an expression's proven type falls in one operator category.
        When:    prove_control_flow, for conditions (`boolean`) and bounds and counts (`integer`).
        Expects: expr: an expression, or None. wanted: an operator_proofs.category name.
        Returns: True when its type's category is `wanted`; False for None or another category.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
            # A `void` call is typed too, and produces no value (E4012).
            subject = entry.node.expr
            subject_type = proven_type(program, subject) if subject is not None else None
            if (
                typed(subject)
                and getattr(getattr(subject_type, "kind", None), "name", "") != "VOID"
            ):
                vouch(program, entry.node, owed.SUBJECT_IS_VALUE, _RULE)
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
    """Does:    tests that a statement which leaves the block (RETURN, PANIC, UNREACHABLE!, BREAK,
             CONTINUE) is the block's last statement.
    When:    prove_control_flow, for every statement list of a method, before vouching
             NO_UNREACHABLE_CODE.
    Expects: block: a statement list.
    Returns: False when such a statement has a statement after it; True otherwise, including for an
             empty block.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for position, statement in enumerate(block):
        if type(statement).__name__ in _LEAVES and position != len(block) - 1:
            return False
    return True


def _blocks(body):
    """Does:    yields every statement list in a body, the body included, at any depth.
    When:    prove_control_flow, for NO_UNREACHABLE_CODE.
    Expects: body: a method body: a list, tuple or AST node.
    Returns: a generator of the lists that hold at least one `*Stmt` node; nothing for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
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
    """Does:    vouches IF_CHAIN_PROVEN, derived: every clause of the IF chain owes nothing more.
    When:    the analyzer pipeline's if_chain_proofs pass (pipeline_definition), after every other
             proof, just before the census reads the ledger; tests/test_control_flow_proofs.py.
    Expects: program: the analyzed Program, carrying its verdict ledger. context: the analysis
             context, whose node_index lists every IfStmt.
    Returns: nothing.
    Mutates: the program's verdict ledger: IF_CHAIN_PROVEN on each chain whose IF and ELIF clauses
             are all clear.
    Fails:   does nothing when no ledger is open; a chain with a missing or still-owing clause stays
             owed.
    Errors:  none of its own; the ledger's CompilerInvariantError for a clause it never opened
             propagates: a compiler bug.
    """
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
    """Does:    tests that a bare BREAK has a loop around it, and a `BREAK <label>` a statement
             carrying that label.
    When:    prove_control_flow, before vouching INSIDE_LOOP.
    Expects: node_index: the program's node index. entry: the BreakStmt's node-index entry.
    Returns: True when the target is found walking up the tree; False otherwise.
    Mutates: nothing.
    Fails:   answers False at the enclosing method or LAMBDA (any DECLARATION_KINDS node): a BREAK
             cannot leave either.
    Errors:  never.
    """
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
    """Does:    tests whether a WHEN clause's pattern is a bare name that is a case of its MATCH
             subject's proven ENUM type.
    When:    prove_control_flow, for a WHEN pattern with no proven type.
    Expects: program: the analyzed Program, with proven types and symbols. entry: the
             WhenValueClause's node-index entry.
    Returns: True when the pattern is an unqualified VarRef naming one of the enum's cases.
    Mutates: nothing.
    Fails:   answers False for any other pattern, no parent MATCH, an unproven or non-ENUM subject,
             or an enum the tables do not hold.
    Errors:  never.
    """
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
    """Does:    tests whether the operand of `IS SUCCESS` / `IS FAILURE` produces a STATUS: it is
             typed STATUS, or it calls a method or BIND whose result carries a STATUS slot (a pipe).
    When:    prove_control_flow, before vouching STATUS_OPERAND.
    Expects: program: the analyzed Program, with proven types and call_resolutions. operand: the
             IsStatusExpr's operand.
    Returns: True in either case; False otherwise.
    Mutates: nothing.
    Fails:   answers False for an unresolved call.
    Errors:  never.
    """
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
    """Does:    tests whether a WHEN clause's MATCH subject has a proven STATUS type.
    When:    prove_control_flow, for a StatusLit pattern (`WHEN FAILURE(msg):`).
    Expects: program: the analyzed Program. entry: the WhenValueClause's node-index entry.
    Returns: True when the subject's type is proven and STATUS; False otherwise, including with no
             parent.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.resolved_type import TypeKind

    match = entry.parent
    subject = proven_type(program, getattr(match, "expr", None)) if match is not None else None
    return is_proven(subject) and subject.kind is TypeKind.STATUS
