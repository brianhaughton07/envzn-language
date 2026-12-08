# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/path_validity_proofs.py — a field PATH is not EMPTY where an
# IS VALID test of it still holds.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.path_validity_proofs
#
# E2080's walk (field_validity_diagnostics) tracks a SELF field and a local, and
# proves a read of either from the IS VALID tests that narrow it. It never tracked
# a PATH — `cursor.next`, `.head.next` — so the receiver of `cursor.next.id` stayed
# unproven inside `WHILE cursor.next IS VALID DO { … }`, the shape every sentinel
# list in the kernel walks with (LinkedList, OwnedList, MessageBroker,
# ThreadHandoff). The guard is written; nothing read it. No new keyword is needed:
# the compiler sees that '.next' is never EMPTY where an IS VALID test already
# covers it.
#
# A path's receiver is proven when, climbing from the read to its method:
#
#   GUARD   an enclosing WHILE body or IF branch whose condition narrows the path
#           (`p IS VALID`, AND-composed; OR needs both sides; an ELSE inverts an
#           IF whose condition is `p IS NOT VALID`), the right operand of an AND
#           whose left narrows it, or an earlier statement of an enclosing block
#           `IF p IS NOT VALID THEN { … }` whose body always leaves;
#   NO KILL nothing that can run between that guard and the read can empty the
#           path: no call of any kind (a callee may write any field it reaches),
#           no write to the path's root local, no write or move of a field the
#           path names (an alias may reach the same node), no redeclaration of the
#           root. A loop crossed on the way that is not itself the guard is judged
#           whole, since its back edge runs every statement of its body again.
#
# Two amendments (from SQLite's Statement.bindText):
#
#   A WRITE PROVES   an earlier write of a never-EMPTY value to the exact path
#                    (`.texts[i] := DUPLICATE value`, `.head := CREATE Node()`)
#                    proves it as a guard does, when the caller says what is never
#                    EMPTY (`facts.present`);
#   A CALL KILLS ONLY WHAT IT CAN REACH   a CREATE, a FOREIGN:: call, or a
#                    non-MODIFY method on the path's own element, none of whose
#                    arguments names the path's root or a field it steps through,
#                    cannot empty the path, and no longer ends the search. Every
#                    other call still does: a MODIFY call on SELF, a call handed
#                    the array or its holder.
#
#   A subscript may be a literal, a bare name, or arithmetic over them
#   (`index - 1`); rebinding any name in it moves the slot, which kills the path.
#
# An ASSERT is not a guard: a release build strips it (non-always_on, I.N), and
# a memory-safety proof cannot rest on a check that may not run. A LAMBDA body is
# not climbed out of: it runs when it is called, not where it is written.
# Read-only: it only vouches what E2080's walk leaves owed.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

_RULE = "path_validity"

_LOOPS = frozenset(
    {
        "WhileStmt",
        "UntilStmt",
        "DoWhileStmt",
        "RepeatStmt",
        "ForStmt",
        "ForInStmt",
        "ForEachStmt",
        "LoopIterStmt",
        "CStyleForStmt",
    }
)
_EXITS = frozenset(
    {
        "BreakStmt",
        "ContinueStmt",
        "ReturnStmt",
        "MultiReturnStmt",
        "PanicStmt",
        "ThrowStmt",
        "RaiseStmt",
    }
)
_BOUNDARIES = frozenset(
    {
        "MethodDecl",
        "InitDecl",
        "LambdaExpr",
        "ClassDecl",
        "OperatorDecl",
        "ConversionDecl",
        "CleanupDecl",
    }
)


def path_of(expr) -> "tuple | None":
    """Does:    spells a field-and-subscript chain rooted at SELF or a local as a path: `.head.next`
             is ("SELF", "head", "next"), `cursor.next` is ("cursor", "next"), `ws[i]` is ("ws",
             "[$i]"), `.items[0]` is ("SELF", "items", "[0]").
    When:    prove_path_validity, for a read's receiver; ownership_proofs, for an argument;
             element_receiver_diagnostics, for an element read; tests/test_path_validity_proofs.py.
    Expects: expr: an expression, or None.
    Returns: the path tuple; None for anything else, a chain with no step, or a subscript that is
             not a literal, a bare name, or `+ - *` arithmetic over them (`index - 1` is
             `[$(index-1)]`).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    fields = []
    while type(expr).__name__ in ("FieldAccess", "IndexExpr"):
        if type(expr).__name__ == "FieldAccess":
            fields.append(expr.field)
        else:
            index = expr.index
            value = getattr(index, "value", None)
            if type(index).__name__ == "VarRef" and getattr(index, "name", None):
                fields.append(f"[${index.name}]")
            elif (
                type(index).__name__.endswith("Lit")
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                fields.append(f"[{value}]")
            elif (spelled := _index_text(index)) is not None:
                fields.append(f"[${spelled}]")
            else:
                return None
        expr = expr.obj
    if not fields:
        return None
    kind = type(expr).__name__
    if kind == "SelfRef":
        root = "SELF"
    elif kind == "VarRef" and getattr(expr, "name", None):
        root = expr.name
    else:
        return None
    return (root, *reversed(fields))


_INDEX_OPERATORS = frozenset({"+", "-", "*"})


def _index_text(index) -> "str | None":
    """Does:    spells a subscript of names, integer literals and `+ - *` canonically (`index - 1`
             is `(index-1)`).
    When:    path_of, for a subscript that is neither a bare name nor a literal; itself, for each
             operand.
    Expects: index: the subscript expression.
    Returns: the spelling; None for any other shape.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    kind = type(index).__name__
    if kind == "VarRef" and getattr(index, "name", None):
        return index.name
    value = getattr(index, "value", None)
    if kind.endswith("Lit") and isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if kind == "BinaryExpr" and getattr(index, "op", "") in _INDEX_OPERATORS:
        left, right = _index_text(index.left), _index_text(index.right)
        if left is not None and right is not None:
            return f"({left}{index.op}{right})"
    return None


def _index_names(fields: set) -> set:
    """Does:    collects every local a subscript of the path reads: rebinding one moves the slot.
    When:    _kills, once per kill check.
    Expects: fields: the path's steps.
    Returns: the names inside every `[$...]` step; empty when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import re

    names: set = set()
    for f in fields:
        if f.startswith("[$"):
            names |= set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", f[2:-1]))
    return names


def _narrowed(cond, negated: bool) -> set:
    """Does:    collects the paths a condition proves present when it is TRUE, or, with `negated`,
             when it is FALSE: past an early leave `IF cond THEN { RETURN ... }`, or in its ELSE.
    When:    _proven, for an IF, ELSE, WHILE or AND guard; itself, for each side of AND/OR.
    Expects: cond: a condition expression. negated: True to ask what it proves when false.
    Returns: the set of paths; empty for any other shape. TRUE, an AND proves what either side
             proves and an OR only what both do; FALSE, by De Morgan, a false OR proves what either
             side does and a false AND only what both do.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    kind = type(cond).__name__
    if kind == "IsValidExpr":
        p = path_of(cond.expr)
        return {p} if p is not None and bool(getattr(cond, "negated", False)) == negated else set()
    if kind == "BinaryExpr":
        op = (getattr(cond, "op", "") or "").upper()
        if op not in ("AND", "&&", "OR", "||"):
            return set()
        left, right = _narrowed(cond.left, negated), _narrowed(cond.right, negated)
        # TRUE, an AND proves what either side proves and an OR only what both do.
        # FALSE (`negated`: the early leave `IF a IS NOT VALID OR b IS NOT VALID`, or
        # an ELSE), De Morgan swaps them: a false OR proves what either side does, a
        # false AND only what both do.
        conjunctive = (op in ("AND", "&&")) != negated
        return left | right if conjunctive else left & right
    return set()


def _subtree(node):
    """Does:    yields every AST node under, and including, `node`.
    When:    the walk here (_kills, _names_path, _start); ownership_proofs,
             immutable_class_diagnostics and reference_checker, as a general node walk.
    Expects: node: a node, a list or tuple of nodes, a leaf, or None.
    Returns: a generator of the dataclass nodes, skipping the `source_file` and `nid` fields;
             nothing for a leaf or None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    stack = [node]
    while stack:
        n = stack.pop()
        if n is None or isinstance(n, (str, int, float, bool, bytes)):
            continue
        if isinstance(n, (list, tuple)):
            stack.extend(n)
            continue
        if not (hasattr(type(n), "__dataclass_fields__") and not isinstance(n, type)):
            continue
        yield n
        for f in dataclasses.fields(n):
            if f.name in ("source_file", "nid"):
                continue
            stack.append(getattr(n, f.name, None))


def _is_call(n) -> bool:
    """Does:    tests whether a node is a call of any kind: a `*Call*` node, a CREATE, a conversion
             or a DUPLICATE.
    When:    _kills, for every node it walks.
    Expects: n: an AST node.
    Returns: True for a call; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    kind = type(n).__name__
    return "Call" in kind or kind in ("CreateExpr", "ConversionOp", "DuplicateExpr")


def _kills(node, path: tuple, exclude=(), facts=None) -> bool:
    """Does:    decides whether anything in a statement or expression can empty a path: a call it
             cannot clear, a write or redeclaration of the root, a write or move of a field the path
             names, or a rebinding of a name a subscript reads.
    When:    _proven, for earlier siblings, conditions, crossed loops and operands evaluated before
             the read.
    Expects: node: statements or an expression. path: the path tuple. exclude: the read's own
             ancestors, which run after it. facts: a ProgramFacts, or None, which makes every call a
             kill.
    Returns: True when something can empty the path; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    root, fields = path[0], set(path[1:])
    indices = _index_names(fields)  # an index rebound moves the slot
    for n in _subtree(node):
        if any(n is x for x in exclude):
            continue
        kind = type(n).__name__
        if _is_call(n):
            if facts is not None and _cannot_reach(n, path, facts):
                continue
            return True
        if kind in ("AssignStmt", "VarDecl") and getattr(n, "name", None) in indices:
            return True
        if kind == "MultiAssignStmt" and indices & {n.first_name, *(n.extra_names or [])}:
            return True
        if kind == "AssignStmt":
            chain = list(getattr(n, "chain", None) or [])
            if (n.name == root and (not chain or fields & set(chain))) or fields & set(chain):
                return True
            if getattr(n, "op", "") == ":=" and _moves_named_field(n.expr, fields):
                return True
        elif kind == "SelfAssignStmt":
            if root == "SELF" and n.field in fields:
                return True
            if fields & ({n.field} | set(getattr(n, "chain", None) or [])):
                return True
            if getattr(n, "op", "") == ":=" and _moves_named_field(n.expr, fields):
                return True
        elif kind == "VarDecl":
            if n.name == root:
                return True
            if getattr(n, "op", "") == ":=" and _moves_named_field(n.init, fields):
                return True
        elif kind == "IndexedAssignStmt":
            # `x.next[i] = v` / `cursor[i] := v`: it empties the path when its target
            # names one of the path's fields or its root.
            for t in _subtree(n.target):
                if type(t).__name__ == "FieldAccess" and t.field in fields:
                    return True
                if type(t).__name__ == "VarRef" and t.name == root:
                    return True
            if getattr(n, "op", "") == ":=" and _moves_named_field(n.expr, fields):
                return True
        elif kind == "MultiAssignStmt":
            # A destructuring write binds locals: it rebinds the path's root when it
            # names it.
            if root in {n.first_name, *(n.extra_names or [])}:
                return True
    return False


def _cannot_reach(call, path: tuple, facts) -> bool:
    """Does:    tests whether a call cannot empty a path: a CREATE, a FOREIGN:: call, or a
             non-MODIFY method on the path's own element, with no argument naming the path's root or
             a field the path steps through.
    When:    _kills, for each call when facts are given.
    Expects: call: the call node. path: the path tuple. facts: a ProgramFacts, for `reads_only`.
    Returns: True for such a call; False for any other call.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    kind = type(call).__name__
    if kind == "CreateExpr":
        arguments = getattr(call, "args", None) or []
    elif kind == "MethodCallExpr":
        receiver = call.obj
        foreign = type(receiver).__name__ == "VarRef" and receiver.name == "FOREIGN"
        if not foreign and not (path_of(receiver) == path and facts.reads_only(call)):
            return False
        arguments = call.args or []
    else:
        return False
    return not any(_names_path(argument, path) for argument in arguments)


def _names_path(expr, path: tuple) -> bool:
    """Does:    tests whether an expression names the path's root local, or any field the path steps
             through.
    When:    _cannot_reach, for each argument.
    Expects: expr: an argument expression. path: the path tuple.
    Returns: True when it does; for a SELF root, a bare SELF counts only when the path has no steps.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    root, fields = path[0], set(path[1:])
    for n in _subtree(expr):
        kind = type(n).__name__
        if kind == "FieldAccess" and n.field in fields:
            return True
        if kind == "VarRef" and n.name == root:
            return True
        if kind == "SelfRef" and root == "SELF" and not fields:
            return True
    return False


def _writes_present(statement, path: tuple, facts) -> bool:
    """Does:    tests whether a statement writes a never-EMPTY value to exactly the path (`.texts[i]
             := DUPLICATE value`, `.head := CREATE Node()`).
    When:    _proven, for each earlier sibling (a write proves as a guard does).
    Expects: statement: a statement. path: the path tuple. facts: a ProgramFacts, or None.
    Returns: True for an IndexedAssignStmt or an unchained SelfAssignStmt to the path whose value
             `facts.present` answers; False otherwise and with no facts.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The value is evaluated before the store, so nothing in it can empty the slot the
    store then fills.
    """
    if facts is None:
        return False
    kind = type(statement).__name__
    if kind == "IndexedAssignStmt":
        target = path_of(statement.target)
    elif kind == "SelfAssignStmt" and not (getattr(statement, "chain", None) or []):
        target = ("SELF", statement.field)
    else:
        return False
    # The value is evaluated before the store, so nothing in it can empty the slot
    # the store then fills.
    return target == path and facts.present(statement.expr)


def _moves_named_field(expr, fields: set) -> bool:
    """Does:    tests whether a value is a read of a field the path names, which a `:=` would move
             out.
    When:    _kills, for every `:=` write and declaration.
    Expects: expr: the written value. fields: the path's steps.
    Returns: True for a FieldAccess of one of `fields`; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return type(expr).__name__ == "FieldAccess" and expr.field in fields


def _always_leaves(body) -> bool:
    """Does:    tests whether a block's last statement leaves it (BREAK, CONTINUE, RETURN, PANIC,
             THROW, RAISE).
    When:    _proven, for an early-leave `IF p IS NOT VALID THEN { ... }`.
    Expects: body: a statement list, or None.
    Returns: True when it does; False for an empty body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(body) and type(body[-1]).__name__ in _EXITS


def _proven(index, entry, path: tuple, facts=None) -> bool:
    """Does:    decides whether a path is present where an entry's node reads it, climbing from the
             read to its method: a guard proves it, and anything between the guard and the read that
             can empty it ends the search (see the module header).
    When:    prove_path_validity; ownership_proofs, for an argument path;
             element_receiver_diagnostics, for an element read.
    Expects: index: the node index. entry: the reading node's entry. path: the path tuple. facts: a
             ProgramFacts, answering `present(expr)` (never EMPTY) and `reads_only(call)` (not
             MODIFY), which the write and call rules need; or None.
    Returns: True when an early-leave IF, a never-EMPTY write, an AND's left side, an IF or ELIF
             branch, an ELSE of `IS NOT VALID`, or a WHILE condition proves the path with no kill
             between; False otherwise.
    Mutates: nothing.
    Fails:   answers False at a method, INIT, LAMBDA, class, operator, conversion or CLEANUP
             boundary, and on the first kill.
    Errors:  never.
    """
    child = entry
    exclude = [entry.node]
    for anc in index.ancestors(entry):
        node, kind = anc.node, anc.kind
        exclude.append(node)
        field = child.field_name
        # Earlier siblings in the same block: a kill stops the climb, an early-leave
        # guard proves the path.
        if (
            child.container is not None
            and child.position is not None
            and isinstance(child.container, list)
        ):
            for sib in reversed(child.container[: child.position]):
                if (
                    type(sib).__name__ == "IfStmt"
                    and not sib.elif_clauses
                    and not sib.else_body
                    and path in _narrowed(sib.if_clause.cond, negated=True)
                    and _always_leaves(sib.if_clause.body)
                ):
                    return True
                if _writes_present(sib, path, facts):
                    return True
                if _kills(sib, path, facts=facts):
                    return False
        if kind in _BOUNDARIES:
            return False
        if (
            kind == "BinaryExpr"
            and (getattr(node, "op", "") or "").upper() in ("AND", "&&")
            and field == "right"
        ):
            if path in _narrowed(node.left, negated=False) and not _kills(
                node.left, path, facts=facts
            ):
                return True
        elif kind == "IfClause" and field == "body":
            # The condition runs before the branch: a call in it (even after the
            # test, `p IS VALID AND f()`) may empty the path.
            if _kills(node.cond, path, facts=facts):
                return False
            if path in _narrowed(node.cond, negated=False):
                return True
        elif kind == "IfStmt" and field in ("elif_clauses", "else_body"):
            # Every earlier condition ran first.
            if _kills(node.if_clause.cond, path, facts=facts):
                return False
            if field == "else_body":
                if any(_kills(c.cond, path, facts=facts) for c in node.elif_clauses or ()):
                    return False
                if not node.elif_clauses and path in _narrowed(node.if_clause.cond, negated=True):
                    return True
        elif kind in _LOOPS:
            if (
                kind == "WhileStmt"
                and field == "body"
                and not _kills(node.cond, path, facts=facts)
                and path in _narrowed(node.cond, negated=False)
            ):
                return True
            # A loop crossed on the way (a read in its body or in its condition): its
            # back edge runs the whole body again before the read does.
            if _kills(node, path, exclude=exclude, facts=facts):
                return False
        elif child.container is None and kind not in ("IfStmt", "IfClause"):
            # An expression operand: an operand evaluated before the read may run a
            # call that empties the path first.
            for operand in _operand_fields(node):
                if operand == field:
                    continue
                value = getattr(node, operand, None)
                if _starts_before(value, entry.node) and _kills(value, path, facts=facts):
                    return False
        child = anc
    return False


def _start(node) -> "tuple | None":
    """Does:    finds the earliest (line, col) of any node in a subtree.
    When:    _starts_before, for both sides.
    Expects: node: a node or list.
    Returns: the smallest (line, col); None when no node has a line.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    starts = [
        (getattr(n, "line", 0) or 0, getattr(n, "col", 0) or 0)
        for n in _subtree(node)
        if getattr(n, "line", 0)
    ]
    return min(starts) if starts else None


def _starts_before(value, read) -> bool:
    """Does:    tests whether an operand's source starts before the read does, so it is evaluated
             first.
    When:    _proven, for each operand of an expression the read sits in.
    Expects: value: an operand field's value. read: the reading node.
    Returns: True when both have a position and the operand's is earlier; False for a leaf, None, or
             a missing position.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return False
    a, b = _start(value), _start(read)
    return a is not None and b is not None and a < b


def _operand_fields(node) -> list:
    """Does:    lists a node's dataclass fields other than `source_file`, `nid` and its position
             fields.
    When:    _proven, to walk the operands of an expression the read sits in.
    Expects: node: a dataclass AST node.
    Returns: the field names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses

    return [
        f.name
        for f in dataclasses.fields(node)
        if f.name not in ("source_file", "nid", "line", "col", "end_line", "end_col")
    ]


class ProgramFacts:
    """What the walk asks of the program for the write and call rules: whether an
    expression is never EMPTY, and whether a call is not MODIFY."""

    _LITERALS = frozenset({"StringLit", "IntLit", "FloatLit", "BoolLit", "CharLit", "ComplexLit"})

    def __init__(self, program) -> None:
        """Does:    binds the facts to a program and its recorded call resolutions.
        When:    prove_path_validity; ownership_proofs and element_receiver_diagnostics, before they
                 call _proven.
        Expects: program: the analyzed Program.
        Returns: nothing.
        Mutates: self: `_program` and `_records` (the program's call_resolutions, or {}).
        Fails:   never.
        Errors:  never.
        """
        self._program = program
        self._records = getattr(program, "call_resolutions", None) or {}

    def present(self, expr) -> bool:
        """Does:    tests whether an expression can never be EMPTY: a CREATE, a literal, a DUPLICATE
                 of such a value, or a value whose type is never EMPTY (a REFERENCE, a value stored
                 inline, a primitive, String and its kin).
        When:    _writes_present; ownership_proofs.
        Expects: expr: an expression.
        Returns: True in those cases; False otherwise, including for an unproven type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        from compiler.analyze.acceptance.proof import proven_type
        from compiler.analyze.ownership_proofs import _always_present, _never_empty

        kind = type(expr).__name__
        if kind == "CreateExpr" or kind in self._LITERALS:
            return True
        if kind == "DuplicateExpr":
            return self.present(expr.value)
        resolved = proven_type(self._program, expr)
        return _never_empty(resolved) or _always_present(resolved)

    def reads_only(self, call) -> bool:
        """Does:    tests whether a call's recorded callee is a method that is not MODIFY.
        When:    _cannot_reach, for a call on the path's own element.
        Expects: call: a call node with a `nid`.
        Returns: True for a recorded non-MODIFY MethodDecl; False for no record or any other callee.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        decl = getattr(self._records.get(call.nid), "decl", None)
        return decl is not None and type(decl).__name__ == "MethodDecl" and not decl.is_modify


def prove_path_validity(program, context) -> None:
    """Does:    vouches RECEIVER_NOT_EMPTY on a field read and CALL_RECEIVER_NOT_EMPTY on a method
             call whose receiver is a field path an IS VALID test still covers.
    When:    the analyzer pipeline's path_validity pass (pipeline_definition), after E2080's walk;
             tests/test_path_validity_proofs.py.
    Expects: program: the analyzed Program, carrying its verdict ledger. context: the analysis
             context, with node_index.
    Returns: nothing.
    Mutates: the program's verdict ledger: the claims proven are discharged. Read-only otherwise: it
             vouches only what E2080's walk left owed.
    Fails:   does nothing with no ledger or no node index; a read whose receiver is not a path, or
             whose path is not proven, stays owed.
    Errors:  never.
    """
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    ledger = getattr(program, "verdict_ledger", None)
    index = getattr(context, "node_index", None)
    if ledger is None or index is None:
        return
    facts = ProgramFacts(program)
    for kind, claim in (
        ("FieldAccess", owed.RECEIVER_NOT_EMPTY),
        ("MethodCallExpr", owed.CALL_RECEIVER_NOT_EMPTY),
    ):
        for entry in index.nodes_of_kind(kind):
            node = entry.node
            if not (ledger.has_entry(node) and claim.name in ledger.entry_of(node).outstanding):
                continue
            path = path_of(getattr(node, "obj", None))
            if path is not None and _proven(index, entry, path, facts):
                vouch(program, node, claim, _RULE)
