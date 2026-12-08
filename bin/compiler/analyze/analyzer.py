# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/analyzer.py — move / lock / iterator-invalidation analysis
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.analyzer
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Cross-cutting move / mutation-lock / iterator-invalidation checks that
#   don't fit any single `*_diagnostics.py` family. Tracks the linear
#   propagation of moved-out locals, arms / releases per-source iterator
#   locks, and fires shadow / re-declare / pre-declared checks
#   as statements walk by.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `analyze_module` (analyze/module_checks.py) is the target-aware analyzer entry; it and
#   the module-mode pipeline reach in for `_analyze_stmts` (the per-method
#   walker). Single-file mode (`--single`) runs the full pipeline too. State
#   thread: `declared` (name -> TypeRef), `declared_names` (set of names
#   in scope), `moved` (vestigial, always empty), `locked` (source
#   name -> list[IteratorOrigin]).
#
#   `_analyze_stmts` is a dispatch over NodeType — every statement node
#   has a `_on_<NodeType>` closure inside it. The closures share the
#   ambient state via the surrounding scope and mutate the dicts/sets
#   in place; nested blocks recurse via `_sub`, which deep-copies the
#   ambient state so nested mutation doesn't leak.
#
#   The MODIFY method-name table is computed once per analyze run by
#   `_collect_modify_method_names` and stashed in a module-level global;
#   the per-statement code consults it. `set_modify_method_names` and
#   `set_active_program` let module-mode pre-seed that state from the
#   merged kernel + module + dep programs.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `_on_<NodeType>` — per-NodeType handler closures inside `_analyze_stmts`.
#   `_collect_*` / `set_*` — registry builders + setters for the global
#                            MODIFY table.
#   `_check_locked`        — diagnostic primitive invoked from each handler.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   class IteratorOrigin                     — one lock-map entry
#
#   ─ Expression / call helpers
#     _expr_varrefs(e)                       — collect VarRefs in an expression
#     _find_borrow_accesses(expr)            — {source: kind} for `->iterator()` / `->view()`
#     _find_iterator_accesses(expr)          — back-compat: the source names only
#     _check_locked(expr, locked, loc, line) — flag mutation of locked source
#     _check_locked_deep / _lock_key        — nested receivers, the lock-map key
#     _fresh / _vouch_fresh / _vouch_not_locked — name freshness + positive verdicts
#
#   ─ Registry builders / setters
#     _collect_modify_method_names(program, …)
#     set_modify_method_names(names)
#     set_active_program(program)
#     (the MOVE / class-name / STRUCT registries were removed with the linear
#      MOVE mechanism — move tracking lives in analyze/move_analysis.py)
#
#   ─ Statement walker
#     _analyze_stmts(body, field_names, declared, declared_names, moved,
#                    impl, loc, locked=None)
#       (`moved` is vestigial — always empty since the linear MOVE mechanism
#        was removed; threading it out is its own comment-out cycle)
#       (nested closures: _copy_locked, _arm_lock, _release_iterator_locks,
#        _sub, _reject_form_b_rebind, and one _on_<NodeType> per stmt class)
#
#   ─ Public entries
#     _analyze_stmts(...)                    — per-method move/lock walker
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.analyzer — move/lock/iterator-invalidation analysis.
Entry: `_analyze_stmts` (the per-method walker), driven by module_checks'
`analyze_module` for every build (module and single-file alike).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from compiler.common import ces
from compiler.common.ast_nodes import *  # AST classes — pure data, no underscore-private names
from compiler.analyze.control_flow_scope import statement_blocks


# Per-source origin record for the mutation-lock map. Multiple
# iterators on the same source produce a list of origins. Reassignment of
# an explicit iterator var releases (refcount-style) all entries whose
# iter_var matches; the source key is removed when its list empties.
# Synthetic origins (FOR/LOOP/MATCH/unbound) leave iter_var as None — they
# can't be reassigned (their lock lifetime is the surrounding block).
@dataclass
class IteratorOrigin:
    """One entry in the per-source mutation-lock map."""

    label: str  # display string used in the diagnostic
    iter_var: str | None = None  # iterator's var name; None for synthetic origins


def _expr_varrefs(e) -> list:
    """Does:    collects every VarRef node in an expression, depth-first, through operators,
             field reads, indexes, calls, CREATEs, array literals, STATUS literals and IS
             STATUS tests.
    When:    no caller in the compiler or its tests.
    Expects: e: an expression node.
    Returns: the VarRefs in order; empty for any other node kind.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    match e:
        case VarRef():
            return [e]
        case BinaryExpr():
            return _expr_varrefs(e.left) + _expr_varrefs(e.right)
        case UnaryExpr():
            return _expr_varrefs(e.expr)
        case FieldAccess():
            return _expr_varrefs(e.obj)
        case IndexExpr():
            return _expr_varrefs(e.obj) + _expr_varrefs(e.index)
        case MethodCallExpr():
            return _expr_varrefs(e.obj) + [r for a in e.args for r in _expr_varrefs(a)]
        case CreateExpr():
            return [r for a in e.args for r in _expr_varrefs(a)]
        case ArrayLit():
            return [r for el in e.elements for r in _expr_varrefs(el)]
        case StatusLit() as sl:
            return _expr_varrefs(sl.msg) if sl.msg else []
        case IsStatusExpr() as ise:
            return _expr_varrefs(ise.expr)
        case _:
            return []


# The mutation-lock check rejects mutating method calls on a locked
# (iterated) collection. The set of "mutating method names" derives
# from the kernel `.ev` declarations themselves — every method declared
# `MODIFY METHOD` contributes its name. Built per-analyze() call from
# `program.classes` (and any dep_programs the caller threads in via
# `analyze_module`); see `_collect_modify_method_names` below. The
# constitution's §Iterator mutation-lock paragraph (L851) lists the
# canonical method names; the kernel's collection .ev files are the
# source of truth for which of those names are actually mutating per
# class.


# Single-file-mode safety net. `analyze()` (single-file mode)
# has no `dep_programs` visibility, so kernel collection MODIFY methods
# (`append`, `popLast`, `clear`, etc. from Array.ev / LinkedList.ev /
# Set.ev / Dictionary.ev / etc.) aren't reachable when the user's .ev
# code iterates a kernel collection. The baseline below names every
# canonical mutation method declared on a kernel collection — anchored
# on ENVZN_CONSTITUTION §Iterator's mutation-lock paragraph (L851)
# plus the *Copy variants for value-taking forms. Module-build mode
# (`analyze_module`) merges this baseline with the actual .ev-derived
# set from program + dep_programs, so adding a new MODIFY method to a
# kernel collection automatically expands the locked set there. The
# baseline can be retired once `analyze()` gains dep visibility.
_KERNEL_COLLECTION_MUTATION_BASELINE: frozenset = frozenset(
    {
        "append",
        "appendCopy",
        "prepend",
        "prependCopy",
        "add",
        "addCopy",
        "remove",
        "push",
        "pushCopy",
        "pushFront",
        "pushFrontCopy",
        "pushBack",
        "pushBackCopy",
        "pop",
        "popFirst",
        "popLast",
        "popFront",
        "popBack",
        "enqueue",
        "enqueueCopy",
        "dequeue",
        "insert",
        "insertCopy",
        "insertAt",
        "insertAtCopy",
        "setAt",
        "setAtCopy",
        "clear",
        "sort",
    }
)


def _collect_modify_method_names(program, dep_programs=None) -> frozenset:
    """Does:    builds the set of method names that, called on a locked receiver, invalidate its
             iterator or view: every `MODIFY METHOD` in `program.classes`, every one in a
             class of `dep_programs` (the kernel's collection methods, for module builds),
             and the _KERNEL_COLLECTION_MUTATION_BASELINE safety net.
    When:    module_checks.analyze_module, at entry, before set_modify_method_names.
    Expects: program: the Program. dep_programs: dependency name -> Program, or None.
    Returns: the names as a frozenset.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The check in `_check_locked` is gated on the receiver being locked, so the coarse
    name-only matching only fires on the collection-method case.
    """
    names: set[str] = set(_KERNEL_COLLECTION_MUTATION_BASELINE)
    for c in program.classes:
        for m in c.methods:
            if getattr(m, "is_modify", False):
                names.add(m.name)
    for _ns, dp in (dep_programs or {}).items():
        for c in getattr(dp, "classes", []) or []:
            for m in c.methods:
                if getattr(m, "is_modify", False):
                    names.add(m.name)
    return frozenset(names)


# Per-analyze() cache. Set by `analyze()` / `analyze_module()` (in
# analyze/module_checks.py via `set_modify_method_names`) at the start of each
# top-level analyze call; consulted by `_check_locked`. Module-level
# rather than threaded as a parameter because `_check_locked` is on
# the inner recursive walk where adding a parameter ripples through
# many call sites.
_modify_method_names: frozenset = frozenset()

# Source file of the class whose method body `_analyze_stmts`
# is currently walking. Set at every `_analyze_stmts` entry from its
# `source_file` arg (module_checks' `analyze_module` passes the enclosing
# class's file) so the move / lock / shadow diagnostics below report a real
# `file:line` instead of an empty file (`:line:0` / `:0:0`).
_active_source_file: str = ""

# The parameter names of the method `_analyze_stmts` is currently
# walking. E3044 has to tell a view over a METHOD-LOCAL (whose storage dies at
# method exit, so returning the view dangles) from a view over a PARAM (whose
# storage is the caller's and outlives the call, so returning it is sound).
# `declared_names` cannot answer that on its own: it starts as the params and
# then grows with every local, and a nested block re-enters with a copy in which
# the two are already indistinguishable.
#
# Set ONLY on the outermost entry, which is detectable without a new argument:
# analyze_module calls `_analyze_stmts` with no `locked`, while the nested `_sub`
# always passes one. So `locked is None` IS the "fresh method" signal, and this
# mirrors the `_active_source_file` pattern immediately above.
_active_param_names: frozenset = frozenset()


# The program under check, so the walk's rules can vouch
# for a node through it (`acceptance/proof.vouch`); installed with the MODIFY names.
_active_program: Any = None


def set_active_program(program) -> None:
    """Does:    installs the program the statement walk is checking, so the walk's rules can
             vouch for a node through it.
    When:    module_checks.analyze_module, at entry.
    Expects: program: the Program.
    Returns: nothing.
    Mutates: the module global `_active_program`.
    Fails:   never.
    Errors:  never.
    """
    global _active_program
    _active_program = program


def _fresh(name: str, field_names, declared_names, compiler_named: bool = False) -> bool:
    """Does:    tests whether a declared name is FRESH: no field (E3011) and no binding in this or
             an enclosing scope, the method's parameters included (E3012), holds it, and it
             does not take the leading `_` reserved for the compiler's own names (E1020).
    When:    _analyze_stmts' VarDecl and MultiAssign handlers, for the positive branch.
    Expects: name: the declared name. field_names: the class's field names. declared_names:
             the names in scope. compiler_named: True for a name the compiler made.
    Returns: True for a fresh name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        name not in field_names
        and name not in declared_names
        and (compiler_named or not name.startswith("_"))
    )


def _vouch_fresh(node, obligation_name: str) -> None:
    """Does:    vouches a freshness claim for a node in the active program's ledger.
    When:    _analyze_stmts' VarDecl and MultiAssign handlers.
    Expects: node: the declaring statement. obligation_name: the claim's name in
             acceptance/obligations (NAME_FRESH, NAMES_FRESH).
    Returns: nothing.
    Mutates: the active program's verdict ledger, through vouch.
    Fails:   does nothing when no ledger is open.
    Errors:  AttributeError for an obligation name that does not exist: a compiler bug.
    """
    from compiler.analyze.acceptance import obligations
    from compiler.analyze.acceptance.proof import vouch

    vouch(_active_program, node, getattr(obligations, obligation_name), "analyzer")


def set_modify_method_names(names: frozenset) -> None:
    """Does:    installs the program-derived MODIFY method-name set _check_locked consults.
    When:    module_checks.analyze_module, at entry; tests save and restore the global
             directly.
    Expects: names: the set from _collect_modify_method_names.
    Returns: nothing.
    Mutates: the module global `_modify_method_names`.
    Fails:   never.
    Errors:  never.
    """
    global _modify_method_names
    _modify_method_names = names


def _find_borrow_accesses(expr) -> "dict[str, str]":
    """Does:    finds every non-owning borrow taken out of a named variable in an expression:
             `x->iterator()` (kind "iterator"; the trigger is a call, and a field form is
             rejected at parse time) and `x->view(start, length)`
             (kind "view": a View stores `REFERENCE T[] source` exactly as an iterator does,
             so it takes exactly the same lock).
    When:    _analyze_stmts' handlers, to arm locks; _find_iterator_accesses.
    Expects: expr: an expression node.
    Returns: {variable name: borrow kind}, searched through field reads, call receivers and
             arguments, and binary operands; empty when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The kind is carried out because the diagnostic has to name what armed the lock: telling
    a developer their buffer is "locked for iteration" when they wrote `view()` sends them
    looking for a loop. A later borrow on the same variable overwrites the kind; that only
    affects the LABEL, and `_arm_lock` still appends one origin per borrow, so the refcount
    stays right.
    """
    match expr:
        case MethodCallExpr(obj=VarRef(name=n), method="iterator", args=[]):
            return {n: "iterator"}
        case MethodCallExpr(obj=VarRef(name=n), method="view", args=[_, _]):
            return {n: "view"}
        case FieldAccess() as fa:
            return _find_borrow_accesses(fa.obj)
        case MethodCallExpr() as mc:
            result = _find_borrow_accesses(mc.obj)
            for a in mc.args:
                result.update(_find_borrow_accesses(a))
            return result
        case BinaryExpr() as be:
            result = _find_borrow_accesses(be.left)
            result.update(_find_borrow_accesses(be.right))
            return result
        case _:
            return {}


def _find_iterator_accesses(expr) -> set[str]:
    """Does:    gives the source NAMES of the borrows in an expression, without their kinds.
    When:    _analyze_stmts' LoopIterStmt and MatchStmt handlers. (Its old docstring said the
             analyzer unit tests call it; none does today.)
    Expects: expr: an expression node.
    Returns: the variable names as a set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return set(_find_borrow_accesses(expr).keys())


# The program under analysis, for the proof a call vouches (set by `module_checks`).
_active_program = None


def _vouch_not_locked(call) -> None:
    """Does:    vouches RECEIVER_NOT_LOCKED for a call whose receiver no lock holds.
    When:    _check_locked, in its positive branch.
    Expects: call: the MethodCallExpr.
    Returns: nothing.
    Mutates: the active program's verdict ledger, through vouch.
    Fails:   does nothing with no ledger open or no ledger entry for the call.
    Errors:  never.
    """
    ledger = getattr(_active_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(call):
        return
    from compiler.analyze.acceptance.obligations import RECEIVER_NOT_LOCKED
    from compiler.analyze.acceptance.proof import vouch

    vouch(_active_program, call, RECEIVER_NOT_LOCKED, "move_lock")


def _lock_key(expr) -> "str | None":
    """Does:    names the key a lock is armed under: a local's name, or `.field` for a field of
             SELF.
    When:    _check_locked and _analyze_stmts' FOR handler.
    Expects: expr: a receiver or iterable expression.
    Returns: the key; None for any other receiver, which no lock names.
    Mutates: nothing.
    Fails:   returns None for an unnamed receiver.
    Errors:  never.
    """
    if isinstance(expr, VarRef):
        return expr.name
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, SelfRef):
        return "." + expr.field
    return None


def _check_locked_deep(expr, locked, loc: str, line: int = 0) -> None:
    """Does:    runs _check_locked on every outermost call anywhere inside `expr`: a condition or
             a RETURN value, where a call sits inside a comparison or an operator rather than
             at the top.
    When:    _analyze_stmts' handlers, for every initializer, expression, condition, value and
             index; _check_locked, for a call's receiver and arguments.
    Expects: expr: an AST value, or a list or tuple of them. locked: the lock map. loc: the
             location prefix for the fallback message. line: the statement's line.
    Returns: nothing.
    Mutates: the active program's verdict ledger, through _check_locked.
    Fails:   does not enter a lambda body, which is its own scope.
    Errors:  E5003 from _check_locked.
    """
    from dataclasses import fields, is_dataclass

    if isinstance(expr, MethodCallExpr):
        _check_locked(expr, locked, loc, line)
        return
    if isinstance(expr, (list, tuple)):
        for item in expr:
            _check_locked_deep(item, locked, loc, line)
        return
    if not is_dataclass(expr) or type(expr).__name__ == "LambdaExpr":
        return
    for f in fields(expr):
        value = getattr(expr, f.name, None)
        if is_dataclass(value) or isinstance(value, (list, tuple)):
            _check_locked_deep(value, locked, loc, line)


def _check_locked(expr, locked: "dict[str, list[IteratorOrigin]]", loc: str, line: int = 0) -> None:
    """Does:    rejects a call that mutates a collection locked by an iterator or a view, after
             checking the calls nested in its receiver and arguments.
    When:    _check_locked_deep, for each outermost call.
    Expects: expr: an expression; only a MethodCallExpr is judged. locked: source key ->
             non-empty list of IteratorOrigin. loc: the location prefix for the fallback
             message. line: the statement's line.
    Returns: nothing.
    Mutates: the active program's verdict ledger: RECEIVER_NOT_LOCKED for a receiver no lock
             holds.
    Fails:   does nothing for a non-call, or a call that is not a MODIFY method of a locked
             receiver.
    Errors:  E5003 (collections:mutation-lock), fatal, so the build fails; its detail names the
             first borrow that armed the lock and the mutation attempted. With no CES
             engine (a unit test that bypasses CES init), or if the code were missing from the
             catalog, a ValueError.
    """
    if isinstance(expr, MethodCallExpr):
        # A call inside the receiver or an argument, under an operator too
        # (`.next64() RSHIFT 11`), is checked as one at the top would be.
        _check_locked_deep(expr.obj, locked, loc, line)
        for a in expr.args:
            _check_locked_deep(a, locked, loc, line)
        key = _lock_key(expr.obj)
        if key not in locked:
            # The positive branch: a receiver no lock
            # holds, or one no lock can name — a lock is armed on a named local or
            # on a field of SELF.
            _vouch_not_locked(expr)
        if expr.method in _modify_method_names and key in locked:
            origins = locked[key]
            label = origins[0].label  # report the first borrow that armed the lock
            if ces._ces:
                # E5003: route through CES so the user sees a clean
                # `error [E5003]: ...` line and the multi-error gate
                # can decide whether to keep going.
                #
                # The catalog text speaks of iteration, which was the only way
                # to arm this lock until views did too. The detail below names
                # the borrow that armed it, the mutation being attempted, and
                # the remedy — otherwise a developer who wrote `view()` is told
                # their buffer is "locked during iteration" and goes looking
                # for a loop that does not exist.
                detail = f"'{key}' is borrowed by {label}; ->{expr.method}() would move its storage"
                # `at=expr` is what gives this diagnostic a RANGE and a caret
                # under the offending call rather than a bare point at column 0.
                # It is also what run_span_census.sh CHECK A counts: a reporter
                # site with no `at=` can never render a caret, and no fix-it can
                # be derived from a location that has no extent.
                ces._ces.report_fatal(5003, _active_source_file, line, 0, detail=detail, at=expr)
                # report_fatal either sys.exits or raises RecoverableError;
                # if we reach here the code was missing from the catalog
                # (shouldn't happen — 5003 is registered).
            raise ValueError(
                f"{loc}: '{key}' is locked by {label} and cannot be mutated with ->{expr.method}()"
            )


def _analyze_stmts(
    body: list,
    field_names: set[str],
    declared: dict,
    declared_names: set[str],
    moved: set[str],
    impl: set[str],
    loc: str,
    locked: "dict[str, list[IteratorOrigin]] | None" = None,
    source_file: str = "",
) -> None:
    """Does:    walks a statement block per node type, threading scope and lock state: shadowing
             and redeclaration (E3011, E3012), mutation of a locked collection and rebinding a
             locked source (E5003), and a view escaping its storage (E3044).
    When:    module_checks.analyze_module, once per method body (every build, module and
             single-file alike); itself, through `_sub`, for nested blocks;
             tests/test_floor_rules_2026_11_19.py.
    Expects: body: the statements. field_names: the class's field names. declared: name ->
             TypeRef in scope. declared_names: the names in scope, parameters first. moved:
             vestigial, always empty since the linear MOVE mechanism was removed. impl: passed
             through unread. loc: the location prefix for fallback messages. locked: the lock
             map, or None on the outermost entry of a method. source_file: the enclosing
             class's file.
    Returns: nothing.
    Mutates: `declared`, `declared_names` and `locked` in place (nested blocks get copies);
             the module globals `_active_source_file` (when `source_file` is given, so the
             diagnostics report a real `file:line`) and
             `_active_param_names` (on the outermost entry); the verdict ledger.
    Fails:   a statement kind with no handler is descended into through its blocks with the
             enclosing scope; a SuperInitStmt is skipped.
    Errors:  E3011 and E3012 (reported; a replayed or pre-answered response may accept the
             declaration, and X exits); E5003 and E3044, fatal, so the build fails. With no CES
             engine, a ValueError for each.
    """
    # Record the class file for the diagnostics below.
    if source_file:
        global _active_source_file
        _active_source_file = source_file
    # `locked` is a dict of source-name → list[IteratorOrigin].
    # Multiple iterators on the same source append to the list; reassignment
    # pops by label match. Per-block scoping deep-copies the lists.
    if locked is None:
        # Outermost entry for this method — see `_active_param_names` above.
        global _active_param_names
        _active_param_names = frozenset(declared_names)
        locked = {}

    def _copy_locked(lk: "dict[str, list[IteratorOrigin]]") -> "dict[str, list[IteratorOrigin]]":
        """Does:    deep-copies the lock map so a nested scope can change it without affecting the
                 parent.
        When:    _sub and the loop handlers.
        Expects: lk: the lock map.
        Returns: a new map with copied origin lists.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return {k: list(v) for k, v in lk.items()}

    def _arm_lock(
        target: "dict[str, list[IteratorOrigin]]",
        source_name: str,
        label: str,
        iter_var: "str | None" = None,
    ) -> None:
        """Does:    records one borrow origin for `source_name` in a lock map.
        When:    the VarDecl, ExprStmt, AssignStmt, FOR, LOOP and MATCH handlers.
        Expects: target: the lock map. source_name: the locked variable's key. label: the
                 diagnostic's description of the borrow. iter_var: the binding that holds the
                 borrow, or None for a synthetic origin (FOR, LOOP, MATCH, an unbound call).
        Returns: nothing.
        Mutates: `target`.
        Fails:   never.
        Errors:  never.
        """
        target.setdefault(source_name, []).append(IteratorOrigin(label=label, iter_var=iter_var))

    def _release_iterator_locks(target: "dict[str, list[IteratorOrigin]]", iter_var: str) -> None:
        """Does:    releases every lock entry attributed to `iter_var`, dropping a
                 source's key when no other borrow still holds it.
        When:    _on_AssignStmt, when the iterator variable is reassigned.
        Expects: target: the lock map. iter_var: the reassigned variable.
        Returns: nothing.
        Mutates: `target`.
        Fails:   never; synthetic origins (iter_var None) are unaffected.
        Errors:  never.
        """
        for src in list(target.keys()):
            target[src] = [o for o in target[src] if o.iter_var != iter_var]
            if not target[src]:
                del target[src]

    def _view_source_of(name: str) -> "str | None":
        """Does:    finds the variable a view-typed binding borrows from.
        When:    _check_view_escape, for a view named after it was bound.
        Expects: name: a variable name.
        Returns: the source's key; None when `name` is not a live view binding.
        Mutates: nothing.
        Fails:   returns None in that case.
        Errors:  never.

        Read back out of the lock map rather than tracked in a second structure: `_arm_lock`
        already records one origin per borrow, with `iter_var` naming the binding and a label
        whose kind prefix separates a view from an iterator. That map is already deep-copied into
        nested scopes by `_sub`, so a parallel dict would only be a second thing to keep in step.
        """
        for src, origins in locked.items():
            for o in origins:
                if o.iter_var == name and o.label.startswith("view "):
                    return src
        return None

    def _check_view_escape(expr, situation: str, line: int, at) -> None:
        """Does:    rejects a view that escapes its storage, I.J.i(d): a view "must not outlive the
                 container, be stored into a field, or be returned as an escaping value".
        When:    _on_SelfAssignStmt (situation "stored_in_field") and _on_ReturnStmt
                 ("returned").
        Expects: expr: the stored or returned value. situation: the CES situation key. line: the
                 statement's line. at: the node to span.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when the value is not itself a view (`->copy()` on one is
                 I.J.i(d)'s sanctioned escape back to owned storage), or when a returned view
                 borrows a PARAM, whose storage is the caller's and outlives the call.
        Errors:  E3044, fatal, so the build fails; with no CES engine, a ValueError.

        Both spellings are accepted: the borrow taken inline (`RETURN (local->view(0, 5))`) and
        the borrow bound first and named later (`StringView v := local->view(0, 5)` ... `RETURN
        (v)`). The FIELD clause has no PARAM exemption: the field outlives the method on every
        path. The value is matched at the TOP LEVEL only: a recursive search would reject the very
        remedy the rule offers.
        """
        # The escaping value must BE the view, so match the TOP-LEVEL shape.
        # `_find_borrow_accesses` searches the whole expression, which is right
        # for arming the lock and wrong here: `->copy()` is I.J.i(d)'s sanctioned
        # escape hatch back to owned storage, so `RETURN (local->view(0, 5)->copy())`
        # returns an owning `char32[]` while still CONTAINING a view borrow. A
        # recursive search rejects it, and rejecting the one construct the rule
        # offers as the remedy would leave a developer with nowhere to go.
        src = None
        match expr:
            case MethodCallExpr(obj=VarRef(name=n), method="view", args=[_, _]):
                src = n  # the borrow taken inline
            case VarRef(name=n):
                src = _view_source_of(n)  # the borrow bound first, named here
        if src is None:
            return
        if situation == "returned" and src in _active_param_names:
            return
        detail = (
            f"the view borrows '{src}', whose storage does not outlive "
            f"this escape; ->copy() materialises the slice into owned storage"
        )
        if ces._ces:
            # `at` carries the span so the caret lands on the escaping
            # expression rather than at column 0 — the same reasoning as E5003
            # above, and what run_span_census.sh CHECK A counts.
            ces._ces.report_fatal(
                3044, _active_source_file, line, 0, detail=detail, at=at, situation=situation
            )
        raise ValueError(f"{loc}: {detail}")

    def _sub(body, decl=None, decl_names=None, mv=None, lk=None):
        """Does:    recurses into a nested block, with copies of the ambient state unless given.
        When:    the handlers, for every nested body.
        Expects: body: the statements. decl, decl_names, mv, lk: the declared map, names, moved
                 set and lock map to use, or None for copies of the enclosing ones.
        Returns: nothing.
        Mutates: only the copies (or the maps passed in).
        Fails:   never.
        Errors:  whatever _analyze_stmts reports.
        """
        _analyze_stmts(
            body,
            field_names,
            decl if decl is not None else declared.copy(),
            decl_names if decl_names is not None else declared_names.copy(),
            mv if mv is not None else moved.copy(),
            impl,
            loc,
            lk if lk is not None else _copy_locked(locked),
            source_file=source_file,
        )

    # ── Per-NodeType handlers ─────────────────────────────────────────────────
    # Each closes over field_names/declared/declared_names/moved/locked/impl/loc/_sub.
    # `locked.update(...)` / `moved.update(...)` mutate the shared sets in place
    # (in place of the original `locked |= ...` which would require `nonlocal`).

    def _on_VarDecl(vd):
        """Does:    handles a VarDecl: freshness, shadowing a field, redeclaration, the lock check
                 on its initializer, and a lock armed for each borrow the initializer takes.
        When:    the dispatch, for each VarDecl.
        Expects: vd: the VarDecl.
        Returns: nothing.
        Mutates: `declared`, `declared_names`, `locked`; the ledger (NAME_FRESH).
        Fails:   never.
        Errors:  E3011 (shadows a field; A continues, B treats it as a field update, X exits);
                 E3012 (already declared; A treats it as reassignment, X exits, anything else a
                 ValueError); E5003 from the lock check. With no CES engine, a ValueError for
                 either name error.
        """
        if _fresh(vd.name, field_names, declared_names, getattr(vd, "compiler_named", False)):
            _vouch_fresh(vd, "NAME_FRESH")  # the positive branch
        if vd.name in field_names:
            if ces._ces:
                resp = ces._ces.report_error(
                    3011, _active_source_file, getattr(vd, "line", 0), 0, at=vd
                )
                if resp == "B":
                    pass  # user confirms field update; treat decl as field ref
                elif resp == "X":
                    sys.exit(1)
                # A: intentional local — continue
            else:
                raise ValueError(f"{loc}: '{vd.name}' shadows a class field")
        if vd.name in declared_names:
            if ces._ces:
                resp = ces._ces.report_error(
                    3012, _active_source_file, getattr(vd, "line", 0), 0, at=vd
                )
                if resp == "A":
                    pass  # treat as reassignment, skip re-add to declared
                elif resp == "X":
                    sys.exit(1)
                else:
                    raise ValueError(
                        f"{loc}: '{vd.name}' already declared in this or an enclosing scope"
                    )
            else:
                raise ValueError(
                    f"{loc}: '{vd.name}' already declared in this or an enclosing scope"
                )
        if vd.init:
            _check_locked_deep(vd.init, locked, loc, getattr(vd, "line", 0))
            for src, kind in _find_borrow_accesses(vd.init).items():
                _arm_lock(locked, src, f"{kind} '{vd.name}'", iter_var=vd.name)
        declared[vd.name] = vd.type
        declared_names.add(vd.name)

    def _on_ExprStmt(es):
        """Does:    handles an expression statement: the lock check, then a placeholder lock for a
                 standalone `->iterator()` / `->view()` with no binding, so the lock is in scope
                 for downstream rejection.
        When:    the dispatch, for each ExprStmt.
        Expects: es: the ExprStmt.
        Returns: nothing.
        Mutates: `locked`; the ledger.
        Fails:   never.
        Errors:  E5003 from the lock check.

        E5010 is retired: `append` owns and `appendCopy` copies, so the intent of
        `->append(varRef)` is fixed by the method name typed, and the old prompt only created
        friction in the kernel-preview path.
        """
        # E5010 retired: the constitution-level disambiguation lives
        # in the method-name pair (`append` = owns; `appendCopy` =
        # COPY). The earlier prompt asked the developer to confirm the
        # intent of `->append(varRef)` for class-typed args, but the
        # answer is now structurally fixed by which method name they
        # typed — the prompt is redundant and just creates friction
        # in the kernel-preview path. Append simply consumes.
        _check_locked_deep(es.expr, locked, loc, getattr(es, "line", 0))
        for src, kind in _find_borrow_accesses(es.expr).items():
            # Standalone ->iterator() / ->view() with no binding — arm a
            # placeholder origin so the lock is in scope for downstream
            # rejection.
            _arm_lock(locked, src, f"<unbound {kind}()>")

    def _reject_form_b_rebind(target_name: str, line: int = 0, at=None) -> None:
        """Does:    rejects (Form B) rebinding a locked source variable. Both `name = expr`
                 and `name := expr` trigger: the iterator's storage pointer is unaffected by either,
                 leaving the variable and the borrow permanently desynchronized.
        When:    _on_AssignStmt and _on_MultiAssignStmt.
        Expects: target_name: the assigned name. line: the statement's line. at: the node to
                 span, or None.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when the name is not locked.
        Errors:  E5003, fatal, so the build fails; with no CES engine, a ValueError.
        """
        if target_name in locked:
            origins = locked[target_name]
            label = origins[0].label
            detail = (
                f"'{target_name}' is borrowed by {label}; "
                f"rebinding strands that borrow on the old value"
            )
            if ces._ces:
                # `at` is the assignment node — same span reasoning as above.
                ces._ces.report_fatal(5003, _active_source_file, line, 0, detail=detail, at=at)
            raise ValueError(f"{loc}: {detail}")

    def _on_AssignStmt(s):
        """Does:    handles a simple assignment: the Form-B rebind reject, the lock check on the
                 value, releasing the target's own borrows (unconditional), then
                 arming a lock for each borrow the value takes.
        When:    the dispatch, for each AssignStmt.
        Expects: s: the AssignStmt.
        Returns: nothing.
        Mutates: `locked`; the ledger.
        Fails:   skips the rebind and release steps for a target that is not a bare name.
        Errors:  E5003.
        """
        if isinstance(s.name, str):
            _reject_form_b_rebind(s.name, getattr(s, "line", 0), at=s)
        _check_locked_deep(s.expr, locked, loc, getattr(s, "line", 0))
        # If the LHS is an iterator var being reassigned,
        # release its prior source-locks BEFORE arming the new ones. The
        # release is unconditional — locks attributed to s.name drop even
        # if the new RHS doesn't contain a fresh ->iterator() call.
        if isinstance(s.name, str):
            _release_iterator_locks(locked, s.name)
        for src, kind in _find_borrow_accesses(s.expr).items():
            iv = s.name if isinstance(s.name, str) else None
            label = f"{kind} '{s.name}'" if isinstance(s.name, str) else f"{kind} binding"
            _arm_lock(locked, src, label, iter_var=iv)

    def _on_SelfAssignStmt(s):
        """Does:    handles `.field = expr`: the lock check on the value, and rejecting a view
                 stored into a field that outlives it (E3044).
        When:    the dispatch, for each SelfAssignStmt.
        Expects: s: the SelfAssignStmt.
        Returns: nothing.
        Mutates: the ledger.
        Fails:   never.
        Errors:  E5003, E3044.
        """
        _check_locked_deep(s.expr, locked, loc, getattr(s, "line", 0))
        _check_view_escape(s.expr, "stored_in_field", getattr(s, "line", 0), s.expr)

    def _on_ReturnStmt(s):
        """Does:    handles RETURN: the lock check on the value, and rejecting a view of a local
                 escaping the method (E3044).
        When:    the dispatch, for each ReturnStmt.
        Expects: s: the ReturnStmt.
        Returns: nothing.
        Mutates: the ledger.
        Fails:   does nothing for a RETURN with no value.
        Errors:  E5003, E3044.
        """
        if s.expr:
            _check_locked_deep(s.expr, locked, loc, getattr(s, "line", 0))
            _check_view_escape(s.expr, "returned", getattr(s, "line", 0), s.expr)

    def _on_IfStmt(s):
        """Does:    handles IF: the lock check on every condition (a call in a condition can mutate
                 a locked source as surely as a statement), then each branch in a scope of
                 its own.
        When:    the dispatch, for each IfStmt.
        Expects: s: the IfStmt.
        Returns: nothing.
        Mutates: the ledger; the branches' state is copied.
        Fails:   never.
        Errors:  E5003, and whatever the branches report.
        """
        for clause in [s.if_clause, *s.elif_clauses]:
            _check_locked_deep(
                clause.cond, locked, loc, getattr(clause, "line", 0) or getattr(s, "line", 0)
            )
        _sub(s.if_clause.body)
        for ec in s.elif_clauses:
            _sub(ec.body)
        if s.else_body:
            _sub(s.else_body)

    def _on_WhileStmt(s):
        """Does:    handles WHILE: the lock check on the condition, then the body in a scope of its
                 own.
        When:    the dispatch, for each WhileStmt.
        Expects: s: the WhileStmt.
        Returns: nothing.
        Mutates: the ledger; the body's state is copied.
        Fails:   never.
        Errors:  E5003, and whatever the body reports.
        """
        _check_locked_deep(s.cond, locked, loc, getattr(s, "line", 0))
        _sub(s.body)

    def _on_ForStmt(s):
        """Does:    handles a numeric FOR: walks the body in a scope of its own. The bounds are not
                 lock-checked.
        When:    the dispatch, for each ForStmt.
        Expects: s: the ForStmt.
        Returns: nothing.
        Mutates: nothing here; the body's state is copied.
        Fails:   never.
        Errors:  whatever the body reports.
        """
        _sub(s.body)

    def _on_ForInLike(s):
        """Does:    handles ForInStmt and ForEachStmt alike: locks the iterable for the body (a
                 local, or a field of SELF iterated in place: `FOR x IN .items {
                 .items->append(x) }` reallocates under the loop), binds the loop variable of an
                 array as its element type, and the LOOP index as int32, for the body only.
        When:    the dispatch, for each ForInStmt and ForEachStmt.
        Expects: s: the loop statement.
        Returns: nothing.
        Mutates: nothing here; the body runs on copies.
        Fails:   arms no lock for an iterable that no lock can name.
        Errors:  whatever the body reports.

        The lock is armed for ANY collection-typed VarRef iterable, not just arrays; the array
        check only gates the loop variable's type. The index's read-only-ness (locked rule 4) is
        enforced by assign_diagnostics via E4032: it is not expressible as a TypeRef.
        """
        # Shared between ForInStmt and ForEachStmt — identical analysis logic.
        # Lock-arming (loop_locked.add) fires for ANY collection-typed VarRef
        # iterable, not just arrays — the is_array check only gates loop-var
        # type narrowing, which differs by collection shape.
        loop_decl = declared.copy()
        loop_decl_names = declared_names.copy()
        loop_locked = _copy_locked(locked)
        if isinstance(s.iterable, VarRef):
            it = declared.get(s.iterable.name)
            if it and it.is_array:
                loop_decl[s.var] = TypeRef(it.name, is_array=False)
                loop_decl_names.add(s.var)
            _arm_lock(loop_locked, s.iterable.name, f"FOR loop over '{s.iterable.name}'")
        elif _lock_key(s.iterable) is not None:
            # A field of SELF iterated in place is as locked as a local:
            # `FOR x IN .items { .items->append(x) }` reallocated under the loop.
            _arm_lock(
                loop_locked, _lock_key(s.iterable), f"FOR loop over '{_lock_key(s.iterable)}'"
            )
        # The LOOP index binds as an int32 declared for the body only.
        # Read-only-ness (locked rule 4) is enforced by assign_diagnostics via
        # E4032 — it is NOT expressible as a TypeRef, and a writable copy is
        # exactly the off-by-one this form exists to remove.
        if getattr(s, "index_var", None):
            loop_decl[s.index_var] = TypeRef("int32")
            loop_decl_names.add(s.index_var)
        _sub(s.body, decl=loop_decl, decl_names=loop_decl_names, lk=loop_locked)

    def _on_NdForEach(s):
        """Does:    handles `FOR (i, j) IN grid`: binds each coordinate as int32 for the body
                 and locks the array for the loop's duration.
        When:    the dispatch, for each NdForEachStmt.
        Expects: s: the NdForEachStmt.
        Returns: nothing.
        Mutates: nothing here; the body runs on copies.
        Fails:   arms no lock for an iterable that is not a local.
        Errors:  whatever the body reports. Arity-vs-rank is ndarray_diagnostics' (E2122).
        """
        loop_decl = declared.copy()
        loop_decl_names = declared_names.copy()
        loop_locked = _copy_locked(locked)
        for c in s.coords:
            loop_decl[c] = TypeRef("int32")
            loop_decl_names.add(c)
        if isinstance(s.iterable, VarRef):
            _arm_lock(loop_locked, s.iterable.name, f"FOR coordinates over '{s.iterable.name}'")
        _sub(s.body, decl=loop_decl, decl_names=loop_decl_names, lk=loop_locked)

    # The parser never builds a LoopIterStmt: the iterator-handle LOOP form is withdrawn and
    # reports E1151. Kept in case the form returns.
    def _on_LoopIterStmt(s):
        """Does:    handles `LOOP var = expr->iterator() { body }`: locks the source collection for
                 the body and declares the loop variable.
        When:    the dispatch, for a LoopIterStmt; the parser no longer builds one (the form is
                 withdrawn), so it is never reached today.
        Expects: s: the LoopIterStmt.
        Returns: nothing.
        Mutates: nothing here; the body runs on copies.
        Fails:   never.
        Errors:  whatever the body reports.
        """
        # LOOP <var> = <expr>->iterator() { body } — explicit-iterator
        # form. Arms the same source-collection lock as the other iterator
        # patterns: _find_iterator_accesses extracts the source from
        # iter_expr (typically MethodCallExpr(method="iterator")) and we add
        # it to the loop body's locked set. Loop var is added to declared
        # names; element-type narrowing is deferred (the AST doesn't carry
        # the iterator's element type at this level).
        loop_locked = _copy_locked(locked)
        for src in _find_iterator_accesses(s.iter_expr):
            _arm_lock(loop_locked, src, f"LOOP iterator '{s.var}'")
        loop_decl = declared.copy()
        loop_decl_names = declared_names.copy() | {s.var}
        _sub(s.body, decl=loop_decl, decl_names=loop_decl_names, lk=loop_locked)

    def _on_BlockStmt(s):
        """Does:    handles a nested `{ ... }` block: walks it in a scope of its own.
        When:    the dispatch, for each BlockStmt.
        Expects: s: the BlockStmt.
        Returns: nothing.
        Mutates: nothing here; the block runs on copies.
        Fails:   never.
        Errors:  whatever the block reports.
        """
        _sub(s.body)

    def _on_MatchStmt(s):
        """Does:    handles MATCH: locks any collection the subject takes an iterator of, then walks
                 each WHEN arm with its bound name declared, and the NONE arm.
        When:    the dispatch, for each MatchStmt.
        Expects: s: the MatchStmt.
        Returns: nothing.
        Mutates: `locked`.
        Fails:   never.
        Errors:  whatever the arms report.
        """
        for src in _find_iterator_accesses(s.expr):
            _arm_lock(locked, src, "<MATCH iterator()>")
        for wc in s.when_clauses:
            wc_decl = declared.copy()
            wc_decl_names = declared_names.copy()
            wc_decl[wc.bind_name] = TypeRef(wc.type_name, namespace=wc.type_name_namespace)
            wc_decl_names.add(wc.bind_name)
            _sub(wc.body, decl=wc_decl, decl_names=wc_decl_names)
        if s.none_body is not None:
            _sub(s.none_body)

    def _on_PanicStmt(s):
        """Does:    handles THROW: nothing now; kept so the dispatch still has an entry for the
                 node.
        When:    the dispatch, for each PanicStmt.
        Expects: s: the PanicStmt.
        Returns: nothing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Its only work was the move-check deleted with the linear mechanism.
        """
        # DEAD-CANDIDATE 2026-12-03 — a loop whose body is `pass` does nothing; the move-check it
        # held was deleted with the linear mechanism. Remove after a clean full run:
        # for _a in s.args:
        #     pass

    def _on_ValueMatchStmt(s):
        """Does:    handles VALUE MATCH: walks each WHEN arm and the default in a scope of its own.
        When:    the dispatch, for each ValueMatchStmt.
        Expects: s: the ValueMatchStmt.
        Returns: nothing.
        Mutates: nothing here; the arms run on copies.
        Fails:   never.
        Errors:  whatever the arms report.
        """
        # DEAD-CANDIDATE 2026-12-03 — a guard whose body is `pass` does nothing; the subject
        # move-check it held is gone. The recursion below is live and must stay.
        # Remove after a clean full run:
        # if s.expr is not None:
        #     pass
        for wc in s.when_clauses:
            _sub(wc.body)
        if s.default_body:
            _sub(s.default_body)

    def _on_TryStmt(s):
        """Does:    handles TRY / CATCH / FINALLY: walks the body, each CATCH arm with its bound
                 error declared, and the FINALLY body.
        When:    the dispatch, for each TryStmt.
        Expects: s: the TryStmt.
        Returns: nothing.
        Mutates: nothing here; the arms run on copies.
        Fails:   never.
        Errors:  whatever the arms report.
        """
        _sub(s.body)
        for cc in s.catch_clauses:
            catch_declared = declared.copy()
            catch_names = declared_names.copy()
            catch_declared[cc.bind_name] = TypeRef(cc.error_type, namespace=cc.error_type_namespace)
            catch_names.add(cc.bind_name)
            _sub(cc.body, decl=catch_declared, decl_names=catch_names)
        if s.finally_body:
            _sub(s.finally_body)

    def _on_MultiReturnStmt(s):
        """Does:    handles a multi-value RETURN: nothing now; kept so the dispatch still has an
                 entry for the node.
        When:    the dispatch, for each MultiReturnStmt.
        Expects: s: the MultiReturnStmt.
        Returns: nothing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        # DEAD-CANDIDATE 2026-12-03 — a loop whose body is `pass` does nothing; see
        # _on_PanicStmt above. Remove after a clean full run:
        # for _e in s.exprs:
        #     pass

    def _on_MultiAssignStmt(s):
        """Does:    handles a multi-assignment: the lock check on the value; for the bare-name form
                 (`name1, name2 := expr`, every name pre-declared) the Form-B rebind reject on
                 each name; otherwise the shadow and redeclaration checks on the one new name, the
                 rebind reject on the extra names, and the new name declared. `$?`, the discard,
                 is exempt throughout.
        When:    the dispatch, for each MultiAssignStmt.
        Expects: s: the MultiAssignStmt.
        Returns: nothing.
        Mutates: `declared`, `declared_names`; the ledger (NAMES_FRESH).
        Fails:   never.
        Errors:  E3011, E3012 (X exits; for E3012 anything but A is a ValueError), E5003. With no
                 CES engine, a ValueError for either name error.
        """
        _check_locked_deep(s.rhs, locked, loc, getattr(s, "line", 0))
        # E2067 follow-on: bare-name multi-assign (`name1, name2 := expr`)
        # has all names as PRE-DECLARED — no fresh declaration. Skip the
        # shadow / already-declared checks; treat all names as Form-B
        # rebind targets.
        if getattr(s, "first_is_existing", False):
            _line = getattr(s, "line", 0)
            if isinstance(s.first_name, str):
                _reject_form_b_rebind(s.first_name, _line)
            for name in s.extra_names:
                if isinstance(name, str):
                    _reject_form_b_rebind(name, _line)
            # The positive branch: every name is pre-declared, so none is new to
            # shadow anything.
            _vouch_fresh(s, "NAMES_FRESH")
            return
        # `$?` is the multi-return discard sentinel — no decl, no name
        # in scope; never conflicts with anything. Skip the shadow /
        # already-declared checks for it.
        _line = getattr(s, "line", 0)
        # The positive branch: the one name the statement declares is fresh (the
        # others are pre-declared targets), or it is the `$?` discard.
        if s.first_name == "$?" or _fresh(s.first_name, field_names, declared_names):
            _vouch_fresh(s, "NAMES_FRESH")
        if s.first_name != "$?":
            if s.first_name in field_names:
                if ces._ces:
                    if ces._ces.report_error(3011, _active_source_file, _line, 0, at=s) == "X":
                        sys.exit(1)
                else:
                    raise ValueError(f"{loc}: '{s.first_name}' shadows a class field")
            if s.first_name in declared_names:
                if ces._ces:
                    resp = ces._ces.report_error(3012, _active_source_file, _line, 0, at=s)
                    if resp == "X":
                        sys.exit(1)
                    elif resp != "A":
                        raise ValueError(
                            f"{loc}: '{s.first_name}' already declared in this or an enclosing scope"
                        )
                else:
                    raise ValueError(
                        f"{loc}: '{s.first_name}' already declared in this or an enclosing scope"
                    )
        # Form B: extra_names are pre-declared targets being assigned
        # (the first_name is a fresh declaration, exempt). Reject if any
        # extra-name is locked. `$?` discards are exempt.
        for name in s.extra_names:
            if isinstance(name, str) and name != "$?":
                _reject_form_b_rebind(name, _line)
        if s.first_name != "$?":
            declared[s.first_name] = s.first_type
            declared_names.add(s.first_name)

    # ── Dispatch ──────────────────────────────────────────────────────────────
    for stmt in body:
        match stmt:
            case VarDecl():
                _on_VarDecl(stmt)
            case ExprStmt():
                _on_ExprStmt(stmt)
            case AssignStmt():
                _on_AssignStmt(stmt)
            case SelfAssignStmt():
                _on_SelfAssignStmt(stmt)
            case ReturnStmt():
                _on_ReturnStmt(stmt)
            case IfStmt():
                _on_IfStmt(stmt)
            case WhileStmt():
                _on_WhileStmt(stmt)
            case ForStmt():
                _on_ForStmt(stmt)
            case ForInStmt():
                _on_ForInLike(stmt)
            case ForEachStmt():
                _on_ForInLike(stmt)
            case NdForEachStmt():
                _on_NdForEach(stmt)
            case LoopIterStmt():
                _on_LoopIterStmt(stmt)
            case BlockStmt():
                _on_BlockStmt(stmt)
            case SuperInitStmt():
                pass  # no move/lock checks on constructor args at this level
            case MatchStmt():
                _on_MatchStmt(stmt)
            case PanicStmt():
                _on_PanicStmt(stmt)
            case ValueMatchStmt():
                _on_ValueMatchStmt(stmt)
            case TryStmt():
                _on_TryStmt(stmt)
            case MultiReturnStmt():
                _on_MultiReturnStmt(stmt)
            case MultiAssignStmt():
                _on_MultiAssignStmt(stmt)
            case IndexedAssignStmt():
                # The calls in the index and the value run like any other, so the
                # lock check sees them.
                _check_locked_deep([stmt.target, stmt.expr], locked, loc, getattr(stmt, "line", 0))
            case _ if type(stmt).__name__ == "CStyleForStmt" and isinstance(stmt.init, VarDecl):
                # The counter `FOR (int32 i = 0; …)` is declared in the loop's scope,
                # shared with the body: shadow / redeclaration rules apply.
                _sub([stmt.init, *(stmt.body or [])])
            case _:
                # Every other statement kind — CStyleFor, DO-WHILE, REPEAT, UNTIL,
                # CONCURRENT, PARALLEL, SYNCHRONIZED, UNSAFE, WHEN IMPLEMENTS —
                # is walked through the blocks it carries, with the enclosing scope,
                # so the move, lock and shadow checks do not stop at its door.
                for _blk in statement_blocks(stmt):
                    _sub(_blk)
