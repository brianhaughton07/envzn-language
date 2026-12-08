# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/move_rhs_diagnostics.py — `:=` move RHS-shape diagnostic
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.move_rhs_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Part of the reference checker. Rejects move-
#   assignment (`:=`) whose RHS is a REFERENCE or MUTABLE REFERENCE. References
#   don't own — there is no ownership to transfer — and the compiler will not
#   insert an auto-clone here. The dev must call `->clone()` explicitly to
#   take a copy.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Walks every method / INIT / CLEANUP body — both arms of a WHEN included —
#   and checks four shapes: a `:=` `VarDecl`, a `:=` `AssignStmt` /
#   `SelfAssignStmt`, a `:=` `IndexedAssignStmt` (`arr[k] := arr[j]`), and a
#   `RETURN` of an array element from a method that returns an owned value.
#   Fires E6040 when the source is a reference: its resolved type carries
#   `is_reference` / `is_mutable_reference`, or it is a subscript read of an
#   OWNING element — `arr[i]` is a reference to a slot the array keeps owning
#   (see the element-read rule below). Every site is reported.
#
#   When the source's type is missing from the side-table the pass is silent —
#   including everything inside a WHEN arm, which expr_typing does not type by
#   design until monomorphization analyzes the concrete body.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_move_rhs(program)              — public entry
#   _walk_stmts(stmts, ...)                  — recursive statement walker
#   _walk_stmt(stmt, ...)                    — per-statement dispatch
#   _check_move_rhs(rhs, expr_types, ...)    — fires E6040 on reference RHS
# ─────────────────────────────────────────────────────────────────────────────
"""`:=` move RHS-shape diagnostic (E6040).

The rule is CONSTITUTION §Assignment Operators.

The `:=` move operator cannot transfer
ownership from a REFERENCE / MUTABLE REFERENCE RHS — references do
not own, so there is no ownership to transfer. Auto-clone is never
inserted; the dev must call `->clone()` explicitly to take a copy.

Walks every method / INIT / cleanup body, finds VarDecl(op=":=") and
AssignStmt(op=":=") nodes, and resolves the RHS type via
`program.expr_types`. Fires E6040 when the RHS's type carries
`is_reference` or `is_mutable_reference`.

Runs on every module; no `language_version` gate applies.
"""

from __future__ import annotations
from compiler.analyze.control_flow_scope import executable_bodies, index_for, statement_blocks
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.type_reading import (
    array_dims,
    head_name,
    is_dynamic_array,
    is_fixed_array,
    is_mutable_reference,
    is_ndarray,
    is_reference,
)

from typing import TYPE_CHECKING

from compiler.common import ces
from compiler.common import primitives
from compiler.common.ces import file_of
from compiler.common.ast_nodes import (
    VarDecl,
    AssignStmt,
    SelfAssignStmt,
    IndexedAssignStmt,
    IndexExpr,
    MultiIndexExpr,
    ReturnStmt,
    VarRef,
)
from compiler.common.supertype_edges import parent_key

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


def diagnose_move_rhs(program: "Program", index=None) -> None:
    """Does:    reports E6040 at every `:=` whose source is a REFERENCE or MUTABLE REFERENCE,
             an element read `arr[i]` included (a subscript yields a reference to a slot the
             array keeps owning, I.G(d)), and at an owned-value RETURN of either.
    When:    the analyzer pipeline's `move_rhs` pass (pipeline_definition); tests
             (test_reference_parsing, test_return_reference, test_obligation_applicability,
             test_ownership_proofs).
    Expects: program: the analyzed Program. index: the pipeline's node index, or None to
             build one.
    Returns: nothing.
    Mutates: the module's `_program`, which _vouch_not_from_reference reads; the verdict
             ledger (MOVE_NOT_FROM_REFERENCE).
    Fails:   a source whose type is missing from the side table is skipped silently,
             everything inside a WHEN arm included.
    Errors:  none of its own; E6040 per site through _report, which continues.

    Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and CLEANUP — comes
    off the node index. The class's type
    parameters and qualifier are in scope in all of them, a generic METHOD's on top, and a
    body that returns an owned value (a METHOD or operator) carries that into the RETURN rule.
    """
    global _program
    _program = program
    expr_types = resolved_table(program, index) or {}
    source_file = getattr(program, "source_file", "")
    tables = getattr(program, "symbols", None)
    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP — off the node index. The class's type parameters and qualifier are in scope in all of
    # them, a generic METHOD's on top, and a body that returns an owned value
    # (a METHOD or operator) carries that into the RETURN rule.
    index = index_for(program, index, source_file)
    for owner, c, body in executable_bodies(index):
        ctx = _Ctx(
            expr_types,
            source_file,
            tables,
            frozenset(getattr(c, "type_params", None) or ()),
            quals=(getattr(c, "qualifier", None),),
        )
        mtps = (getattr(owner, "type_params", None) or ()) if owner is not c else ()
        if mtps:
            ctx = ctx.with_type_params(mtps, (getattr(owner, "qualifier", None),))
        if type(owner).__name__ in ("MethodDecl", "ConversionOp"):
            ctx = ctx.with_owned_return(_returns_owned(owner))
        _walk_stmts(body, ctx)


class _Ctx:
    """What one class body's walk needs: the typing side-table, the symbol
    tables (to classify an element type), and the type parameters in scope —
    a `T` element is owning, because `T` may instantiate to a class."""

    __slots__ = ("expr_types", "source_file", "tables", "type_params", "owned_return", "quals")

    def __init__(
        self,
        expr_types,
        source_file,
        tables,
        type_params,
        owned_return: bool = False,
        quals: tuple = (),
    ):
        """Does:    holds what one body's walk needs.
        When:    diagnose_move_rhs, per body; with_type_params and with_owned_return.
        Expects: expr_types: the resolved-type table. source_file: the fallback file. tables:
                 the symbol tables, or None. type_params: the type parameter names in scope.
                 owned_return: whether the body returns an owned value. quals: the TEMPLATE
                 qualifiers in scope (class, then method).
        Returns: nothing.
        Mutates: the new instance's slots.
        Fails:   never.
        Errors:  never.

        The qualifiers decide whether a type parameter can bind an object at all (`HASH IS int32,
        int64` never does), which the return-of-a-reference rule needs.
        """
        self.expr_types = expr_types
        self.source_file = source_file
        self.tables = tables
        self.type_params = type_params
        self.owned_return = owned_return
        # The TEMPLATE qualifiers in scope (class, then method): they decide
        # whether a type parameter can bind an object at all (`HASH IS int32,
        # int64` never does), which the return-of-a-reference rule needs.
        self.quals = quals

    def with_type_params(self, extra, quals: tuple = ()) -> "_Ctx":
        """Does:    widens the context with a generic method's type parameters and qualifier.
        When:    diagnose_move_rhs, for a body whose owner declares its own type parameters.
        Expects: extra: the method's type parameter names. quals: its qualifiers.
        Returns: a new _Ctx with both added.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _Ctx(
            self.expr_types,
            self.source_file,
            self.tables,
            self.type_params | frozenset(extra),
            self.owned_return,
            self.quals + tuple(quals),
        )

    def with_owned_return(self, owned: bool) -> "_Ctx":
        """Does:    copies the context with a new owned-return flag.
        When:    diagnose_move_rhs, for a METHOD or CONVERSIONS operator body.
        Expects: owned: whether the body returns an owned value.
        Returns: a new _Ctx.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _Ctx(
            self.expr_types, self.source_file, self.tables, self.type_params, owned, self.quals
        )


def _returns_owned(m) -> bool:
    """Does:    tests whether a method's single result is an owned value.
    When:    diagnose_move_rhs, for each METHOD or CONVERSIONS operator.
    Expects: m: a MethodDecl or ConversionOp.
    Returns: True for one non-void, non-reference return; False for a REFERENCE / MUTABLE
             REFERENCE return (`Array.operator []` returns the slot itself, which is exactly
             right), a pipe or comma return (their slots are named locals, checked where they
             are bound), and no return.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(m, "extra_returns", None):
        return False
    if getattr(m, "returns_is_reference", False) or getattr(
        m, "returns_is_mutable_reference", False
    ):
        return False
    rt = getattr(m, "return_type", None)
    if rt is None or getattr(rt, "name", None) in (None, "void"):
        return False
    return not (getattr(rt, "is_reference", False) or getattr(rt, "is_mutable_reference", False))


def _walk_stmts(stmts, ctx) -> None:
    """Does:    checks every `:=` site in a statement list.
    When:    diagnose_move_rhs, per body; _walk_stmt, for each nested block.
    Expects: stmts: a statement list, or None. ctx: the body's _Ctx.
    Returns: nothing.
    Mutates: the verdict ledger, through _walk_stmt.
    Fails:   does nothing for an empty or missing list.
    Errors:  none of its own; E6040 is reported through _report.
    """
    if not stmts:
        return
    for s in stmts:
        _walk_stmt(s, ctx)


def _walk_stmt(stmt, ctx) -> None:
    """Does:    checks one statement's `:=` shape and walks its nested blocks.
    When:    _walk_stmts; itself, for a C-style FOR's counter declaration and step.
    Expects: stmt: a statement. ctx: the body's _Ctx.
    Returns: nothing.
    Mutates: the verdict ledger: MOVE_NOT_FROM_REFERENCE for a `:=` binding whose source is
             judged safe, and for every `=` / `=@` binding (nothing moved).
    Fails:   never.
    Errors:  none of its own; E6040 through _report for a `:=` VarDecl, AssignStmt,
             SelfAssignStmt or IndexedAssignStmt (`arr[k] := arr[j]`) from a reference, and
             for a RETURN of an owning element or of a named owning reference from
             a method that returns an owned value.

    Nested blocks are derived from the node's fields (statement_blocks): IF / ELSE IF / ELSE,
    WHEN IMPLEMENTS, MATCH and its NONE body, VALUE MATCH and its DEFAULT, RECOVER and
    FINALLY, loops. The hand-listed fields this replaced missed VALUE MATCH arms, NONE, and
    RECOVER arms, and named `then_body` / `stmts` / `block`, which no node has. For a RETURN
    only a NAME is checked: a computed value over references (`RETURN (a + b)`) is a fresh
    result; a blittable reference is not checked, since returning one into a plain result is
    the implicit copy I.I.vi(a.ii) allows.
    """
    line = getattr(stmt, "line", 0) or 0
    if isinstance(stmt, VarDecl) and getattr(stmt, "op", None) == ":=":
        if _check_move_rhs(stmt.init, ctx, line):
            _vouch_not_from_reference(stmt)
    if isinstance(stmt, (AssignStmt, SelfAssignStmt)) and getattr(stmt, "op", None) == ":=":
        if _check_move_rhs(stmt.expr, ctx, line):
            _vouch_not_from_reference(stmt)
    if (
        isinstance(stmt, (VarDecl, AssignStmt, SelfAssignStmt))
        and getattr(stmt, "op", None) != ":="
    ):
        # The positive branch: no `:=`, nothing moved.
        _vouch_not_from_reference(stmt)
    if isinstance(stmt, IndexedAssignStmt) and getattr(stmt, "op", None) == ":=":
        # `arr[k] := arr[j]` — the slot-to-slot move. It moves out of a slot the
        # array keeps owning and leaves it empty, which nothing tracks (reading
        # it later crashed). Same rule as any `:=` from a reference.
        _check_move_rhs(stmt.expr, ctx, line)
    if isinstance(stmt, ReturnStmt) and ctx.owned_return and stmt.expr is not None:
        # `RETURN (arr[i])` from a method that returns an owned value moves out
        # of the slot exactly as `x := arr[i]` does — it reached clang as a
        # `release()` on a const handle.
        rhs = stmt.expr
        t = resolved_of(ctx.expr_types, rhs)
        if t is not None and _is_owning_element_read(rhs, t, ctx):
            _report(
                rhs,
                ctx,
                line,
                "`RETURN (arr[i])` would move out of a slot the array still "
                "owns — return `DUPLICATE arr[i]`, return a REFERENCE, or "
                "take the element with `remove(i)`",
                situation="return_element",
            )
        elif t is not None and isinstance(rhs, VarRef) and _is_owning_reference(t, ctx):
            # `RETURN (r)` where `r` is a REFERENCE / MUTABLE REFERENCE
            # (a borrowed parameter, or a `=@` local) and the method returns an
            # owned value: the same move out of a reference as `x := r`, and it
            # reached clang. Only a NAME is checked: a computed value over
            # references (`RETURN (a + b)` on two borrowed arrays) is a fresh
            # result whose type merely inherits the operands' reference flag.
            # A blittable reference is not checked — returning
            # one into a plain result is the implicit copy I.I.vi(a.ii) allows.
            _report(
                rhs,
                ctx,
                line,
                "a REFERENCE does not own what it names, so RETURN cannot "
                "hand it over — return `DUPLICATE` of it, or declare the "
                "result a REFERENCE",
                situation="return_reference",
            )
    # Recurse into every nested statement block, derived from the node's fields:
    # IF / ELSE IF / ELSE, WHEN IMPLEMENTS, MATCH and its NONE body,
    # VALUE MATCH and its DEFAULT, RECOVER and FINALLY, loops. The hand-listed
    # fields this replaces missed VALUE MATCH arms, NONE, and RECOVER arms, and
    # named `then_body` / `stmts` / `block`, which no node has.
    if type(stmt).__name__ == "CStyleForStmt":
        # The counter's declaration and the step are statements too.
        for part in (stmt.init, stmt.step):
            if part is not None:
                _walk_stmt(part, ctx)
    for block in statement_blocks(stmt):
        _walk_stmts(block, ctx)


def _is_owning_reference(t, ctx) -> bool:
    """Does:    tests whether a value is a REFERENCE / MUTABLE REFERENCE of a non-blittable
             type.
    When:    _walk_stmt, for a RETURN of a name from an owned-value method.
    Expects: t: the value's resolved type. ctx: the body's _Ctx.
    Returns: True when param_modes.param_kind puts the type in OWNING_KINDS; False for a
             non-reference, or when there are no symbol tables.
    Mutates: nothing.
    Fails:   returns False when the symbol tables are missing.
    Errors:  never.

    It uses the one classifier the parameter modes use, so this rule and theirs cannot
    disagree about what owns.
    """
    if not (is_reference(t) or is_mutable_reference(t)):
        return False
    if ctx.tables is None:
        return False
    from compiler.analyze.param_modes import param_kind, OWNING_KINDS

    return param_kind(t, ctx.type_params, ctx.tables, ctx.quals) in OWNING_KINDS


def _check_move_rhs(rhs, ctx, line) -> bool:
    """Does:    reports E6040 when a `:=` source is a reference: a REFERENCE / MUTABLE
             REFERENCE typed expression, or a subscript read of an owning element.
    When:    _walk_stmt, for each `:=` site.
    Expects: rhs: the source expression, or None. ctx: the body's _Ctx. line: the
             statement's line.
    Returns: True when it judged the source (its type resolved) and found it is not a
             reference; False when it reported, or could not judge.
    Mutates: nothing.
    Fails:   returns False, reporting nothing, for None or an untyped source.
    Errors:  none of its own; E6040 through _report.
    """
    if rhs is None:
        return False
    t = resolved_of(ctx.expr_types, rhs)
    if t is None:
        return False  # can't determine — skip conservatively
    if is_reference(t) or is_mutable_reference(t):
        _report(rhs, ctx, line, None)
        return False
    if _is_owning_element_read(rhs, t, ctx):
        _report(
            rhs,
            ctx,
            line,
            "`arr[i]` is a reference to an element the array still owns — "
            "copy it with `DUPLICATE arr[i]`, borrow it with `=@`, take it "
            "out with `remove(i)`, or move it within an `Array` with "
            "`swap(i, j)` / `replace(i, v)`",
            situation="element_read",
        )
        return False
    return True


# The program under analysis, for the proof a binding vouches.
_program = None


def _vouch_not_from_reference(stmt) -> None:
    """Does:    vouches MOVE_NOT_FROM_REFERENCE for a binding that moves nothing out of a
             reference.
    When:    _walk_stmt.
    Expects: stmt: a VarDecl, AssignStmt or SelfAssignStmt.
    Returns: nothing.
    Mutates: the ledger of the program diagnose_move_rhs set in `_program`.
    Fails:   does nothing when no ledger is open, the node has no entry, or it does not owe
             the obligation.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import MOVE_NOT_FROM_REFERENCE
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(MOVE_NOT_FROM_REFERENCE.name):
        vouch(_program, stmt, MOVE_NOT_FROM_REFERENCE, "move_rhs")


def _report(rhs, ctx, line, detail, situation=None) -> None:
    """Does:    reports E6040 at one reference-shaped `:=` or RETURN source.
    When:    _check_move_rhs and _walk_stmt.
    Expects: rhs: the source expression. ctx: the body's _Ctx. line: the statement's line.
             detail: the per-site line, or None. situation: the catalog situation key, or None.
    Returns: nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  E6040; the RecoverableError is caught so every site is reported, and SystemExit
             at the --max-errors cap propagates. With no CES engine (a bare unit-test run), a
             ValueError naming E6040.
    """
    if not ces._ces:
        # No CES (a bare unit-test run of this pass): the only channel left is
        # the exception, as before the per-site reporting below existed.
        raise ValueError(
            f"line {line}: `:=` cannot transfer ownership from a "
            f"REFERENCE or MUTABLE REFERENCE — references don't own. "
            f"Use `DUPLICATE` for an explicit copy. See E6040."
        )
    from compiler.common.ces import RecoverableError

    try:
        # `rhs` is the reference-shaped source of the `:=`. Every site is
        # reported (not just the first), so one build names them all.
        ces._ces.report_error(
            6040,
            file_of(rhs) or ctx.source_file,
            line,
            getattr(rhs, "col", 0) or 0,
            detail=detail,
            situation=situation,
            at=rhs,
        )
    except RecoverableError:
        pass


# ── the element-read rule ────────────────────────────────────────────────────
#
# A subscript does not hand over what it indexes. The array keeps owning the
# slot; `arr[i]` is a REFERENCE to it — `Array[T]` already declares exactly that
# (`operator [] RETURNS MUTABLE REFERENCE T`), and a native `T[]` / `T[N]` /
# `T[N+]` / `T[R,C]` element is the same place. So `x := arr[i]` is a move from
# a reference, which I.G(d) makes a compile error. It used to compile, in two
# different wrong ways: a native array silently DEEP-CLONED the element (the
# emitter's `_subscript_deep_copy`), and `arr[k] := arr[j]` MOVED it and left a
# null slot that a later read dereferenced.
#
# Only an OWNING element is a move: a class, an interface, a type parameter
# (which may instantiate to a class), or a VALUE CLASS that is not byte-copyable
# (it holds owning fields). A primitive, enum, struct or byte-copyable value
# class element is a value, and `x = arr[i]` / `x := arr[i]` copies it as before.
# That is the same set `_subscript_deep_copy` cloned — the sites that were
# silently cloned are exactly the sites that now have to say what they mean.


def _is_owning_element_read(rhs, t, ctx) -> bool:
    """Does:    tests whether an expression reads an owning element out of a subscript.
    When:    _check_move_rhs and _walk_stmt.
    Expects: rhs: the expression. t: its resolved type. ctx: the body's _Ctx.
    Returns: True when the subscript yields a reference and the element type owns.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not _subscript_yields_reference(rhs, ctx):
        return False
    return _is_owning_element(t, ctx)


def _subscript_yields_reference(rhs, ctx) -> bool:
    """Does:    tests whether a subscript yields a reference to a slot the container keeps.
    When:    _is_owning_element_read.
    Expects: rhs: an expression. ctx: the body's _Ctx.
    Returns: True for an N-D cell, and for a subscript of a native array (borrowed or not) or
             an N-D array, or of a class whose `operator []` returns a reference; False for
             any other expression or an untyped object.
    Mutates: nothing.
    Fails:   returns False when the object's type is unknown.
    Errors:  never.
    """
    if isinstance(rhs, MultiIndexExpr):
        return True  # a dense N-D cell is always a place
    if not isinstance(rhs, IndexExpr):
        return False
    rt = resolved_of(ctx.expr_types, rhs.obj)
    if rt is None:
        return False
    # A borrowed array (`REFERENCE T[] a`) indexes to the same place; its
    # reference flags ride alongside the shape flags, so no unwrapping is needed.
    if is_dynamic_array(rt) or (array_dims(rt) if is_fixed_array(rt) else None) or is_ndarray(rt):
        return True
    return _class_index_returns_reference(head_name(rt), ctx)


def _class_index_returns_reference(name, ctx, _depth: int = 0) -> bool:
    """Does:    tests whether a class's `operator []` is declared to return a reference,
             searching up its EXTENDS chain.
    When:    _subscript_yields_reference; itself, for the parent class.
    Expects: name: a class name. ctx: the body's _Ctx. _depth: the recursion depth.
    Returns: True for `Array[T]` and everything that EXTENDS it. False when the class or its
             operator is not found, and for a dictionary, whose `operator []` returns `V` by
             value (it duplicates internally), so `x := d[key]` stays legal.
    Mutates: nothing.
    Fails:   returns False with no symbol tables, past depth 16, or for an unknown class.
    Errors:  never.
    """
    tables = ctx.tables
    if not name or tables is None or _depth > 16:
        return False
    decl = tables.lookup_class(name)
    if decl is None:
        return False
    for m in getattr(decl, "methods", None) or []:
        if getattr(m, "name", None) == "__op_index__":
            return bool(
                getattr(m, "returns_is_reference", False)
                or getattr(m, "returns_is_mutable_reference", False)
                or getattr(getattr(m, "return_type", None), "is_reference", False)
                or getattr(getattr(m, "return_type", None), "is_mutable_reference", False)
            )
    parent = parent_key(decl, tables)
    if not parent:
        return False
    return _class_index_returns_reference(parent, ctx, _depth + 1)


def _head(name: str) -> str:
    # An EXTENDS edge may still carry type arguments (`Array<T>` — the
    # C++ spelling — or `Array[T]`); the operator lives on the head.
    """Does:    strips the type arguments from an EXTENDS edge: `Array<T>` / `Array[T]` ->
             `Array`.
    When:    no caller in this module or elsewhere; other modules keep their own `_head`.
    Expects: name: a type name.
    Returns: the head name, trimmed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An edge may still carry type arguments, in the C++ spelling or Envzn's; the
    operator lives on the head.
    """
    for mark in ("<", "["):
        cut = name.find(mark)
        if cut != -1:
            name = name[:cut]
    return name.strip()


def _is_owning_element(t, ctx) -> bool:
    """Does:    tests whether an element type owns, so reading it out of a slot is a move.
    When:    _is_owning_element_read.
    Expects: t: the element's resolved type. ctx: the body's _Ctx.
    Returns: True for a type parameter in scope, a class, an interface, or a VALUE CLASS
             that is not byte-copyable. False for an array, a primitive, a value-class-backed
             primitive, an enum, a STRUCT, a byte-copyable VALUE CLASS, or an unknown name.
    Mutates: nothing.
    Fails:   returns False with no symbol tables.
    Errors:  never.

    A VALUE CLASS holding owning fields (`CollisionNode[K, V, HASH]`) is moved field by
    field, and the moved-from slot keeps empty handles a later read dereferences. Unknown
    copyability (a generic over its parameters) counts as owning, unless the TEMPLATE
    qualifier forces every parameter BLITTABLE (`Pair[T]` with `T IS BLITTABLE`, enforced by
    E2110-E2114): then `back := pairs[1]` is a copy.
    """
    if is_dynamic_array(t) or is_fixed_array(t) or is_ndarray(t):
        return False  # an array-of-arrays cell: not in scope here
    name = head_name(t)
    if not name or name == "?":
        return False
    if name in ctx.type_params:
        return True
    if primitives.is_primitive(name) or primitives.is_value_class_backed(name):
        return False
    tables = ctx.tables
    if tables is None:
        return False
    if tables.is_enum(name) or tables.is_struct(name):
        return False
    decl = tables.lookup_class(name)
    if decl is not None:
        if not getattr(decl, "is_value_class", False):
            return True
        # A VALUE CLASS is a plain value only when it is byte-copyable. One that
        # holds owning fields (`CollisionNode[K, V, HASH]`, whose K and V may be
        # heap handles) is moved field-by-field, and the moved-from slot keeps
        # empty handles a later read dereferences — the same hole as a class
        # slot. Copyability UNKNOWN (a generic over its parameters) is treated
        # as owning: the instantiation may well be.
        verdict = (getattr(tables, "blit_verdicts", None) or {}).get(name)
        if verdict is not None and verdict[0] is True:
            return False
        # A generic value class whose TEMPLATE qualifier forces EVERY parameter
        # BLITTABLE (`Pair[T]` with `T IS BLITTABLE`) is byte-copyable at every
        # instantiation — the analyzer enforces the qualifier (E2110-E2114) — even
        # though its declaration-level verdict is UNKNOWN. Same predicate the
        # blittability pass and build_ir use; `back := pairs[1]` is a copy.
        from compiler.common.ast_nodes import qualifier_forces_all_blittable

        if qualifier_forces_all_blittable(
            getattr(decl, "qualifier", None), getattr(decl, "type_params", None) or []
        ):
            return False
        return True
    return tables.is_interface(name)
