# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/move_analysis.py — CFG-aware move-out tracking
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.move_analysis
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Control-flow-aware move-out tracking (it replaced a linear
#   `_validate_move_outs` walk). Tracks per-branch
#   move state and merges at IF / MATCH / WHILE / FOR / TRY join points,
#   so a name moved on one branch but not the other is flagged as
#   "possibly moved" rather than mis-classified as "definitely moved" or
#   silently allowed. Closes L-9 part 1.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   Public entry: `analyze_program(program)`. Walks every method / INIT
#   body, threading a `MoveState` (definitely-moved + possibly-moved
#   maps, plus an `owning_locals` map of class-typed locals in scope)
#   through each statement.
#
#   At each `:=` site, the RHS expression's source name is added to
#   `state.moved`; any later read fires the "moved out via `:=`"
#   diagnostic (same shape as the linear walk). At each join point
#   `merge_branch_states` computes the merged state — intersection for
#   definitely-moved (a name is definitely moved only if every reaching
#   branch moved it), union-minus-intersection for possibly-moved.
#
#   Loop handling is conservative: body moves become `possibly_moved` at
#   the loop tail (the body may execute zero or many times). The merge
#   keeps the analysis sound without requiring a fixed-point iteration.
#
#   L-9 parts 2 + 3 (arg-pass and RETURN as semantic moves) were dropped
#   from V1 — class-typed params emit as `const T&`, so `f(c); use c`
#   doesn't consume `c`. The `append(c)` kernel-idiom MOVE is handled
#   by the analyzer's iterator-lock machinery, not here.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `MoveState.copy()` deep-copies the maps at branch entry; `merge`
#   produces a single state at the branch's join point.
#   `owning_locals` tracks class-typed locals declared in the current
#   scope; used by the move-RHS rejection logic to gate diagnostics to
#   the right kind of source.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   class MoveState                            — per-walk-point state
#     copy()                                   — shallow clone for branching
#   merge_branch_states(branch_states, owning_locals) — join-point merge
#   analyze_program(program)                   — public entry
#   _walk_block(stmts, state, class_decl, …)
#   _walk_stmt(stmt, state, class_decl, …)
#   _check_reads(expr, state, class_decl, method_name, stmt)
#   _iter_var_refs(obj)                        — recursive VarRef walker
#   _is_class_type(t, class_names)
#   _reject_disallowed_move_rhs(class_decl, method_name, rhs, …)
# ─────────────────────────────────────────────────────────────────────────────
"""CFG-aware move-out tracking.

A control-flow-aware analysis that merges per-branch state at join points.

Per-branch poison merging:

  IF cond {
      y := x        // moves x on truthy
  } ELSE {
      use x         // reads x — fine on this path; a LINEAR walk false-rejects
  }
  use x             // possibly moved — rejected for the right reason
                    // ("possibly moved on truthy branch"), not the wrong
                    // one ("definitely moved").

Arg-pass and RETURN are not semantic moves in V1 — class-typed parameters emit
as `const T&` (pass-by-const-reference), so `f(c); use c` does NOT
consume `c`. Only `:=` produces a move; `append(c)` is the one
exception (kernel-idiom move into collection), and that's already
handled by the analyzer's iterator-lock machinery. This pass therefore
focuses entirely on branch-aware tracking.

The analyser walks every statement, applies the move rules at `:=` sites
(through `_reject_disallowed_move_rhs`), and merges state at IF / MATCH /
WHILE / FOR / TRY join points. A moved read and a possibly-moved read each
have their own diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from compiler.analyze.control_flow_scope import (
    executable_bodies,
    expression_children,
    index_for,
    member_name,
    owner_params,
)
from compiler.common.ast_node_index import group_by_node
from compiler.common import ces
from compiler.common.ces import file_of
from compiler.common.ast_nodes import qualifier_param_admits_owning
from compiler.common.ast_nodes import (
    VarRef,
    VarDecl,
    AssignStmt,
    SelfAssignStmt,
    IndexedAssignStmt,
    IfStmt,
    WhileStmt,
    ForStmt,
    ForInStmt,
    ForEachStmt,
    MatchStmt,
    TryStmt,
    LoopIterStmt,
    CStyleForStmt,
    ReturnStmt,
    MultiReturnStmt,
    PanicStmt,
    BreakStmt,
    ContStmt,
    FieldAccess,
    SelfRef,
    MethodCallExpr,
    CreateExpr,
    IndexExpr,
    RepeatStmt,
    UntilStmt,
    DoWhileStmt,
    NdForEachStmt,
    ValueMatchStmt,
    StatusLit,
    TypeRef,
    WhenImplementsStmt,
    BlockStmt,
    SynchronizedStmt,
    UnsafeStmt,
    ConcurrentStmt,
    ParallelStmt,
    MultiAssignStmt,
    EmptyLit,
    NoneLit,
)

if TYPE_CHECKING:
    from compiler.common.ast_nodes import Program


@dataclass
class MoveState:
    """Per-method-body state at a particular point in the walk.

    `moved` — names that are *definitely* poisoned on every reaching
    control-flow path. Read of a moved name is rejected with the
    "moved out via `:=`" diagnostic (same shape as the linear walk).

    `possibly_moved` — names poisoned on at least one but not every
    reaching path. Read of a possibly-moved name is rejected with a
    distinct diagnostic that names the divergent branch.

    `owning_locals` — names of currently-tracked owning class-typed
    locals + parameters. Drives the "is this `:=` source a tracked
    owning local?" check.

    The state is mutated in-place inside straight-line walks and
    branched via `.copy()` at IF / MATCH / loop entries. Merge at
    join points is via `merge_branch_states`.
    """

    moved: dict[str, str] = field(default_factory=dict)
    possibly_moved: dict[str, str] = field(default_factory=dict)
    owning_locals: dict = field(default_factory=dict)
    # EVERY local's declared TypeRef, class-typed or not.
    # `owning_locals` is narrower — class handles, and growable
    # array LOCALS too (`b := a` moves the array and poisons `a`); never array
    # parameters, whose ABI is a borrow.
    # The owning-parameter path needs arrays too, so it reads this map and
    # filters with `_is_owning_type` rather than reusing the narrower one.
    local_types: dict = field(default_factory=dict)
    # BORROWER local name -> the owned local it borrows from. A class
    # with a REFERENCE data field (StringView.source) holds a pointer into
    # another value's storage, so it is only as alive as that value. The move
    # checker poisoned the source and said nothing about the borrower, which
    # then read through a moved-from object at run time.
    borrows: dict[str, str] = field(default_factory=dict)
    # A `=@` local's declared type (an invalidating call through it needs
    # the receiver's class), and the array element it was bound to, when that is
    # `.arr[i]` with a bare local index: invalidating the referent invalidates
    # that slot, which must then leave the array in the same method.
    ref_types: dict = field(default_factory=dict)
    ref_into: dict[str, str] = field(default_factory=dict)

    def copy(self) -> "MoveState":
        """Does:    copies the state for a branch: every map is cloned one level deep (the TypeRefs
                 inside are shared).
        When:    _walk_stmt, at every IF / MATCH / loop / TRY / arm entry.
        Expects: nothing.
        Returns: a new MoveState with copies of moved, possibly_moved, owning_locals,
                 local_types, borrows, ref_types and ref_into.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return MoveState(
            moved=dict(self.moved),
            possibly_moved=dict(self.possibly_moved),
            owning_locals=dict(self.owning_locals),
            local_types=dict(self.local_types),
            borrows=dict(self.borrows),
            ref_types=dict(self.ref_types),
            ref_into=dict(self.ref_into),
        )


def merge_branch_states(branch_states: list[MoveState], owning_locals: dict) -> MoveState:
    """Does:    computes the MoveState at a join point. Definitely moved: a name in EVERY
             branch's `moved`. Possibly moved: a name in ANY branch's moved or possibly_moved,
             minus the definitely moved.
    When:    _walk_stmt, after IF, MATCH, TRY, VALUE MATCH and WHEN IMPLEMENTS arms.
             verify/ownership_flow ports the same lattice.
    Expects: branch_states: the states of the branches that reach the join. owning_locals:
             the entry state's (locals declared inside a branch do not survive it; parser
             scoping handles that).
    Returns: the merged state. Borrow edges, `=@` types and element bindings are STRUCTURAL,
             not flow-poison, so they are unioned where `moved` intersects. `local_types` is
             not carried (empty); the callers keep only `moved` and `possibly_moved`. For no
             branches, an empty state with `owning_locals`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not branch_states:
        return MoveState(moved={}, possibly_moved={}, owning_locals=dict(owning_locals))

    # Definitely moved = intersection of branch moveds.
    moved_keys = set(branch_states[0].moved.keys())
    for s in branch_states[1:]:
        moved_keys &= set(s.moved.keys())
    moved = {k: branch_states[0].moved.get(k, "moved on every branch") for k in moved_keys}

    # Possibly moved = union of all branch moved + possibly_moved,
    # minus definitely-moved.
    possibly_keys: set[str] = set()
    for s in branch_states:
        possibly_keys |= set(s.moved.keys())
        possibly_keys |= set(s.possibly_moved.keys())
    possibly_keys -= moved_keys
    possibly = {k: "possibly moved on some branch" for k in possibly_keys}

    # Borrow edges are STRUCTURAL, not flow-poison: a branch that created one
    # tells us where that borrower points, and a borrower declared inside a
    # branch does not outlive it (parser scoping). So union, where `moved`
    # intersects.
    merged_borrows: dict = {}
    merged_ref_types: dict = {}
    merged_ref_into: dict = {}
    for s in branch_states:
        merged_borrows.update(s.borrows)
        merged_ref_types.update(s.ref_types)
        merged_ref_into.update(s.ref_into)
    return MoveState(
        moved=moved,
        possibly_moved=possibly,
        owning_locals=dict(owning_locals),
        borrows=merged_borrows,
        ref_types=merged_ref_types,
        ref_into=merged_ref_into,
    )


# ── Public entry ─────────────────────────────────────────────────────────

# The owning-parameter table for the module being analyzed, set once at
# `analyze_program` entry and read by `_consume_move_args` on the inner
# recursive walk. Module-level rather than threaded, for the reason the
# neighbouring analyzer records about its own lock map: the consumer sits deep
# in a recursion whose signature would otherwise ripple through ~15 call sites.
# `analyze_program` is invoked once per module build, so there is no re-entrancy.
_move_params: "dict[tuple[str, str, int, int], bool]" = {}
# The positions `_collect_move_params` recorded False only because two overloads of
# one arity disagree — not known to be non-owning.
_ambiguous_positions: "set[tuple[str, str, int, int]]" = set()

# Classes that hold a REFERENCE data field, i.e. whose instances
# BORROW storage they do not own. Same lifetime as `_move_params`: rebuilt at
# each `analyze_program` entry, read by the walk below.
_borrower_classes: "set[str]" = set()


def _collect_borrower_classes(program) -> "set[str]":
    """Does:    collects every class with at least one REFERENCE data field, local and dependency
             alike. `StringView` (`PRIVATE REFERENCE char32[] source`) is the
             motivating member; the rule is structural, so a developer's own borrowing class
             is tracked on the same terms.
    When:    analyze_program, at entry.
    Expects: program: the Program, with its symbols tables.
    Returns: the class names as a set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: "set[str]" = set()

    def _scan(decls) -> None:
        """Does:    adds each declaration with a REFERENCE field to the result set.
        When:    _collect_borrower_classes, over the program's and the tables' classes.
        Expects: decls: class declarations, or None.
        Returns: nothing.
        Mutates: the enclosing result set.
        Fails:   never.
        Errors:  never.
        """
        for c in decls or ():
            if any(getattr(f, "is_reference", False) for f in (getattr(c, "fields", None) or [])):
                out.add(getattr(c, "name", ""))

    _scan(getattr(program, "classes", None))
    _syms = getattr(program, "symbols", None)
    _sc = getattr(_syms, "classes", None) if _syms is not None else None
    if _sc is not None:
        _scan(list(_sc.values()))
    out.discard("")
    return out


def _borrow_source(init, state: "MoveState") -> "str | None":
    """Does:    finds the local a borrower is constructed FROM: the receiver of
             `src->view(0,5)`, or the first local argument of `CREATE StringView(chars, 0, 5)`
             that does not land on an owning INIT parameter.
    When:    _walk_stmt, for a borrower-class VarDecl or a rebinding `=` / `=@`.
    Expects: init: the initializer or assigned value. state: the MoveState.
    Returns: the local's name; None when it cannot be resolved: an unresolved source binds
             nothing.
    Mutates: nothing.
    Fails:   returns None when unresolved.
    Errors:  never.

    An owning argument is TRANSFERRED, not borrowed: the constructor now OWNS it.
    `ByteBufferIterator` proves the distinction: it declares a REFERENCE field and so is a
    borrower class, but its OWNING `INIT(binary[])` takes a local snapshot precisely so the
    referent lives as long as the iterator. Binding that argument would
    accuse the kernel's own fix for the neighbouring dangle.
    """
    if isinstance(init, MethodCallExpr):
        obj = getattr(init, "obj", None)
        if isinstance(obj, VarRef) and obj.name in state.local_types:
            return obj.name
        return None
    if isinstance(init, CreateExpr):
        # A owning argument is TRANSFERRED, not borrowed — the constructor now
        # OWNS it, so it creates no borrow edge. `ByteBufferIterator` is the
        # case that proves the distinction: it declares a REFERENCE field and
        # so is a borrower class, but its OWNING `INIT(binary[])` takes a
        # local snapshot precisely so the referent lives as long as the
        # iterator. Binding that argument would accuse
        # the kernel's own fix for the neighbouring dangle.
        cname = getattr(init, "class_name", "") or ""
        args = list(getattr(init, "args", None) or [])
        for i, a in enumerate(args):
            if _move_params.get((cname, "INIT", len(args), i)):
                continue
            if isinstance(a, VarRef) and a.name in state.local_types:
                return a.name
    return None


def _iter_calls(obj):
    """Does:    yields every MethodCallExpr and CreateExpr inside an AST value, nested ones
             included: an argument may itself be a call whose own arguments are moved.
    When:    _consume_move_args, _invalidating_calls and _discharges.
    Expects: obj: any AST value.
    Returns: a generator of the calls, outer before inner.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    if isinstance(obj, (MethodCallExpr, CreateExpr)):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_calls(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_calls(getattr(obj, f.name))


def _receiver_class(call, state: "MoveState", class_decl=None) -> "str | None":
    """Does:    names the class a method call dispatches on: the enclosing class for a bare
             sibling call (`.take(a)`) or a SELF receiver, a non-array owning local's class,
             or a NAMESPACE or PRIMITIVE member reached by name (`Sorter.what[T](x)`,
             `opaque[T]->wrap(x)`).
    When:    _consume_move_args.
    Expects: call: the MethodCallExpr. state: the MoveState. class_decl: the enclosing class,
             or None.
    Returns: the class name; None when it cannot be resolved.
    Mutates: nothing.
    Fails:   returns None: deliberately conservative, an unresolved receiver poisons NOTHING.
    Errors:  never.

    Under-approximating misses some real moves; over-approximating poisons an argument that
    was never consumed, which rejects correct code. Between a gap and a false accusation, the
    gap is the safer default, and the queued universal call-site checker closes it properly.
    Resolving only VarRef receivers would miss every self-call (tests/test_passes.py covers
    it). An ARRAY local's
    TypeRef names its ELEMENT; its methods are the substrate's, never the element class's.
    """
    obj = getattr(call, "obj", None)
    # A BARE SIBLING CALL — `.take(a)` — dispatches on the enclosing class.
    # Its receiver is absent or a SelfRef, not a VarRef, so resolving only
    # VarRef receivers missed every self-call: the shape kernel code is full of.
    # tests/test_passes.py covers it.
    if obj is None or isinstance(obj, SelfRef):
        return getattr(class_decl, "name", None)
    if isinstance(obj, VarRef):
        t = state.owning_locals.get(obj.name)
        # An ARRAY local's TypeRef names its ELEMENT (`String` for `String[]`);
        # its methods are the substrate's, never the element class's.
        if t is not None and not _is_array_local_type(t):
            return getattr(t, "name", None)
        if obj.name not in state.local_types and any(k[0] == obj.name for k in _move_params):
            # A NAMESPACE or PRIMITIVE member, reached by name (`Sorter.what[T](x)`,
            # and `opaque[T]->wrap(x)` once routed to the instance its host holds):
            # no local of that name, so the name is the owner.
            return obj.name
    return None


def _consume_move_args(expr, state: "MoveState", class_names: set, class_decl=None) -> None:
    """Does:    poisons every argument that lands on an owning parameter: a bare owning
             local is moved, an owning field read is moved out, and a subscript at an owning
             position is refused.
    When:    _walk_stmt, for every expression of a statement and every condition, iterable
             and range, strictly AFTER the read-check of the same statement.
    Expects: expr: the expression. state: the MoveState. class_names: the known class names.
             class_decl: the enclosing class, or None.
    Returns: nothing.
    Mutates: state.moved (and possibly_moved, through _poison_field_move); the verdict
             ledger (SUBSCRIPT_NOT_REMOVAL, outside the dry pass).
    Fails:   does nothing with no owning-parameter table; skips an unresolved receiver, an
             argument that is an expression, and a local whose type owns nothing.
    Errors:  E3043 for a subscript at an owning position, fatal, so the build fails; with no
             CES engine, a ValueError.

    The order matters: `sink->append(a)` both READS `a` and consumes it; checking reads first
    lets that call be legal, and it is the next read of `a` that is rejected. A subscript is
    refused HERE rather than left to the emitter, which would reach clang with "copying
    parameter of type 'const _ev_unique<DynamicString>'", an internal handle type at a
    location the developer never wrote; `remove(index)` is what moves an element out.
    """
    if expr is None or not _move_params:
        return
    for call in _iter_calls(expr):
        args = getattr(call, "args", None) or []
        arity = len(args)
        cname: "str | None"
        if isinstance(call, CreateExpr):
            cname = call.class_name or ""
            member = "INIT"
        else:
            cname = _receiver_class(call, state, class_decl)
            member = getattr(call, "method", "")
        if not cname:
            continue
        # SUBSCRIPT_NOT_REMOVAL's positive branch: every
        # subscript argument lands on a parameter the map knows does not own. An
        # ambiguous overload position (also False) and a member the map does not
        # know under this class (an inherited one) decide nothing.
        if (
            all(
                (cname, member, arity, i) in _move_params
                and _move_params[(cname, member, arity, i)] is False
                and (cname, member, arity, i) not in _ambiguous_positions
                for i, arg in enumerate(args)
                if isinstance(arg, IndexExpr)
            )
            and isinstance(call, MethodCallExpr)
            and _exit_record is None
        ):
            _vouch_claim(call, "SUBSCRIPT_NOT_REMOVAL")
        for i, arg in enumerate(args):
            # A SUBSCRIPT at a owning position is a mistake, not a move.
            # `sink->append(arr[0])` asks to take an element out of `arr` while
            # leaving `arr.length` still counting it — a hole. Taking an element
            # out is what `remove(index)` is for: it returns the element moved
            # out through a pipe-XOR and shifts the remainder down.
            #
            # Rejected HERE rather than left to the emitter. Without this the
            # emit reaches clang, which answers with "copying parameter of type
            # 'const _ev_unique<DynamicString>'" — an internal handle type, at a
            # location the developer never wrote. The analyzer must not admit
            # what the emitter cannot lower.
            if isinstance(arg, IndexExpr) and _move_params.get((cname, member, arity, i)):
                if ces._ces:
                    _root = getattr(getattr(arg, "obj", None), "name", None)
                    _src = getattr(class_decl, "source_file", "") or ""
                    _line = getattr(arg, "line", 0) or 0
                    ces._ces.report_fatal(
                        3043,
                        _src,
                        _line,
                        0,
                        at=arg,
                        detail=(
                            f"`{_root}[…]` is a slot, not a value you own; "
                            f"`{_root}->remove(index)` moves the element out"
                            if _root
                            else "a subscript is a slot, not a value you own; "
                            "`remove(index)` moves the element out"
                        ),
                    )
                raise ValueError("a subscript cannot be moved from — use remove(index)")
            if _move_params.get((cname, member, arity, i)) and isinstance(arg, FieldAccess):
                _poison_field_move(
                    arg,
                    state,
                    class_names,
                    f"moved out by `{cname}"
                    f"{'(...)' if member == 'INIT' else '->' + member + '(...)'}`, "
                    f"whose parameter {i} owns its argument",
                )
                continue
            if not isinstance(arg, VarRef):
                continue
            if not _move_params.get((cname, member, arity, i)):
                continue
            if not _is_owning_type(state.local_types.get(arg.name), class_names):
                continue
            state.moved.setdefault(
                arg.name,
                f"moved by `{cname}"
                f"{'(...)' if member == 'INIT' else '->' + member + '(...)'}` "
                f"— parameter {i} owns its argument (a plain parameter takes "
                f"ownership; pass `DUPLICATE {arg.name}` to keep yours)",
            )


def _collect_move_params(program) -> "dict[tuple[str, str, int, int], bool]":
    """Does:    maps `(class name, member name, ARITY, param index)` -> True for every parameter
             that owns, across the program AND its dependency and kernel classes,
             constructors included under the member name "INIT".
    When:    analyze_program, at entry.
    Expects: program: the Program, with its symbols tables.
    Returns: the map. A position where two overloads of one arity disagree is recorded False.
    Mutates: the module set `_ambiguous_positions`, adding each such position.
    Fails:   never; an ambiguous position poisons nothing.
    Errors:  never.

    Two defects a simpler collector would have are avoided. KEYED BY
    CLASS: a `(method_name, index)` key would make any class's `append` at index 0 poison
    every class's, and since every INIT is named "INIT", one owning constructor would poison
    every constructor. INCLUDES CONSTRUCTORS: not `c.methods` only.

    `owns` and `is_reference` are separate flags, so a REFERENCE parameter is never
    collected; REFERENCE is the family-wide text/binary constructor default, so most array
    parameters in the kernel are borrows.

    ARITY IS IN THE KEY. `StringIterator` has INIT#0 (arity 3, REFERENCE source, start,
    length) and INIT#1 (arity 1, an owned snapshot); without arity
    `CREATE StringIterator(src, 0, len)` would poison a borrowed argument. Arity is sound but
    not complete: `DynamicString.append(String)` and `append(DynamicString)` share a key, so
    that position is False (benchmarks/s03_string was once rejected this way); only the
    argument's type could decide it, which is the queued universal call-site checker's job.
    """
    out: "dict[tuple[str, str, int, int], bool]" = {}

    def _add(class_name: str, member_name: str, member) -> None:
        """Does:    records each parameter of one member under its (class, member, arity, index)
                 key, marking a position ambiguous when overloads of one arity disagree.
        When:    _scan, for each method, INIT and extra INIT.
        Expects: class_name: the class. member_name: the method's name or "INIT". member: the
                 declaration.
        Returns: nothing.
        Mutates: the result map and `_ambiguous_positions`.
        Fails:   never.
        Errors:  never.
        """
        params = getattr(member, "params", []) or []
        arity = len(params)
        for i, p in enumerate(params):
            key = (class_name, member_name, arity, i)
            moves = bool(getattr(p, "owns", False))
            if key in out and out[key] != moves:
                # AMBIGUOUS — two overloads of the same arity disagree about
                # this position, so arity cannot tell them apart and only the
                # argument's TYPE can. Record False: an unresolvable position
                # poisons NOTHING.
                #
                # Not hypothetical, and the corpus found it where the design
                # said it would not exist. `DynamicString` declares BOTH
                # `append(String s)` and `append(DynamicString d)` — same
                # arity, same index, one a move and one not. Keyed on arity
                # alone, `hay->append(line)` with a String argument hits the
                # owning entry and is falsely accused; benchmarks/s03_string was
                # rejected exactly this way.
                #
                # Under-approximating misses a real move. Over-approximating
                # rejects correct code. Between the two, the miss is the only
                # safe default — and closing it properly is signature matching,
                # which is the queued universal call-site checker's job.
                out[key] = False
                _ambiguous_positions.add(key)
                continue
            if moves or key not in out:
                out[key] = moves

    def _scan(classes) -> None:
        """Does:    records every method and constructor of each named class.
        When:    _collect_move_params, over the program's and the tables' classes.
        Expects: classes: class declarations, or None.
        Returns: nothing.
        Mutates: the result map, through _add.
        Fails:   skips a class with no name.
        Errors:  never.
        """
        for c in classes or ():
            cname = getattr(c, "name", None)
            if not cname:
                continue
            for m in getattr(c, "methods", []) or []:
                _add(cname, getattr(m, "name", ""), m)
            init = getattr(c, "init", None)
            if init is not None:
                _add(cname, "INIT", init)
            for extra in getattr(c, "extra_inits", []) or []:
                _add(cname, "INIT", extra)

    _scan(getattr(program, "classes", []))
    syms = getattr(program, "symbols", None)
    if syms is not None and getattr(syms, "classes", None):
        _scan(list(syms.classes.values()))
    return out


# The program under analysis, for the proofs a read vouches.
_program = None


def analyze_program(program: "Program", index=None) -> None:
    """Does:    checks every executable body (METHOD, INIT, extra INIT, CONVERSIONS operator,
             CLEANUP) for use-after-move, possibly-moved reads, borrowers outliving their
             source, and always-present fields read or left moved out.
    When:    the analyzer pipeline's moves_cfg pass (pipeline_definition imports it as
             analyze_moves_cfg).
    Expects: program: the Program, with its symbols tables. index: the node index, or None
             (built then).
    Returns: nothing.
    Mutates: the module tables (`_program`, `_move_params`, `_ambiguous_positions`,
             `_borrower_classes`, `_class_decls`, `_emptied_fields`, `_field_reads`,
             `_effects`, `_writes`), rebuilt per call so a second module in the same process
             cannot inherit the first's; `is_move` on each moving site; the verdict ledger.
    Fails:   in the dry pre-pass, a body that raises is ignored (it fails loudly in the real
             pass); the pre-pass stops after 8 rounds even if not settled.
    Errors:  E3010, E3024, E3026, E3043, E3047 and E3025 from the walk, each fatal, so the
             build fails; a ValueError for each with no CES engine.

    Invalidation effects: a DRY pass, with CES detached and nothing reported, records
    which of its own fields each body leaves moved out on some exit, and which it writes on
    every path; a method that invalidates by calling another needs the callee's effect first,
    so the pass repeats until the tables stop changing.
    """
    global _program
    _program = program
    class_names = {c.name for c in program.classes}
    # Also include classes from dep programs so cross-module class-typed
    # locals are tracked correctly.
    # `Program.symbols` is declared `object | None` ON PURPOSE — naming its
    # real type would make the parse-phase AST depend on `analyze.symbols`, a
    # layering violation. So the narrowing happens here, at the use.
    _syms = getattr(program, "symbols", None)
    _sym_classes = getattr(_syms, "classes", None) if _syms is not None else None
    if _sym_classes is not None:
        class_names |= set(_sym_classes.keys())
    # The owning-parameter table for this module. Rebuilt per call
    # so a second module in the same process cannot inherit the first's.
    global _move_params, _borrower_classes, _effects, _field_reads
    global _class_decls, _exit_record, _cur_body
    _ambiguous_positions.clear()
    _move_params = _collect_move_params(program)
    _borrower_classes = _collect_borrower_classes(program)
    _class_decls = {}
    if _sym_classes is not None:
        _class_decls.update({_base_name(c) or k: c for k, c in _sym_classes.items()})
    _class_decls.update({c.name: c for c in program.classes})
    global _emptied_fields
    _emptied_fields = _collect_emptied_fields(program.classes)

    # Every executable body — METHOD, INIT, extra INIT, CONVERSIONS operator and
    # CLEANUP.
    index = index_for(program, index, getattr(program, "source_file", "") or "")
    bodies: list = []
    for c, members in group_by_node(executable_bodies(index), key=lambda b: b[1]):
        owning_fields = {
            f.name: f
            for f in c.fields
            if not getattr(f, "is_reference", False) and not getattr(f, "foreign_cpp_type", None)
        }
        ref_fields = {f.name for f in c.fields if getattr(f, "is_reference", False)}

        for owner, _cls, mbody in members:
            mname = member_name(c, owner)
            bodies.append((owner, c, mname, mbody, owner_params(owner), ref_fields, owning_fields))

    # Invalidation effects. A DRY pass (nothing reported) records which of
    # its own fields each body leaves moved out on some exit; a method that
    # invalidates by calling another needs the callee's effect first, so the
    # pass repeats until the table stops changing.
    global _writes, _seed_moved
    _field_reads = _collect_field_reads(index, class_names)
    _effects = {}
    _writes = {}
    _saved_ces = ces._ces
    try:
        ces._ces = None
        for _round in range(8):
            fresh: dict = {}
            fresh_w: dict = {}
            for owner, c, mname, mbody, mparams, ref_fields, owning_fields in bodies:
                if mname in ("INIT", "CLEANUP"):
                    continue
                k = (c.name, mname)
                # (1) what it leaves moved out, from a whole object
                _exit_record = []
                _seed_moved = frozenset()
                try:
                    _walk_body(
                        owner, c, mname, mbody, mparams, class_names, ref_fields, owning_fields
                    )
                except Exception:
                    pass  # a body that fails here fails loudly below
                left = set().union(*_exit_record) if _exit_record else set()
                if left:
                    fresh[k] = frozenset(fresh.get(k, frozenset()) | left)
                # (2) what it writes on every path, from an object with every
                #     always-present field moved out
                own = frozenset(
                    f.name
                    for f in getattr(c, "fields", None) or []
                    if _field_is_owning(c, f.name, class_names)
                )
                if own:
                    _exit_record = []
                    _seed_moved = own
                    try:
                        _walk_body(
                            owner, c, mname, mbody, mparams, class_names, ref_fields, owning_fields
                        )
                        still = set().union(*_exit_record) if _exit_record else set(own)
                        wrote = own - still
                    except Exception:
                        wrote = frozenset()
                    if wrote:
                        fresh_w[k] = frozenset(wrote) & fresh_w.get(k, frozenset(wrote))
            _exit_record = None
            _seed_moved = frozenset()
            if fresh == _effects and fresh_w == _writes:
                break
            _effects, _writes = fresh, fresh_w
    finally:
        _exit_record = None
        _seed_moved = frozenset()
        ces._ces = _saved_ces

    for owner, c, mname, mbody, mparams, ref_fields, owning_fields in bodies:
        _walk_body(owner, c, mname, mbody, mparams, class_names, ref_fields, owning_fields)
    _cur_body = None


def _walk_body(owner, c, mname, mbody, mparams, class_names, ref_fields, owning_fields) -> None:
    """Does:    walks one executable body from its parameters to its end (the end is an exit
             too, unless every path returned already), then vouches FIELDS_RESTORED_AT_EXIT
             when no exit left a field moved out, or the method is one no other module can
             call (INTERNAL / PRIVATE) and leaves only whole fields moved: that is its
             recorded effect, which every caller in the module is held to (E3026), as
             `HashBucket.removeEntry` is to `takeOut`.
    When:    analyze_program, in the dry pre-pass and the real pass.
    Expects: owner: the method, INIT, operator or CLEANUP. c: its class. mname: its member
             name. mbody: its statements. mparams: its parameters. class_names: the known class
             names. ref_fields, owning_fields: the class's REFERENCE and owning fields.
    Returns: nothing.
    Mutates: `_cur_body`, `_exit_dirty`, `_exit_elements`; the verdict ledger (real pass,
             methods only).
    Fails:   never quietly.
    Errors:  whatever the walk reports.
    """
    global _cur_body
    _cur_body = (owner, c, mname)
    state = MoveState()
    for p in mparams:
        if (
            _is_class_type(p.type, class_names)
            or _is_interface_type(p.type)
            or _is_move_only_value(p.type)
        ):
            state.owning_locals[p.name] = p.type
        # Every parameter's declared type, class-typed or not — the
        # consumption path filters with `_is_owning_type` and needs
        # arrays too. Recording only VarDecls missed PARAMETERS
        # entirely, so `run(Foo a) { .take(a) }` poisoned nothing.
        state.local_types[p.name] = p.type
    for f in _seed_moved:
        state.moved["." + f] = "seeded"
    global _exit_dirty, _exit_elements
    _exit_dirty = False
    _exit_elements = False
    _walk_block(mbody, state, c, mname, class_names, ref_fields, owning_fields)
    if not _block_diverges(mbody):
        _at_exit(state, None)
    # The positive branch: no exit of the body left a field
    # (or a field's element) moved out or possibly moved out — or the method is one
    # no other module can call (INTERNAL / PRIVATE) and leaves only whole fields
    # moved: that is its recorded effect (`_effects`), and every caller, all in this
    # module, is held to it (E3026), as `HashBucket.removeEntry` is to `takeOut`.
    hidden = (
        getattr(c, "is_internal", False)
        or getattr(owner, "is_internal", False)
        or getattr(owner, "is_private", False)
    )
    restored = not _exit_dirty or (
        hidden and not _exit_elements and mname not in ("INIT", "CLEANUP")
    )
    if (
        _exit_record is None
        and restored
        and _program is not None
        and type(owner).__name__ == "MethodDecl"
    ):
        ledger = getattr(_program, "verdict_ledger", None)
        if ledger is not None and ledger.entry_of(owner).owes("FIELDS_RESTORED_AT_EXIT"):
            from compiler.analyze.acceptance.obligations import FIELDS_RESTORED_AT_EXIT
            from compiler.analyze.acceptance.proof import vouch

            vouch(_program, owner, FIELDS_RESTORED_AT_EXIT, "moves_cfg")


# ── Field paths: a moved-out field is legal, a READ before the next WRITE is
#    not (E3026) ─────────────────────────────────────────────────────────────
#
# A field is tracked in the same `moved` / `possibly_moved` maps as a local,
# under a key no local can spell:
#
#     ".f"          a field of the object the body runs on
#     "x.f"         a field of the local `x`
#     ".arr[i]"     the element of the array field `.arr` at the local index `i`
#
# Moving out of an always-present field used to be refused outright (E3026, a
# blanket rule written when a field could be declared Optional). A move is now
# legal; what is refused is reading the field before it is written again. When
# a method ENDS with one of its own fields still moved out, that set is the
# method's *invalidation effect*: a caller that runs it has an invalidated
# receiver it may write, overwrite, remove or drop — never read. An invalidated
# array ELEMENT must leave the array (`remove(i)`) or be overwritten in the
# same method, because a later reader of the array cannot be checked by index.

# `(class name, method name)` -> the fields a call leaves moved out. Computed by
# a dry pre-pass to a fixpoint (a method may invalidate by calling another).
_effects: "dict[tuple[str, str], frozenset]" = {}
# `(class name, method name)` -> the always-present fields a call WRITES on every
# path out of it. A sibling call that refills a field makes it whole again.
_writes: "dict[tuple[str, str], frozenset]" = {}
# Dry pass only: fields to seed as moved out when a body starts (to learn which
# of them every exit has written).
_seed_moved: "frozenset" = frozenset()
# `(class name, method name)` -> every field of its own object a body may READ,
# transitively through bare sibling calls. A sibling call is a read of exactly
# these fields, not of the whole object.
_field_reads: "dict[tuple[str, str], frozenset]" = {}
# class name -> ClassDecl, local and dependency classes alike.
_class_decls: "dict[str, object]" = {}
# Set while the dry pre-pass runs: exits are RECORDED into this list rather than
# checked, and no diagnostic is reported.
_exit_record: "list | None" = None
# The executable body being walked: (owner node, class decl, member name).
_cur_body: "tuple | None" = None
# Set when an exit of the current body leaves a field moved out.
_exit_dirty = False
# Set when an exit of the current body leaves a field's ELEMENT moved out (never legal).
_exit_elements = False


def _base_name(t) -> str:
    """Does:    strips a TypeRef's name to its last `::` segment.
    When:    analyze_program, _field_is_owning, _field_key, _invalidating_calls.
    Expects: t: a TypeRef, a declaration, or None.
    Returns: the bare name; "" when there is none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (getattr(t, "name", "") or "").split("::")[-1]


# An ALWAYS-PRESENT field is one no reader has to prove present:
#   - its type has no EMPTY state at all — `String`, `ByteBuffer` (I.D.vii), or a
#     type parameter some instantiation binds to a handle; or
#   - it is class-typed and its own class never assigns it `EMPTY` — INIT must
#     assign it (I.E(e.i)), so by the class's own contract it is never absent.
# A class field the class DOES set to `EMPTY` (`PoolSlot.socket`) is EMPTY-able:
# moving out of it leaves it EMPTY, which is a state its readers already test.
_ALWAYS_PRESENT = frozenset({"String", "ByteBuffer"})
# class name -> the fields that class assigns `EMPTY` somewhere.
_emptied_fields: "dict[str, frozenset]" = {}


def _scan_emptied(o, hit: set) -> None:
    """Does:    adds to `hit` every own field a `.f = EMPTY` under `o` assigns.
    When:    _collect_emptied_fields, and itself recursively.
    Expects: o: any AST value. hit: the set to fill.
    Returns: nothing.
    Mutates: `hit`.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    if (
        isinstance(o, SelfAssignStmt)
        and not (o.chain or [])
        and isinstance(o.expr, (EmptyLit, NoneLit))
    ):
        hit.add(o.field)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return
    if isinstance(o, (list, tuple)):
        for i in o:
            _scan_emptied(i, hit)
    elif is_dataclass(o):
        for f in dc_fields(o):
            _scan_emptied(getattr(o, f.name), hit)


def _collect_emptied_fields(classes) -> "dict[str, frozenset]":
    """Does:    maps each class to the fields it assigns EMPTY somewhere (INITs, methods,
             CLEANUP): those fields are EMPTY-able, so moving out of one is a state its readers
             already test.
    When:    analyze_program, at entry.
    Expects: classes: the program's class declarations.
    Returns: {class name: frozenset of field names}.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: dict = {}
    for c in classes:
        hit: set = set()
        _scan_emptied(
            [
                getattr(c, "init", None),
                getattr(c, "extra_inits", None),
                getattr(c, "methods", None),
                getattr(c, "cleanup", None),
            ],
            hit,
        )
        out[getattr(c, "name", "")] = frozenset(hit)
    return out


def _field_is_owning(cls, fname: str, class_names: set) -> bool:
    """Does:    tests whether `cls.fname` is an ALWAYS-PRESENT field that a `:=` moves: a String
             or ByteBuffer (no EMPTY state, I.D.vii), a type parameter some instantiation
             binds to a handle, or a class-typed field its class never assigns EMPTY (INIT
             must assign it, I.E(e.i)).
    When:    analyze_program's dry pass, _field_key.
    Expects: cls: the class declaration, or None. fname: the field. class_names: the known
             class names.
    Returns: True for such a field; False for a REFERENCE, FOREIGN, CONSTANT or array field,
             a primitive-only type parameter (a bit copy), an EMPTY-able field, or no field.
    Mutates: nothing.
    Fails:   returns False when the class or field is unknown.
    Errors:  never.
    """
    if cls is None:
        return False
    for f in getattr(cls, "fields", None) or []:
        if f.name != fname:
            continue
        if (
            getattr(f, "is_reference", False)
            or getattr(f, "foreign_cpp_type", None)
            or getattr(f, "is_constant", False)
        ):
            return False
        t = f.type
        if (
            getattr(t, "is_array", False)
            or getattr(t, "fixed_dims", None)
            or getattr(t, "is_ndarray", False)
        ):
            return False
        if getattr(t, "name", None) in (getattr(cls, "type_params", None) or []):
            # Only a parameter some instantiation binds to a handle moves; a
            # `HASH IS int32, uint64, …` parameter is always a bit copy.
            return qualifier_param_admits_owning(getattr(cls, "qualifier", None), t.name)
        if _base_name(t) in _ALWAYS_PRESENT:
            return True
        return _is_class_type(t, class_names) and fname not in _emptied_fields.get(
            getattr(cls, "name", ""), ()
        )
    return False


def _is_own_field(name: str, state: "MoveState") -> bool:
    """Does:    tests whether a BARE name is a field of the body's own object rather than a local
             or parameter (`valid = FALSE` reads and writes `.valid`).
    When:    _field_read_paths and _walk_stmt.
    Expects: name: the bare name. state: the MoveState.
    Returns: True for such a field; False outside a body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if _cur_body is None or name in state.local_types or name in state.owning_locals:
        return False
    cls = _cur_body[1]
    return any(f.name == name for f in getattr(cls, "fields", None) or [])


def _field_key(expr, state: "MoveState", class_names: set) -> "str | None":
    """Does:    gives the tracked key of an owning field read by `expr`: `.f` for SELF's field,
             `x.f` for a local's.
    When:    _poison_field_move.
    Expects: expr: an expression. state: the MoveState. class_names: the known class names.
    Returns: the key; None for a non-owning field or any other expression. A BARE field name
             (`cmd := compilerSetting`) is lowered as a copy, never a move, so it moves nothing.
    Mutates: nothing.
    Fails:   returns None in those cases.
    Errors:  never.
    """
    cls = _cur_body[1] if _cur_body is not None else None
    if isinstance(expr, FieldAccess):
        obj = expr.obj
        if isinstance(obj, SelfRef) or obj is None:
            return "." + expr.field if _field_is_owning(cls, expr.field, class_names) else None
        if isinstance(obj, VarRef):
            t = state.local_types.get(obj.name) or state.owning_locals.get(obj.name)
            ocls = _class_decls.get(_base_name(t)) if t is not None else None
            if _field_is_owning(ocls, expr.field, class_names):
                return f"{obj.name}.{expr.field}"
        return None
    # A BARE field name (`cmd := compilerSetting`) is lowered as a copy —
    # `_ev_duplicate(compilerSetting)` — never a move, so it moves nothing out.
    return None


def _poison_field_move(expr, state: "MoveState", class_names: set, how: str) -> None:
    """Does:    marks an owning field moved out: `x := .f`, `ret := .f`, or `.f` handed to an
             owning parameter. Legal; its next READ is not, until it is written.
    When:    _consume_move_args and _walk_stmt, at every `:=` and owning argument.
    Expects: expr: the moved expression. state: the MoveState. class_names: the known class
             names. how: the reason, for the diagnostic.
    Returns: nothing.
    Mutates: state.moved and state.possibly_moved.
    Fails:   does nothing when `expr` reads no owning field.
    Errors:  never.
    """
    key = _field_key(expr, state, class_names)
    if key is not None:
        state.moved[key] = how
        state.possibly_moved.pop(key, None)


def _unpoison(state: "MoveState", prefix: str) -> None:
    """Does:    makes `prefix` (a field, a local or an element) whole again after a write, and
             every path under it too.
    When:    _walk_stmt, for writes and redeclarations; _invalidating_calls, for a sibling
             call that refills fields.
    Expects: state: the MoveState. prefix: the written key.
    Returns: nothing.
    Mutates: state.moved and state.possibly_moved.
    Fails:   never.
    Errors:  never.
    """
    for m in (state.moved, state.possibly_moved):
        for k in [
            k for k in m if k == prefix or k.startswith(prefix + ".") or k.startswith(prefix + "[")
        ]:
            m.pop(k, None)


def _element_key(expr) -> "str | None":
    """Does:    gives the key of `.arr[i]` with a bare local index: the only element shape
             trackable.
    When:    _walk_stmt, for `=@` bindings and element writes.
    Expects: expr: an expression.
    Returns: `.arr[i]`; None for any other shape.
    Mutates: nothing.
    Fails:   returns None for other shapes.
    Errors:  never.
    """
    if (
        isinstance(expr, IndexExpr)
        and isinstance(expr.obj, FieldAccess)
        and isinstance(expr.obj.obj, (SelfRef, type(None)))
        and isinstance(expr.index, VarRef)
    ):
        return f".{expr.obj.field}[{expr.index.name}]"
    return None


def _poisoned(state: "MoveState", key: str) -> "tuple[str, bool, str] | None":
    """Does:    tests whether `key`, or anything inside it, is moved out.
    When:    _check_field_reads.
    Expects: state: the MoveState. key: a tracked key.
    Returns: (why, definite, the moved key) for the first match, definitely moved first;
             None when nothing is.
    Mutates: nothing.
    Fails:   returns None when nothing matches.
    Errors:  never.
    """
    for m, definite in ((state.moved, True), (state.possibly_moved, False)):
        for k, why in m.items():
            if k == key or k.startswith(key + ".") or k.startswith(key + "["):
                return why, definite, k
    return None


def _field_read_paths(expr, state: "MoveState", skip: set):
    """Does:    yields `(key, node)` for every field-path READ in `expr`: `.f`, `x.f`, every
             prefix of a chain (`.head.next`), a bare own field, a whole local (`x*`, which
             reads every field of it), and `(".", call)` for a bare sibling call, which reads
             that sibling's own field set.
    When:    _check_field_reads.
    Expects: expr: an expression. state: the MoveState. skip: node ids to leave out (a slot
             written, an array a `remove(i)` discharges).
    Returns: a generator of pairs.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    if expr is None or getattr(expr, "nid", None) in skip:
        return
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, (SelfRef, type(None))):
        yield "." + expr.field, expr
        return
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, VarRef):
        yield f"{expr.obj.name}.{expr.field}", expr
        return
    if isinstance(expr, FieldAccess) and isinstance(expr.obj, FieldAccess):
        # `.head.next`: the whole path is read, and so is every field above it.
        path, root = [expr.field], expr.obj
        while isinstance(root, FieldAccess):
            path.append(root.field)
            if not isinstance(root.obj, FieldAccess):
                break
            root = root.obj
        base = (
            ""
            if isinstance(root.obj, (SelfRef, type(None)))
            else root.obj.name
            if isinstance(root.obj, VarRef)
            else None
        )
        if base is not None:
            yield base + "." + ".".join(reversed(path)), expr
        yield from _field_read_paths(expr.obj, state, skip)
        return
    if isinstance(expr, VarRef):
        if _is_own_field(expr.name, state):
            yield "." + expr.name, expr
        else:
            yield expr.name + "*", expr  # the whole local: reads every field of it
        return
    if isinstance(expr, MethodCallExpr) and isinstance(expr.obj, (SelfRef, type(None))):
        yield ".", expr
    if isinstance(expr, (str, int, float, bool)):
        return
    if isinstance(expr, (list, tuple)):
        for item in expr:
            yield from _field_read_paths(item, state, skip)
    elif is_dataclass(expr):
        for f in dc_fields(expr):
            yield from _field_read_paths(getattr(expr, f.name), state, skip)


def _report_field(code_detail: str, node, stmt, class_decl, method_name: str) -> None:
    """Does:    reports E3026, one code for every way an always-present field is used while
             moved out: read before rewritten, left invalidated where no caller can see it,
             or left invalidated in a slot of an array.
    When:    _check_field_reads, _at_exit and _walk_stmt.
    Expects: code_detail: the detail line. node: the node to span. stmt: the enclosing
             statement, or None. class_decl: the class. method_name: the member.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing in the dry pre-pass, which records exits and judges nothing.
    Errors:  E3026, fatal, so the build fails; with no CES engine, a ValueError (§I.I).
    """
    if _exit_record is not None:
        return  # dry pass: record exits, judge nothing
    if ces._ces:
        src, line = _diag_pos(node, stmt, class_decl)
        ces._ces.report_fatal(
            3026,
            file_of(node) or src,
            line,
            getattr(node, "col", 0) or 0,
            at=node,
            detail=code_detail,
        )
    raise ValueError(
        f"class '{getattr(class_decl, 'name', '?')}' / {method_name}: "
        f"{code_detail}. A field moved out with `:=` may be written again, or "
        f"its object removed or dropped; it may not be read until it is "
        f"written. See ENVZN_CONSTITUTION.md §I.I."
    )


def _check_field_reads(
    expr, state: "MoveState", class_decl, method_name: str, stmt=None, skip: "set | None" = None
) -> None:
    """Does:    the read half of the field rule: reports a read of a field, a path under it, or a
             whole local while something in it is moved out, and a sibling call that reads a
             moved-out field.
    When:    _check_reads, first.
    Expects: expr: the expression read. state: the MoveState. class_decl: the class.
             method_name: the member. stmt: the enclosing statement, or None. skip: node ids
             to leave out, or None.
    Returns: nothing.
    Mutates: the verdict ledger: FIELD_NOT_MOVED_OUT on reads proven clean.
    Fails:   with nothing moved out, vouches every field read in `expr` and returns.
    Errors:  E3026, through _report_field.
    """
    if expr is None:
        return
    if not (state.moved or state.possibly_moved):
        # The positive branch: nothing is moved out at this
        # point, so no field read in `expr` reads a moved-out field.
        _vouch_field_reads(expr)
        return
    for key, node in _field_read_paths(expr, state, skip or set()):
        if key == ".":
            cname = getattr(class_decl, "name", "")
            for f in sorted(_field_reads.get((cname, node.method), frozenset())):
                hit = _poisoned(state, "." + f)
                if hit is not None:
                    _report_field(
                        f"`{node.method}()` reads `.{f}`, which "
                        f"{'' if hit[1] else 'possibly '}was {hit[0]}",
                        node,
                        stmt,
                        class_decl,
                        method_name,
                    )
            continue
        if key.endswith("*"):
            # A whole-local read. The local ITSELF moved is E3010's, below;
            # this is only the case of a field of it moved out.
            base = key[:-1]
            hit = None
            for m, definite in ((state.moved, True), (state.possibly_moved, False)):
                for k, why in m.items():
                    if k.startswith(base + ".") or k.startswith(base + "["):
                        hit = hit or (why, definite, k)
            if hit is not None:
                _report_field(
                    f"`{base}` is read whole while its field `{hit[2]}` is "
                    f"{'' if hit[1] else 'possibly '}moved out — it was {hit[0]}",
                    node,
                    stmt,
                    class_decl,
                    method_name,
                )
            continue
        hit = _poisoned(state, key)
        if hit is None and isinstance(node, FieldAccess):
            _vouch_field_reads(node, whole=False)
        if hit is not None:
            shown, inner = key.lstrip("."), hit[2].lstrip(".")
            what = "it" if inner == shown else f"`{inner}`"
            _report_field(
                f"`{shown}` is read while {what} is "
                f"{'' if hit[1] else 'possibly '}moved out — it was {hit[0]}",
                node,
                stmt,
                class_decl,
                method_name,
            )


def _vouch_field_reads(expr, whole: bool = True) -> None:
    """Does:    vouches FIELD_NOT_MOVED_OUT for a field read, or for every field read inside an
             expression.
    When:    _check_field_reads, _walk_stmt.
    Expects: expr: a FieldAccess or an expression. whole: False to vouch `expr` itself only.
    Returns: nothing.
    Mutates: the verdict ledger, through vouch.
    Fails:   does nothing with no ledger open.
    Errors:  never.
    """
    from compiler.analyze.acceptance.obligations import FIELD_NOT_MOVED_OUT
    from compiler.analyze.acceptance.proof import vouch

    if not whole:
        vouch(_program, expr, FIELD_NOT_MOVED_OUT, "moves_cfg")
        return
    for node in _iter_field_accesses(expr):
        vouch(_program, node, FIELD_NOT_MOVED_OUT, "moves_cfg")


def _iter_field_accesses(obj):
    """Does:    yields every FieldAccess inside any AST value.
    When:    _vouch_field_reads.
    Expects: obj: any AST value.
    Returns: a generator of FieldAccess nodes.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    if isinstance(obj, FieldAccess):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_field_accesses(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_field_accesses(getattr(obj, f.name))


def _invalidating_calls(expr, state: "MoveState", class_decl) -> None:
    """Does:    applies the recorded effects of the calls in `expr`: a sibling call refills the
             fields it always writes and moves out the fields it leaves moved out; a call on
             a local invalidates the local (and the array element it was bound to by `=@`); a
             call on an own field invalidates that field.
    When:    _walk_stmt, after the consume step, for every expression and condition.
    Expects: expr: the expression. state: the MoveState. class_decl: the enclosing class.
    Returns: nothing.
    Mutates: state.moved and state.possibly_moved.
    Fails:   does nothing while no effects or writes are recorded.
    Errors:  never.
    """
    if not (_effects or _writes):
        return
    for call in _iter_calls(expr):
        if not isinstance(call, MethodCallExpr):
            continue
        obj = call.obj
        if isinstance(obj, (SelfRef, type(None))):
            _k = (getattr(class_decl, "name", ""), call.method)
            for f in _writes.get(_k, ()):
                _unpoison(state, "." + f)
            eff = _effects.get(_k)
            for f in eff or ():
                state.moved["." + f] = f"moved out by `{call.method}()`"
            continue
        if isinstance(obj, VarRef):
            t = (
                state.local_types.get(obj.name)
                or state.owning_locals.get(obj.name)
                or state.ref_types.get(obj.name)
            )
            eff = _effects.get((_base_name(t), call.method)) if t is not None else None
            if eff:
                why = (
                    f"invalidated by `{obj.name}->{call.method}()`, which "
                    f"moves out {', '.join('.' + f for f in sorted(eff))}"
                )
                state.moved[obj.name] = why
                slot = state.ref_into.get(obj.name)
                if slot is not None:
                    state.moved[slot] = why
            continue
        if isinstance(obj, FieldAccess) and isinstance(obj.obj, (SelfRef, type(None))):
            ocls = None
            for f in getattr(class_decl, "fields", None) or []:
                if f.name == obj.field:
                    ocls = _base_name(f.type)
            eff = _effects.get((ocls or "", call.method))
            if eff:
                state.moved["." + obj.field] = f"invalidated by `.{obj.field}->{call.method}()`"


def _discharges(expr, state: "MoveState") -> set:
    """Does:    finds `.arr->remove(i)` calls that take an invalidated element out of the array,
             the one read of `.arr` a poisoned slot allows, and clears that slot.
    When:    _walk_stmt, before the read-checks of a straight-line statement.
    Expects: expr: the expression. state: the MoveState.
    Returns: the node ids of the `.arr` receivers to skip in the read-check.
    Mutates: state.moved and state.possibly_moved.
    Fails:   returns an empty set when there is none.
    Errors:  never.
    """
    out: set = set()
    for call in _iter_calls(expr):
        if (
            isinstance(call, MethodCallExpr)
            and call.method == "remove"
            and isinstance(call.obj, FieldAccess)
            and isinstance(call.obj.obj, (SelfRef, type(None)))
            and len(call.args or []) == 1
            and isinstance(call.args[0], VarRef)
        ):
            key = f".{call.obj.field}[{call.args[0].name}]"
            if key in state.moved or key in state.possibly_moved:
                state.moved.pop(key, None)
                state.possibly_moved.pop(key, None)
                out.add(call.obj.nid)
    return out


def _at_exit(state: "MoveState", stmt) -> None:
    """Does:    handles a path leaving the body: in the dry pre-pass records the own fields left
             moved out; in the real pass marks the body dirty and refuses an element left
             invalidated, an INIT leaving a field moved out, and a visible method leaving one
             (a caller in another module cannot see that).
    When:    _walk_body, at a body's end; _walk_stmt, at every RETURN.
    Expects: state: the MoveState. stmt: the RETURN, or None at the body's end.
    Returns: nothing.
    Mutates: the dry-pass record, or `_exit_dirty` and `_exit_elements`.
    Fails:   does nothing outside a body; an INTERNAL or PRIVATE method may leave whole fields
             moved out (its recorded effect).
    Errors:  E3026, through _report_field.
    """
    if _cur_body is None:
        return
    owner, cls, mname = _cur_body
    keys = set(state.moved) | set(state.possibly_moved)
    if _exit_record is not None:
        _exit_record.append(
            {k[1:] for k in keys if k.startswith(".") and "." not in k[1:] and "[" not in k}
        )
        return
    global _exit_dirty, _exit_elements
    if any(k.startswith(".") for k in keys):
        _exit_dirty = True
    if any(k.startswith(".") and "[" in k for k in keys):
        _exit_elements = True
    node = stmt if stmt is not None else owner
    for k in sorted(keys):
        if "[" in k and k.startswith("."):
            _report_field(
                f"the element `{k[1:]}` leaves `{mname}` invalidated — "
                f"`{k[1:].split('[')[0]}->remove("
                f"{k.split('[')[1].rstrip(']')})` or a write to the slot "
                f"must come first",
                node,
                stmt,
                cls,
                mname,
            )
    own = {k for k in keys if k.startswith(".") and "[" not in k}
    if own and mname == "INIT":
        _report_field(
            f"INIT leaves {', '.join(sorted(own))} moved out — a new object must be whole",
            node,
            stmt,
            cls,
            mname,
        )
    if own and mname not in ("INIT", "CLEANUP"):
        visible = not (
            getattr(cls, "is_internal", False)
            or getattr(owner, "is_internal", False)
            or getattr(owner, "is_private", False)
        )
        if visible:
            _report_field(
                f"`{mname}` leaves {', '.join(sorted(own))} moved out, "
                f"and a caller in another module cannot see that — "
                f"declare it INTERNAL or PRIVATE",
                node,
                stmt,
                cls,
                mname,
            )


def _outlives_body(key: str, entry_names: set) -> bool:
    """Does:    tests whether a loop body's poison survives the body: a name that existed before
             it, and every field path, whose object outlives any block.
    When:    _walk_stmt, for the loop second pass and the outward merge.
    Expects: key: a moved key. entry_names: the locals in scope at loop entry.
    Returns: True when it survives.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if key in entry_names or key.startswith("."):
        return True
    return key.split(".", 1)[0] in entry_names and "." in key


def _scan_own_reads(o, fnames: set, seen: set, sib: set) -> None:
    """Does:    collects the own fields read under `o` and the bare sibling methods it calls.
    When:    _collect_field_reads, and itself recursively.
    Expects: o: any AST value. fnames: the class's field names. seen: the set of fields read.
             sib: the set of sibling methods called.
    Returns: nothing.
    Mutates: `seen` and `sib`.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    if isinstance(o, FieldAccess) and isinstance(o.obj, (SelfRef, type(None))):
        seen.add(o.field)
    elif isinstance(o, VarRef) and o.name in fnames:
        seen.add(o.name)
    if isinstance(o, MethodCallExpr) and isinstance(o.obj, (SelfRef, type(None))):
        sib.add(o.method)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return
    if isinstance(o, (list, tuple)):
        for i in o:
            _scan_own_reads(i, fnames, seen, sib)
    elif is_dataclass(o):
        for f in dc_fields(o):
            _scan_own_reads(getattr(o, f.name), fnames, seen, sib)


def _collect_field_reads(index, class_names: set) -> "dict[tuple[str, str], frozenset]":
    """Does:    builds each body's own-field read set, closed over bare sibling calls.
    When:    analyze_program, before the dry pre-pass.
    Expects: index: the node index. class_names: the known class names (unused).
    Returns: {(class name, member name): frozenset of field names}.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    direct: dict = {}
    calls: dict = {}
    for owner, cls, body in executable_bodies(index):
        key = (cls.name, member_name(cls, owner))
        fnames = {f.name for f in getattr(cls, "fields", None) or []}
        seen: set = set()
        sib: set = set()
        _scan_own_reads(body, fnames, seen, sib)
        direct[key] = direct.get(key, set()) | seen
        calls[key] = calls.get(key, set()) | sib
    changed = True
    while changed:
        changed = False
        for key, sibs in calls.items():
            for s in sibs:
                extra = direct.get((key[0], s), set()) - direct[key]
                if extra:
                    direct[key] |= extra
                    changed = True
    return {k: frozenset(v) for k, v in direct.items()}


# ── Statement walker ─────────────────────────────────────────────────────


def _walk_block(
    stmts: "list | None",
    state: MoveState,
    class_decl,
    method_name: str,
    class_names: set,
    ref_fields: set,
    owning_fields: dict,
) -> None:
    """Does:    walks a straight-line block, threading `state` through each statement.
    When:    _walk_body and _walk_stmt, for every body.
    Expects: stmts: the statements, or None. state: the MoveState. class_decl: the class.
             method_name: the member. class_names: the known class names. ref_fields,
             owning_fields: the class's REFERENCE and owning fields.
    Returns: nothing.
    Mutates: `state`, and what _walk_stmt mutates.
    Fails:   never.
    Errors:  whatever _walk_stmt reports.
    """
    for stmt in stmts or ():
        _walk_stmt(stmt, state, class_decl, method_name, class_names, ref_fields, owning_fields)


def _consume_move_rhs(stmt, expr, state: "MoveState", target_desc: str) -> None:
    """Does:    poisons the RHS owning local of a `:=`, whatever the LHS form
             (local, field, indexed, chained), so a later read is a use-after-move (E3010).
    When:    _walk_stmt, for a `:=` assignment, field write or element write.
    Expects: stmt: the statement. expr: its RHS. state: the MoveState. target_desc: the
             target, for the reason text.
    Returns: nothing.
    Mutates: state.moved; `stmt.is_move = True` (D1: the MOVE verdict on the site).
    Fails:   does nothing unless the RHS is a bare owning local. The owning_locals guard is
             the safety net: a `:=` whose RHS is a primitive value is never
             poisoned.
    Errors:  never.
    """
    if isinstance(expr, VarRef) and expr.name in state.owning_locals:
        state.moved[expr.name] = f"moved by `{target_desc} := {expr.name}`"
        stmt.is_move = True  # D1: record the MOVE verdict on the site


def _index_target_desc(target) -> str:
    """Does:    renders an IndexedAssignStmt target as `arr[...]` for the move diagnostic.
    When:    _walk_stmt, for an element write.
    Expects: target: the IndexExpr.
    Returns: `name[...]`; "<array element>" when the index root is not a plain VarRef (a
             nested index or a field chain).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(getattr(target, "obj", None), "name", None)
    return f"{name}[…]" if isinstance(name, str) else "<array element>"


_DIVERGING_STMTS = (ReturnStmt, MultiReturnStmt, PanicStmt, BreakStmt, ContStmt)


def _block_diverges(block) -> bool:
    """Does:    tests whether a block exits on EVERY path (RETURN, THROW, BREAK, CONTINUE), so a
             move inside it never flows past the enclosing IF / MATCH.
    When:    _walk_body and _walk_stmt, to drop diverging branches from the merge.
    Expects: block: a statement list, or None.
    Returns: True when its last statement diverges, or is an IF with ELSE / a MATCH with a
             NONE arm whose every arm diverges; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Excluding such a branch keeps `possibly_moved` precise: a `:=` move in a branch that then
    RETURNs must not leave its RHS possibly moved downstream. (This shows on
    `RedBlackTreeDictionary.alloc`, which moves `fresh` into the arena on the free-list
    branch, then RETURNs, then moves it on the fall-through: two disjoint single-move paths,
    not a use-after-move.)
    """
    if not block:
        return False
    last = block[-1]
    if isinstance(last, _DIVERGING_STMTS):
        return True
    if isinstance(last, IfStmt):
        if last.else_body is None:
            return False  # no else → a false cond falls through
        bodies = [last.if_clause.body]
        bodies += [ec.body for ec in (last.elif_clauses or [])]
        bodies.append(last.else_body)
        return all(_block_diverges(b) for b in bodies)
    if isinstance(last, MatchStmt):
        none_body = getattr(last, "none_body", None)
        if not none_body:
            return False  # no none/else arm → may fall through
        bodies = [wc.body for wc in (last.when_clauses or [])]
        bodies.append(none_body)
        return all(_block_diverges(b) for b in bodies)
    return False


def _walk_stmt(
    stmt,
    state: MoveState,
    class_decl,
    method_name: str,
    class_names: set,
    ref_fields: set,
    owning_fields: dict,
) -> None:
    """Does:    walks one statement: read-checks, consumption, effects, and the structural
             update; branches the state at IF / MATCH / TRY / VALUE MATCH / WHEN arms and
             merges at the join, walks a loop body twice (the second pass sees what the next
             iteration sees), and walks a bare block, SYNCHRONIZED, UNSAFE, CONCURRENT
             or PARALLEL body in line.
    When:    _walk_block, per statement; itself, for a C-style FOR's init.
    Expects: stmt: the statement. state: the MoveState. class_decl: the class. method_name:
             the member. class_names: the known class names. ref_fields, owning_fields: the
             class's REFERENCE and owning fields.
    Returns: nothing.
    Mutates: `state`; `is_move` on moving sites; the verdict ledger (NO_FIELD_LEFT_MOVED,
             field-move and field-read claims).
    Fails:   a diverging branch is left out of the merge; when every branch diverges, the
             state is left unchanged.
    Errors:  E3010, E3024, E3025, E3026, E3043, E3047, each fatal, so the build fails.

    Loops are conservative: the body's moves become possibly moved after the loop, but only
    for names that existed on entry (a name first seen inside the body is block-local: found
    in Networking/HttpClient.ev, where a body's `h` poisoned the next `FOR h IN`). The second
    pass seeds only DEFINITELY moved entry names, as possibly moved (the loop may run zero
    times): a conditional move on the path that ENDS the loop is never re-read, and seeding it
    rejected four correct benchmarks. A PANIC with an own field moved out is refused (the
    take_mut hazard, evir-battery t15: the RECOVER that catches it could read the field).
    """

    # ── IF / ELIF / ELSE ─────────────────────────────────────────────────
    if isinstance(stmt, IfStmt):
        # Condition is read in the outer scope (same state).
        _check_reads(stmt.if_clause.cond, state, class_decl, method_name, stmt)
        # Then consume: a call in the condition moves its arguments as one
        # in a statement does, and a subscript there is no removal (E3043).
        _consume_move_args(stmt.if_clause.cond, state, class_names, class_decl)
        _invalidating_calls(stmt.if_clause.cond, state, class_decl)
        # Each branch gets its own copy of the entry state.
        # A branch that DIVERGES (returns/throws/breaks/continues on every path)
        # never flows to the code after the IF, so its move-state is excluded from
        # the merge (else the returning free-list branch's `fresh` move
        # would make the fall-through append a false E3024). Each branch is still
        # walked for its own read-checks; only the merge contribution is dropped.
        branch_states = []
        truthy_state = state.copy()
        _walk_block(
            stmt.if_clause.body,
            truthy_state,
            class_decl,
            method_name,
            class_names,
            ref_fields,
            owning_fields,
        )
        if not _block_diverges(stmt.if_clause.body):
            branch_states.append(truthy_state)
        for ec in stmt.elif_clauses or []:
            _check_reads(ec.cond, state, class_decl, method_name, stmt)
            _consume_move_args(ec.cond, state, class_names, class_decl)
            _invalidating_calls(ec.cond, state, class_decl)
            elif_state = state.copy()
            _walk_block(
                ec.body, elif_state, class_decl, method_name, class_names, ref_fields, owning_fields
            )
            if not _block_diverges(ec.body):
                branch_states.append(elif_state)
        if stmt.else_body is not None:
            else_state = state.copy()
            _walk_block(
                stmt.else_body,
                else_state,
                class_decl,
                method_name,
                class_names,
                ref_fields,
                owning_fields,
            )
            if not _block_diverges(stmt.else_body):
                branch_states.append(else_state)
        else:
            # No-else branch is equivalent to a pass-through path.
            branch_states.append(state.copy())
        if branch_states:
            merged = merge_branch_states(branch_states, state.owning_locals)
            state.moved = merged.moved
            state.possibly_moved = merged.possibly_moved
        # else: every branch diverges → the code after the IF is unreachable;
        # leave `state` unchanged.
        return

    # ── MATCH ────────────────────────────────────────────────────────────
    if isinstance(stmt, MatchStmt):
        _check_reads(stmt.expr, state, class_decl, method_name, stmt)
        # Diverging arms excluded from the merge (see the IfStmt handler).
        branch_states = []
        for wc in stmt.when_clauses or []:
            wc_state = state.copy()
            _walk_block(
                wc.body, wc_state, class_decl, method_name, class_names, ref_fields, owning_fields
            )
            if not _block_diverges(wc.body):
                branch_states.append(wc_state)
        if getattr(stmt, "none_body", None):
            nb_state = state.copy()
            _walk_block(
                stmt.none_body,
                nb_state,
                class_decl,
                method_name,
                class_names,
                ref_fields,
                owning_fields,
            )
            if not _block_diverges(stmt.none_body):
                branch_states.append(nb_state)
        else:
            # No none_body — pass-through path.
            branch_states.append(state.copy())
        if branch_states:
            merged = merge_branch_states(branch_states, state.owning_locals)
            state.moved = merged.moved
            state.possibly_moved = merged.possibly_moved
        return

    # ── WHILE / FOR / FOR-IN / FOR-EACH / LOOP ──────────────────────────
    # Conservative: walk body once; everything moved or possibly_moved
    # in the body becomes possibly_moved at exit (the loop may run zero
    # or many iterations — no path-specific guarantee).
    if isinstance(
        stmt,
        (
            WhileStmt,
            ForStmt,
            ForInStmt,
            ForEachStmt,
            LoopIterStmt,
            CStyleForStmt,
            RepeatStmt,
            UntilStmt,
            DoWhileStmt,
            NdForEachStmt,
        ),
    ):
        # Read-checks for any condition / iterable / range expressions.
        for attr in ("cond", "iterable", "from_expr", "to_expr", "step", "count", "iter_expr"):
            e = getattr(stmt, attr, None)
            if e is not None:
                _check_reads(e, state, class_decl, method_name, stmt)
                _consume_move_args(e, state, class_names, class_decl)
                _invalidating_calls(e, state, class_decl)
        body_state = state.copy()
        if isinstance(stmt, CStyleForStmt) and getattr(stmt, "init", None):
            _walk_stmt(
                stmt.init,
                body_state,
                class_decl,
                method_name,
                class_names,
                ref_fields,
                owning_fields,
            )
        _walk_block(
            stmt.body, body_state, class_decl, method_name, class_names, ref_fields, owning_fields
        )
        # ── SECOND PASS — what the NEXT iteration sees ────────────────
        # The walk above is iteration ONE. A name it moves is still moved when
        # the body runs again, and reading it there is a use-after-move that
        # one pass structurally cannot see: the body was entered from a copy of
        # the loop-entry state, so nothing carries a poison back to the top.
        #
        # Unfixed this is the quietest defect in the family. It does not panic
        # and it does not corrupt — it returns plausible values:
        #
        #     FOR i = 0 UNTIL 3 { DynamicString b := a  print(b->length()) }
        #     -> 2, 0, 0    exit 0, no diagnostic
        #
        # Two passes are enough and a third could add nothing: the lattice is
        # one bit per name and monotone, so pass 2 can only turn names on, and
        # every name pass 3 could reach is already on.
        #
        # Seeded as POSSIBLY moved, not definitely: the loop may run zero times,
        # and iteration one is legitimate. E3024 is therefore the right code,
        # which also makes these sites greppable if one needs exempting.
        #
        # Restricted to ENTRY names for the same reason the outward merge is —
        # a local declared inside the body is fresh on every iteration, so
        # carrying its poison forward would reject correct code.
        # DEFINITELY moved only — a conditionally-moved name is not carried.
        #
        # If the body moves a name on only SOME path, the iteration that matters
        # may not be one of them, and seeding it accuses code that is correct.
        # The benchmarks found this immediately:
        #
        #     WHILE NOT placed DO {
        #         ... IF ... THEN { .slots[slot] := sl   placed = TRUE }
        #     }
        #
        # `sl` moves on the path that ENDS the loop, so it can never be read
        # moved — but pass 2 seeded it and rejected four benchmarks that had
        # been correct for as long as they have existed.
        #
        # The cost is a missed diagnostic when a conditional move genuinely
        # does repeat. That is the same trade every other under-approximation
        # here makes, and it is the only one available: proving the loop cannot
        # re-enter after the move is reachability analysis, not move analysis.
        _entry = set(state.owning_locals) | set(state.local_types)
        carried = {k: r for k, r in body_state.moved.items() if _outlives_body(k, _entry)}
        if carried:
            second = state.copy()
            for k, r in carried.items():
                second.possibly_moved.setdefault(k, f"possibly moved on an earlier iteration — {r}")
            _walk_block(
                stmt.body, second, class_decl, method_name, class_names, ref_fields, owning_fields
            )
        # Merge the body's poisons outward as possibly_moved — but ONLY for
        # names that existed on entry. A name first seen inside the body is
        # BLOCK-LOCAL: its scope ended with the block, and a later name that
        # merely spells the same way is a different variable.
        #
        # Found in Networking/HttpClient.ev. A WHILE body declares
        # `HttpHeader h := CREATE(key, value)` and moves it with
        # `parsedHeaders->append(h)` — entirely correct. The poison escaped the
        # loop, and the NEXT statement, `FOR h IN parsedHeaders`, was rejected
        # on its first read of ITS `h`. The two share only a name.
        #
        # `merge_branch_states` already relies on this principle for
        # `owning_locals` ("locals declared inside a branch don't survive the
        # branch"); the `moved` maps simply never applied it. The loop
        # BINDING itself (`FOR h IN`) is covered by the same rule — it is not
        # an entry name either.
        entry_names = set(state.owning_locals) | set(state.local_types)
        for k, reason in body_state.moved.items():
            if _outlives_body(k, entry_names) and k not in state.moved:
                state.possibly_moved.setdefault(k, f"possibly moved in loop body — {reason}")
        for k, reason in body_state.possibly_moved.items():
            if _outlives_body(k, entry_names) and k not in state.moved:
                state.possibly_moved.setdefault(k, reason)
        return

    # ── TRY / CATCH / FINALLY ───────────────────────────────────────────
    if isinstance(stmt, TryStmt):
        try_state = state.copy()
        _walk_block(
            stmt.body, try_state, class_decl, method_name, class_names, ref_fields, owning_fields
        )
        branch_states = [try_state]
        for cc in getattr(stmt, "catch_clauses", None) or []:
            cc_state = state.copy()
            # A RECOVER's binding is the Error the handler OWNS, bound at its entry
            # (translate/REQUEST_recover_binding_drop.md): an owning local of the
            # handler, as a STATUS arm's message is of its arm. So `kept := e` moves it,
            # a read after that is E3010, and drop_insertion drops it on every way out
            # that did not move it.
            bound = getattr(cc, "bind_name", None)
            if bound:
                _unpoison(cc_state, bound)
                cc_state.owning_locals[bound] = TypeRef(
                    name=cc.error_type, namespace=getattr(cc, "error_type_namespace", None)
                )
                cc_state.local_types[bound] = cc_state.owning_locals[bound]
            _walk_block(
                cc.body, cc_state, class_decl, method_name, class_names, ref_fields, owning_fields
            )
            branch_states.append(cc_state)
        merged = merge_branch_states(branch_states, state.owning_locals)
        state.moved = merged.moved
        state.possibly_moved = merged.possibly_moved
        if getattr(stmt, "finally_body", None):
            _walk_block(
                stmt.finally_body,
                state,
                class_decl,
                method_name,
                class_names,
                ref_fields,
                owning_fields,
            )
        return

    # ── VALUE MATCH / WHEN IMPLEMENTS — alternative arms ────────────────
    # Each arm is one path, as a MATCH arm is: walk it from a copy and merge.
    # With no DEFAULT / ELSE the statement may run no arm at all, so the state
    # before it is one of the paths. These, and every block below, must not fall
    # through to the straight-line handler, which checks a statement's
    # expressions and never walks its body: a use-after-move inside any of them
    # would not be seen.
    if isinstance(stmt, (ValueMatchStmt, WhenImplementsStmt)):
        # A STATUS arm's bound message (`WHEN FAILURE(msg)`) is a String the arm OWNS:
        # both backends build it at the arm's entry. So it is an owning local of that
        # arm, declared fresh on each entry — `String kept := msg` moves it, and a read
        # after that is E3010, exactly as for a declared local.
        binds: list = []
        if isinstance(stmt, ValueMatchStmt):
            _check_reads(stmt.expr, state, class_decl, method_name, stmt)
            arms = [wc.body for wc in (stmt.when_clauses or [])]
            for wc in stmt.when_clauses or []:
                pattern = getattr(wc, "pattern", None)
                if pattern is not None and not isinstance(pattern, list):
                    if isinstance(pattern, StatusLit) and isinstance(pattern.msg, VarRef):
                        binds.append(pattern.msg.name)
                        continue  # the bind is a declaration, not a read
                    _check_reads(pattern, state, class_decl, method_name, stmt)
                binds.append(None)
            otherwise = getattr(stmt, "default_body", None)
        else:
            arms = [stmt.if_body or []]
            otherwise = getattr(stmt, "else_body", None)
        branch_states = []
        for i, body in enumerate(arms + ([otherwise] if otherwise else [])):
            arm_state = state.copy()
            bound = binds[i] if i < len(binds) else None
            if bound is not None:
                _unpoison(arm_state, bound)
                arm_state.owning_locals[bound] = TypeRef(name="String")
                arm_state.local_types[bound] = arm_state.owning_locals[bound]
            _walk_block(
                body, arm_state, class_decl, method_name, class_names, ref_fields, owning_fields
            )
            if not _block_diverges(body):
                branch_states.append(arm_state)
        if not otherwise:
            branch_states.append(state.copy())
        if branch_states:
            merged = merge_branch_states(branch_states, state.owning_locals)
            state.moved = merged.moved
            state.possibly_moved = merged.possibly_moved
        return

    # ── A bare block, SYNCHRONIZED, UNSAFE, CONCURRENT, PARALLEL ────────
    # The body runs once, in sequence with what follows: a CONCURRENT body runs
    # on the calling thread, and a PARALLEL block launches one task, so a name
    # moved into it is moved for the statements after it (I.L).
    if isinstance(stmt, (BlockStmt, SynchronizedStmt, UnsafeStmt, ConcurrentStmt, ParallelStmt)):
        if isinstance(stmt, SynchronizedStmt) and stmt.mutex_expr is not None:
            _check_reads(stmt.mutex_expr, state, class_decl, method_name, stmt)
        _walk_block(
            stmt.body, state, class_decl, method_name, class_names, ref_fields, owning_fields
        )
        return

    # ── Straight-line statements ─────────────────────────────────────────
    # (a) Read-check every embedded expression first — every expression the
    # statement holds, derived from its fields. A
    # hand-kept list would have no IndexedAssignStmt `target`, so
    # `xs[k] = v` read `xs` and `k` unchecked after either had moved; it also
    # named `scrutinee` and `values`, which no node has.
    _skip: set = set()
    for e in expression_children(stmt):
        _skip |= _discharges(e, state)
    if isinstance(stmt, IndexedAssignStmt):
        _skip.add(getattr(stmt.target, "nid", None))  # the slot written, not read
    for e in expression_children(stmt):
        _check_reads(e, state, class_decl, method_name, stmt, skip=_skip)
    if isinstance(stmt, IndexedAssignStmt) and isinstance(stmt.target, IndexExpr):
        # The slot is written, but its index is read and its array is the place
        # written into: `.vals[i] := v` needs `.vals` itself in place (an element
        # of it moved out is what the write repairs).
        _check_reads(stmt.target.index, state, class_decl, method_name, stmt)
        holder = stmt.target.obj
        if isinstance(holder, FieldAccess) and _exit_record is None:
            key = (
                "." + holder.field
                if isinstance(holder.obj, (SelfRef, type(None)))
                else f"{holder.obj.name}.{holder.field}"
                if isinstance(holder.obj, VarRef)
                else None
            )
            if key is not None and key not in state.moved and key not in state.possibly_moved:
                _vouch_field_reads(holder, whole=False)
    # (a.2) THEN consume: poison any argument landing on a owning parameter.
    # Strictly after (a) — a consuming call also READS its argument,
    # and checking reads first is what makes the call itself legal while the
    # NEXT read of that name is rejected.
    for e in expression_children(stmt):
        _consume_move_args(e, state, class_names, class_decl)
        _invalidating_calls(e, state, class_decl)
    # (b) Apply structural updates per stmt kind.
    if isinstance(stmt, VarDecl) and stmt.init is not None:
        op = getattr(stmt, "op", "=")
        _vouch_if_no_field_move(stmt, stmt.init)
        # A redeclared name starts whole, paths under it included.
        _unpoison(state, stmt.name)
        state.ref_types.pop(stmt.name, None)
        state.ref_into.pop(stmt.name, None)
        if op == ":=":
            _poison_field_move(stmt.init, state, class_names, f"moved out by `{stmt.name} := …`")
        if op == "=@":
            state.ref_types[stmt.name] = stmt.type
            _slot = _element_key(stmt.init)
            if _slot is not None:
                state.ref_into[stmt.name] = _slot
        if op == ":=" and (
            _is_class_type(stmt.type, class_names)
            or _is_interface_type(stmt.type)
            or _is_array_local_type(stmt.type)
            or _is_move_only_value(stmt.type)
        ):
            if _is_class_type(stmt.type, class_names):
                _reject_disallowed_move_rhs(
                    class_decl, method_name, stmt.init, ref_fields, owning_fields
                )
                _vouch_field_move_checked(stmt)  # E3025 held
            if isinstance(stmt.init, VarRef) and stmt.init.name in state.owning_locals:
                state.moved[stmt.init.name] = f"moved by `{stmt.name} := {stmt.init.name}`"
                stmt.is_move = True  # D1: record the MOVE verdict on the site
            state.owning_locals[stmt.name] = stmt.type
            state.local_types[stmt.name] = stmt.type
            state.moved.pop(stmt.name, None)
            state.possibly_moved.pop(stmt.name, None)
        elif op == "=@" and (
            _is_class_type(stmt.type, class_names) or _is_interface_type(stmt.type)
        ):
            state.owning_locals.pop(stmt.name, None)
            state.moved.pop(stmt.name, None)
            state.possibly_moved.pop(stmt.name, None)
        else:
            if (
                _is_class_type(stmt.type, class_names)
                or _is_interface_type(stmt.type)
                or _is_array_local_type(stmt.type)
                or _is_move_only_value(stmt.type)
            ):
                state.owning_locals[stmt.name] = stmt.type
            state.local_types[stmt.name] = stmt.type
            state.moved.pop(stmt.name, None)
            state.possibly_moved.pop(stmt.name, None)
        # A BORROWER declaration binds to the local it borrows from,
        # whichever operator declared it: `StringView w := src->view(0, 5)`
        # makes `w` only as alive as `src`. Re-declaring the name drops any
        # stale edge first, so a rebound borrower never carries the old source.
        state.borrows.pop(stmt.name, None)
        _tn = getattr(stmt.type, "name", None)
        if _tn in _borrower_classes:
            _owner = _borrow_source(stmt.init, state)
            if _owner is not None:
                state.borrows[stmt.name] = _owner
        return

    if isinstance(stmt, AssignStmt):
        op = getattr(stmt, "op", "=")
        chain = getattr(stmt, "chain", None)
        _vouch_if_no_field_move(stmt, stmt.expr)
        _nm = stmt.name if isinstance(stmt.name, str) else None
        if _nm is not None:
            # Rebinding the index of an invalidated slot would aim the
            # `remove(i)` that must follow at a different element.
            for _k in list(state.moved) + list(state.possibly_moved):
                if _k.startswith(".") and _k.endswith(f"[{_nm}]"):
                    _report_field(
                        f"`{_nm}` is rebound while `{_k[1:]}` is invalidated",
                        stmt,
                        stmt,
                        class_decl,
                        method_name,
                    )
            if op == ":=":
                _poison_field_move(stmt.expr, state, class_names, f"moved out by `{_nm} := …`")
            if chain:
                _unpoison(state, ".".join([_nm] + list(chain)))
            elif _is_own_field(_nm, state):
                _unpoison(state, "." + _nm)
            else:
                _unpoison(state, _nm)
        if op == ":=":
            base = stmt.name if isinstance(stmt.name, str) else "?"
            if chain:
                # A chained-LHS move `local.f := x` MOVES the RHS into
                # the field — the old `if chain: return` skipped this, leaving a
                # later read of `x` undiagnosed. Poison the RHS (no LHS rebind).
                _consume_move_rhs(stmt, stmt.expr, state, ".".join([base] + list(chain)))
                return
            if isinstance(stmt.name, str) and stmt.name in state.owning_locals:
                _reject_disallowed_move_rhs(
                    class_decl, method_name, stmt.expr, ref_fields, owning_fields
                )
                _vouch_field_move_checked(stmt)  # E3025 held
                _consume_move_rhs(stmt, stmt.expr, state, base)
                # A local-target `:=` REBINDS the local → un-poison it.
                state.moved.pop(stmt.name, None)
                state.possibly_moved.pop(stmt.name, None)
            return
        # `=` / `=@`: a chained write goes through a field (no rebind); a plain
        # write rebinds the local → un-poison it.
        if chain:
            return
        if isinstance(stmt.name, str):
            state.moved.pop(stmt.name, None)
            state.possibly_moved.pop(stmt.name, None)
            # Rebinding either END invalidates the edge: the borrower
            # now points somewhere else, and a rebound SOURCE is no longer the
            # value the borrower captured. Dropping rather than re-deriving is
            # deliberate: a stale edge would accuse correct code.
            state.borrows.pop(stmt.name, None)
            for _b, _o in list(state.borrows.items()):
                if _o == stmt.name:
                    state.borrows.pop(_b, None)
            _t2 = state.local_types.get(stmt.name)
            if getattr(_t2, "name", None) in _borrower_classes:
                _own2 = _borrow_source(getattr(stmt, "expr", None), state)
                if _own2 is not None:
                    state.borrows[stmt.name] = _own2
        return

    if isinstance(stmt, SelfAssignStmt):
        # A `:=` into a field never reaches the E3025 check: proven only when it
        # moves no field at all.
        _vouch_if_no_field_move(stmt, stmt.expr)
        if getattr(stmt, "op", "=") == ":=":  # `.current := .pending`
            _poison_field_move(stmt.expr, state, class_names, f"moved out by `.{stmt.field} := …`")
        if not (getattr(stmt, "chain", None) or []):
            _unpoison(state, "." + stmt.field)  # written: whole again
        # `.field := source` MOVES the RHS owning-local into the field — the
        # source is consumed exactly like a local- or indexed-target `:=`. The
        # field-target case matters (a read of `source` after the move
        # null-derefs at runtime); the LHS depth (`chain`) doesn't change that
        # the RHS local is moved.
        if getattr(stmt, "op", "=") == ":=":
            tgt = ".".join([stmt.field] + list(getattr(stmt, "chain", []) or []))
            _consume_move_rhs(stmt, stmt.expr, state, "." + tgt)
        return

    if isinstance(stmt, IndexedAssignStmt):
        if getattr(stmt, "op", "=") == ":=":
            _poison_field_move(
                stmt.expr,
                state,
                class_names,
                f"moved out by `{_index_target_desc(stmt.target)} := …`",
            )
        _slot = _element_key(stmt.target)
        if _slot is not None:
            _unpoison(state, _slot)  # overwritten
        # `arr[idx] := x` MOVES the RHS owning-local into the slot — the
        # value-array append idiom `arr[arr.length] := x`. The emitter `std::move`s
        # the RHS into the element, so a later read of `x` is a use-after-move;
        # poison it (E3010) exactly like the local- and field-target cases.
        if getattr(stmt, "op", "=") == ":=":
            _consume_move_rhs(stmt, stmt.expr, state, _index_target_desc(stmt.target))
        return

    if isinstance(stmt, MultiAssignStmt):
        for _n in [stmt.first_name] + list(stmt.extra_names or []):
            _unpoison(state, "." + _n if _is_own_field(_n, state) else _n)
        return

    if isinstance(stmt, (ReturnStmt, MultiReturnStmt)):
        _at_exit(state, stmt)
        return

    if isinstance(stmt, PanicStmt):
        # The take_mut hazard (evir-battery t15): a PANIC between the move out
        # and the write back unwinds with the object still broken, and the
        # RECOVER that catches it can read the field.
        own = sorted(
            k
            for k in set(state.moved) | set(state.possibly_moved)
            if k.startswith(".") and "[" not in k
        )
        if own:
            _report_field(
                f"PANIC unwinds with {', '.join(own)} moved out — "
                f"the RECOVER that catches it could read it; write it "
                f"back first",
                stmt,
                stmt,
                class_decl,
                method_name,
            )
        elif _exit_record is None:
            # The positive branch: judged, and no owned
            # field is moved out where this PANIC unwinds (E3026 is fatal, so a
            # later pass that found one would stop the build).
            _vouch_claim(stmt, "NO_FIELD_LEFT_MOVED")
        return

    # ExprStmt / PanicStmt / AssertStmt / SuperInitStmt / BreakStmt / ContStmt —
    # read-checks already done in (a); no move state updates.


# ── Read-checks (the diagnostic point) ────────────────────────────────────


def _diag_pos(vr, stmt, class_decl):
    """Does:    picks the source location for a move-checker diagnostic.
    When:    _report_field and _check_reads.
    Expects: vr: the node read. stmt: the enclosing statement, or None. class_decl: the class.
    Returns: (the class's source file, the read's own line, else the statement's, else the
             class's): never `:0:0` while one is known.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A position-less read comes from multi-return or pipe-slot desugaring. The file is always
    the class's (one class per file, so every method statement shares it).
    """
    src = getattr(class_decl, "source_file", "") or ""
    line = (
        getattr(vr, "line", 0)
        or (getattr(stmt, "line", 0) if stmt is not None else 0)
        or getattr(class_decl, "line", 0)
    )
    return src, line


def _check_reads(
    expr, state: MoveState, class_decl, method_name: str, stmt=None, skip: "set | None" = None
) -> None:
    """Does:    rejects reads in `expr` of moved or possibly-moved names, of a borrower whose
             source was moved away, and of moved-out fields.
    When:    _walk_stmt, for every expression a statement reads, before consumption.
    Expects: expr: the expression. state: the MoveState. class_decl: the class. method_name:
             the member. stmt: the enclosing statement, a location fallback.
             skip: node ids the field rule leaves out, or None.
    Returns: nothing.
    Mutates: the verdict ledger: NAME_NOT_MOVED and VIEW_SOURCE_LIVE on each read that passed.
    Fails:   does nothing for None.
    Errors:  E3047 (a borrow outlives its source; checked first, since the borrower's own
             name is never moved), E3010 (definitely moved), E3024 (possibly moved), and
             E3026 from the field rule, each fatal, so the build fails; with no CES engine, a
             ValueError.

    E3044 refuses the two ESCAPE clauses of I.J.i(d) (returned, stored into a field); E3047 is
    the third way a view outlives what it points at, and the only one the escape clauses do
    not name.
    """
    if expr is None:
        return
    _check_field_reads(expr, state, class_decl, method_name, stmt, skip)
    for vr in _iter_var_refs(expr):
        # A BORROWER is poisoned with its source. `StringView w`
        # holds a REFERENCE into `src`'s storage, so once `src` is moved away
        # every read through `w` reaches a moved-from object. Checked BEFORE
        # the plain moved-name arms below: the borrower's own name is not in
        # `moved`, which is exactly why this built clean and read freed
        # storage at run time. E3044 already refuses the two ESCAPE clauses of
        # I.J.i(d) (returned, stored into a field); this is the third way a
        # view outlives what it points at, and the only one the escape clauses
        # do not name.
        _owner = state.borrows.get(vr.name)
        if _owner is not None and (_owner in state.moved or _owner in state.possibly_moved):
            _definite = _owner in state.moved
            _why = state.moved.get(_owner) or state.possibly_moved.get(_owner) or "moved"
            if ces._ces:
                _src, _line = _diag_pos(vr, stmt, class_decl)
                ces._ces.report_fatal(
                    3047,
                    file_of(vr) or _src,
                    _line,
                    getattr(vr, "col", 0) or 0,
                    at=vr,
                    detail=(
                        f"`{vr.name}` borrows `{_owner}`, which was "
                        f"{'' if _definite else 'possibly '}{_why} — the "
                        f"borrow outlives what it points at"
                    ),
                )
            raise ValueError(
                f"class '{class_decl.name}' / {method_name}: read of "
                f"`{vr.name}`, which borrows `{_owner}` after that source "
                f"was moved away. ({_why}.) A view holds a REFERENCE into "
                f"its source's storage and is only as alive as the source. "
                f"Read the view before the move, or take an owning copy. "
                f"See ENVZN_CONSTITUTION.md §I.J.i(d)."
            )
        if vr.name in state.moved:
            if ces._ces:
                _src, _line = _diag_pos(vr, stmt, class_decl)
                # `at=vr` — the READ after the move. Without it the developer is
                # told a variable was consumed but not which read is blamed, in
                # a method that may read it several times.
                # `detail` names the move that consumed it — the read is at the
                # caret, but the cause is a different line.
                ces._ces.report_fatal(
                    3010,
                    file_of(vr) or _src,
                    _line,
                    getattr(vr, "col", 0) or 0,
                    at=vr,
                    detail=f"`{vr.name}` was {state.moved[vr.name]}",
                )
            raise ValueError(
                f"class '{class_decl.name}' / {method_name}: read of "
                f"`{vr.name}` after it was moved out via `:=`. "
                f"({state.moved[vr.name]}.) Once a class-typed local "
                f"is the RHS of `:=`, ownership transfers to the LHS "
                f"and the source is poisoned for the rest of the "
                f"method. To keep a copy, write `.clone()` explicitly "
                f"on the RHS. "
                f"See ENVZN_CONSTITUTION.md §Memory Model > Assignment "
                f"Operators."
            )
        if vr.name in state.possibly_moved:
            if ces._ces:
                _src, _line = _diag_pos(vr, stmt, class_decl)
                # POSSIBLY moved — CFG-dependent, so the developer is most
                # likely to disagree with the compiler here, and least able to
                # check it without a caret on the exact read.
                ces._ces.report_fatal(
                    3024, file_of(vr) or _src, _line, getattr(vr, "col", 0) or 0, at=vr
                )
            raise ValueError(
                f"class '{class_decl.name}' / {method_name}: read of "
                f"`{vr.name}` which was possibly moved out via `:=` "
                f"on some control-flow path. ({state.possibly_moved[vr.name]}.) "
                f"Make the move unconditional, hoist the read into the "
                f"branch where the move did not happen, or `.clone()` "
                f"explicitly to keep a copy across the branch. "
                f"See ENVZN_CONSTITUTION.md §Memory Model > Assignment "
                f"Operators."
            )
        # The positive branch: the read got past every
        # refusal above, so here the name still holds its value and any source it
        # borrows from is still there.
        from compiler.analyze.acceptance.obligations import NAME_NOT_MOVED, VIEW_SOURCE_LIVE
        from compiler.analyze.acceptance.proof import vouch

        vouch(_program, vr, NAME_NOT_MOVED, "moves_cfg")
        vouch(_program, vr, VIEW_SOURCE_LIVE, "moves_cfg")


# ── Helpers (subset of analyze.support's set, duplicated to avoid cycles) ──


def _iter_var_refs(obj):
    """Does:    yields every VarRef inside any AST value.
    When:    _check_reads.
    Expects: obj: any AST value.
    Returns: a generator of VarRef nodes.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common.dataclass_fields import fields_of as dc_fields, is_dataclass

    if isinstance(obj, VarRef):
        yield obj
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_var_refs(item)
    elif is_dataclass(obj):
        for f in dc_fields(obj):
            yield from _iter_var_refs(getattr(obj, f.name))


def _is_class_type(t, class_names: set) -> bool:
    """Does:    tests whether a TypeRef is a non-array class type in `class_names`.
    When:    _walk_body, _field_is_owning, _walk_stmt; analyze/facts.
    Expects: t: a TypeRef, or None. class_names: the known class names.
    Returns: True for such a type.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return False
    if getattr(t, "is_array", False):
        return False
    return getattr(t, "name", None) in class_names


def _is_interface_type(t) -> bool:
    """Does:    tests whether a TypeRef is a non-array INTERFACE type: a lens, which owns its
             object exactly as a class handle does, so a local or parameter of it is an owning
             local and a `:=` from it is a MOVE (translate/REQUEST_derived_e9_interface_move.md).
    When:    _walk_body, for each parameter; _walk_stmt, for each declaration.
    Expects: t: a TypeRef, or None.
    Returns: True for such a type; False for an array, None, or when the active program has
             no symbol tables.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Kept apart from `_is_class_type`, which also drives class-only rules (which RHS may be
    moved, field presence); only owning-local admission reads this.
    """
    if (
        t is None
        or getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
    ):
        return False
    name = getattr(t, "name", None)
    tables = getattr(_program, "symbols", None) if _program is not None else None
    if name is None or tables is None:
        return False
    ns = getattr(t, "namespace", None)
    return bool(tables.is_interface((name, ns) if ns else name))


def _is_move_only_value(t) -> bool:
    """Does:    tests whether a TypeRef is a move-only value: a move-only primitive (`opaque`,
             I.D.v (c)), owned by one binding, or a GROUP that can hold an owning handle (it
             lowers to `std::variant<_ev_unique<...>, ...>`, which has no copy).
    When:    _walk_body, _walk_stmt, _is_owning_type.
    Expects: t: a TypeRef, or None.
    Returns: True for such a type; False for an array or None.
    Mutates: nothing.
    Fails:   returns False for a group when the active program has no symbol tables.
    Errors:  never.

    A transfer moves such a value, spelled `:=` as for an object; `=` between two is E3023
    (expr_diagnostics), and a later read is a use-after-move (E3010). Kept apart from
    `_is_class_type`, which also drives class-only rules (which RHS may be moved, field
    presence). The group test is the one the
    parameter modes use (`param_modes._group_holds_owner`), so the two rules cannot disagree.
    """
    from compiler.common import primitives

    if (
        t is None
        or getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
    ):
        return False
    name = getattr(t, "name", None)
    if primitives.is_move_only(name):
        return True
    # A GROUP that can hold an owning handle is a move-only value too: it lowers to
    # `std::variant<_ev_unique<…>, …>`, which has no copy, so `:=` and an owning
    # parameter move it and a later read is a use-after-move. The test is the one
    # the parameter modes use (`param_modes._group_holds_owner`), so the two rules
    # cannot disagree about which groups own.
    tables = getattr(_program, "symbols", None) if _program is not None else None
    if name is None or tables is None or not tables.is_group(name):
        return False
    from compiler.analyze.param_modes import _group_holds_owner

    ns = getattr(t, "namespace", None)
    return _group_holds_owner((name, ns) if ns else name, tables)


def _is_array_local_type(t) -> bool:
    """Does:    tests whether a TypeRef is a growable array LOCAL (`T[]`, `T[N+]` or `T[R,C]`)
             whose `:=` MOVES it (`Widget[] b := a` moves the handle and POISONS `a`; it is
             not a deep copy).
    When:    _receiver_class and _walk_stmt.
    Expects: t: a TypeRef, or None.
    Returns: True for such a type; False for a fixed `T[N]` (a whole-array `:=` onto it is
             already E2046) and None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Locals only: the caller registers declarations, never parameters, whose array ABI is a
    borrow.
    """
    if t is None or getattr(t, "fixed_dims", None):
        return False  # `T[N+]` is is_array with no fixed_dims
    return bool(getattr(t, "is_array", False) or getattr(t, "is_ndarray", False))


def _is_owning_type(t, class_names: set) -> bool:
    """Does:    tests whether a TypeRef names a value that OWNS heap storage an owning parameter
             could transfer: any array (dynamic, fixed or N-D), a class, or a move-only value.
    When:    _consume_move_args, for a local passed to an owning parameter.
    Expects: t: a TypeRef, or None. class_names: the known class names.
    Returns: True for such a type; False for None and a primitive scalar.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately NOT the same test as `_is_class_type`. All three array
    spellings are tested, because only the dynamic `T[]` sets `is_array`: `T[N]` and `T[N+]`
    set `fixed_dims`, and `dims` is the EvIR spelling absent from a TypeRef; testing one of
    the three is how three separate compiler bugs were written. An array of primitives
    counts: what matters is whether a CREATE allocated (`int32[] arr := CREATE(5)` is an
    owning handle). A growable array local's `:=` moves it, see _is_array_local_type.
    """
    if t is None:
        return False
    if (
        getattr(t, "is_array", False)
        or getattr(t, "fixed_dims", None)
        or getattr(t, "is_ndarray", False)
    ):
        return True
    return getattr(t, "name", None) in class_names or _is_move_only_value(t)


def _vouch_claim(stmt, claim_name: str) -> None:
    """Does:    vouches `claim_name` on `stmt` where it is owed.
    When:    _consume_move_args (SUBSCRIPT_NOT_REMOVAL), _walk_stmt (NO_FIELD_LEFT_MOVED).
    Expects: stmt: the node. claim_name: the claim's name in acceptance/obligations.
    Returns: nothing.
    Mutates: the verdict ledger, through vouch.
    Fails:   does nothing with no ledger, no entry, or the claim not owed.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt) or not ledger.entry_of(stmt).owes(claim_name):
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    vouch(_program, stmt, getattr(owed, claim_name), "move_analysis")


def _vouch_field_move_checked(stmt) -> None:
    """Does:    vouches MOVE_NOT_FROM_REFERENCE_FIELD where E3025's check ran and held.
    When:    _walk_stmt, after _reject_disallowed_move_rhs; _vouch_if_no_field_move.
    Expects: stmt: the declaration or assignment.
    Returns: nothing.
    Mutates: the verdict ledger, through vouch.
    Fails:   does nothing with no ledger, no entry, or the claim not owed.
    Errors:  never.
    """
    ledger = getattr(_program, "verdict_ledger", None)
    if ledger is None or not ledger.has_entry(stmt):
        return
    from compiler.analyze.acceptance.obligations import MOVE_NOT_FROM_REFERENCE_FIELD
    from compiler.analyze.acceptance.proof import vouch

    if ledger.entry_of(stmt).owes(MOVE_NOT_FROM_REFERENCE_FIELD.name):
        vouch(_program, stmt, MOVE_NOT_FROM_REFERENCE_FIELD, "move_analysis")


def _vouch_if_no_field_move(stmt, rhs) -> None:
    """Does:    the vacuous half: vouches MOVE_NOT_FROM_REFERENCE_FIELD when there is no `:=`, or
             its source reads no field, or reads a field declared owning on its receiver's
             class.
    When:    _walk_stmt, for every VarDecl, AssignStmt and SelfAssignStmt.
    Expects: stmt: the statement. rhs: its value.
    Returns: nothing.
    Mutates: the verdict ledger.
    Fails:   leaves the claim owed for a `:=` from a REFERENCE field, judged at E3025's site
             (a `.field` on SELF bound to an owned local), or owed where no site judges it (a
             named return).
    Errors:  never.
    """
    if getattr(stmt, "op", "=") != ":=" or not isinstance(rhs, FieldAccess):
        _vouch_field_move_checked(stmt)
    elif _owning_field_read(rhs):
        # `x.f` / `.a.f` / `.f`: `f` is declared owning on its receiver's class,
        # so the move takes no REFERENCE field. A REFERENCE `.f` is judged at
        # E3025's site, or stays owed where no site judges it (a named return).
        _vouch_field_move_checked(stmt)


def _owning_field_read(access) -> bool:
    """Does:    tests whether the field `access` reads is declared, on its receiver's resolved
             class (searched up the EXTENDS chain), or on its STRUCT or UNION, as no (MUTABLE)
             REFERENCE.
    When:    _vouch_if_no_field_move.
    Expects: access: a FieldAccess.
    Returns: True for an owning field; False otherwise.
    Mutates: nothing.
    Fails:   returns False for an unproven receiver, one of another kind, or a field not found.
    Errors:  never.

    A UNION resolves as a STRUCT; a union arm may be a REFERENCE (a "ref" arm), so its flags
    still decide.
    """
    from compiler.analyze.acceptance.proof import is_proven, proven_type
    from compiler.common.resolved_type import TypeKind

    receiver = proven_type(_program, access.obj)
    if is_proven(receiver) and receiver.kind is TypeKind.REFERENCE and receiver.args:
        receiver = receiver.args[0]
    tables = getattr(_program, "symbols", None)
    if is_proven(receiver) and receiver.kind is TypeKind.STRUCT and receiver.decl is not None:
        # A UNION resolves as a STRUCT: its arm, or a STRUCT's member, is declared on
        # it. A union arm may be a REFERENCE (a "ref" arm), so its flags still decide.
        from compiler.analyze.union_diagnostics import _lookup

        holder = _lookup(_program, "unions", receiver.decl.name) or _lookup(
            _program, "structs", receiver.decl.name
        )
        field = next((f for f in (holder.fields if holder else ()) if f.name == access.field), None)
        return field is not None and not (
            getattr(field, "is_reference", False) or getattr(field, "is_mutable_reference", False)
        )
    if (
        not is_proven(receiver)
        or receiver.kind not in (TypeKind.CLASS, TypeKind.VALUE_CLASS)
        or receiver.decl is None
        or tables is None
    ):
        return False
    cls = tables.lookup_class((receiver.decl.name, receiver.decl.module))
    from compiler.common.supertype_edges import parent_declaration

    while cls is not None:
        field = next((f for f in cls.fields if f.name == access.field), None)
        if field is not None:
            return not (field.is_reference or field.is_mutable_reference)
        cls = parent_declaration(cls, tables) if tables is not None else None
    return False


def _reject_disallowed_move_rhs(
    class_decl, method_name: str, rhs, ref_fields: set, owning_fields: dict
) -> None:
    """Does:    rejects a `:=` whose RHS is a REFERENCE-field read of SELF: REFERENCEs do not
             own, so ownership cannot be transferred from one. This is the rule's only home.
    When:    _walk_stmt, for a `:=` declaration or assignment to an owning class local.
    Expects: class_decl: the class. method_name: the member. rhs: the moved value.
             ref_fields: the class's REFERENCE fields. owning_fields: its owning fields
             (unused: the blanket move-out ban that read it is retired).
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing for any other RHS. A move out of an owning self-field is legal;
             reading it before the next write is E3026, judged by the field-path tracking.
    Errors:  E3025, fatal, so the build fails; with no CES engine, a ValueError.
    """
    if isinstance(rhs, FieldAccess) and isinstance(rhs.obj, SelfRef):
        if rhs.field in ref_fields:
            if ces._ces:
                # `rhs` is the REFERENCE-field read being moved from.
                ces._ces.report_fatal(
                    3025,
                    file_of(rhs) or getattr(class_decl, "source_file", "") or "",
                    getattr(rhs, "line", 0) or 0,
                    getattr(rhs, "col", 0) or 0,
                    at=rhs,
                )
            raise ValueError(
                f"class '{class_decl.name}' / {method_name}: cannot use "
                f"`:=` with REFERENCE-field source `.{rhs.field}` — "
                f"REFERENCEs do not own; ownership cannot be transferred "
                f"from a non-owning handle. Use `=@` to rebind a handle, "
                f"or `.{rhs.field}.clone()` to deep-copy the referent. "
                f"See ENVZN_CONSTITUTION.md §Memory Model > Assignment "
                f"Operators."
            )
