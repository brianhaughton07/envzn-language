# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/drop_insertion.py — the IrDrop scope-exit pass.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Inserts IrDrop scope-exit markers into lowered method/init/cleanup bodies — the
#   canonical scope-exit anchor the Layer-1 CFG needs: borrow RELEASE points (Layer-2
#   loan liveness) and owned-value DROP points (V3/LLVM RAII, leak cleanup on unwind).
#   One home shared by all consumers (LOCKED).
#
#   At the END of each lexical scope (statement-list body), it appends an IrDrop
#   for each DROPPABLE local declared in that scope — a borrow binding (`=@`,
#   AssignKind.REFBIND) or an owned class handle (TypeKind.CLASS) — in stack-pop
#   (reverse-declaration) order. It recurses into every nested scope (IF arms,
#   loop bodies, MATCH arms, TRY body/catches/finally, CONCURRENT/PARALLEL/
#   SYNCHRONIZED/UNSAFE/bare blocks).
#
#   COMMENTS in V2 emit: the C++ backend keeps the drops and renders each as a
#   `// IrDrop <name>` comment (`cxx_emit/emitter/stmt_return._s_IrDrop`).
#   clang's RAII still does the teardown; golden pins the drop set,
#   so the drops LLVM will owe are visible and reviewable. build_ir keeps the
#   drops for verify + V3/LLVM. `strip_module_drops` has no caller in the
#   compiler; tests use it for a drop-free view.
#
#   SCOPE: EXIT-PRECISE placement. A RETURN / BREAK / CONTINUE
#   carries the drops for every scope it LEAVES, innermost-first and reverse-
#   declaration within each — so the ordering rule of I.I(d) holds across nested
#   scopes, not merely within one. Three pieces:
#
#     the TERMINATOR TABLE (`_frames_to_unwind`) — which scopes a jump leaves,
#       including the labelled forms, and the two RETURN BARRIERS (`IrParallel`,
#       `IrLambda`) whose body returns from a lambda rather than the method.
#     TRAILING SUPPRESSION — a scope that ENDS in a terminator does not also get
#       its textual-end drops: the exit above already emitted them, in the right
#       place. Keyed on "this scope ends in a terminator", never on "a drop follows
#       a return somewhere" — a drop after an IF that merely CONTAINS a return is
#       still reachable on the fall-through path.
#     MOVE-OUT EXCLUSION — a local whose ownership has left (`:=`, an owning
#       param, or a RETURN of the local) must not be dropped; that is a use-after-free, an
#       I.A floor breach.
#
#   `IrPanic` deliberately carries NO drops: the landing pad owns
#   the exceptional edge and derives its set from the same scope stack, so emitting
#   here as well would be a double free.
#
#   THE LANDING PADS discharge I.I(d)'s "exception unwinding" clause. Every statement is stamped
#   with the `pad_id` of the drops an exception raised INSIDE it would owe, and each body's
#   distinct pads land in a table on its carrier (`cleanup_pads`). Not new analysis:
#   the fifth row of `_frames_to_unwind`, over the same stack, same reverse-declaration
#   order, same MOVE-OUT exclusion. Four rulings:
#     WHICH STATEMENTS — any whose live set is non-empty after its own moves, not
#       "any that can throw": that would be a nothrow analysis, which is ruled out.
#     TRY IS A BOUNDARY — a pad inside a TRY body / RECOVER / FINALLY stops at the
#       TRY; the backend chains to the `IrTry`'s OWN pad for the outer locals. Walking
#       past it would drop locals a RECOVER keeps alive — a use-after-free.
#     BARRIERS — a lambda / PARALLEL body stops where RETURN stops; its pads live in
#       the enclosing method's table, the only carrier there is.
#     IDENTITY — dedup on the DECLARATION, never the name: sibling IF arms may each
#       declare their own `w`, and a pad shared on the name frees the wrong one.
#
#   V2 emit renders the drops as comments and emits nothing for the pads.
# ─────────────────────────────────────────────────────────────────────────────
"""IrDrop scope-exit insertion — the borrow-release / owned-drop anchor."""

from __future__ import annotations

import dataclasses as dc
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from .. import nodes as ir
from compiler.common.dataclass_fields import fields_of, is_dataclass
from ..ir_walker import child_field_names, iter_nodes, map_exprs
from ..shape_queries import (
    arg_borrowed,
    arg_moved_names,
    index_methods,
    is_owning_handle,
    moved_source_name,
    resolve_params,
    returned_names,
)
from compiler.common.method_symbol import method_symbol, type_name_hash
from compiler.common.resolved_type import RefShape, TypeKind, ValueShape

if TYPE_CHECKING:
    from ..module import IrModule


# ── PIPE SLOTS ARE IMPLICIT LOCALS ───────────────────────────────────────────────
# An owned `$RETURNED` behaves like a local declared at the top of
# the success branch (the THEN of a pipe IF — the ELSE under `IF NOT` — or the body
# of a pipe WHILE) and going out of scope at that branch's end. So it rides the same
# frame as a declared local: every exit and every pad owes its drop unless the
# branch moved it, and the branch moves it by reading it — the slot is consumed on
# its first read (E6061), and E6109 leaves a binding as the only read there is. The
# FAILURE branch owes nothing: its value slot is EMPTY.
@dataclass(frozen=True)
class _SlotLet(ir.IrLet):
    """A pipe slot standing in a frame as a local. Never emitted — it only gives the
    slot a place in `frame.lets`, so its drop is `IrDrop(var=temp, slot_index=i)`."""

    temp_name: str = ""
    slot_index: int = 0


# A SYNCHRONIZED block's LOCK is the same kind of obligation: taken at entry, before anything the
# block declares, and owed on every way out. So it stands first in the block's frame as
# an implicit local, and every rule above places its release exactly where it
# places a drop: the block's end, an exit that leaves it, and every pad inside
# it, after the block's own locals and before the enclosing scope's.
@dataclass(frozen=True)
class _LockLet(ir.IrLet):
    """A SYNCHRONIZED block's lock standing in its frame as a local. Never
    emitted; its "drop" is the `IrSynchRelease` of block `sync_id`."""

    sync_id: int = 0
    release_symbol: str | None = None


def _lock_let(s) -> "_LockLet":
    """Does:    builds the implicit local that stands for a SYNCHRONIZED block's lock in its
             frame.
    When:    _rebuild_nested, giving a numbered IrSynchronized body its region's
             `slot_lets`.
    Expects: s: an IrSynchronized with a `sync_id`, whose `mutex` carries a type.
    Returns: a _LockLet named `$sync<sync_id>`, typed as the mutex, with an EMPTY init and
             the block's sync_id and release_symbol.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # Every concrete IrExpr carries `type` (nodes.IrExpr); the base cannot declare it.
    t = getattr(s.mutex, "type")
    return _LockLet(
        name=f"$sync{s.sync_id}",
        type=t,
        init=ir.IrEmpty(type=t, span=s.span),
        kind=ir.AssignKind.VALUE,
        span=s.span,
        sync_id=s.sync_id,
        release_symbol=s.release_symbol,
    )


# A STATUS MATCH ARM'S READ BINDING is the same kind of obligation. `WHEN FAILURE(msg)`
# builds `msg` as a String from the STATUS's 128 message bytes at the arm's entry, so it
# is an owned local declared at the top of the arm body and going out of scope at the
# arm's end. It rides the arm's frame like a declared local, and every rule above places
# it: the exit drops of a RETURN / BREAK / CONTINUE leaving the arm, the arm's trailing
# drops, the pad of every statement in it, MOVE-OUT exclusion (`String kept := msg`), and
# the fresh-binding discard on each entry to the arm. An arm that binds but never reads
# (`bind_read` False) builds nothing and owes nothing, so it stands nothing in the frame.
# A RECOVER's read binding stands the same way, as a `_RecoverLet` (below).
@dataclass(frozen=True)
class _BindLet(ir.IrLet):
    """A STATUS MATCH arm's read binding standing in the arm's frame as a local. Never
    emitted; its drop is an ordinary owned `IrDrop` of `bind_name`."""


def _bind_lets(arm) -> tuple:
    """Does:    builds the implicit local that stands for a STATUS MATCH arm's read binding in
             the arm's frame.
    When:    _rebuild_nested, giving each IrMatch arm body its region's `slot_lets`.
    Expects: arm: an IrMatchArm.
    Returns: a 1-tuple holding a DEEP _BindLet named `bind_name`, typed `bind_type`, with an
             EMPTY init, spanned at the arm body's first statement; an empty tuple when the
             arm binds nothing, never reads its binding, or carries no bind type (every
             non-STATUS arm).
    Mutates: nothing.
    Fails:   returns an empty tuple whenever nothing is owed.
    Errors:  never.
    """
    if not (arm.bind_name and arm.bind_read and arm.bind_type is not None):
        return ()
    # `init` is never read for a binding (it is not emitted); EMPTY of the String type
    # fills the required field honestly rather than with a None it does not admit.
    span = getattr(arm.body[0], "span", None) if arm.body else None
    span = ir.Span() if span is None else span
    return (
        _BindLet(
            name=arm.bind_name,
            type=arm.bind_type,
            init=ir.IrEmpty(type=arm.bind_type, span=span),
            kind=ir.AssignKind.DEEP,
            span=span,
        ),
    )


# A RECOVER that reads its binding OWNS the Error it caught, as a local of the handler
# bound at its entry (translate/REQUEST_recover_binding_drop.md): dropped where the
# handler falls through, ahead of every exit that leaves it, and in the pad of every
# statement in it; a move out of it ends its ownership like any local's. The C++
# backend never needed this — `EvRaised`'s destructor drops the object however the
# catch block ends — but LLVM has no destructors. Its drop goes through the object's
# TAG (`drop_dispatch`), because `RECOVER (Error e)` may hold a `MathError` and the
# static type's `_drop` would tear down the wrong class. A binding that is never read
# stands nothing here: translate drops that Error before the handler runs (gh #318).
@dataclass(frozen=True)
class _RecoverLet(ir.IrLet):
    """A RECOVER's read binding standing in the handler's frame as a local. Never
    emitted; its drop is an owned `IrDrop` of `bind_name` through the object's tag."""


def _recover_lets(c) -> tuple:
    """Does:    builds the implicit local that stands for a RECOVER's read binding in the
             handler's frame.
    When:    _rebuild_nested, giving each IrRecover body its _TRY region's `slot_lets`.
    Expects: c: an IrRecover.
    Returns: a 1-tuple holding a DEEP _RecoverLet named `bind_name`, typed `bind_type`, with
             an EMPTY init, spanned at the clause; an empty tuple when the clause binds
             nothing, never reads its binding, or carries no bind type.
    Mutates: nothing.
    Fails:   returns an empty tuple whenever nothing is owed.
    Errors:  never.
    """
    if not (c.bind_name and c.bind_read and c.bind_type is not None):
        return ()
    span = c.span if c.span is not None else ir.Span()
    return (
        _RecoverLet(
            name=c.bind_name,
            type=c.bind_type,
            init=ir.IrEmpty(type=c.bind_type, span=span),
            kind=ir.AssignKind.DEEP,
            span=span,
        ),
    )


# A FOR IN's ITERATOR is a temporary of the LOOP (translate/REQUEST_for_in_protocol.md):
# `iterator()` builds it before the first `hasNext()`, and it is owed a drop however the
# loop ends. So it stands in the ENCLOSING frame — not the body's, which is entered once
# per iteration — from the loop statement on: in the loop's own pad (its `hasNext()` /
# `next()` can unwind; the slot starts EMPTY, so a drop before `iterator()` ran is the
# null check's no-op), in every pad inside the body, and in the drops of every jump that
# leaves the enclosing frame (a RETURN, a labelled BREAK past the loop). A bare BREAK
# stops at the loop body and lands after the loop, where the loop's own drop is placed;
# then it leaves the frame, so nothing later drops it again.
@dataclass(frozen=True)
class _IterLet(ir.IrLet):
    """A FOR IN's iterator standing in the enclosing frame while its loop runs. Never
    emitted; its drop is an ordinary owned `IrDrop` of `iter_temp`."""


def _iter_let(s) -> "_IterLet | None":
    """Does:    builds the implicit local that stands for a FOR IN's iterator.
    When:    _insert_body, at a FOR IN loop, before the loop's pad is stamped.
    Expects: s: an IrLoop.
    Returns: a DEEP _IterLet named `iter_temp`, typed `iter_type`, with an EMPTY init,
             spanned at the loop; None for any other loop, a FOR IN that states no
             iterator, and an iterator that owns nothing (a value class).
    Mutates: nothing.
    Fails:   returns None whenever nothing is owed.
    Errors:  never.
    """
    if not (isinstance(s, ir.IrLoop) and s.iter_temp and s.iter_type is not None):
        return None
    let = _IterLet(
        name=s.iter_temp,
        type=s.iter_type,
        init=ir.IrEmpty(type=s.iter_type, span=s.span),
        kind=ir.AssignKind.DEEP,
        span=s.span,
    )
    return let if _droppable(let) else None


def _slot_key(temp: str, i: int) -> str:
    """Does:    spells the frame name of slot `i` of the pipe temp `temp`.
    When:    _slot_lets and _slot_reads, so a slot's declaration and its read name the same
             entry.
    Expects: temp: the pipe statement's temp_name. i: the slot index.
    Returns: `temp[i]`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"{temp}[{i}]"


def _slot_lets(s) -> tuple:
    """Does:    builds the implicit locals of a pipe statement's success branch, one per owned
             slot.
    When:    _rebuild_nested (an IrPipeIf's success arm, an IrPipeWhile's body) and
             _insert_body (the slots a `WHILE NOT` loop drops as it ends).
    Expects: s: an IrPipeIf or IrPipeWhile, with `temp_name`, `slot_types` and `slot_owns`.
    Returns: a tuple of DEEP _SlotLets named by _slot_key, each with an EMPTY init of the
             slot's type; empty when no slot is owned.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # `init` is never read for a slot (it is not emitted); EMPTY of the slot's type
    # fills the required field honestly rather than with a None it does not admit.
    return tuple(
        _SlotLet(
            name=_slot_key(s.temp_name, i),
            type=t,
            init=ir.IrEmpty(type=t, span=s.span),
            kind=ir.AssignKind.DEEP,
            span=s.span,
            temp_name=s.temp_name,
            slot_index=i,
        )
        for i, (t, owns) in enumerate(zip(s.slot_types, s.slot_owns))
        if owns
    )


def _slot_reads(s) -> set:
    """Does:    names the pipe value slots statement `s` reads in its OWN expressions — never
             in a nested statement, which is walked as its own statement.
    When:    _Ctx.note_moves: a slot is consumed by its read.
    Expects: s: an IR statement.
    Returns: the _slot_key names of every SLOT read (a STATUS message or error-code read is
             not one); an empty set when it reads none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set = set()

    def walk(v) -> None:
        """Does:    visits one value under `s`, recording each SLOT pipe read.
        When:    _slot_reads, first on `s`, then recursively.
        Expects: v: an IR node, a tuple or list, or any other value.
        Returns: nothing.
        Mutates: the enclosing `out` set.
        Fails:   never; a nested statement, and a value that is neither a dataclass nor a
                 tuple or list, is skipped.
        Errors:  never.
        """
        if isinstance(v, ir.IrStmt) and v is not s:
            return
        if isinstance(v, ir.IrPipeRead):
            if v.slot_kind is ir.PipeSlotKind.SLOT:
                out.add(_slot_key(v.temp_name, v.slot_index))
            return
        if isinstance(v, (tuple, list)):
            for item in v:
                walk(item)
        elif is_dataclass(v) and not isinstance(v, type):
            # Only the fields that can hold an IR node; no pipe read is in the type layer.
            for field_name in child_field_names(type(v)):
                walk(getattr(v, field_name, None))

    walk(s)
    return out


def _droppable(let: "ir.IrLet") -> bool:
    """Does:    tests whether a local has a scope-exit action: a RELEASE for a borrow binding,
             a teardown for an owning handle.
    When:    _insert_body (which declarations enter a frame), _exit_drops, _drops_for,
             _marks_scope and _insert_branching.
    Expects: let: an IrLet, or one of this file's synthetic lets.
    Returns: True for a `=@` (REFBIND) binding, and for a non-CONSTANT local whose type
             is_owning_handle (a heap CLASS or INTERFACE, a native array); False otherwise —
             a method-body CONSTANT, a VALUE_CLASS, a stack struct, a primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    TWO different jobs under one predicate, and they mean different things downstream:

      a BORROW BINDING (`=@`) -> a RELEASE marker, not a teardown. It owns nothing,
        so there is nothing to destroy; `verify/loan_flow` pops it from the live-loan
        set, and the LLVM dictionary translates it to the EMPTY string.
      an OWNING HANDLE       -> a real teardown (`IrDrop+IrClass`: null-check, call
        the class `_drop`, free).

    INTERFACE counts as well as CLASS; a bare `kind == CLASS` would miss it.
    `cxx_emit/type_lowering.py` (lower_storage) routes CLASS and INTERFACE through the SAME
    `_owning_handle` call, so an interface-typed local owns heap and owed a drop it
    never got — invisible under C++ (RAII frees it), a leak under LLVM. INTERFACE is
    not a second kind to enumerate; it IS a heap class, which is why the predicate
    now asks that question instead of naming kinds. A VALUE_CLASS stays out: it is
    stored inline and owns no handle, so a drop would be a SECOND owner.
    """
    if let.kind == ir.AssignKind.REFBIND:
        return True
    # A method-body CONSTANT owes no teardown. `CONSTANT T[]` lowers to static
    # constant data — no growth block and no drop — so a marker here
    # would ask the backend to free something it never allocated.
    if getattr(let, "is_constant", False):
        return False
    return is_owning_handle(let.type)


# ── objects held by a STACK STRUCT ───────────────────────
# A struct is a value on the stack: its own storage goes with the frame and owes
# no drop. But an object put into one of its fields by `:=` — directly, or as an
# argument to the struct's CREATE, which stores it — is OWNED by that struct, and
# that OBJECT is dropped when the struct goes out of scope: one `IrDrop
# <struct>.<field>` per owning field. A struct that is itself moved away took its
# objects with it; a field moved out of it is the new owner's to drop.
def _struct_decl(t, idx):
    """Does:    finds the declaration of a bare STRUCT type in the method index.
    When:    _owned_paths.
    Expects: t: a ResolvedType, or None. idx: the method index (`index_methods`), which keys
             a struct as `("<struct>", name)`.
    Returns: the first declaration under that key.
    Mutates: nothing.
    Fails:   returns None for None, a wrapper, a kind other than STRUCT, a type with no decl
             name, and a struct the index does not hold.
    Errors:  never.
    """
    if t is None or getattr(t, "is_wrapper", False) or t.kind is not TypeKind.STRUCT:
        return None
    name = getattr(getattr(t, "decl", None), "name", None)
    found = idx.get(("<struct>", name)) if name else None
    return found[0] if found else None


def _owned_paths(prefix: str, t, idx, depth: int = 0) -> list:
    """Does:    lists every owning object a stack struct of type `t` holds, recursing through
             inline struct fields (`d.inner.name`).
    When:    _holds_objects, _drops_for and _insert_branching; it recurses into itself.
    Expects: prefix: the path so far, the local's name at the top. t: the struct's
             ResolvedType. idx: the method index. depth: the nesting depth, 0 at the top.
    Returns: `[(path, type)]`, one per owning field in declaration order, with a generic
             struct's type parameters bound to this instantiation's arguments. A CONSTANT or
             REFERENCE field owns nothing and is left out.
    Mutates: nothing.
    Fails:   returns an empty list for a type that is not an indexed struct, and for a
             struct nested more than eight levels deep.
    Errors:  never.
    """
    st = _struct_decl(t, idx)
    if st is None or depth > 8:
        return []
    bound = dict(zip(getattr(st, "type_params", ()) or (), getattr(t, "args", ()) or ()))
    out: list = []
    for f in getattr(st, "fields", ()) or ():
        if (
            getattr(f, "is_constant", False)
            or getattr(f, "ref_shape", RefShape.NONE) is not RefShape.NONE
        ):
            continue  # a reference field owns nothing
        ft = f.type
        if ft is not None and ft.kind is TypeKind.TYPE_PARAM:
            ft = bound.get(getattr(getattr(ft, "decl", None), "name", None), ft)
        path = f"{prefix}.{f.name}"
        if is_owning_handle(ft):
            out.append((path, ft))
        elif ft is not None and ft.kind is TypeKind.STRUCT:
            out.extend(_owned_paths(path, ft, idx, depth + 1))
    return out


def _holds_objects(let, idx) -> bool:
    """Does:    tests whether a local is a stack struct that owns at least one object, and so
             is a frame entry.
    When:    _insert_body, deciding which declarations and owned parameters enter a frame.
    Expects: let: an IrLet. idx: the method index.
    Returns: True when it is neither a `=@` binding nor a CONSTANT and _owned_paths finds an
             owning field; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        let.kind is not ir.AssignKind.REFBIND
        and not getattr(let, "is_constant", False)
        and bool(_owned_paths(let.name, let.type, idx))
    )


# A VALUE LOCAL THAT IS BORROWED GETS A SCOPE-END MARKER.
# A VALUE CLASS, a stack struct or a primitive lives inline in the frame and owes
# no teardown, so `_droppable` leaves it out — a drop of one would be a SECOND
# owner. But a `=@` can borrow one (`REFERENCE Arithmetic[int64] ar =@ ac`, with
# `Acc[T]` a VALUE CLASS), and the reference walk proves a borrow safe by finding
# its owner's END: with no `IrDrop` there was no end to compare against, and the
# walk — which now refuses what it cannot prove — refused six correct sites in
# smokes/templates (E3046). The marker is the precedent a borrow's own `IrDrop`
# already set: not a teardown but a position, "this name's storage ends here".
# Its TYPE says which: a value type has nothing to free, so a backend owes no
# code for it (C++ renders the existing `// IrDrop` comment; LLVM, nothing).
#
# Only a local some `=@` in the body actually borrows gets one. Every other value
# local would carry a marker nothing reads.
def _borrow_root(e):
    """Does:    names the local a borrow expression starts from, through field and index paths
             and the wrappers a bind can put round it (an upcast to an interface is an
             `IrCoerce`; `&x` an `IrAddressOf`).
    When:    _lent_values, for each borrow source and each call receiver and argument.
    Expects: e: an IR expression.
    Returns: the root local's name.
    Mutates: nothing.
    Fails:   returns None when the root is not an IrVarRef bound LOCAL: a parameter, SELF, a
             call result, a literal.
    Errors:  never.
    """
    while True:
        if isinstance(
            e, (ir.IrFieldRead, ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)
        ):
            e = e.obj
        elif isinstance(e, ir.IrElementRef):
            e = e.recv
        elif isinstance(e, ir.IrCoerce):
            e = e.value
        elif isinstance(e, (ir.IrAddressOf, ir.IrDeref, ir.IrRefOf, ir.IrMutRefCast)):
            e = e.inner
        else:
            break
    return e.name if isinstance(e, ir.IrVarRef) and e.binding is ir.Binding.LOCAL else None


def _lent_values(body) -> frozenset:
    """Does:    collects the locals a `=@` in `body` may borrow.
    When:    insert_module_drops, once per body, into `_Ctx.lent`.
    Expects: body: the body's statements, or None.
    Returns: a frozenset of local names: for each REFBIND IrLet or IrAssign, the root of its
             source and, when the source is a call or CREATE (bound directly, or through a
             pipe slot `=@ $=`), the roots of the call's receiver and every argument. Empty
             when nothing borrows.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A borrow of a CALL's result may borrow the call's receiver or any of its arguments
    (the callee's summary says which, and the walk reads it), so all of their roots are
    marked: a marker on a local the borrow turns out not to reach costs a comment, and a
    missing one is a refused build.
    """
    refs: list = []
    pipes: dict = {}
    for top in body or ():
        for n in iter_nodes(top):
            if isinstance(n, (ir.IrPipeIf, ir.IrPipeWhile)):
                pipes[n.temp_name] = n.call
            init = (
                n.init
                if isinstance(n, ir.IrLet)
                else n.value
                if isinstance(n, ir.IrAssign)
                else None
            )
            if init is not None and n.kind is ir.AssignKind.REFBIND:
                refs.append(init)
    out: set = set()
    for init in refs:
        src = pipes.get(init.temp_name) if isinstance(init, ir.IrPipeRead) else init
        calls = [src] if isinstance(src, (ir.IrCall, ir.IrCreate)) else []
        for e in (
            [getattr(c, "recv", None) for c in calls]
            + [a for c in calls for a in (c.args or ())]
            + [src]
        ):
            root = _borrow_root(e) if e is not None else None
            if root is not None:
                out.add(root)
    return frozenset(out)


def _marks_scope(let, ctx) -> bool:
    """Does:    tests whether a local gets a storage-end marker: a non-owning, non-borrow
             local that some `=@` in this body borrows.
    When:    _exit_drops, _insert_body and _insert_branching, choosing a local's drops.
    Expects: let: an IrLet. ctx: the body's _Ctx, with `lent` filled.
    Returns: True when the local is not a `=@` binding, not a CONSTANT, not _droppable, and
             is named in ctx.lent; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        let.kind is not ir.AssignKind.REFBIND
        and not getattr(let, "is_constant", False)
        and let.name in ctx.lent
        and not _droppable(let)
    )


def _field_path(e) -> str | None:
    """Does:    spells a field read rooted at a bare variable as a dotted path.
    When:    _Ctx.note_moves, _moved_field_args, _returned_field_paths, _drops_field_root
             and _split_return.
    Expects: e: an IR expression.
    Returns: `d.name` / `d.inner.name`.
    Mutates: nothing.
    Fails:   returns None when `e` is not a field read, or its chain is rooted at something
             other than an IrVarRef.
    Errors:  never.
    """
    parts = []
    while isinstance(e, ir.IrFieldRead):
        parts.append(e.field)
        e = e.obj
    if parts and isinstance(e, ir.IrVarRef):
        return ".".join([e.name] + parts[::-1])
    return None


# ── WHAT A DROP CALLS ─────────────────────────────────────────────────────────
# Stated where the drop is made, because only here is a borrow's RELEASE told apart
# from an owner's TEARDOWN — both are an IrDrop of a class-typed name, and reading the
# type alone would hand a borrow a `_drop` and free what it never owned.
def _drop(var: str, t, span, *, owns: bool = True, slot_index: int | None = None):
    """Does:    builds an IrDrop with its call stated.
    When:    _drops_for, _exit_drops, _name_temps and _insert_branching: every drop this
             file makes.
    Expects: var: the dropped name (a local, a field path `d.name`, a temporary `$t<n>`, a
             pipe temp). t: its ResolvedType, or None. span: the drop's span. owns: False
             for a borrow or a storage marker. slot_index: the pipe slot, or None.
    Returns: an IrDrop whose drop_symbol is the class's `_drop` for an owned heap CLASS
             object; drop_dispatch set and no symbol for an owned INTERFACE value, whose
             teardown is its concrete class's; neither for a borrow, a native array (the
             substrate frees it), a value or a storage marker.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; whatever method_symbol raises propagates.
    """
    sym, dispatch = None, False
    if owns and t is not None and is_owning_handle(t):
        if t.kind is TypeKind.INTERFACE:
            dispatch = True
        elif t.kind is TypeKind.CLASS and t.decl is not None:
            sym = method_symbol(t.decl, "_drop", (), ())
    return ir.IrDrop(
        var=var, type=t, span=span, slot_index=slot_index, drop_symbol=sym, drop_dispatch=dispatch
    )


def _drops_for(let, skip, idx, span, marked: bool = False) -> list:
    """Does:    lists the drops a frame entry owes at an exit: itself, or — for a stack
             struct — each object it still holds.
    When:    _exit_drops, _pad_for, _insert_body (a scope's end, a `WHILE NOT` loop's slots)
             and _insert_branching.
    Expects: let: a frame entry (an IrLet, _SlotLet, _LockLet, _BindLet or _RecoverLet). skip: whole
             names and field paths already moved out. idx: the method index. span: each
             drop's span. marked: True when the local carries a storage-end marker
             (_marks_scope).
    Returns: one slot IrDrop for a _SlotLet; one IrSynchRelease for a _LockLet; one
             dispatched IrDrop for a _RecoverLet; one IrDrop for a droppable local (non-owning for a `=@`); otherwise an IrDrop per held
             object not moved out, then, when `marked`, a non-owning marker for the struct's
             own storage.
    Mutates: nothing.
    Fails:   returns an empty list for a local in `skip` that is not a `=@` binding, and
             whenever nothing is owed.
    Errors:  never.
    """
    if let.kind is not ir.AssignKind.REFBIND and let.name in skip:
        return []
    if isinstance(let, _SlotLet):
        return [_drop(let.temp_name, let.type, span, slot_index=let.slot_index)]
    if isinstance(let, _LockLet):
        return [
            ir.IrSynchRelease(sync_id=let.sync_id, release_symbol=let.release_symbol, span=span)
        ]
    if isinstance(let, _RecoverLet):  # the caught Error: torn down through its tag
        return [ir.IrDrop(var=let.name, type=let.type, span=span, drop_dispatch=True)]
    if _droppable(let):
        return [_drop(let.name, let.type, span, owns=let.kind is not ir.AssignKind.REFBIND)]
    held = [
        _drop(path, t, span)
        for path, t in _owned_paths(let.name, let.type, idx)
        if not any(path == m or path.startswith(m + ".") for m in skip)
    ]
    if marked:
        # the objects a struct holds go first, then the marker for its own storage,
        # which calls nothing: the frame owns the bytes
        held.append(_drop(let.name, let.type, span, owns=False))
    return held


def _moved_field_args(call, idx) -> set:
    """Does:    names the field paths (`d.name`) handed to a call that TAKES them: an owning
             parameter, or a struct CREATE, which stores every argument.
    When:    _Ctx.note_moves, for each non-FOREIGN call in a statement.
    Expects: call: an IrCall or IrCreate. idx: the method index.
    Returns: the moved paths. A struct CREATE takes every field-path argument; a class
             CREATE takes one only when every INIT of the call's arity owns that parameter;
             a call, only when resolve_params resolves the callee and the parameter owns.
    Mutates: nothing.
    Fails:   returns an empty set when no argument is a field path, when the callee does not
             resolve, and when no INIT has the call's arity — the field's object keeps its
             drop.
    Errors:  never.
    """
    args = tuple(getattr(call, "args", ()) or ())
    paths = [(i, _field_path(a)) for i, a in enumerate(args)]
    paths = [(i, p) for i, p in paths if p]
    if not paths:
        return set()
    if isinstance(call, ir.IrCreate):
        cname = getattr(call.cls, "name", None)
        if ("<struct>", cname) in idx:
            return {p for _, p in paths}
        cands = [m for m in idx.get((cname, "<init>")) or () if len(m.params) == len(args)]
        return {
            p for i, p in paths if cands and all(getattr(m.params[i], "owns", False) for m in cands)
        }
    params = resolve_params(call.callee, idx) if isinstance(call, ir.IrCall) else None
    return {
        p
        for i, p in paths
        if params is not None and i < len(params) and getattr(params[i], "owns", False)
    }


def _returned_field_paths(s) -> set:
    """Does:    names the field paths (`d.name`) a RETURN or MULTIRETURN hands to the caller.
    When:    _exit_drops, adding them to the skip set beside returned_names.
    Expects: s: any IR statement.
    Returns: the paths; an empty set for any other statement and for a RETURN with no
             value.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    vals: tuple = ()
    if isinstance(s, ir.IrReturn):
        vals = (s.value,) if s.value is not None else ()
    elif isinstance(s, ir.IrMultiReturn):
        vals = tuple(s.values or ())
    return {p for p in (_field_path(v) for v in vals) if p}


def _map_lambdas(e, fn):
    """Does:    returns `e` with every nested IrLambda's `body_stmts` mapped through `fn`, as a
             RETURN-barrier region.
    When:    _rebuild_nested, on every statement it returns; it recurses into itself.
    Expects: e: an IR node, or any other value. fn: a body transform `fn(body, region)`.
    Returns: `e` ITSELF when nothing changed, so a body with no lambda keeps node identity
             and the emitted output cannot move; otherwise a copy carrying the mapped
             bodies. A lambda's expression body is walked for lambdas too.
    Mutates: nothing of its own; `fn` may (insert's callback advances the body's _Ctx).
    Fails:   never; a value that is not an `Ir` dataclass passes through.
    Errors:  none of its own; whatever `fn` raises propagates.

    A LAMBDA is an EXPRESSION (`IrLambda(IrExpr)`), so `_rebuild_nested` below —
    which maps statement bodies — cannot reach it. Its block body is a real scope
    that can declare an owning local:

        xs->map(LAMBDA(x) { Widget w := CREATE Widget()  ... RETURN (y) })

    is reachable; it emits `_ev_unique<Widget> w = ...` INSIDE the
    C++ lambda. RAII frees it there, so the C++ backend never noticed; under LLVM,
    with no drop, it leaks. Reachability is the criterion — the corpus happening to
    contain no such lambda today is not a reason to leave it.

    Generic over dataclass fields rather than a per-node-type table: a lambda can
    sit under ANY expression field of ANY statement (twenty statement nodes carry
    one), and an enumerated table is the drift this file's `_rebuild_nested` comment
    already warns about. Descends through `Ir*` values only, and STOPS at statements
    — a statement body is `_rebuild_nested`'s job, and descending into one here
    would process it twice.
    """
    if isinstance(e, ir.IrLambda):
        inner = _map_lambdas(e.body_expr, fn) if e.body_expr is not None else None
        # F2 — a LAMBDA body is a RETURN BARRIER: `RETURN` inside it returns from
        # the lambda, so it must not unwind the enclosing method's frames.
        body = fn(e.body_stmts, _BARRIER) if e.body_stmts else e.body_stmts
        if inner is e.body_expr and body is e.body_stmts:
            return e
        return dc.replace(e, body_expr=inner, body_stmts=body)
    if not is_dataclass(e) or not type(e).__name__.startswith("Ir"):
        return e  # ResolvedType / Span / TypeId — no lambdas
    edits = {}
    # Only the fields that can hold an IR node; a lambda is never in the type layer.
    for field_name in child_field_names(type(e)):
        v = getattr(e, field_name, None)
        # SKIP nested STATEMENTS — a statement body is `_rebuild_nested`'s job and
        # it has already mapped them; descending here would process them twice.
        # The skip is on the FIELD VALUE, never on `e` itself: `_rebuild_nested`
        # calls this WITH a statement, so guarding the entry point would make the
        # whole walk a no-op (it did, until this was fixed).
        if isinstance(v, ir.IrStmt):
            continue
        if isinstance(v, tuple):
            if v and isinstance(v[0], ir.IrStmt):
                continue  # a body tuple
            nv = tuple(_map_lambdas(x, fn) for x in v)
            if any(a is not b for a, b in zip(nv, v)):
                edits[field_name] = nv
        elif is_dataclass(v):
            nv = _map_lambdas(v, fn)
            if nv is not v:
                edits[field_name] = nv
    return dc.replace(e, **edits) if edits else e


class _Region(NamedTuple):
    """What KIND of scope a nested body is — the four facts the terminator table
    asks about. Carried from `_rebuild_nested`, which is the only place that knows
    which field of which node a body came from."""

    label: str | None = None  # `LABEL <name>` — the labelled jump target
    is_loop_body: bool = False  # a bare CONTINUE stops here
    is_break_stop: bool = False  # a bare BREAK stops here
    is_ret_barrier: bool = False  # a RETURN here returns from a LAMBDA, not the method
    is_try_region: bool = False  # an EXCEPTION here is dispatched by the enclosing TRY
    # A TRY BODY only (never its RECOVER / FINALLY, whose TRY does not catch what
    # they raise): the `_Handler` a pad stopping here catches with.
    handler: "_Handler | None" = None
    # A TRY BODY or RECOVER body of a TRY that has a FINALLY (never the FINALLY
    # itself, which its own TRY does not re-run): `(try_id, pad_id)` of that TRY, the
    # FINALLY a pad stopping here runs and the pad the unwind goes to after it.
    finally_of: tuple[int, int | None] | None = None
    # The implicit locals declared at the body's top: a pipe statement's SUCCESS body
    # owns its owned slots (`_slot_lets`), a SYNCHRONIZED body its lock (`_lock_let`),
    # a STATUS MATCH arm its read binding (`_bind_lets`).
    slot_lets: tuple = ()


class _Handler(NamedTuple):
    """What a pad stopping at a TRY body needs to say it catches."""

    catches: tuple  # IrCatchClause, the TRY's RECOVERs in source order
    on_no_match: int | None  # the IrTry statement's own pad_id
    span: object  # the first RECOVER's
    catch_all: bool = False  # the TRY handles every unwind (IrMain's)


_PLAIN = _Region()
_LOOP = _Region(is_loop_body=True, is_break_stop=True)
# F1 — `IrParallel` lowers to `spawn([&]{ ... })`, so a RETURN inside returns from
# the LAMBDA. Dropping the enclosing method's locals there frees the calling
# thread's stack out from under it. `IrConcurrent` is NOT a barrier.
_BARRIER = _Region(is_ret_barrier=True)
# A TRY body, each RECOVER body and the FINALLY body: an exception raised inside is
# the TRY's to dispatch, so a pad stops here. Invisible to every jump row.
_TRY = _Region(is_try_region=True)


class _Frame:
    """One lexical scope on the walk stack. `lets` grows as the scan passes each
    declaration, so a jump only ever unwinds what has actually been declared
    ABOVE it — which is what makes a single linear pass correct here."""

    __slots__ = ("region", "lets", "decls", "serial")

    def __init__(self, region: _Region, serial: int = 0):
        """Does:    opens an empty frame for one lexical scope.
        When:    _insert_body, once per scope it walks.
        Expects: region: the scope's _Region. serial: the frame's number, unique in the
                 body (ctx.frames).
        Returns: nothing.
        Mutates: self: region, serial, and empty `lets` and `decls`.
        Fails:   never.
        Errors:  never.
        """
        self.region = region
        self.lets: list = []
        # A per-body serial for each entry of `lets`, parallel to it: the pad's dedup
        # identity for a DECLARATION. Not the name (sibling scopes reuse names) and
        # not `id()` (test_nid_grep_zero keeps object identity out of the compiler).
        self.decls: list[int] = []
        # Distinguishes two TRY regions (or two lambda bodies) whose live sets are
        # equal: their pads dispatch differently, so they must not dedup together.
        self.serial = serial


class _Ctx:
    """Per-BODY walk state. `moved` is method-scoped.

    PATH-SENSITIVE at a branch (`_insert_branching`): each arm starts with the moves made
    before the branch, and only arms that fall through reach the join. Loops and TRY keep
    the linear rule — a move inside them poisons the name for every LATER exit, including
    exits on paths where the move did not happen. That over-suppresses, and
    over-suppression is a LEAK while under-suppression is a USE-AFTER-FREE. The two errors
    are not symmetric, so the conservative direction is the only one available there until
    per-local drop flags exist (named as Part 3)."""

    __slots__ = (
        "idx",
        "moved",
        "pads",
        "frames",
        "lets",
        "temps",
        "tries",
        "rets",
        "syncs",
        "lent",
    )

    def __init__(self, idx):
        """Does:    opens the walk state for one body.
        When:    insert_module_drops, once per body; _insert_body when it is given no ctx.
        Expects: idx: the method index (`index_methods`), or {} when there is none.
        Returns: nothing.
        Mutates: self: every counter at 0, empty `moved` and `pads`, empty `lent`.
        Fails:   never.
        Errors:  never.
        """
        self.idx = idx
        self.moved: set[str] = set()
        # The body's pad table, keyed on (stop frame, declarations) — see `_pad_for`.
        self.pads: dict = {}
        self.frames = 0
        self.lets = 0
        self.temps = 0  # the next `$t<n>` — one counter per body
        self.tries = 0  # the next `IrTry.try_id` — one counter per body
        self.rets = 0  # the next `_ev_ret<n>` (`_split_return`) — one per body
        self.syncs = 0  # the next `IrSynchronized.sync_id` — one counter per body
        self.lent: frozenset = frozenset()  # value locals a `=@` borrows (`_lent_values`)

    def note_moves(self, s) -> None:
        """Does:    records every ownership transfer statement `s` performs.
        When:    _insert_body, on each statement before its exits and its pad are worked
                 out.
        Expects: s: an IR statement.
        Returns: nothing.
        Mutates: self.moved, adding the local a `:=` MOVE consumes, every pipe slot the
                 statement reads, the field path of `x := d.name`, the field paths handed to
                 an owning parameter or a struct CREATE, and every bare local a non-FOREIGN
                 call moves or whose fate it cannot tell (POSSIBLY MOVED: it leaks, never
                 corrupts).
        Fails:   never.
        Errors:  none of its own; an error resolving a callee propagates.
        """
        n = moved_source_name(s)  # `:=` of a bare owning local
        if n:
            self.moved.add(n)
        self.moved |= _slot_reads(s)  # a pipe slot is consumed by its read
        # `x := d.name` moves ONE object out of a stack struct.
        if getattr(s, "is_move", False):
            src = s.init if isinstance(s, ir.IrLet) else getattr(s, "value", None)
            fp = _field_path(src)
            if fp:
                self.moved.add(fp)
        for call in _iter_calls(s):
            if not getattr(call, "is_foreign", False):
                self.moved |= _moved_field_args(call, self.idx)
        for call in _iter_calls(s):
            # A FOREIGN call CANNOT take ownership, so its arguments are never
            # moved and their drops must survive.
            #
            # Without this the conservative rule below suppresses them: a
            # `FOREIGN::` callee never resolves, so every argument lands in
            # `unknown` and is read as possibly-moved. That was harmless while
            # arrays were not droppable — it is not now. `Stdio.readByte` is the
            # shape: `char8[] slot = CREATE(1)` handed to `FOREIGN::read(0, slot, 1)`
            # as a BORROW, still owned by the frame, owed a free at both returns.
            # Under C++ the drop is stripped and nothing notices; under LLVM every
            # FFI buffer in the kernel leaks.
            #
            # Safe as a blanket rule because ownership cannot cross the boundary:
            # there is no owning param on any `FOREIGN BIND` in the kernel, and a C
            # function has no way to release an Envzn value. If a bind ever needs
            # to consume one, that is a language decision (and a diagnostic), not
            # something this pass should infer from an unresolved callee.
            if getattr(call, "is_foreign", False):
                continue
            mv, unknown = arg_moved_names(call, self.idx)
            # `unknown` joins `moved`: an unresolvable callee (a free function,
            # `IrCreate`) yields no verdict, and the safe reading of "no verdict"
            # is POSSIBLY MOVED. Leaks, never corrupts.
            self.moved |= mv | unknown


def _iter_calls(s):
    """Does:    collects every IrCall / IrCreate in this statement's own EXPRESSIONS.
    When:    _Ctx.note_moves.
    Expects: s: an IR statement.
    Returns: the calls, in walk order (a call before the calls in its operands); an empty
             list when there are none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Stops at nested statements for the same reason `_map_lambdas` does: a nested
    body is visited in its own right, and descending here would double-count its
    moves into the enclosing frame.
    """
    seen: list = []

    def walk(e):
        """Does:    records `e` when it is a call, then visits its child fields.
        When:    _iter_calls, first on the statement, then recursively.
        Expects: e: an IR node, or any other value.
        Returns: nothing.
        Mutates: the enclosing `seen` list.
        Fails:   never; a nested statement or body tuple is skipped, and a value that is not
                 an `Ir` dataclass ends the descent.
        Errors:  never.
        """
        if isinstance(e, (ir.IrCall, ir.IrCreate)):
            seen.append(e)
        if not is_dataclass(e) or not type(e).__name__.startswith("Ir"):
            return
        # Only the fields that can hold an IR node; a call is never in the type layer.
        for field_name in child_field_names(type(e)):
            v = getattr(e, field_name, None)
            if isinstance(v, ir.IrStmt):
                continue
            if isinstance(v, tuple):
                if v and isinstance(v[0], ir.IrStmt):
                    continue
                for x in v:
                    walk(x)
            elif is_dataclass(v):
                walk(v)

    walk(s)
    return seen


# The fifth question `_frames_to_unwind` answers: not a statement, but "an exception
# raised here".
_EXCEPTION = object()

_TERMINATORS = (
    ir.IrReturn,
    ir.IrMultiReturn,
    ir.IrBreak,
    ir.IrContinue,
    ir.IrPanic,
    ir.IrUnreachable,
)


def _frames_to_unwind(stack, s) -> list:
    """Does:    lists the scopes a terminator, or an exception (`_EXCEPTION`), leaves, as
             indices into `stack`, INNERMOST FIRST.
    When:    _insert_body, on each terminator; _exit_drops; _pad_for, with `_EXCEPTION`.
    Expects: stack: the frames, outermost first. s: a statement, or `_EXCEPTION`.
    Returns: the indices the table below names; an empty list for PANIC, UNREACHABLE and
             any statement that is not a terminator.
    Mutates: nothing.
    Fails:   returns an empty list, unwinding NOTHING, when a BREAK / CONTINUE target is not
             on the stack.
    Errors:  never.

    The table:

      IrReturn / IrMultiReturn  all, stopping at the first `is_ret_barrier`
      IrBreak(None)             up to and including the nearest `is_break_stop`
      IrBreak(L)                up to and including the frame labelled L
      IrContinue(None)          up to and including the nearest `is_loop_body`
      IrContinue(L)             up to and including the body frame of loop L
      IrUnreachable             none — it stops the program without unwinding
      IrPanic                   none — the LANDING PAD owns the exceptional edge
      _EXCEPTION (the pad)      all, stopping at the first `is_ret_barrier` or
                                `is_try_region`

    A jump whose target is not on the stack unwinds NOTHING rather than guessing:
    a wrong frame count is a double free or a leak, and an unresolved label is a
    front-end question (E4036/E4037), not this pass's to answer.
    """
    if s is _EXCEPTION:
        out = []
        for i in range(len(stack) - 1, -1, -1):
            out.append(i)
            r = stack[i].region
            if r.is_ret_barrier or r.is_try_region:
                break
        return out
    if isinstance(s, (ir.IrPanic, ir.IrUnreachable)):
        return []
    if isinstance(s, (ir.IrReturn, ir.IrMultiReturn)):
        out = []
        for i in range(len(stack) - 1, -1, -1):
            out.append(i)
            if stack[i].region.is_ret_barrier:
                break
        return out
    if isinstance(s, ir.IrBreak):
        stops = (lambda r: r.is_break_stop) if s.label is None else (lambda r: r.label == s.label)
    elif isinstance(s, ir.IrContinue):
        stops = (lambda r: r.is_loop_body) if s.label is None else (lambda r: r.label == s.label)
    else:
        return []
    out, found = [], False
    for i in range(len(stack) - 1, -1, -1):
        out.append(i)
        if stops(stack[i].region):
            found = True
            break
    return out if found else []


# A RETURN'S VALUE IS EVALUATED AT THE RETURN, and the drops it owes sit in front
# of it, so a value that READS a dropped local reads freed memory:
#
#     ByteBuffer utf8 := name INTO ByteBuffer
#     REFERENCE binary[] nb =@ utf8->data()
#     RETURN (keyBytesAre(id, nb, 0, nb.length))   -> drop nb, drop utf8, ret <call>
#
# `returned_names` only spares a local the value IS, not one it reads. C++ never
# showed it — clang builds the return value before the destructors run — but the
# EvIR said otherwise, and an LLVM backend reads the EvIR. The fix is the order
# C++ already has: the value goes into a local of its own, then the drops, then
# the return of that local, which `returned_names` spares. Only a value that reads
# something the exit drops is split, so every other RETURN is unchanged.
def _reads_dropped(vals, drops) -> bool:
    """Does:    tests whether a terminator's values read a local or parameter whose root an
             exit drop names.
    When:    _split_return, deciding which RETURN values to hoist ahead of the drops.
    Expects: vals: the return values. drops: the IrDrops the exit owes.
    Returns: True when an IrVarRef bound LOCAL or PARAM in some value names the root (the
             part before the first `.`) of a drop's var.
    Mutates: nothing.
    Fails:   returns False when there are no drops.
    Errors:  never.
    """
    roots = {d.var.split(".", 1)[0] for d in drops}
    if not roots:
        return False
    for v in vals:
        for n in iter_nodes(v):
            if (
                isinstance(n, ir.IrVarRef)
                and n.name in roots
                and n.binding in (ir.Binding.LOCAL, ir.Binding.PARAM)
            ):
                return True
    return False


def _drops_field_root(v, drops) -> bool:
    """Does:    tests whether `v` is a by-value field path (`r.size`) whose root `r`, or an
             ancestor of its path, the exit drops — not merely a sibling field.
    When:    _split_return.
    Expects: v: a return value. drops: the IrDrops the exit owes.
    Returns: True when so. False for a value that is not a field path, for an owning field
             (the RETURN moves it out), and when only the path itself or a sibling is
             dropped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    path = _field_path(v)
    if path is None or is_owning_handle(getattr(v, "type", None)):
        return False
    return any(
        d.var == path.split(".", 1)[0] or path.startswith(d.var + ".")
        for d in drops
        if d.var != path
    )


def _settled(v) -> bool:
    """Does:    tests whether `v` is unchanged by anything another thread does once a lock is
             released.
    When:    _split_return, on an exit that releases a SYNCHRONIZED lock.
    Expects: v: a return value.
    Returns: True for a read of a local or parameter that is not a BORROW, and for an
             expression built only of literals, EMPTY and NONE; False for anything else,
             which may read what the lock guards.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(v, ir.IrVarRef):
        return (
            v.binding in (ir.Binding.LOCAL, ir.Binding.PARAM)
            and getattr(v, "value_shape", None) is not ValueShape.BORROW
        )
    return all(
        type(n).__name__.endswith("Lit") or isinstance(n, (ir.IrEmpty, ir.IrNone))
        for n in iter_nodes(v)
    )


def _split_return(stack, s, ctx) -> tuple:
    """Does:    hoists a RETURN's values into locals ahead of the drops its exit owes, when a
             value reads something the exit drops, or must be read while a lock is held.
    When:    _insert_body, on each RETURN / MULTIRETURN, after its moves are noted.
    Expects: stack: the frames. s: an IrReturn or IrMultiReturn. ctx: the body's _Ctx.
    Returns: `(lets, ret)`: one VALUE IrLet `_ev_ret<n>` per value that needs it, in order,
             and the terminator rewritten to return those locals in their place.
    Mutates: ctx.rets, advanced once per local made.
    Fails:   returns `()` when no value needs it, the common case.
    Errors:  never.
    """
    vals = (
        (s.value,)
        if isinstance(s, ir.IrReturn) and s.value is not None
        else tuple(s.values or ())
        if isinstance(s, ir.IrMultiReturn)
        else ()
    )
    rows = _exit_drops(stack, s, ctx)
    drops = [d for d in rows if isinstance(d, ir.IrDrop)]
    # A RELEASE on this exit: the value must be read while the lock is still held,
    # so anything that is not settled once the lock goes is hoisted too, as C++
    # computes a return value inside its lock guard's scope.
    releases = any(isinstance(d, ir.IrSynchRelease) for d in rows)
    # A value that IS a local, or a field path of one, is already spared by the
    # skip set (`returned_names` / `_returned_field_paths`): nothing to split —
    # EXCEPT a field path whose ROOT (or an ancestor path) the exit still drops,
    # read by value. `RETURN (r.size)` spares the path `r.size`, but `IrDrop r`
    # would stay in front of it, so the IR would read `r` after its own drop; under
    # last-use liveness that drop would end the borrow `r` early and an E6048 on
    # `.part := …` between the bind and the RETURN would be lost
    # (compiler-battery/e6048_selfFieldMutatedWhileBorrowed). An OWNING field is
    # moved out by the RETURN, which is what the path skip already handles.
    split = [
        (
            not isinstance(v, ir.IrVarRef)
            and (_field_path(v) is None or _drops_field_root(v, drops))
            and _reads_dropped((v,), drops)
        )
        or (releases and not _settled(v))
        for v in vals
    ]
    if not any(split):
        return ()
    lets: list = []
    new_vals: list = []
    for v, needs in zip(vals, split):
        if not needs:
            new_vals.append(v)
            continue
        name = f"_ev_ret{ctx.rets}"
        ctx.rets += 1
        # Every concrete IrExpr carries `type` and `span`; the base cannot declare
        # them (nodes.IrExpr), so they are read the way the base allows.
        vt, vs = getattr(v, "type"), getattr(v, "span")
        lets.append(ir.IrLet(name=name, type=vt, init=v, kind=ir.AssignKind.VALUE, span=s.span))
        new_vals.append(ir.IrVarRef(name=name, type=vt, span=vs))
    if isinstance(s, ir.IrReturn):
        return tuple(lets), dc.replace(s, value=new_vals[0])
    return tuple(lets), dc.replace(s, values=tuple(new_vals))


def _exit_drops(stack, s, ctx, leaves=None) -> list:
    """Does:    lists the drops a terminator owes, innermost scope first and reverse-declaration
             within each — I.I(d)'s ordering rule, applied across the scopes the jump leaves
             rather than only within one.
    When:    _insert_body, placing them in front of each terminator; _split_return, to see
             what the exit drops.
    Expects: stack: the frames. s: the terminator. ctx: the body's _Ctx. leaves: the frame
             indices from _frames_to_unwind, or None to work them out.
    Returns: the IrDrops and IrSynchReleases. A moved or returned local, and a moved or
             returned field path, is skipped — never a `=@` binding, which is not
             move-excluded.
    Mutates: nothing.
    Fails:   returns an empty list when nothing is owed or the jump unwinds nothing.
    Errors:  never.
    """
    skip = set(ctx.moved) | returned_names(s) | _returned_field_paths(s)
    out: list = []
    for i in _frames_to_unwind(stack, s) if leaves is None else leaves:
        for let in reversed(stack[i].lets):
            if not _droppable(let):  # a stack struct: its objects
                out.extend(_drops_for(let, skip, ctx.idx, s.span, _marks_scope(let, ctx)))
                continue
            # A BORROW BINDING is never move-excluded. It owns nothing, so it
            # cannot be moved out — and its `IrDrop` is not a teardown at all but
            # the RELEASE marker `verify/loan_flow` pops the live loan on. Letting
            # the move set reach it would keep a loan alive past its scope and make
            # the borrow checker MORE permissive, which is the one direction a
            # memory-safety pass must never drift. (3 kernel sites, found by the
            # drop audit: `String.view`/`ByteBuffer.view`/`StringView.view`.)
            if let.kind is not ir.AssignKind.REFBIND and let.name in skip:
                continue
            # a pipe slot / a lock: named apart; a RECOVER binding: dropped through its tag
            if isinstance(let, (_SlotLet, _LockLet, _RecoverLet)):
                out.extend(_drops_for(let, skip, ctx.idx, s.span))
                continue
            out.append(
                _drop(let.name, let.type, s.span, owns=let.kind is not ir.AssignKind.REFBIND)
            )
    return out


# ── STATEMENT TEMPORARIES ────────────────────────────────────────────────────
# An OWNING value built inside an expression and only LENT there has no name, so
# nothing above can drop it: every drop in this file is keyed on an `IrLet`. The
# shapes are ordinary —
#
#     RETURN (("-")->concat(digits))        a literal as the RECEIVER
#     s->startsWith("--")                    a literal to a REFERENCE parameter
#     makeName()->length()                   a call's result, used and gone
#
# — and C++ destroys each at the end of its full expression without being asked.
#
# WHAT IS A TEMPORARY. A FRESH owning value (not a read of something that already
# has an owner) sitting in a position that BORROWS it. The positions are a closed
# list, and each is a rule the compiler already holds:
#
#     IrCall.recv                the receiver is borrowed for the call
#     IrCall.args / IrCreate.args   when the callee's PARAMETER does not own
#                                (`shape_queries.arg_borrowed` — the same `owns`
#                                stamp `arg_moved_names` reads for a named local)
#     IrGetPointee / IrAddressOf the node IS "an owner, lent as a pointer"
#     IrStatusLit.msg, IrAssert.message, IrPanic.args
#                                a message is copied out of, never kept
#     IrExprStmt.expr            a result nobody took
#
# EVERYWHERE ELSE IS "NOT OURS TO DROP" — an initializer, an assigned or returned
# value, an owning argument, an array element, and every position this list does
# not name. (An array literal's elements but the last are HELD — `_holds` — named
# and in the statement's pad, never in a `temp_drops`: the array owns them on the
# normal path, and nothing does if a later element unwinds.) That default is deliberate and it is the same one the rest of the
# file takes: a temporary missed here LEAKS; one dropped that something else also
# owns is a DOUBLE FREE. Only the first is survivable, so only a position known to
# borrow yields a drop.
#
# ORDER. Creation order is evaluation order — a node's operands before the node,
# fields in declaration order (`recv` before `args`) — and the drops are its
# reverse, as for a scope.
#
# A LAMBDA is a barrier: a temporary inside its body belongs to the call that runs
# the body, not to the statement that merely builds the closure. Its block body is
# walked as a body of its own (`_map_lambdas`); an EXPRESSION-bodied lambda's
# temporaries are not stamped yet (a leak, and a short list — see the audit).
_NOT_FRESH = tuple(
    c
    for c in (
        getattr(ir, n, None)
        for n in (
            "IrVarRef",
            "IrFieldRead",
            "IrSelf",
            "IrIndex",
            "IrMultiIndex",
            "IrProvenReadAt",
            "IrProvenWriteAt",
            "IrElementRef",
            "IrPipeRead",
            "IrNone",
            "IrLambda",
        )
    )
    if c is not None
)

# Statements whose own expression fields are evaluated on a path that never
# reaches "after the statement": the message is built, then the frame unwinds.
# Their temporaries are the PAD's alone.
_NO_NORMAL_PATH = (ir.IrPanic, ir.IrAssert)


def _is_message_read(e) -> bool:
    """Does:    tests whether `e` is `$!`, a STATUS message read.
    When:    _is_fresh_owner and _lends.
    Expects: e: an IR expression.
    Returns: True for an IrPipeRead of kind STATUS_MSG; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Unlike a value slot, which the pipe temp owns, it BUILDS a String at the read (C++
    `_string_from_utf8(…message)`, LLVM a heap String), so it is a fresh owner like a call
    result.
    """
    return isinstance(e, ir.IrPipeRead) and e.slot_kind is ir.PipeSlotKind.STATUS_MSG


def _is_fresh_owner(e) -> bool:
    """Does:    tests whether `e` is a FRESH owning value: one built here, not a read of
             something that already has an owner.
    When:    _name_temps, deciding whether a value in a lending position is a temporary.
    Expects: e: an IR node.
    Returns: True for an IrExpr that is not a read (a variable, field, element, pipe slot,
             NONE or LAMBDA: `_NOT_FRESH`) — a `$!` message read excepted — whose
             value_shape is OWNING and whose type is an owning handle; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        isinstance(e, ir.IrExpr)
        and (not isinstance(e, _NOT_FRESH) or _is_message_read(e))
        and getattr(e, "value_shape", None) is ValueShape.OWNING
        and is_owning_handle(getattr(e, "type", None))
    )


def _lends(parent, fname: str, i, idx) -> bool:
    """Does:    tests whether `parent` only BORROWS the value in its field `fname` (element
             `i`).
    When:    _name_temps, for each child expression.
    Expects: parent: an IR expression. fname: the field's name. i: the element index in a
             tuple field, or None for a single field. idx: the method index.
    Returns: True for an IrCall's receiver; an IrCall / IrCreate argument arg_borrowed says
             is borrowed; the `inner` of an IrGetPointee or IrAddressOf; an IrStatusLit's
             computed `msg` (not a string literal, not a relayed `$!`). False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; whatever arg_borrowed raises propagates.
    """
    if isinstance(parent, ir.IrCall):
        if fname == "recv":
            return True
        return fname == "args" and arg_borrowed(parent, i, idx)
    if isinstance(parent, ir.IrCreate):
        return fname == "args" and arg_borrowed(parent, i, idx)
    if isinstance(parent, (ir.IrGetPointee, ir.IrAddressOf)):
        return fname == "inner"
    if isinstance(parent, ir.IrStatusLit):
        # A LITERAL message builds no String on either backend: LLVM copies the
        # constant's bytes into the STATUS's inline field, C++ passes it as a
        # `const char*` (`_STATUS_FAILURE`). Nothing exists to drop, so it is no
        # temporary.
        # A computed message (a call, a `format`) is one, and keeps its stamps.
        # `FAILURE($!)` RELAYS the message: both backends copy its 128 bytes into the new
        # STATUS and build no String, so a bare `$!` there is no temporary either.
        return (
            fname == "msg"
            and not isinstance(parent.msg, ir.IrStringLit)
            and not _is_message_read(parent.msg)
        )
    return False


def _root_lends(stmt, fname: str) -> bool:
    """Does:    asks _lends's question of a statement's own expression field.
    When:    _stamp_temps, for each of the statement's top-level expressions.
    Expects: stmt: an IR statement. fname: the field's name.
    Returns: True for IrExprStmt.expr, IrAssert.message and IrPanic.args; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        (isinstance(stmt, ir.IrExprStmt) and fname == "expr")
        or (isinstance(stmt, ir.IrAssert) and fname == "message")
        or (isinstance(stmt, ir.IrPanic) and fname == "args")
    )


def _holds(parent, fname: str, i, n: int) -> bool:
    """Does:    tests whether element `i` (of `n`) of `parent`'s field `fname` is owned by
             NOBODY while later work in the same expression can still unwind.
    When:    _name_temps, for each element of a tuple field.
    Expects: parent: an IR expression. fname: the field's name. i: the element index.
             n: the tuple's length.
    Returns: True for every element of an IrArrayLit's `elements` but the last; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Each element moves into the array, but the array is not built until the last one is.
    The last is built at the point
    the literal completes, so nothing after it can strand it.
    """
    return isinstance(parent, ir.IrArrayLit) and fname == "elements" and i < n - 1


def _name_temps(e, lent: bool, ctx, made: list, held: bool = False):
    """Does:    names every temporary in `e`'s subtree, in creation order.
    When:    _stamp_root, on each full expression; it recurses into itself.
    Expects: e: an IR expression, or any other value. lent: True when e's parent only
             borrows it. ctx: the body's _Ctx. made: the list to append to. held: True for
             a held array-literal element (_holds).
    Returns: `e` with each temporary's `temp` set to `$t<n>`; the same object when it holds
             no temporary. A LAMBDA, or a value that is not an expression, comes back
             unchanged.
    Mutates: made, appended with `(IrDrop, on_normal_path)` per temporary; ctx.temps,
             advanced per temporary.
    Fails:   never.
    Errors:  never.

    A HELD value (`_holds`) is named the same way, but it is dropped only if the
    expression unwinds: on the normal path it has an owner by the time the
    expression ends, so no `temp_drops` names it.
    """
    if isinstance(e, ir.IrLambda) or not isinstance(e, ir.IrExpr):
        return e
    edits = {}
    for f in fields_of(e):
        v = getattr(e, f.name)
        if isinstance(v, ir.IrExpr):
            nv = _name_temps(v, _lends(e, f.name, None, ctx.idx), ctx, made)
            if nv is not v:
                edits[f.name] = nv
        elif isinstance(v, tuple) and v and isinstance(v[0], ir.IrExpr):
            nv = tuple(
                _name_temps(
                    x, _lends(e, f.name, i, ctx.idx), ctx, made, _holds(e, f.name, i, len(v))
                )
                for i, x in enumerate(v)
            )
            if any(a is not b for a, b in zip(nv, v)):
                edits[f.name] = nv
    if (lent or held) and _is_fresh_owner(e):
        name = f"$t{ctx.temps}"
        ctx.temps += 1
        made.append((_drop(name, e.type, e.span), lent))  # a temporary is a fresh owner
        edits["temp"] = name
    return dc.replace(e, **edits) if edits else e


def _stamp_root(e, lent: bool, ctx, temps: list, normal: bool):
    """Does:    stamps one FULL EXPRESSION: names its temporaries and, on the normal path,
             hangs their drops on the root in reverse creation order.
    When:    _stamp_temps, on each expression a statement or its records hold.
    Expects: e: the root expression. lent: whether the statement only borrows it
             (_root_lends). ctx: the body's _Ctx. temps: the statement's pad rows.
             normal: False for a statement with no normal path (PANIC, ASSERT).
    Returns: `e` with its temporaries named and, when `normal`, `temp_drops` holding the
             lent ones' drops, newest first; `e` itself when it holds no temporary.
    Mutates: temps, appended with every temporary's IrDrop, held or lent: each is a row of
             the statement's pad; ctx.temps, through _name_temps.
    Fails:   never.
    Errors:  never.
    """
    made: list = []
    e = _name_temps(e, lent, ctx, made)
    if not made:
        return e
    temps.extend(d for d, _ in made)
    ends = tuple(reversed([d for d, on_normal in made if on_normal]))
    return dc.replace(e, temp_drops=ends) if normal and ends else e


def _stamp_temps(node, ctx, temps: list, stmt=None):
    """Does:    stamps the temporaries of every one of a statement's OWN full expressions.
    When:    _insert_body, on each statement before its pad is chosen; it recurses into the
             clause / arm / slot records inside the statement.
    Expects: node: a statement, or a clause/arm/slot record inside one. ctx: the body's
             _Ctx. temps: the statement's pad rows. stmt: the statement `node` belongs to,
             or None when `node` is the statement.
    Returns: `node` with its expressions stamped; the same object when nothing changed.
    Mutates: temps and ctx.temps, through _stamp_root.
    Fails:   never.
    Errors:  never.

    Generic over dataclass fields for the reason `_map_lambdas` is; STOPS at nested
    statements (and cleanup pads) — a body is a scope of its own and its statements are
    stamped when the walk reaches them.
    """
    stmt = node if stmt is None else stmt
    normal = not isinstance(stmt, _NO_NORMAL_PATH)
    edits = {}
    for f in fields_of(node):
        v = getattr(node, f.name)
        if isinstance(v, ir.IrExpr):
            nv = _stamp_root(v, node is stmt and _root_lends(stmt, f.name), ctx, temps, normal)
        elif isinstance(v, tuple) and v and not isinstance(v[0], ir.IrStmt):
            nv = tuple(
                _stamp_root(x, node is stmt and _root_lends(stmt, f.name), ctx, temps, normal)
                if isinstance(x, ir.IrExpr)
                else (
                    _stamp_temps(x, ctx, temps, stmt)
                    if is_dataclass(x)
                    and type(x).__name__.startswith("Ir")
                    and not isinstance(x, (ir.IrStmt, ir.IrCleanupPad))
                    else x
                )
                for x in v
            )
            if not any(a is not b for a, b in zip(nv, v)):
                nv = v
        else:
            continue
        if nv is not v:
            edits[f.name] = nv
    return dc.replace(node, **edits) if edits else node


def _clear_temps(node):
    """Does:    undoes _stamp_temps: every `temp` / `temp_drops` under `node`'s own
             expressions goes back to unset.
    When:    _strip_body and _unstamp_body, for the drop-free and pad-free views; it
             recurses into the records inside a statement.
    Expects: node: a statement, or a clause/arm/slot record inside one.
    Returns: `node` with its temporaries cleared; the same object when nothing changed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """

    def clear(e):
        """Does:    clears one expression's temporary stamp.
        When:    map_exprs, on each expression under the statement.
        Expects: e: an IrExpr.
        Returns: a copy with `temp` None and `temp_drops` empty, or `e` itself when neither
                 was set.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if e.temp is not None or e.temp_drops:
            return dc.replace(e, temp=None, temp_drops=())
        return e

    edits = {}
    for f in fields_of(node):
        v = getattr(node, f.name)
        if isinstance(v, ir.IrExpr):
            nv = map_exprs(v, clear)
        elif isinstance(v, tuple) and v and not isinstance(v[0], ir.IrStmt):
            nv = tuple(
                map_exprs(x, clear)
                if isinstance(x, ir.IrExpr)
                else (
                    _clear_temps(x)
                    if is_dataclass(x)
                    and type(x).__name__.startswith("Ir")
                    and not isinstance(x, (ir.IrStmt, ir.IrCleanupPad))
                    else x
                )
                for x in v
            )
            if not any(a is not b for a, b in zip(nv, v)):
                nv = v
        else:
            continue
        if nv is not v:
            edits[f.name] = nv
    return dc.replace(node, **edits) if edits else node


def _pad_for(stack, ctx, temps=()) -> int | None:
    """Does:    chooses the landing pad for an exception raised at this point, making it on
             first use.
    When:    _insert_body, on each statement after its moves are noted and its temporaries
             stamped.
    Expects: stack: the frames. ctx: the body's _Ctx. temps: the statement's temporaries'
             IrDrops, in creation order.
    Returns: the pad's `pad_id`.
    Mutates: ctx.pads, gaining an IrCleanupPad (a CATCH pad, with the TRY's handler facts,
             when the walk stops at a TRY body; stating the TRY's FINALLY and the pad after
             it, when it stops at the body or a RECOVER body of a TRY with a FINALLY) when
             none has this key: the stop frame's
             serial when it dispatches or belongs to another function, the live
             declarations' serials, and the temporaries' names.
    Fails:   returns None when the unwinder has nothing to do here: no live owned local, no
             temporary, and not inside a TRY region.
    Errors:  never.

    Called AFTER the statement's own moves are noted: a local moved into the call that
    raises is the callee's to drop, never the pad's. `returned_names` is deliberately
    NOT excluded — a RETURN's value is still the frame's while its expression runs.

    BORROWS STAY OUT. A `=@` drop is loan_flow's release marker, not a teardown; in a
    pad it would make a borrow-only frame owe a landing pad with nothing to do, which
    the pad filter forbids.

    Inside a TRY region the pad exists even when EMPTY — the RECOVER / FINALLY is the
    work the unwinder has to do. Anywhere else, an empty set is None: a plain `call`.
    """
    leaves = _frames_to_unwind(stack, _EXCEPTION)
    live = [
        (serial, let)
        for i in leaves
        for serial, let in zip(reversed(stack[i].decls), reversed(stack[i].lets))
        if let.kind is not ir.AssignKind.REFBIND
        and let.name not in ctx.moved
        and _drops_for(let, ctx.moved, ctx.idx, let.span)
    ]  # no marker: a pad has no work for one
    lets = [let for _serial, let in live]
    stop = stack[leaves[-1]] if leaves else None
    in_try = stop is not None and stop.region.is_try_region
    if not lets and not in_try and not temps:
        return None
    # Identity is the DECLARATION (its per-body serial), plus the frame the walk
    # stopped at when that frame dispatches or belongs to another function. Equal
    # key => same landing pad, exactly clang's dedup.
    bound = (
        stop.serial
        if stop is not None and (stop.region.is_try_region or stop.region.is_ret_barrier)
        else None
    )
    # A statement's TEMPORARIES are part of what an exception raised inside it
    # owes, and they are the newest things alive, so they lead the row — reverse
    # creation, then the locals as before. Their names are unique in the body, so a
    # statement with temporaries never shares a pad; one without is keyed exactly
    # as it always was.
    key = (bound, tuple(serial for serial, _let in live), tuple(t.var for t in temps))
    pad = ctx.pads.get(key)
    if pad is None:
        drops = tuple(reversed(temps)) + tuple(
            d for let in lets for d in _drops_for(let, ctx.moved, ctx.idx, let.span)
        )
        h = stop.region.handler if (in_try and stop is not None) else None
        pad = ir.IrCleanupPad(pad_id=len(ctx.pads), drops=drops)
        if h is not None:
            # A CATCH pad. Its drops are the TRY body's own locals (the walk stopped
            # at the TRY), which die before a handler runs and before the exception
            # moves on alike — so `handler_drops` is the same set, written out.
            pad = dc.replace(
                pad,
                catches=h.catches,
                handler_drops=drops,
                on_no_match=h.on_no_match,
                span=h.span,
                catch_all=h.catch_all,
            )
        f = stop.region.finally_of if (in_try and stop is not None) else None
        if f is not None:
            # The TRY's FINALLY runs on the way out — after the drops, and on a
            # catching row only when no clause matches — then the unwind goes on to
            # the TRY statement's own pad (`on_no_match`'s value on a catching row).
            pad = dc.replace(pad, finally_try_id=f[0], then_pad=f[1])
        ctx.pads[key] = pad
    return pad.pad_id


def _rebuild_nested(s, fn):
    """Does:    returns `s` with each of its nested scope-bodies mapped through `fn`, each
             with the _Region it is.
    When:    every body walk in build_ir: _insert_body, _insert_branching, _strip_body and
             _unstamp_body here; coerce_pass, normalize_receivers,
             normalize_reference_sources, normalize_constant_reads, normalize_value_derefs
             and stamp_pipe_subscripts.
    Expects: s: an IR statement. fn: a body-tuple to body-tuple transform, `fn(body,
             region)`.
    Returns: the rebuilt statement. A leaf statement passes through unchanged but for the
             lambdas _map_lambdas reaches; an absent optional body (ELSE, DEFAULT, FINALLY,
             catch-all) stays None — it is not an empty one.
    Mutates: nothing of its own; `fn` may.
    Fails:   never.
    Errors:  none of its own; whatever `fn` raises propagates.

    Shared by both insert and strip so the node coverage lives in one place.

    EVERY path exits through `_map_lambdas`, because a lambda's block body is a
    scope too and it hides in an EXPRESSION — `IrIf`'s clause conditions,
    `IrLoop`'s iterable, `IrMatch`'s subject, a call argument. Handling only the
    statement bodies would reach the scopes the parser indents and miss the ones a
    lambda introduces.
    """

    def opt(b, region=_PLAIN):
        """Does:    maps an optional body, keeping an absent one absent.
        When:    _rebuild_nested, for an ELSE, DEFAULT, FINALLY or catch-all body.
        Expects: b: a body tuple, or None. region: its _Region, _PLAIN by default.
        Returns: `fn(b, region)`.
        Mutates: nothing of its own; `fn` may.
        Fails:   returns None for None.
        Errors:  none of its own; whatever `fn` raises propagates.
        """
        return None if b is None else fn(b, region)

    if isinstance(s, ir.IrIf):
        out = dc.replace(
            s,
            clauses=tuple(dc.replace(c, body=fn(c.body, _PLAIN)) for c in s.clauses),
            else_body=opt(s.else_body),
        )
    elif isinstance(s, ir.IrPipeIf):
        # The success arm owns the slots: the THEN, or the ELSE under `IF NOT`.
        win = _PLAIN._replace(slot_lets=_slot_lets(s))
        out = dc.replace(
            s,
            then_body=fn(s.then_body, _PLAIN if s.negated else win),
            else_body=opt(s.else_body, win if s.negated else _PLAIN),
        )
    elif isinstance(s, ir.IrPipeWhile):
        body_region = _LOOP if s.negated else _LOOP._replace(slot_lets=_slot_lets(s))
        out = dc.replace(s, body=fn(s.body, body_region))
    elif isinstance(s, ir.IrWhenImplements):
        out = dc.replace(s, then_body=fn(s.then_body, _PLAIN), else_body=fn(s.else_body, _PLAIN))
    elif isinstance(s, ir.IrLoop):
        # A loop body stops a bare BREAK and a bare CONTINUE, and carries the
        # label a jump can name explicitly.
        out = dc.replace(s, body=fn(s.body, _LOOP._replace(label=getattr(s, "label", None))))
    elif isinstance(s, ir.IrParallel):
        out = dc.replace(s, body=fn(s.body, _BARRIER))
    elif isinstance(s, ir.IrBlock):
        # A labelled BLOCK is a labelled-BREAK target but NOT a bare-break stop —
        # `BREAK` with no label names a loop, never a block.
        out = dc.replace(s, body=fn(s.body, _Region(label=getattr(s, "label", None))))
    elif isinstance(s, ir.IrSynchronized):
        held = _PLAIN._replace(slot_lets=(_lock_let(s),)) if s.sync_id is not None else _PLAIN
        out = dc.replace(s, body=fn(s.body, held))
    elif isinstance(s, (ir.IrConcurrent, ir.IrUnsafe)):
        out = dc.replace(s, body=fn(s.body, _PLAIN))
    elif isinstance(s, ir.IrMatch):
        out = dc.replace(
            s,
            # A STATUS arm that reads its binding owns it, as a local of the arm
            # (`_bind_lets`); every other arm's region is plain.
            arms=tuple(
                dc.replace(a, body=fn(a.body, _PLAIN._replace(slot_lets=_bind_lets(a))))
                for a in s.arms
            ),
            default_body=opt(s.default_body),
        )
    elif isinstance(s, ir.IrTry):
        # A RECOVER that READS its binding owns the caught Error as a local of the
        # handler (`_recover_lets`). F4 held that the binding borrows the EH runtime's
        # object and owes nothing — true of the C++ backend, where `EvRaised`'s
        # destructor drops it, and false under LLVM, which has no destructor to lean on.
        #
        # All three bodies are `_TRY` regions: a pad inside one stops at the TRY.
        # Only the BODY's catches with the RECOVERs; a stamped TRY says so.
        out = dc.replace(
            s,
            body=fn(s.body, _TRY._replace(handler=_handler(s), finally_of=_finally_of(s))),
            catches=tuple(
                dc.replace(
                    c,
                    body=fn(
                        c.body,
                        _TRY._replace(slot_lets=_recover_lets(c), finally_of=_finally_of(s)),
                    ),
                )
                for c in s.catches
            ),
            finally_body=opt(s.finally_body, _TRY),
            catch_all=opt(s.catch_all, _TRY),
        )
    elif isinstance(s, (ir.IrSnapshot, ir.IrAssert, ir.IrUnreachable, ir.IrStacktrace)) and s.dump:
        # The debug dump is a scope of its own: the Strings its calls build are
        # temporaries it owes drops for, as any body does. It holds no jump, so a
        # plain region.
        out = dc.replace(s, dump=fn(s.dump, _PLAIN))
    else:
        out = s
    return _map_lambdas(out, fn)


def _handler(s) -> "_Handler | None":
    """Does:    gathers the catch facts a pad stopping at a TRY body needs.
    When:    _rebuild_nested, building an IrTry body's _TRY region.
    Expects: s: an IrTry.
    Returns: a _Handler: one IrCatchClause per RECOVER (the try_id, its index, the error
             type's name hash), the TRY's own pad_id as `on_no_match`, the first RECOVER's
             span (the TRY's when it has none), and whether it has a catch-all.
    Mutates: nothing.
    Fails:   returns None before _insert_body numbers the TRY, on the strip / unstamp walks
             (which clear the number first), and for a TRY with no RECOVER and no
             catch-all.
    Errors:  none of its own; whatever type_name_hash raises propagates.
    """
    if s.try_id is None or not (s.catches or s.catch_all is not None):
        return None
    return _Handler(
        catches=tuple(
            ir.IrCatchClause(
                error_type=c.error_type,
                try_id=s.try_id,
                index=i,
                name_hash=type_name_hash(c.error_type),
            )
            for i, c in enumerate(s.catches)
        ),
        on_no_match=s.pad_id,
        span=s.catches[0].span if s.catches else s.span,
        catch_all=s.catch_all is not None,
    )


def _finally_of(s) -> tuple[int, int | None] | None:
    """Does:    gathers the FINALLY facts a pad stopping at a TRY body or RECOVER body needs.
    When:    _rebuild_nested, building an IrTry body's and each RECOVER body's _TRY region.
    Expects: s: an IrTry.
    Returns: `(try_id, pad_id)`: the TRY whose FINALLY the unwind runs, and the TRY
             statement's own pad, where the unwind continues after it (None: resume out of
             the function).
    Mutates: nothing.
    Fails:   returns None before _insert_body numbers the TRY, on the strip / unstamp walks
             (which clear the number first), and for a TRY with no FINALLY.
    Errors:  never.
    """
    if s.try_id is None or s.finally_body is None:
        return None
    return (s.try_id, s.pad_id)


def _owned_param_lets(params, span=None) -> list:
    """Does:    declares each OWNED parameter as a synthetic local of the method's outermost
             scope.
    When:    _insert_body, at the top of a body insert_module_drops hands it with params.
    Expects: params: the method's IrParams, or empty. span: the method's span, or None.
    Returns: one IrLet per parameter with `owns` set and no REFERENCE shape, its init a
             PARAM read of itself, located at the parameter's span, else `span`, else an
             empty Span; an empty list when no parameter owns.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An OWNED parameter (plain non-blittable) is a local of the callee:
    it arrives owned and must be dropped at every exit unless it is moved on or
    returned. Seeded as a synthetic declaration in the
    method's outermost scope, so every exit, pad and move rule a local gets
    applies to it unchanged. A `REFERENCE` parameter is a borrow: never.

    `IrParam` carries no span of its own, so the declaration — and every drop
    derived from it — is located at the METHOD that owns the parameter (`span`).
    Without it the drop had an empty span, which the `.evir` span-completeness
    gate rightly rejects.
    """
    out = []
    for p in params or ():
        if getattr(p, "owns", False) and getattr(p, "ref_shape", None) in (None, RefShape.NONE):
            out.append(
                ir.IrLet(
                    name=p.name,
                    type=p.type,
                    init=ir.IrVarRef(name=p.name, binding=ir.Binding.PARAM, type=p.type),
                    span=getattr(p, "span", None) or span or ir.Span(),
                )
            )
    return out


def _insert_body(stmts, region=_PLAIN, stack=None, ctx=None, params=(), params_span=None) -> tuple:
    """Does:    inserts the drops for one scope: those each TERMINATOR owes for the scopes it
             leaves, then — unless the scope ends in a terminator that unwound it — the
             textual-end drops for what it declared, in reverse-declaration order; and
             recurses into every nested scope.
    When:    insert_module_drops, once per body; itself, through _rebuild_nested, and
             _insert_branching, per arm. The unit tests call it on a bare body.
    Expects: stmts: the body, or None. region: the scope's _Region. stack: the enclosing
             frames, or None at the top. ctx: the body's _Ctx, or None for a fresh one.
             params: the method's IrParams (outermost scope only). params_span: the
             method's span.
    Returns: the new body as a tuple: each statement stamped (temporaries, pad_id, try_id,
             sync_id), a RETURN that reads what its exit drops split, the drops
             ahead of each terminator, a `WHILE NOT` loop's slot drops after it, and the
             trailing drops.
    Mutates: ctx: `moved`, `pads` and every counter. The input statements are replaced,
             never changed.
    Fails:   never.
    Errors:  none of its own; an error resolving a callee propagates.

    The defaults make this callable on a bare body (the unit tests do). An EMPTY
    method index is the honest default for a caller that has none: every callee
    then fails to resolve, so `arg_moved_names` reports its arguments UNKNOWN and
    the pass suppresses their drops — conservative, which is the safe direction.
    """
    stack = [] if stack is None else stack
    ctx = _Ctx({}) if ctx is None else ctx
    ctx.frames += 1
    frame = _Frame(region, ctx.frames)
    for let in _owned_param_lets(params, params_span):
        if _droppable(let) or _holds_objects(let, ctx.idx):
            ctx.lets += 1
            frame.lets.append(let)
            frame.decls.append(ctx.lets)
    for let in region.slot_lets:
        ctx.moved.discard(let.name)  # each entry to the branch owns afresh
        ctx.lets += 1
        frame.lets.append(let)
        frame.decls.append(ctx.lets)
    stack = stack + [frame]
    sub = lambda body, r: _insert_body(body, r, stack, ctx)  # noqa: E731
    out: list = []
    unwound_here = False
    work = list(stmts or ())
    while work:
        s = work.pop(0)
        # Linear scan: a move recorded HERE poisons every LATER exit, which is what
        # makes a single pass leak-safe. Noted before the exit below so a RETURN
        # whose own value expression moves a local sees that move.
        ctx.note_moves(s)
        # A RETURN whose value reads what its exit drops is split into
        # `_ev_ret<n> = value; RETURN (_ev_ret<n>)`, and both go round this loop as
        # ordinary statements. Checked after its moves are noted, so a local the
        # value moves out (and so is not dropped) does not force a split.
        if isinstance(s, (ir.IrReturn, ir.IrMultiReturn)):
            split = _split_return(stack, s, ctx)
            if split:
                work[:0] = [*split[0], split[1]]
                continue
        # A DECLARATION IS A FRESH BINDING. `moved` is keyed by name, so a local
        # moved in one scope used to poison a SIBLING scope's own local of the same
        # name — `int64 want` passed to `insert` in one loop left the next loop's
        # `String want` without a drop (intKeyedDictSmoke). Whatever an earlier
        # binding of this name did, this one starts owned.
        if isinstance(s, ir.IrLet):
            ctx.moved.discard(s.name)
        # `IF NOT call() THEN {…}` with no ELSE: SUCCESS is the implicit arm, and an
        # owned slot is dropped there, so it gets a body (`_strip_body` turns a
        # drops-only body back into None for the C++ view).
        if isinstance(s, ir.IrPipeIf) and s.negated and s.else_body is None and any(s.slot_owns):
            s = dc.replace(s, else_body=())
        # A FOR IN's iterator enters the frame BEFORE the loop's own stamp, so the loop's
        # pad and every pad and exit inside it hold it (`_IterLet`).
        iter_let = _iter_let(s)
        if iter_let is not None:
            ctx.moved.discard(iter_let.name)
            ctx.lets += 1
            frame.lets.append(iter_let)
            frame.decls.append(ctx.lets)
        # THE UNWIND STAMP — before recursing, so a compound statement's pad covers
        # its own expressions (a condition, an iterable) in the scope they run in.
        # `IrUnreachable` aborts without unwinding; an `IrDrop` is never input here.
        if isinstance(s, ir.IrStmt) and not isinstance(s, ir.IrUnreachable):
            # The statement's own temporaries first: they are in its pad.
            temps: list = []
            s = _stamp_temps(s, ctx, temps)
            pid = _pad_for(stack, ctx, tuple(temps))
            if pid is not None:
                s = dc.replace(s, pad_id=pid)
        if isinstance(s, ir.IrTry):
            # Numbered after its own stamp, so `on_no_match` (its pad_id) is known
            # when `_rebuild_nested` hands its body the handler.
            s = dc.replace(s, try_id=ctx.tries)
            ctx.tries += 1
        if isinstance(s, ir.IrSynchronized):
            # Numbered after its own stamp: the block's pad covers evaluating the
            # mutex, before the lock is held, so it owes no release.
            s = dc.replace(s, sync_id=ctx.syncs)
            ctx.syncs += 1
        if isinstance(s, _TERMINATORS):
            leaves = _frames_to_unwind(stack, s)
            out.extend(_exit_drops(stack, s, ctx, leaves))
            out.append(_rebuild_nested(s, sub))
            # Did THAT terminator carry THIS frame's set? Only then may the
            # textual-end copy be suppressed. See the note below.
            unwound_here = (len(stack) - 1) in leaves
            continue
        unwound_here = False
        if isinstance(s, _BRANCHING):
            s = _insert_branching(s, stack, ctx)
        else:
            s = _rebuild_nested(s, sub)
        out.append(s)
        if iter_let is not None:
            # the loop's end, where a BREAK out of it lands too; then out of the frame
            out.extend(_drops_for(iter_let, set(), ctx.idx, s.span))
            at = next(i for i, x in enumerate(frame.lets) if x is iter_let)
            del frame.lets[at]
            del frame.decls[at]
        if isinstance(s, ir.IrPipeWhile) and s.negated:
            # `WHILE NOT call()` EXITS on success: no branch can bind the value, so
            # it is dropped as the loop ends. A BREAK leaves on FAILURE, where the
            # slot is EMPTY and its drop is the null check's no-op.
            for let in _slot_lets(s):
                out.extend(_drops_for(let, ctx.moved, ctx.idx, s.span))
        if isinstance(s, ir.IrLet) and (
            _droppable(s) or _holds_objects(s, ctx.idx) or _marks_scope(s, ctx)
        ):
            ctx.lets += 1
            frame.lets.append(s)
            frame.decls.append(ctx.lets)
    # TRAILING SUPPRESSION, reproduced rather than reinvented:
    # keyed on "this scope ENDS in a terminator", never on "a drop follows a return
    # somewhere" — a drop after an IF that merely CONTAINS a return is still
    # reachable on the fall-through path and must stay.
    #
    # SHARPENED to "ends in a terminator THAT UNWOUND THIS FRAME". The weaker test
    # deleted drops outright: a scope ending in `PANIC` (which carries no drops —
    # the landing pad owns that edge) or in a jump whose label is not on the stack
    # unwinds NOTHING, so suppressing there removes the only copy. Measured on the
    # kernel: 91 owning locals lost their drop entirely, which is a LEAK, and the
    # audit's `droppable_never_dropped` went 0 -> 91 saying exactly that. The
    # suppression is correct ONLY because the exit emitted this frame's set; the
    # condition must therefore test that it did, not merely that a terminator sits
    # there. (This is why translate's own EARLY_EXITS triple excludes IrPanic.)
    if not unwound_here:
        for let in reversed(frame.lets):
            # MOVE-OUT EXCLUSION APPLIES HERE TOO. Without it a local moved into a
            # `CREATE` that then falls off the end of its scope is dropped anyway, by
            # the owner that no longer owns it: a DOUBLE FREE.
            #
            # The kernel cannot show its absence: its move-outs almost all RETURN, so
            # the scope ends in a terminator, trailing suppression removes this copy,
            # and the exit path — which filters too — is the only one that runs. A
            # method that moves and then simply ends has no such cover.
            #
            # Borrows are exempt for the same reason as at an exit: a `=@` owns
            # nothing, cannot be moved, and its drop is loan_flow's release marker.
            if let.kind is not ir.AssignKind.REFBIND and let.name in ctx.moved:
                continue
            out.extend(_drops_for(let, ctx.moved, ctx.idx, let.span, _marks_scope(let, ctx)))
    return tuple(out)


# PATH-SENSITIVE MOVES AT A BRANCH. `ctx.moved` used to accumulate
# linearly across a whole body, so a local moved on ONE arm lost its drop on EVERY
# path — `r1` moved into `CREATE ResolvedDep(..)` then RETURNed on the success arm
# leaked on the fall-through. That is a leak under LLVM, and for the reference walk
# an owner with no end to compare against. Each arm now starts from the moves made
# BEFORE the branch; only arms that FALL THROUGH reach the join; and a local moved
# on some falling-through arms but not others is dropped at the end of each arm
# that kept it. After the join it may have been moved, so it is dead anyway —
# dropping it early on the arms that still own it is exact, and needs no runtime
# drop flag. Loops and TRY keep the linear rule (a move inside them stays
# conservative: a possible leak, never a double free).
_BRANCHING = (ir.IrIf, ir.IrPipeIf, ir.IrMatch, ir.IrWhenImplements)


def _falls_through(body) -> bool:
    """Does:    tests whether an arm reaches the join.
    When:    _insert_branching.
    Expects: body: an arm's body after insertion.
    Returns: False when the arm's last statement leaves it (RETURN / BREAK / CONTINUE /
             PANIC / UNREACHABLE) — that arm never reaches the join; True otherwise, an
             empty arm included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return not (body and isinstance(body[-1], _TERMINATORS))


def _has_implicit_arm(s) -> bool:
    """Does:    tests whether a branch statement also reaches the join WITHOUT running any
             arm.
    When:    _insert_branching.
    Expects: s: a branch statement.
    Returns: True for an IF / pipe-IF with no ELSE and a MATCH with no DEFAULT; False
             otherwise (a WHEN IMPLEMENTS included).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(s, (ir.IrIf, ir.IrPipeIf)):
        return s.else_body is None
    if isinstance(s, ir.IrMatch):
        return s.default_body is None
    return False


def _insert_branching(s, stack, ctx):
    """Does:    inserts drops into a branch statement's arms with PATH-SENSITIVE moves: each
             arm starts from the moves made before the branch, and an enclosing scope's
             local moved on some falling-through arms only is dropped at the end of each
             arm that kept it.
    When:    _insert_body, for an IrIf, IrPipeIf, IrMatch or IrWhenImplements.
    Expects: s: the branch statement, already stamped. stack: the enclosing frames.
             ctx: the body's _Ctx.
    Returns: the statement with each arm processed by _insert_body, the owed drops
             appended to each falling-through arm, and, when the implicit arm owes drops,
             a synthesized ELSE / DEFAULT holding only them.
    Mutates: ctx.moved, set to the union of the moves on every path that reaches the join;
             when none does, to the pre-branch moves plus every arm's. ctx's counters and
             pads, through _insert_body.
    Fails:   never.
    Errors:  none of its own; an error resolving a callee propagates.
    """
    pre = set(ctx.moved)
    arms: list = []  # [result tuple, moved set, is_arm]

    def run(body, region):
        """Does:    processes one arm as a scope of its own, starting from the pre-branch
                 moves.
        When:    _insert_branching's first _rebuild_nested pass, per nested body.
        Expects: body: the arm's statements. region: its _Region.
        Returns: the processed body.
        Mutates: `arms`, appended with `[result, moves, is_arm]`; ctx.moved, reset to the
                 pre-branch set first. A lambda body in a condition (a RETURN barrier) is
                 not an arm: it is processed without the reset and recorded as such.
        Fails:   never.
        Errors:  none of its own; whatever _insert_body raises propagates.
        """
        if region.is_ret_barrier:  # a lambda body in a condition: not an arm
            res = _insert_body(body, region, stack, ctx)
            arms.append([res, None, False])
            return res
        ctx.moved = set(pre)
        res = _insert_body(body, region, stack, ctx)
        arms.append([res, set(ctx.moved), True])
        return res

    _rebuild_nested(s, run)
    joins = [m for res, m, is_arm in arms if is_arm and _falls_through(res)]
    if _has_implicit_arm(s):
        joins.append(set(pre))
    if not joins:  # every arm leaves: the join is unreachable
        ctx.moved = pre.union(*[m for _r, m, a in arms if a])
        joined_all = ctx.moved
    else:
        joined_all = set().union(*joins)
        ctx.moved = joined_all
    # Locals of an ENCLOSING scope moved on some falling-through arms only — a
    # whole local, or one object held in a stack struct's field (`d.name`).
    outer = {
        let.name: let for fr in stack for let in fr.lets if let.kind is not ir.AssignKind.REFBIND
    }
    paths = {
        p: (t, let.span)
        for let in outer.values()
        if not _droppable(let)
        for p, t in _owned_paths(let.name, let.type, ctx.idx)
    }
    conditional = {n for n in joined_all - pre if n in outer or n in paths} if joins else set()

    def owed_drops(names, kept_moved):
        """Does:    lists the drops an arm owes for `names` it did NOT move: a whole local,
                 the objects a whole stack struct still holds, or one field's object.
        When:    replay, per falling-through arm; _insert_branching, for the implicit arm.
        Expects: names: conditionally moved names and field paths. kept_moved: the moves
                 on this path.
        Returns: a tuple of drops, the names taken in sorted order. A field path is
                 dropped on its own only when its root is not in `names` or this path
                 moved the root.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out: list = []
        for n in sorted(names):
            if n in kept_moved:
                continue
            if n in outer:
                out.extend(
                    _drops_for(
                        outer[n], kept_moved, ctx.idx, outer[n].span, _marks_scope(outer[n], ctx)
                    )
                )
            elif n.split(".", 1)[0] not in names or n.split(".", 1)[0] in kept_moved:
                t, span = paths[n]
                out.append(_drop(n, t, span))
        return tuple(out)

    it = iter(arms)

    def replay(body, region):
        """Does:    returns an arm's stored result, with the drops it owes for conditional
                 moves appended when it falls through.
        When:    _insert_branching's second _rebuild_nested pass, which visits the bodies
                 in the same order as the first.
        Expects: body, region: unused; the result comes from `arms`, in order.
        Returns: the stored result, plus owed_drops for a falling-through arm.
        Mutates: advances the iterator over `arms`.
        Fails:   never.
        Errors:  never; both passes walk the same statement.
        """
        res, moved, is_arm = next(it)
        if not is_arm or not _falls_through(res):
            return res
        return res + owed_drops(conditional, moved)

    out = _rebuild_nested(s, replay)
    # The IMPLICIT arm (an IF / pipe-IF with no ELSE, a MATCH with no DEFAULT)
    # reaches the join too, still owning everything it did before the branch. A
    # conditional move therefore owes its drops THERE as well, and that path has
    # no body to put them in — so it gets one, holding only those drops.
    # `_strip_body` turns a drops-only body back into None, so the C++ backend's
    # view is unchanged.
    drops = owed_drops({n for n in conditional if n not in pre}, pre)
    if _has_implicit_arm(s) and drops:
        if isinstance(out, ir.IrMatch):
            out = dc.replace(out, default_body=drops)
        else:
            out = dc.replace(out, else_body=drops)
    return out


def _strip_body(stmts, region=None) -> tuple:
    """Does:    undoes _insert_body: removes every IrDrop and IrSynchRelease, clears the
             pad_id, try_id and sync_id stamps and the temporaries, and returns a
             synthesized drops-only ELSE / DEFAULT to None, recursing into nested scopes.
    When:    strip_module_drops, per body; itself, through _rebuild_nested.
    Expects: stmts: the body, or None. region: unused.
    Returns: the body as a tuple. A RETURN that _split_return split stays split.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Takes `region` only to share `_rebuild_nested`'s callback shape with insert — the
    node coverage must never fork between the two directions.
    """
    out: list = []
    for s in stmts or ():
        if isinstance(s, (ir.IrDrop, ir.IrSynchRelease)):
            continue
        if isinstance(s, ir.IrStmt) and s.pad_id is not None:
            s = dc.replace(s, pad_id=None)  # the unwind stamp goes with the drops
        if isinstance(s, ir.IrTry) and s.try_id is not None:
            s = dc.replace(s, try_id=None)  # ... and the TRY's number with the pads
        if isinstance(s, ir.IrSynchronized) and s.sync_id is not None:
            s = dc.replace(s, sync_id=None)  # ... and the block's, with its releases
        s = _clear_temps(s)  # ...and so do the temporaries
        out.append(_undo_synth_arm(s, _rebuild_nested(s, _strip_body)))
    return tuple(out)


def _undo_synth_arm(before, after):
    """Does:    returns an ELSE / DEFAULT that held ONLY drops to None.
    When:    _strip_body, on each statement, comparing it before and after its bodies are
             stripped.
    Expects: before: the statement as insertion left it. after: the same statement with its
             bodies stripped.
    Returns: `after` with its else_body (IF / pipe-IF) or default_body (MATCH) set to None
             when `before`'s held only IrDrops; `after` unchanged otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Such a body was synthesized by `_insert_branching` for a conditional move on the
    implicit arm; it had no body in the source, so stripping returns it to None. Source
    cannot produce a drops-only body.
    """
    if isinstance(before, (ir.IrIf, ir.IrPipeIf)):
        eb = before.else_body
        if eb and all(isinstance(x, ir.IrDrop) for x in eb):
            return dc.replace(after, else_body=None)
    elif isinstance(before, ir.IrMatch):
        db = before.default_body
        if db and all(isinstance(x, ir.IrDrop) for x in db):
            return dc.replace(after, default_body=None)
    return after


def _map_module_bodies(module: "IrModule", fn) -> "IrModule":
    """Does:    maps every body of `module` through `fn(body, declaration)`, which returns
             `(body, pads)`, and lands the pads on the body's carrier.
    When:    insert_module_drops, strip_module_drops and unstamp_module_pads.
    Expects: module: an IrModule. fn: the body transform; the declaration is None for a
             class CLEANUP block (insert reads its owned parameters from it, strip and
             unstamp ignore it).
    Returns: a new IrModule with every class's INIT, extra INITs, methods and CLEANUP, every
             NAMESPACE function, every CONVERSIONS operator and helper, the program entry
             and the raw thread entry rebuilt.
    Mutates: nothing.
    Fails:   never; an absent INIT, entry or thread entry stays None.
    Errors:  none of its own; whatever `fn` raises propagates.

    Strip returns `()`, so clearing the table rides on the SAME walk that clears the
    drops — one edit, both directions, never split.
    """

    def carry(node):
        """Does:    maps one body-carrying declaration through `fn`.
        When:    _map_module_bodies, per INIT, method, namespace function, conversion
                 operator or helper, program entry and thread entry.
        Expects: node: a declaration with `body` and `cleanup_pads`.
        Returns: a copy with the new body, and its pads in `cleanup_pads`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; whatever `fn` raises propagates.
        """
        body, pads = fn(node.body, node)
        return dc.replace(node, body=body, cleanup_pads=pads)

    new_classes = []
    for c in module.classes:
        cleanup, cleanup_pads = fn(c.cleanup, None)
        new_classes.append(
            dc.replace(
                c,
                init=carry(c.init) if c.init is not None else None,
                extra_inits=tuple(carry(ii) for ii in c.extra_inits),
                methods=tuple(carry(m) for m in c.methods),
                cleanup=cleanup,
                cleanup_pads=cleanup_pads,
            )
        )
    # NAMESPACE free functions and CONVERSIONS operator/helper bodies are method
    # bodies too, and both directions reach them — or an owning local in
    # `HexCodec.encode` or a `TextConverter` operator would get no drop at all.
    #
    # Extending INSERT and STRIP together is what makes this safe: they share this
    # function, and `kernel_emit` reads namespace/conversion bodies off the STRIPPED
    # module, so a one-sided extension leaks a stray `#line` + blank per drop into
    # the emitted headers. One edit, both directions, never split.
    new_ns = tuple(
        dc.replace(n, methods=tuple(carry(m) for m in n.methods))
        for n in (getattr(module, "namespaces", ()) or ())
    )
    new_cv = tuple(
        dc.replace(
            cv,
            operators=tuple(carry(o) for o in (cv.operators or ())),
            helpers=tuple(carry(h) for h in (cv.helpers or ())),
        )
        for cv in (getattr(module, "conversions", ()) or ())
    )
    # The program entry is a body too: its drops and
    # pads are stamped, and cleared, exactly as a method's.
    main = getattr(module, "main", None)
    # So is a raw thread's C entry, the same shape.
    thread_entry = getattr(module, "thread_entry", None)
    return dc.replace(
        module,
        classes=tuple(new_classes),
        namespaces=new_ns,
        conversions=new_cv,
        main=carry(main) if main is not None else None,
        thread_entry=carry(thread_entry) if thread_entry is not None else None,
    )


def insert_module_drops(module: "IrModule", deps: tuple = ()) -> "IrModule":
    """Does:    inserts IrDrop scope-exit markers, cleanup pads and the temporaries' drops
             into every body of `module` (for verify's loan-release + V3 RAII).
    When:    build_ir (evir/build_ir/driver.py), after the program entry and thread entry
             are built and before the CallKind check; and the pass-unit tests.
    Expects: module: the root IrModule. deps: the dependency IrModules, indexed with it.
    Returns: the new root module: every class's INIT, methods and CLEANUP, every NAMESPACE
             function and CONVERSIONS body, the program entry and the thread entry, each
             with its drops and its `cleanup_pads`. The deps are only read.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error resolving a callee propagates.

    DEPS ARE PART OF THE INDEX, and leaving them out was a leak.
    `arg_moved_names` resolves a CREATE through this index and, finding nothing,
    returns "no verdict" — which `_Ctx.note_moves` must read as POSSIBLY MOVED,
    so the argument's drop is suppressed. Inside a module that is not the kernel
    that hit EVERY kernel CREATE: `CREATE String(orig)` over
    `INIT(REFERENCE char32[])` COPIES its argument, `orig` is still owned by the
    frame, and its teardown was dropped on the floor. Measured over the corpus:
    90 `droppable_never_dropped` rows, ALL of them in smokes, ZERO in the kernel
    — the kernel's own classes are in its own module, so it was the one build
    where the lookup could succeed.

    The analyzer has always known this. `analyze/callsite_conformance.py` checks
    every CREATE against its INIT — name, arity, argument types — with
    `dep_programs` in its index. This pass simply was not handed the same deps,
    two stages later, and guessed where it could have looked.
    """
    idx = index_methods((module, *deps))

    # A FRESH `_Ctx` per body: `moved` is method-scoped, so one body's transfers
    # must not suppress another body's drops — and the pad table is per body too.
    def one(body, node=None):
        """Does:    inserts the drops into one body, with a fresh _Ctx.
        When:    _map_module_bodies, per body.
        Expects: body: the body's statements. node: the declaration that carries it, or
                 None for a CLEANUP block.
        Returns: `(body, pads)`: the new body, and its IrCleanupPads in pad_id order.
        Mutates: nothing outside its own _Ctx.
        Fails:   never.
        Errors:  none of its own; an error resolving a callee propagates.
        """
        ctx = _Ctx(idx)
        ctx.lent = _lent_values(body)
        out = _insert_body(
            body,
            _PLAIN,
            [],
            ctx,
            params=getattr(node, "params", ()) or (),
            params_span=getattr(node, "span", None),
        )
        return out, tuple(ctx.pads.values())

    return _map_module_bodies(module, one)


# The drop-free view of a module, for tests that compare lowering with drops out of the picture;
# the compiler never calls it.
def strip_module_drops(module: "IrModule") -> "IrModule":
    """Does:    returns `module` with every IrDrop and IrSynchRelease removed and every pad,
             try, sync and temporary stamp cleared, `cleanup_pads` included: the drop-free
             view.
    When:    the pass-unit tests (test_drop_insertion, test_cleanup_pads, test_param_slots,
             test_drop_paths, the translate-request tests); no caller in the compiler.
    Expects: module: an IrModule after insert_module_drops.
    Returns: the new IrModule.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Written as the V2-emit view: build_ir inserts drops (verify consumes them); the V2
    C++ emitter had no use for them (clang's destructors do RAII), so it rendered a
    drop-free module and emit stayed byte-identical. The emitter now keeps
    the drops as `// IrDrop` comments instead (cxx_emit/emitter/shell.py). When V3/LLVM
    lands, emit consumes the drops instead of stripping them.
    """
    return _map_module_bodies(module, lambda body, _node: (_strip_body(body), ()))


# The view with every drop kept and the unwind stamps cleared, for tests; the compiler never
# calls it.
def unstamp_module_pads(module: "IrModule") -> "IrModule":
    """Does:    returns `module` with every IrDrop kept but the unwind stamps cleared:
             `pad_id`, `try_id`, the temporaries and the `cleanup_pads` tables.
    When:    no live caller in compiler/; tests/test_translate_requests_1019.py.
    Expects: module: an IrModule after insert_module_drops.
    Returns: the new IrModule. IrSynchReleases and `sync_id` are left in place.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The C++ backend's view: KEEP every IrDrop — the emitter
    renders each as a `// IrDrop <name>` comment so the drop set can be counted
    and reviewed in the emitted C++ — but clear the unwind-pad stamps
    (`pad_id`, `cleanup_pads`), which only an LLVM backend consumes; clang's
    exception tables already own that edge.
    """
    return _map_module_bodies(module, lambda body, _node: (_unstamp_body(body), ()))


def _unstamp_body(stmts, region=None) -> tuple:
    """Does:    clears one body's unwind stamps — `pad_id`, `try_id` and the temporaries —
             keeping every IrDrop, recursing into nested scopes.
    When:    unstamp_module_pads, per body; itself, through _rebuild_nested.
    Expects: stmts: the body, or None. region: unused.
    Returns: the body as a tuple. IrSynchReleases and `sync_id` are left in place.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    for s in stmts or ():
        if isinstance(s, ir.IrStmt) and not isinstance(s, ir.IrDrop) and s.pad_id is not None:
            s = dc.replace(s, pad_id=None)
        if isinstance(s, ir.IrTry) and s.try_id is not None:
            s = dc.replace(s, try_id=None)
        if not isinstance(s, ir.IrDrop):
            s = _clear_temps(s)
        out.append(s if isinstance(s, ir.IrDrop) else _rebuild_nested(s, _unstamp_body))
    return tuple(out)
