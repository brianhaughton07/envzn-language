# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/residence.py — the marked-holder walk: a borrow stored in a holder
# must be released before the storage it borrows dies.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.residence
#
# THE RULE. Three parties: the REFERENT (storage that
# is borrowed — `p.bytes`), the REFERER (a value that carries the borrow — a BinaryWord
# over `p.bytes`, and every copy of it), and the HOLDER (anything a referer is stored
# into — a Dictionary, an Array, a field). The holder may outlive the referent. What
# may not is the referer's RESIDENCE in the holder: on every path, the referer leaves
# the holder before the referent dies. It leaves by the first of
#
#     1. a paired remove — a call that takes an element out of the storage the
#        referer went into, with the same arguments the add had (the key);
#     2. release-all — a call that replaces that storage (`.buckets := fresh`);
#     3. the holder's own death.
#
# Otherwise the build fails with E3040. The walk that finds none of these and the
# walk that cannot tell are both refusals; the message says which.
#
# NOTHING IS NAMED. No collection, no method, no class is known to this module. What
# a method does to its receiver's storage is read off its body and summarised:
#
#   retains[i]  argument i is moved into these fields of the receiver
#   takes       the method moves an element OUT of these fields' storage
#   reassigns   the method replaces these fields with new storage (release-all)
#   returns     what the method's result borrows: SELF, argument i, or unknown
#
# — derived bottom-up from the only places storage is touched: a store into a field,
# a store into an element, and a FOREIGN crossing tagged ELEMENT_MOVE (`ev_arr_put` in,
# `ev_arr_take*` out). The summaries are a monotone fixed point over every class the
# build can read (the root, its template instances, and a dependency's bodies through
# the `.evir` sidecar).
#
# ONE ASSUMPTION is trusted rather than proven, stated once: a Hasher is deterministic
# (`kernel/src/Hasher.ev`), so a remove with the add's key finds the add's entry.
#
# NOT YET BUILT: a borrow of SELF that leaves a call (`keys()`,
# `view()`), BY_DESIGN sites per instance, and a holder whose storage hides behind a raw
# handle. A field assigned a referer directly (`.f := w`) stays with the holder walk
# (`ref_lifecycle`), which already owns the field shapes.
# ─────────────────────────────────────────────────────────────────────────────
"""The marked-holder walk — a referer's residence in a holder nests inside its
referent's lifetime."""

from __future__ import annotations

from dataclasses import dataclass, field

from compiler.common.resolved_type import TypeKind
from compiler.evir.ir_walker import iter_nodes
from compiler.evir.shape_peel import peel as _peel

from ..evir import nodes as ir
from .ir_cfg import EDGE_EXCEPTIONAL as _EXCEPTIONAL

SAFE, UNSAFE, CANNOT_DECIDE = "SAFE", "UNSAFE", "CANNOT_DECIDE"

#: An origin: ("LOCAL", name) | ("PARAM", index) | ("SELF", None) | ("UNKNOWN", None).
SELF = ("SELF", None)
UNKNOWN = ("UNKNOWN", None)


# ── what a method does to its receiver's storage ──────────────────────────────────────


@dataclass
class Summary:
    retains: dict = field(default_factory=dict)  # param index -> set of fields
    takes: set = field(default_factory=set)  # fields an element is moved out of
    reassigns: set = field(default_factory=set)  # fields replaced with new storage
    returns: set = field(default_factory=set)  # origins of the result's borrow
    makes: set = field(default_factory=set)  # classes the result is CREATEd as

    def key(self):
        """Does:    reduces the summary to a hashable tuple that does not depend on set order.
        When:    Summaries.__init__, comparing each round's merged summary with the old one to tell
                 whether the fixed point moved.
        Expects: nothing.
        Returns: a tuple of the sorted retains (index, fields) pairs, takes, reassigns, returns
                 (sorted by repr) and makes.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            tuple(sorted((i, tuple(sorted(f))) for i, f in self.retains.items())),
            tuple(sorted(self.takes)),
            tuple(sorted(self.reassigns)),
            tuple(sorted(self.returns, key=repr)),
            tuple(sorted(self.makes)),
        )


def _members(c):
    """Does:    lists the members of a class the walk summarises and judges: its INIT, any extra
             INITs, then its methods.
    When:    Summaries.__init__, building one table entry per member; Walk.judge_class, judging each
             member's body.
    Expects: c: an IrClass; a missing `init`, `extra_inits` or `methods` reads as none.
    Returns: a new list, INIT first; empty for a class with no members.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = [c.init] if getattr(c, "init", None) is not None else []
    out += list(getattr(c, "extra_inits", ()) or ())
    out += list(getattr(c, "methods", ()) or ())
    return out


def _mname(m) -> str:
    """Does:    names a member, reading a nameless one (an INIT) as `INIT`.
    When:    Summaries.__init__ (table keys), _Method.judge (the trace line), _Method._finding, and
             check_module's cfg_of.
    Expects: m: an IrMethod or an INIT.
    Returns: the member's name, or "INIT" when it has none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(m, "name", None) or "INIT"


def _key(cname, mname, arity):
    """Does:    builds the (class, member, arity) key the summary tables are indexed by.
    When:    Summaries.__init__ (the modify table and by_name), Summaries.of and Summaries.may_keep.
    Expects: cname: a class or interface name. mname: a member name. arity: its parameter count.
    Returns: the tuple (cname, mname, arity).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (cname, mname, arity)


def _signature(symbol, mname):
    """Does:    cuts the `(...)->(...)` signature out of a method symbol: what tells one
             overload from another, the same under an interface's owner as under the class
             that implements it.
    When:    Summaries.of, matching a call's symbol to an overload whose own symbol differs only in
             its owner.
    Expects: symbol: a method symbol string, or anything else. mname: the member's name, or None.
    Returns: the text from the `(` after `.<mname>` to the end; None when symbol is not a str, mname
             is None, or `.<mname>(` does not occur in it.
    Mutates: nothing.
    Fails:   returns None for a symbol it cannot cut.
    Errors:  never.
    """
    if not isinstance(symbol, str) or mname is None:
        return None
    i = symbol.find("." + mname + "(")
    return symbol[i + len(mname) + 1 :] if i >= 0 else None


def _is_type_param(t) -> bool:
    """Does:    tests whether a type is a type parameter (`T` inside a generic body): unknown until
             the instance, so never "carries none".
    When:    Summaries.carried, Summaries._may_borrow and Summaries._field_can_hold.
    Expects: t: a ResolvedType, or anything with or without a `kind`.
    Returns: True when t's kind is TypeKind.TYPE_PARAM; False otherwise, and always False if
             TypeKind has no TYPE_PARAM member.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return getattr(t, "kind", None) is getattr(TypeKind, "TYPE_PARAM", object())


def _is_elem_store(op) -> bool:
    """Does:    tests whether a FOREIGN crossing puts an element's bytes into C storage: moved in
             (`ev_arr_put`) or copied in through its address (`ev_ndarr_fill`).
    When:    Summaries._compute, reading each argument's operation on a FOREIGN call.
    Expects: op: one of a call's `foreign_ops`.
    Returns: True when the op's kind names ELEMENT_MOVE or ELEMENT_REF; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    k = str(getattr(op, "kind", ""))
    return "ELEMENT_MOVE" in k or "ELEMENT_REF" in k


def _is_elem_move(op) -> bool:
    """Does:    tests whether a FOREIGN crossing moves an element (ELEMENT_MOVE).
    When:    Summaries._compute, on a FOREIGN call's `foreign_return`: an element moved out
             (`ev_arr_take*`) is a take.
    Expects: op: a foreign operation, or None.
    Returns: True when the op's kind names ELEMENT_MOVE; False otherwise, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "ELEMENT_MOVE" in str(getattr(op, "kind", ""))


class _Body:
    """The flow-insensitive facts of one body: aliases of the receiver's fields, the
    pipe temporaries, and every local's bindings."""

    def __init__(self, stmts, params):
        """Does:    indexes the flow-insensitive facts of one body: aliases of the receiver's
                 fields, the pipe temporaries, and every local's bindings, types and stored
                 contents.
        When:    Summaries._compute and _Method.__init__, once per member body.
        Expects: stmts: the body's statements, or None. params: the parameter names, in order.
        Returns: nothing.
        Mutates: self: params (name -> index), alias (local REFERENCE -> self field), pipes (temp ->
                 call), binds (local -> values bound), marks (empty here), types (local -> declared
                 type), contents (local object -> values stored into its fields), nodes (every node,
                 in walk order).
        Fails:   never: a node of a shape it does not read is only added to `nodes`.
        Errors:  never.

        A multi-assign (`found, value := b->lookup(h, key)`) binds every typed slot to the call; a
        `$?` discard binds nothing. A chained store that is not a `=@` (`fresh.item := p`) records
        what the object now carries in `contents`. A `=@` whose source is rooted in a self field
        makes the local an alias of that field.
        """
        self.params = {p: i for i, p in enumerate(params)}
        self.alias: dict = {}  # local REFERENCE -> field of SELF it borrows
        self.pipes: dict = {}  # pipe temp -> the call that filled it
        self.binds: dict = {}  # local -> [expr bound to it]
        self.marks: dict = {}  # holder local -> origins of what was stored in it
        self.types: dict = {}  # local -> its declared type, where one is known
        self.contents: dict = {}  # local object -> values stored into its fields
        self.nodes = []
        for s in stmts or ():
            for nd in iter_nodes(s):
                self.nodes.append(nd)
                if isinstance(nd, ir.IrPipeIf) or (
                    type(nd).__name__ in ("IrPipeWhile",) and hasattr(nd, "temp_name")
                ):
                    self.pipes[getattr(nd, "temp_name", None)] = getattr(nd, "call", None)
                if isinstance(nd, ir.IrMultiAssign):
                    # `found, value := b->lookup(h, key)` binds every slot to the call;
                    # the call's summary says what its results borrow (merged: safe).
                    for sl in getattr(nd, "slots", ()) or ():
                        if getattr(sl, "type", None) is None:
                            continue  # a `$?` discard binds nothing
                        self.binds.setdefault(sl.name, []).append(nd.rhs)
                        self.types.setdefault(sl.name, sl.type)
                    continue
                if isinstance(nd, ir.IrLet) and getattr(nd, "type", None) is not None:
                    self.types.setdefault(nd.name, nd.type)
                if isinstance(nd, (ir.IrLet, ir.IrAssign)) and not getattr(nd, "self_root", False):
                    val = getattr(nd, "init", None) if isinstance(nd, ir.IrLet) else nd.value
                    if (
                        val is not None
                        and getattr(nd, "chain", None)
                        and nd.kind != ir.AssignKind.REFBIND
                    ):
                        # `fresh.item := p`: the object `fresh` now carries `p`.
                        self.contents.setdefault(nd.name, []).append(val)
                        continue
                    if val is None or getattr(nd, "chain", None):
                        continue
                    self.binds.setdefault(nd.name, []).append(val)
                    if nd.kind == ir.AssignKind.REFBIND:
                        f = self.self_field(val)
                        if f is not None:
                            self.alias[nd.name] = f

    def self_field(self, expr):
        """Does:    finds the field of SELF a chain begins at (`.buckets[i]` -> `buckets`), through
                 a local alias of one.
        When:    _Body.__init__ (aliases), Summaries._compute, and _Method's obligations,
                 _touches_storage and _release.
        Expects: expr: an IR expression, or None.
        Returns: the field's name; None for anything not rooted in SELF, for bare SELF, and for a
                 chain longer than 64 steps.
        Mutates: nothing.
        Fails:   returns None for a shape it does not follow.
        Errors:  never.
        """
        cur, last = _peel(expr), None
        for _ in range(64):
            if isinstance(cur, ir.IrSelf):
                return last
            if isinstance(cur, ir.IrVarRef):
                if cur.binding == ir.Binding.SELF_FIELD:
                    return cur.name
                return self.alias.get(cur.name)
            if isinstance(cur, ir.IrFieldRead):
                last = cur.field
                cur = _peel(cur.obj)
            elif isinstance(
                cur, (ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)
            ):
                cur = _peel(cur.obj)
            elif isinstance(cur, ir.IrElementRef):
                cur = _peel(cur.recv)
            else:
                return None
        return None

    def root_local(self, expr):
        """Does:    finds the local a chain begins at (`p.bytes` -> `p`), through field reads,
                 indexes, element references and address-of.
        When:    Summaries.origin and Summaries._compute (local holders), and _Method throughout
                 (holders, returned locals, release and death tests).
        Expects: expr: an IR expression, or None.
        Returns: the local's name; None for a self-field reference, any other shape, and a chain
                 longer than 64 steps.
        Mutates: nothing.
        Fails:   returns None for a shape it does not follow.
        Errors:  never.
        """
        cur = _peel(expr)
        for _ in range(64):
            if isinstance(cur, ir.IrVarRef):
                return cur.name if cur.binding != ir.Binding.SELF_FIELD else None
            nxt = (
                getattr(cur, "obj", None)
                if isinstance(
                    cur,
                    (
                        ir.IrFieldRead,
                        ir.IrIndex,
                        ir.IrMultiIndex,
                        ir.IrProvenReadAt,
                        ir.IrProvenWriteAt,
                    ),
                )
                else getattr(cur, "recv", None)
                if isinstance(cur, ir.IrElementRef)
                else getattr(cur, "inner", None)
                if isinstance(cur, ir.IrAddressOf)
                else None
            )
            if nxt is None:
                return None
            cur = _peel(nxt)
        return None


class Summaries:
    """The fixed point over every class the walk can read."""

    def __init__(self, classes: dict, carrying, body_of=None, interfaces=()):
        """Does:    computes the fixed point of member summaries over every class the walk can read.
        When:    Walk.__init__, once per module check; tests/test_residence.py through Walk.
        Expects: classes: class name -> IrClass, the root's and the dependencies'. carrying: the
                 names of the borrow-carrying types. body_of: (class, member) -> body for a
                 dependency's body read through the sidecar, or None. interfaces: IrInterfaces whose
                 methods' declared mutability counts.
        Returns: nothing.
        Mutates: self: classes, carrying, body_of, modify (declared MODIFY per (class, name,
                 arity)), table and _bodies (one entry per overload, keyed by the method's symbol),
                 by_name (the overloads of a name), and rounds.
        Fails:   stops after 200 rounds even if a summary is still growing; the table then holds the
                 last round's union.
        Errors:  none of its own; an error from _compute propagates.

        ONE ENTRY PER OVERLOAD, keyed by the method's symbol. Envzn overloads by argument type, so a
        (class, name, arity) key let one overload's body stand in for another's; a member with no
        symbol is keyed by its (class, name, arity) and its position. Each round merges the new
        summary into the old by union, so the table only grows.
        """
        self.classes = classes  # name -> IrClass
        self.carrying = carrying  # borrow-carrying type names
        self.body_of = body_of
        # Declared mutability of every method the build can see, interfaces included:
        # a callee with no readable body can still be known NOT to touch its receiver.
        self.modify: dict = {}
        for n, c in classes.items():
            for m in getattr(c, "methods", ()) or ():
                k = _key(n, m.name, len(m.params or ()))
                self.modify[k] = self.modify.get(k, False) or bool(getattr(m, "is_modify", False))
        for i in interfaces:
            n = getattr(getattr(i, "id", None), "name", None)
            for m in getattr(i, "methods", ()) or ():
                self.modify[
                    _key(n, getattr(m, "name", None), len(getattr(m, "params", ()) or ()))
                ] = bool(getattr(m, "is_modify", False))
        # ONE ENTRY PER OVERLOAD, keyed by the method's symbol. Envzn overloads by
        # argument type — `insert(REFERENCE binary[] key, V)` and `insert(BinaryWord
        # key, V)` share a name and an arity — so a (class, name, arity) key let one
        # overload's body stand in for the other's. `by_name` finds the overloads of a
        # name; a call picks its own by symbol.
        self.table: dict = {}
        self._bodies: dict = {}
        self.by_name: dict = {}
        for n, c in classes.items():
            for m in _members(c):
                nk = _key(n, _mname(m), len(getattr(m, "params", ()) or ()))
                k = getattr(m, "symbol", None) or (nk, len(self.by_name.get(nk, ())))
                self.table[k] = Summary()
                self._bodies[k] = (c, m)
                self.by_name.setdefault(nk, []).append(k)
        for _round in range(200):
            moved = False
            for k, (c, m) in self._bodies.items():
                new = self._compute(c, m)
                old = self.table[k]
                merged = Summary(
                    retains={
                        i: set(old.retains.get(i, set())) | set(new.retains.get(i, set()))
                        for i in set(old.retains) | set(new.retains)
                    },
                    takes=old.takes | new.takes,
                    reassigns=old.reassigns | new.reassigns,
                    returns=old.returns | new.returns,
                    makes=old.makes | new.makes,
                )
                if merged.key() != old.key():
                    self.table[k] = merged
                    moved = True
            if not moved:
                break
        self.rounds = _round + 1

    # ── lookup ──
    def storage(self, cname) -> set:
        """Does:    collects every field ANY member of a class stores an argument into: where the
                 class keeps what it is given.
        When:    Summaries.releases_all.
        Expects: cname: a class name.
        Returns: a new set of field names; empty for a class that keeps nothing or is not in the
                 table.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out: set = set()
        for (n, _m, _a), keys in self.by_name.items():
            if n == cname:
                for k in keys:
                    for fs in self.table[k].retains.values():
                        out |= fs
        return out

    def releases_all(self, s, cname) -> bool:
        """Does:    tests whether a member replaces every field its class keeps anything in, so
                 whatever went in through this receiver is gone.
        When:    Summaries._compute (a call on a self field), _Method._release, and
                 tests/test_residence.py.
        Expects: s: a member's Summary. cname: the receiver's class name, or None.
        Returns: True only when the class keeps something and s reassigns all of it; False for a
                 class that keeps nothing (nothing to release) and for a reassignment of some other
                 field.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        kept = self.storage(cname)
        return bool(kept) and kept <= s.reassigns

    def of(self, cname, mname, arity, symbol=None):
        """Does:    looks up the summary of one member: with a symbol, that overload; without, the
                 union of every overload of the name and arity, pessimistic and never wrong.
        When:    Summaries.callee and Summaries._init_keeps; tests/test_residence.py.
        Expects: cname: a class name. mname: the member's name. arity: its argument count. symbol:
                 the call's method symbol, or None.
        Returns: the overload's Summary when the symbol, or its signature, matches; else the one
                 summary when the name has one overload; else a new union of all of them; None when
                 the class has no such member.
        Mutates: nothing.
        Fails:   returns None for an unknown member. A union never claims a release: its takes and
                 reassigns are emptied, because a release is a fact about ONE body.
        Errors:  never.
        """
        keys = self.by_name.get(_key(cname, mname, arity), ())
        if symbol is not None:
            if symbol in self.table:
                return self.table[symbol]
            sig = _signature(symbol, mname)
            for k in keys:
                if isinstance(k, str) and sig is not None and _signature(k, mname) == sig:
                    return self.table[k]
        if not keys:
            return None
        if len(keys) == 1:
            return self.table[keys[0]]
        out = Summary()
        for k in keys:
            sm = self.table[k]
            for i, fs in sm.retains.items():
                out.retains.setdefault(i, set()).update(fs)
            out.takes |= sm.takes
            out.reassigns |= sm.reassigns
            out.returns |= sm.returns
            out.makes |= sm.makes
        # A merged summary may not claim a release: a release is a fact about ONE body.
        out.takes = set()
        out.reassigns = set()
        return out

    def body(self, c, m):
        """Does:    picks the body to read for a member: the sidecar's for a dependency, else its
                 own.
        When:    Summaries._compute, Summaries._init_keeps and _Method.__init__.
        Expects: c: the member's class. m: the member.
        Returns: body_of's statements when it gives a non-empty body; otherwise m.body, or () when
                 it has none.
        Mutates: nothing.
        Fails:   returns () for a member with no readable body.
        Errors:  none of its own; an error from body_of propagates.
        """
        got = self.body_of(c, m) if self.body_of is not None else None
        return got if got else (getattr(m, "body", ()) or ())

    def carries(self, t) -> bool:
        """Does:    tests whether a type can carry a borrow: its class is borrow-carrying, or one of
                 its type arguments is.
        When:    Summaries.carried, origin, _may_borrow, _field_can_hold, _is_referer_binding and
                 _compute; _Method._refers.
        Expects: t: a ResolvedType, or None.
        Returns: True for a borrow-carrying class or a type with such an argument; False for None,
                 for a REFERENCE type, and otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if t is None or getattr(t, "kind", None) is TypeKind.REFERENCE:
            return False
        d = getattr(t, "decl", None)
        if d is not None and getattr(d, "name", None) in self.carrying:
            return True
        return any(self.carries(a) for a in (getattr(t, "args", ()) or ()))

    def may_keep(self, call, recv_class=None) -> bool:
        """Does:    decides whether a callee with no readable body can keep an argument in its
                 receiver.
        When:    Summaries._compute and _Method._obligations_once, for a call whose summary is
                 missing.
        Expects: call: an IrCall. recv_class: the class the receiver was made as, or None.
        Returns: the declared MODIFY flag of the method under recv_class, else under the callee's
                 owner; True when neither is known.
        Mutates: nothing.
        Fails:   never: unknown mutability answers True, the pessimistic side.
        Errors:  never.

        A plain METHOD (not MODIFY) cannot change its receiver (I.K), so it has nowhere to put an
        argument.
        """
        cal = getattr(call, "callee", None)
        args = len(getattr(call, "args", ()) or ())
        for owner in (recv_class, getattr(getattr(cal, "owner", None), "name", None)):
            got = self.modify.get(_key(owner, getattr(cal, "name", None), args))
            if got is not None:
                return got
        return True

    def callee_in(self, b: _Body, call):
        """Does:    finds a call's summary, resolving its receiver through what it was made as:
                 `d->remove(1)` on a `Dictionary` that was CREATEd a ChainedHashDictionary.
        When:    Summaries.carried, Summaries.origin, Summaries._compute (local holders) and
                 _Method.callee.
        Expects: b: the calling body's facts. call: an IrCall.
        Returns: the summary under the callee's own owner when there is one; else under the one
                 class the receiver was made as, or the merge over several; None when there is no
                 receiver, the receiver is SELF, or no class answers.
        Mutates: nothing.
        Fails:   returns None for a callee it cannot resolve.
        Errors:  never.
        """
        got = self.callee(call)
        if got is not None:
            return got
        recv = getattr(call, "recv", None)
        if recv is None or isinstance(_peel(recv), ir.IrSelf):
            return None
        made = self.made_as(b, recv)
        if len(made) == 1:
            return self.callee(call, next(iter(made)))
        return self.merged(call, made)

    def merged(self, call, classes):
        """Does:    merges a call's summaries over every class its receiver may have been CREATEd as
                 (`seen` declared in each arm of an IF).
        When:    Summaries.callee_in, when the receiver was made as more than one class.
        Expects: call: an IrCall. classes: the candidate class names.
        Returns: a new Summary: what any of them keeps or returns, it keeps or returns; a take or
                 reassignment only when every one makes it. None when classes is empty or any class
                 has no summary.
        Mutates: nothing.
        Fails:   returns None when a single class cannot be read.
        Errors:  never.
        """
        sums = [self.callee(call, c) for c in sorted(classes)]
        if not sums or any(x is None for x in sums):
            return None
        out = Summary()
        for x in sums:
            for i, fs in x.retains.items():
                out.retains.setdefault(i, set()).update(fs)
            out.returns |= x.returns
            out.makes |= x.makes
        out.takes = set.intersection(*(set(x.takes) for x in sums))
        out.reassigns = set.intersection(*(set(x.reassigns) for x in sums))
        return out

    def callee(self, call, recv_class=None):
        """Does:    looks up a call's summary by its callee's owner (or a given receiver class),
                 name, argument count and symbol.
        When:    Summaries.callee_in, made_as, merged and _compute; _Method.callee.
        Expects: call: an IrCall. recv_class: the receiver's class name, or None for the callee's
                 owner.
        Returns: what Summaries.of answers: the Summary, or None.
        Mutates: nothing.
        Fails:   returns None for a callee with no summary.
        Errors:  never.
        """
        cal = getattr(call, "callee", None)
        owner = recv_class or getattr(getattr(cal, "owner", None), "name", None)
        return self.of(
            owner,
            getattr(cal, "name", None),
            len(getattr(call, "args", ()) or ()),
            getattr(cal, "symbol", None),
        )

    # ── the carried-argument relation (which parameters a value is made from) ──
    def carried(self, b: _Body, expr, seen=None) -> set:
        """Does:    finds which parameters, by index, a value is made from: the carried-argument
                 relation a member's `retains` is built on.
        When:    Summaries._compute, for each value stored into the receiver's storage.
        Expects: b: the body's facts. expr: an IR expression, or None. seen: locals already
                 followed, or None.
        Returns: a set of parameter indices: through locals, pipe slots, DUPLICATE/MOVE, address-of,
                 a CREATE's arguments, and a call's summarised returns. Empty for a value whose type
                 cannot carry a borrow, for None, a cycle, a FOREIGN call, and any other shape.
        Mutates: nothing; `seen` is extended by copy, never in place.
        Fails:   never: a call with no summary may hand any argument back, so it answers every
                 argument and the receiver.
        Errors:  never.

        A value whose TYPE cannot carry a borrow carries none, whatever it was computed from: `int64
        h = hasher->hash(key)` does not keep `key`.
        """
        seen = set() if seen is None else seen
        e = _peel(expr)
        if e is None:
            return set()
        # A value whose TYPE cannot carry a borrow carries none, whatever it was
        # computed from: `int64 h = hasher->hash(key)` does not keep `key`. Without
        # this every offset and hash a byte-key dictionary stores looked like the key.
        t = getattr(e, "type", None)
        if (
            t is not None
            and getattr(t, "kind", None) is not TypeKind.REFERENCE
            and not self.carries(t)
            and not _is_type_param(t)
        ):
            return set()
        if isinstance(e, (ir.IrAddressOf,)):
            return self.carried(b, e.inner, seen)
        if type(e).__name__ in ("IrDuplicate", "IrMove"):
            return self.carried(b, getattr(e, "value", None) or getattr(e, "inner", None), seen)
        if isinstance(e, ir.IrVarRef):
            if e.name in b.params:
                return {b.params[e.name]}
            if e.name in seen:
                return set()
            seen = seen | {e.name}
            out: set = set()
            for v in list(b.binds.get(e.name, ())) + list(b.contents.get(e.name, ())):
                out |= self.carried(b, v, seen)
            return out
        if isinstance(e, ir.IrPipeRead):
            return self.carried(b, b.pipes.get(e.temp_name), seen)
        if isinstance(e, ir.IrCreate):
            out = set()
            for a in getattr(e, "args", ()) or ():
                out |= self.carried(b, a, seen)
            return out
        if isinstance(e, ir.IrCall) and not getattr(e, "is_foreign", False):
            s = self.callee_in(b, e)
            args = getattr(e, "args", ()) or ()
            if s is None:  # unreadable: it may hand any argument back
                out = set()
                for a in args:
                    out |= self.carried(b, a, seen)
                return out | self.carried(b, getattr(e, "recv", None), seen)
            out = set()
            for o in s.returns:
                if o[0] == "PARAM" and o[1] < len(args):
                    out |= self.carried(b, args[o[1]], seen)
                elif o == SELF:
                    out |= self.carried(b, getattr(e, "recv", None), seen)
            return out
        return set()

    def made_as(self, b: _Body, expr, seen=None, recv_class=None) -> set:
        """Does:    finds the class or classes a value was CREATEd as, through locals and calls.
        When:    Summaries.callee_in, Summaries._compute (a member's `makes`) and _Method.__init__
                 (holder classes).
        Expects: b: the body's facts. expr: an IR expression. seen: locals already followed, or
                 None. recv_class: the receiver's class for a call at the top level, or None.
        Returns: a set of class names: a CREATE's class, the union over a local's bindings, or the
                 `makes` of a call's summary. Empty when nothing is known.
        Mutates: nothing.
        Fails:   returns an empty set for a value it cannot trace.
        Errors:  never.
        """
        seen = set() if seen is None else seen
        e = _peel(expr)
        if isinstance(e, ir.IrCreate):
            n = getattr(getattr(e, "cls", None), "name", None)
            return {n} if n else set()
        if isinstance(e, ir.IrVarRef) and e.name not in seen:
            out: set = set()
            for v in b.binds.get(e.name, ()):
                out |= self.made_as(b, v, seen | {e.name})
            return out
        if isinstance(e, ir.IrCall) and not getattr(e, "is_foreign", False):
            recv = getattr(e, "recv", None)
            rc = recv_class
            if rc is None and recv is not None and not isinstance(_peel(recv), ir.IrSelf):
                made = self.made_as(b, recv, seen)
                rc = next(iter(made)) if len(made) == 1 else None
            sm = self.callee(e, rc)
            return set(sm.makes) if sm is not None else set()
        return set()

    # ── origins: what storage a value's borrow points into ──
    def origin(self, b: _Body, expr, seen=None) -> set:
        """Does:    finds what storage a value's borrow points into, as a set of origins: ("LOCAL",
                 name), ("PARAM", index), SELF or UNKNOWN.
        When:    Summaries._compute (holder marks and returns); _Method._obligations_once,
                 outliving_referers, returned_referers; tests/test_residence.py.
        Expects: b: the body's facts. expr: an IR expression, or None. seen: locals already
                 followed, or None.
        Returns: SELF for SELF, a self field or an alias of one; PARAM for a parameter. A referer
                 local answers the origins of its bindings, its stored contents and its marks; an
                 unbound borrow-carrying local answers UNKNOWN; any other local is an owner and
                 answers itself as LOCAL. A field, element or pipe slot answers its base's; an array
                 CREATE answers nothing; a class CREATE answers the origins of the arguments its
                 INIT keeps; a call answers what its summary says the result borrows, UNKNOWN when
                 it has none. Empty for None, a cycle, a FOREIGN call and any other shape.
        Mutates: nothing.
        Fails:   returns UNKNOWN rather than nothing where a borrow cannot be traced.
        Errors:  none of its own; an error from _init_keeps propagates.

        A non-escaping LAMBDA (I.F.v) can hand back what it was given, or a borrow of what its
        DEFINING frame owns, which outlives this one; so its result borrows what its arguments
        borrow. A SELF borrow of a CONTAINER is also a borrow of what it holds: `remove` and
        `lookup` hand back copies of stored referers, so the receiver's marks are added.
        """
        seen = set() if seen is None else seen
        e = _peel(expr)
        if e is None:
            return set()
        if isinstance(e, ir.IrSelf):
            return {SELF}
        if isinstance(e, (ir.IrAddressOf,)):
            return self.origin(b, e.inner, seen)
        if type(e).__name__ in ("IrDuplicate", "IrMove"):
            return self.origin(b, getattr(e, "value", None) or getattr(e, "inner", None), seen)
        if isinstance(e, ir.IrVarRef):
            if e.binding == ir.Binding.SELF_FIELD:
                return {SELF}
            if e.name in b.params:
                return {("PARAM", b.params[e.name])}
            if e.name in b.alias:
                return {SELF}
            binds = b.binds.get(e.name, ())
            if e.name in seen:
                return set()
            seen = seen | {e.name}
            # A referer local is a COPY: its origin is what it was made from. Any other
            # local is an owner: the borrow is of IT.
            if binds and any(self._is_referer_binding(b, v) for v in binds):
                out: set = set()
                for v in binds:
                    out |= self.origin(b, v, seen)
                # A local HOLDER also borrows whatever was stored into it: `keys()`
                # builds an empty list, appends windows into SELF's pool, returns it.
                for v in b.contents.get(e.name, ()):
                    out |= self.origin(b, v, seen)
                return out | b.marks.get(e.name, set())
            t = b.types.get(e.name) or getattr(e, "type", None)
            if t is not None and self.carries(t):
                # A referer whose binding this body does not show (a named result slot
                # filled elsewhere): what it borrows is unknown — never "itself".
                return (
                    {UNKNOWN}
                    if not binds
                    else set().union(*(self.origin(b, v, seen) for v in binds))
                )
            return {("LOCAL", e.name)}
        if isinstance(
            e, (ir.IrFieldRead, ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)
        ):
            return self.origin(b, e.obj, seen)
        if isinstance(e, ir.IrElementRef):
            return self.origin(b, e.recv, seen)
        if isinstance(e, ir.IrPipeRead):
            return self.origin(b, b.pipes.get(e.temp_name), seen)
        if isinstance(e, ir.IrCreate) and getattr(getattr(e, "type", None), "kind", None) in (
            TypeKind.ARRAY,
            getattr(TypeKind, "SSO_ARRAY", None),
            getattr(TypeKind, "NDARRAY", None),
        ):
            return set()  # an array allocation: its arguments are sizes
        if isinstance(e, ir.IrCreate):
            out = set()
            params = getattr(e, "init_params", ()) or ()
            if not params:
                params = self._init_params(
                    getattr(getattr(e, "cls", None), "name", None),
                    len(getattr(e, "args", ()) or ()),
                )
            kept = self._init_keeps(
                getattr(getattr(e, "cls", None), "name", None), len(getattr(e, "args", ()) or ())
            )
            for i, a in enumerate(getattr(e, "args", ()) or ()):
                if kept is not None and i not in kept:
                    continue  # read in INIT, copied, or not kept at all
                pt = params[i] if i < len(params) else None
                if pt is not None and not (
                    getattr(pt, "kind", None) is TypeKind.REFERENCE or self.carries(pt)
                ):
                    continue  # an int offset or a size borrows nothing
                out |= self.origin(b, a, seen)
            return out
        if isinstance(e, ir.IrCall) and getattr(e, "is_lambda_call", False):
            # A non-escaping LAMBDA (I.F.v) can hand back what it was given, or a
            # borrow of what its DEFINING frame owns — the caller's frame, which
            # outlives this one. So its result borrows what its arguments borrow, and
            # anything else it borrows is outside this frame, like a parameter's.
            out = set()
            for a in getattr(e, "args", ()) or ():
                out |= self.origin(b, a, seen)
            return out
        if isinstance(e, ir.IrCall) and not getattr(e, "is_foreign", False):
            s = self.callee_in(b, e)
            args = getattr(e, "args", ()) or ()
            if s is None:
                return {UNKNOWN}
            out = set()
            for o in s.returns:
                if o[0] == "PARAM" and o[1] < len(args):
                    out |= self.origin(b, args[o[1]], seen)
                elif o == SELF:
                    recv = getattr(e, "recv", None)
                    out |= self.origin(b, recv, seen)
                    # A SELF borrow of a CONTAINER is also a borrow of what it holds:
                    # `remove` and `lookup` hand back copies of stored referers.
                    out |= b.marks.get(b.root_local(recv), set())
                elif o == UNKNOWN:
                    out.add(UNKNOWN)
            return out
        return set()

    def _may_borrow(self, b, v) -> bool:
        """Does:    tests whether a value can carry a borrow at all, read from its type or the
                 declared type of the local it names.
        When:    Summaries._compute, skipping a returned STATUS or int.
        Expects: b: the body's facts. v: an IR expression.
        Returns: True for a REFERENCE, a borrow-carrying type or a type parameter, and for a value
                 with no known type; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        e = _peel(v)
        t = getattr(e, "type", None)
        if t is None and isinstance(e, ir.IrVarRef):
            t = b.types.get(e.name)
        if t is None:
            return True
        return (
            getattr(t, "kind", None) is TypeKind.REFERENCE or self.carries(t) or _is_type_param(t)
        )

    def _field_can_hold(self, f) -> bool:
        """Does:    tests whether a store into a field can keep a borrow.
        When:    Summaries._compute, before it records a store into a self field as retained.
        Expects: f: the field's IrField, or None.
        Returns: True for a REFERENCE field, a borrow-carrying type, a type parameter or a type with
                 a type-parameter argument, and for a field the walk cannot see; False for a field
                 like `int64[] copied`, which holds a copy of the values.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        t = getattr(f, "type", None)
        if f is None or t is None:
            return True
        return (
            getattr(t, "kind", None) is TypeKind.REFERENCE
            or self.carries(t)
            or _is_type_param(t)
            or any(_is_type_param(a) for a in (t.args or ()))
        )

    def _init_keeps(self, cname, arity):
        """Does:    finds which INIT arguments the new object KEEPS a borrow of: those bound into a
                 field with `=@`, and borrow-carrying values stored into a field.
        When:    Summaries.origin, on a CREATE of a class.
        Expects: cname: the class name. arity: the CREATE's argument count.
        Returns: a set of argument indices (`GroupBy.INIT` takes four REFERENCE parameters and keeps
                 one, `.cols =@`), with each parameter handed through `SUPER(...)` to an argument
                 the parent INIT keeps (every argument, when the parent's cannot be read); None,
                 meaning every one, when the class is unknown, its INIT has no readable body, or
                 not exactly one INIT has that arity.
        Mutates: nothing.
        Fails:   returns None, the pessimistic answer, when the INIT cannot be read.
        Errors:  none of its own; an error from holder_flow.field_borrow_origin_sets or
                 ir_cfg.build_ir_cfg propagates.
        """
        from .holder_flow import field_borrow_origin_sets
        from .ir_cfg import build_ir_cfg

        c = self.classes.get(cname)
        if c is None:
            return None
        inits = [
            i
            for i in ([c.init] if getattr(c, "init", None) else [])
            + list(getattr(c, "extra_inits", ()) or ())
            if len(getattr(i, "params", ()) or ()) == arity
        ]
        if len(inits) != 1:
            return None
        init = inits[0]
        body = self.body(c, init)
        if not body:
            return None
        names = tuple(p.name for p in init.params)
        kept = set()
        for os_ in field_borrow_origin_sets(build_ir_cfg(body, "INIT"), names).values():
            kept |= {i for k, i in os_ if k == "PARAM"}
        sm = self.of(cname, "INIT", arity, getattr(init, "symbol", None))
        if sm is not None:
            kept |= set(sm.retains)  # a borrow-carrying value stored
        # `SUPER(a, b)`: an argument the parent INIT keeps is kept by this object too
        for st in body:
            if not isinstance(st, ir.IrSuperInit) or st.implicit or not st.args:
                continue
            parent = getattr(getattr(st.target, "owner", None), "name", None)
            up = self._init_keeps(parent, len(st.args)) if parent else None
            for i in range(len(st.args)) if up is None else up:
                a = _peel(st.args[i]) if i < len(st.args) else None
                if isinstance(a, ir.IrVarRef) and a.binding is ir.Binding.PARAM and a.name in names:
                    kept.add(names.index(a.name))
        return kept

    def _init_params(self, cname, arity) -> tuple:
        """Does:    reads the parameter types of a class's INIT of a given arity.
        When:    Summaries.origin, when a CREATE node carries no `init_params` of its own.
        Expects: cname: the class name. arity: the CREATE's argument count.
        Returns: a tuple of parameter types (an entry may be None); () when the class is unknown or
                 not exactly one INIT has that arity, and then every argument counts,
                 pessimistically.
        Mutates: nothing.
        Fails:   returns () when the INIT cannot be picked.
        Errors:  never.
        """
        c = self.classes.get(cname)
        if c is None:
            return ()
        inits = [
            i
            for i in ([c.init] if getattr(c, "init", None) else [])
            + list(getattr(c, "extra_inits", ()) or ())
            if len(getattr(i, "params", ()) or ()) == arity
        ]
        if len(inits) != 1:
            return ()
        return tuple(getattr(p, "type", None) for p in inits[0].params)

    def _is_referer_binding(self, b, v) -> bool:
        """Does:    tests whether a value is a referer: a value of a borrow-carrying type.
        When:    Summaries.origin; _Method.outliving_referers and _Method._refers.
        Expects: b: the body's facts (passed through the recursion). v: an IR expression.
        Returns: with a type, whether that type carries a borrow; untyped, True for a CREATE of a
                 borrow-carrying class and for a DUPLICATE or MOVE of a referer; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Read from the TYPE: a DUPLICATE or a pipe slot of an int is not a referer, and inside a
        generic body a `T` is not one either; the template is judged in each instance, where `T` is
        known.
        """
        e = _peel(v)
        t = getattr(e, "type", None)
        if t is not None:
            return self.carries(t)
        if isinstance(e, ir.IrCreate):
            return getattr(getattr(e, "cls", None), "name", None) in self.carrying
        if type(e).__name__ in ("IrDuplicate", "IrMove"):
            return self._is_referer_binding(
                b, getattr(e, "value", None) or getattr(e, "inner", None)
            )
        return False

    # ── one member's summary ──
    def _compute(self, c, m) -> Summary:
        """Does:    computes one member's summary from its body: what it retains, takes and
                 reassigns, what its result is made as, and what its result borrows.
        When:    Summaries.__init__, for every member in every round of the fixed point.
        Expects: c: the member's class. m: the member.
        Returns: a new Summary.
        Mutates: nothing outside the Summary it builds and the local _Body's marks; it reads the
                 current table through the callee lookups.
        Fails:   never: a callee with no summary on the receiver's own storage keeps every argument
                 (unless declared a plain METHOD) and releases nothing; an element moved into C
                 storage that is not this object's is kept under the field "?", which is never
                 released and refuses as not proven.
        Errors:  none of its own; an error from origin propagates.

        Writing a cell drops what the cell held, so an element store is a TAKE as well as a store. A
        store through a local alias of a self field (`cursor.next := newNode` with `cursor =@
        .head`) is a store into that field. What each local holder was given is gathered over up to
        three passes, so a holder built here and returned carries the borrows of what went into it.
        Named result slots are read from their assignments, not from the RETURN.
        """
        params = tuple(p.name for p in (getattr(m, "params", ()) or ()))
        b = _Body(self.body(c, m), params)
        s = Summary()
        fields = {f.name: f for f in (getattr(c, "fields", ()) or ())}

        def put(idx: set, f):
            """Does:    records that each parameter in idx is kept in field f.
            When:    Summaries._compute, at every store it finds.
            Expects: idx: parameter indices, from carried. f: a field name, or "?".
            Returns: nothing.
            Mutates: the summary being computed: adds f to its retains for each index.
            Fails:   never.
            Errors:  never.
            """
            for i in idx:
                s.retains.setdefault(i, set()).add(f)

        for nd in b.nodes:
            if isinstance(nd, ir.IrIndexAssign):
                f = b.self_field(nd.target)
                if f is not None:
                    if self._field_can_hold(fields.get(f)):
                        put(self.carried(b, nd.value), f)
                    # Writing a cell drops what the cell held: an element store is a
                    # TAKE as well as a store (`.vals[idx] := EMPTY` removes a value).
                    s.takes.add(f)
            elif (
                isinstance(nd, ir.IrAssign)
                and not getattr(nd, "self_root", False)
                and nd.chain
                and nd.kind != ir.AssignKind.REFBIND
                and b.alias.get(nd.name) is not None
            ):
                # `cursor.next := newNode` with `cursor =@ .head`: a store through a
                # local alias of our own storage is a store into that field. Missing it
                # made every linked structure look like it kept nothing.
                put(self.carried(b, nd.value), b.alias[nd.name])
                s.takes.add(b.alias[nd.name])  # it replaces what was there
            elif isinstance(nd, ir.IrAssign) and getattr(nd, "self_root", False):
                if nd.kind == ir.AssignKind.REFBIND:
                    continue
                f = nd.name
                if self._field_can_hold(fields.get(f)):
                    put(self.carried(b, nd.value), f)
                ft = getattr(fields.get(f), "type", None)
                if (
                    not nd.chain
                    and ft is not None
                    and getattr(ft, "kind", None) not in (TypeKind.PRIMITIVE, TypeKind.ENUM)
                ):
                    s.reassigns.add(f)
            elif isinstance(nd, ir.IrCall):
                args = getattr(nd, "args", ()) or ()
                if getattr(nd, "is_foreign", False):
                    f = b.self_field(args[0]) if args else None
                    if f is None:
                        # An element moved (or its bytes copied) into C storage that is
                        # not this object's: kept somewhere the walk cannot name. "?" is
                        # never released and refuses as not proven.
                        for a, op in zip(args, getattr(nd, "foreign_ops", ()) or ()):
                            if _is_elem_store(op):
                                put(self.carried(b, a), "?")
                        continue
                    for a, op in zip(args, getattr(nd, "foreign_ops", ()) or ()):
                        if _is_elem_store(op):
                            put(self.carried(b, a), f)
                    if _is_elem_move(getattr(nd, "foreign_return", None)):
                        s.takes.add(f)
                    continue
                recv = getattr(nd, "recv", None)
                callee = self.callee(nd)
                if recv is None or isinstance(_peel(recv), ir.IrSelf):
                    if callee is None:
                        continue
                    for j, fs in callee.retains.items():  # same object: same fields
                        if j < len(args):
                            for f in fs:
                                put(self.carried(b, args[j]), f)
                    s.takes |= callee.takes
                    s.reassigns |= callee.reassigns
                    continue
                f = b.self_field(recv)
                if f is None:
                    continue
                if callee is None:
                    # Unreadable callee on our own storage: pessimistically it keeps
                    # every argument (unless it is declared unable to), and it
                    # releases nothing.
                    if self.may_keep(nd):
                        for a in args:
                            put(self.carried(b, a), f)
                    continue
                for j in callee.retains:
                    if j < len(args):
                        put(self.carried(b, args[j]), f)
                if callee.takes or callee.reassigns:
                    s.takes.add(f)
                if self.releases_all(
                    callee, getattr(getattr(nd.callee, "owner", None), "name", None)
                ):
                    s.reassigns.add(f)

        # What each LOCAL holder was given — so a holder built here and returned (or
        # read back) carries the borrows of what went into it.
        for _pass in range(3):
            marks: dict = {}
            for nd in b.nodes:
                if isinstance(nd, ir.IrIndexAssign):
                    h = b.root_local(nd.target)
                    if h is not None and b.self_field(nd.target) is None:
                        marks.setdefault(h, set()).update(
                            o for o in self.origin(b, nd.value) if o[0] != "LOCAL" or o[1] != h
                        )
                elif isinstance(nd, ir.IrCall) and not getattr(nd, "is_foreign", False):
                    recv = getattr(nd, "recv", None)
                    if (
                        recv is None
                        or isinstance(_peel(recv), ir.IrSelf)
                        or b.self_field(recv) is not None
                    ):
                        continue
                    h = b.root_local(recv)
                    sm = self.callee_in(b, nd)
                    if h is None or sm is None:
                        continue
                    args = getattr(nd, "args", ()) or ()
                    for j in sm.retains:
                        if j < len(args):
                            marks.setdefault(h, set()).update(self.origin(b, args[j]))
            if marks == b.marks:
                break
            b.marks = marks

        # What the result is created as — so a holder handed back by a call (`cl :=
        # d->clone()`) is judged by its class, as a CREATEd one is.
        for nd in b.nodes:
            if isinstance(nd, ir.IrReturn) and nd.value is not None:
                s.makes |= self.made_as(b, nd.value)

        # What the result borrows — for a result that can carry a borrow at all.
        rtypes = [getattr(m, "return_type", None)] + [
            getattr(x, "type", None) for x in (getattr(m, "extra_returns", ()) or ())
        ]
        if any(self.carries(t) for t in rtypes):
            for nd in b.nodes:
                vals: tuple = ()
                if isinstance(nd, ir.IrReturn) and nd.value is not None:
                    vals = (nd.value,)
                elif type(nd).__name__ == "IrMultiReturn":
                    vals = tuple(getattr(nd, "values", ()) or ())
                for v in vals:
                    if not self._may_borrow(b, v):
                        continue  # a STATUS, an int: says nothing
                    for o in self.origin(b, v):
                        s.returns.add(o if o[0] != "LOCAL" else UNKNOWN)
            # Named result slots (`RETURNS (K removedKey, V removedValue | STATUS s)`)
            # are filled by assignment, not by the RETURN.
            names = [getattr(m, "return_name", None)] + [
                getattr(x, "name", None)
                for x in (getattr(m, "extra_returns", ()) or ())
                if self.carries(getattr(x, "type", None))
            ]
            if names and names[0] and not self.carries(getattr(m, "return_type", None)):
                names = names[1:]
            for n in names:
                for v in b.binds.get(n, ()) if n else ():
                    for o in self.origin(b, v):
                        s.returns.add(o if o[0] != "LOCAL" else UNKNOWN)
        return s


# ── the walk ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Finding:
    verdict: str  # UNSAFE (proven) or CANNOT_DECIDE (not proven)
    span: object  # where the referent dies (or the store, when not proven)
    holder: str
    referer: str
    referent: str
    store_span: object
    message: str
    site_class: str = ""
    member: str = ""


def _events(stmt):
    """Does:    lists, in order, the effects inside one CFG statement that the walk cares about.
    When:    _Method._obligations_once, _Method._used_after_death and _Method._walk_paths.
    Expects: stmt: one CFG statement.
    Returns: a list of (kind, name, node): "drop" (the dropped local), "assign" (a local assignment,
             or an existing slot of a multi-assign), "fieldstore" and "chainstore" (the target's
             name), and "call", "index" and "return" with no name. A `=@` and a FOREIGN call are
             left out. Empty when nothing applies.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = []
    for nd in iter_nodes(stmt):
        if isinstance(nd, ir.IrDrop):
            out.append(("drop", nd.var, nd))
        elif (
            isinstance(nd, ir.IrAssign)
            and not getattr(nd, "self_root", False)
            and nd.kind != ir.AssignKind.REFBIND
            and not nd.chain
        ):
            out.append(("assign", nd.name, nd))
        elif isinstance(nd, ir.IrAssign) and nd.kind != ir.AssignKind.REFBIND and not nd.chain:
            out.append(("fieldstore", nd.name, nd))
        elif isinstance(nd, ir.IrAssign) and nd.kind != ir.AssignKind.REFBIND and nd.chain:
            out.append(("chainstore", nd.name, nd))
        elif isinstance(nd, ir.IrMultiAssign):
            for sl in getattr(nd, "slots", ()) or ():
                if getattr(sl, "is_existing", False):
                    out.append(("assign", sl.name, nd))
        elif isinstance(nd, ir.IrCall) and not getattr(nd, "is_foreign", False):
            out.append(("call", None, nd))
        elif isinstance(nd, ir.IrIndexAssign):
            out.append(("index", None, nd))
        elif isinstance(nd, (ir.IrReturn,)) or type(nd).__name__ == "IrMultiReturn":
            out.append(("return", None, nd))
    return out


def _node_key(nd):
    """Does:    builds a node's identity for the pad map: its kind and its exact source range.
    When:    _Method.__init__, building pad_of; _Method._stmt_pad, looking it up.
    Expects: nd: anything iter_nodes yields (nodes and Spans).
    Returns: a tuple of the node's class name, file, start line and column, end line and column;
             None for a node without a span, or one that is not an IR statement or expression.
    Mutates: nothing.
    Fails:   returns None for a non-node or a node with no span.
    Errors:  never.

    Not `id()` (test_nid_grep_zero), and not the Span alone, which a scope-end drop SHARES with its
    declaration: keyed on that, the drop inherited the declaration's pad.
    """
    if not isinstance(nd, (ir.IrStmt, ir.IrExpr)):
        return None
    sp = getattr(nd, "span", None)
    if sp is None:
        return None
    return (
        type(nd).__name__,
        getattr(sp, "file", None),
        getattr(sp, "start_line", None),
        getattr(sp, "start_col", None),
        getattr(sp, "end_line", None),
        getattr(sp, "end_col", None),
    )


def _same_args(a, b) -> bool:
    """Does:    tests two argument lists for structural equality: a literal equals the same literal,
             a variable equals itself.
    When:    _Method._release, deciding whether a remove pairs with the add's key.
    Expects: a, b: two sequences of IR expressions. The caller has checked that no variable among
             them is reassigned in between.
    Returns: True when every pair matches through peeling and address-of; False on a length
             difference, a kind difference, a different name or value, or anything computed (a call,
             a CREATE, any other shape), which is not provably equal.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        x, y = _peel(x), _peel(y)
        if isinstance(x, ir.IrAddressOf):
            x = _peel(x.inner)
        if isinstance(y, ir.IrAddressOf):
            y = _peel(y.inner)
        if type(x) is not type(y):
            return False
        if isinstance(x, ir.IrVarRef):
            if x.name != y.name:
                return False
        elif hasattr(x, "value") and not isinstance(x, (ir.IrCall, ir.IrCreate)):
            if getattr(x, "value", None) != getattr(y, "value", None):
                return False
        else:
            return False  # anything computed: not provably equal
    return True


def _where(span) -> str:
    """Does:    renders a span as a short place for a message.
    When:    _Method.outliving_referers and _Method.judge, building finding messages.
    Expects: span: a Span, or None.
    Returns: `line N` (`line ?` when the span has no line), or `here` for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"line {getattr(span, 'line', '?')}" if span is not None else "here"


class _Method:
    def __init__(self, walk, c, m, cfg):
        """Does:    gathers what the walk needs about one member body: its facts, the class each
                 local holder was made as, the cleanup pad behind each node, and the locals it
                 returns.
        When:    Walk.judge_class, once per member that has a CFG.
        Expects: walk: the Walk (for its summaries). c: the class. m: the member. cfg: the member's
                 IR control-flow graph.
        Returns: nothing.
        Mutates: self: w, c, m, cfg, b, holder_class, holders and released_by (empty), pad_of (node
                 key -> (the pad's dropped names, the statement)), and returned.
        Fails:   never.
        Errors:  none of its own; an error from the summaries' made_as propagates.

        The CFG re-wraps conditions in new statements without the `pad_id` stamp, so every node of a
        stamped statement is mapped to that statement's pad. A returned local outlives the frame,
        whatever the drop order inside it says: the scope-end drops precede the RETURN in the IR.
        """
        self.w, self.c, self.m, self.cfg = walk, c, m, cfg
        params = tuple(p.name for p in (getattr(m, "params", ()) or ()))
        self.b = _Body(walk.s.body(c, m), params)
        self.holder_class: dict = {}
        self.holders: set = set()
        self.released_by: set = set()
        # THE UNWIND PATH (safe on every path). Each statement that
        # can throw carries `pad_id`; the method's `cleanup_pads` list what an
        # exception passing it drops, innermost first. The CFG re-wraps conditions in
        # new statements without the stamp, so map every NODE to its statement's pad.
        pads = {
            p.pad_id: [getattr(d, "var", None) for d in (p.drops or ())]
            for p in (getattr(m, "cleanup_pads", ()) or ())
        }
        self.pad_of: dict = {}
        for st in walk.s.body(c, m):
            pid = getattr(st, "pad_id", None)
            if pid is None or pid not in pads:
                continue
            for nd in iter_nodes(st):
                # IR nodes only: `iter_nodes` also yields Spans, and a scope-end drop
                # SHARES its Span object with the declaration — keyed on that, the
                # drop inherited the declaration's pad.
                k = _node_key(nd)
                if k is not None:
                    self.pad_of.setdefault(k, (pads[pid], st))
        for name in list(self.b.binds):
            made = walk.s.made_as(self.b, ir.IrVarRef(name=name, binding=ir.Binding.LOCAL))
            if len(made) == 1:
                self.holder_class[name] = next(iter(made))
        # Locals the method hands back: they outlive the frame, whatever the drop
        # order inside it says (the scope-end drops precede the RETURN in the IR).
        self.returned: set = set()
        for nd in self.b.nodes:
            vals = (
                (nd.value,)
                if isinstance(nd, ir.IrReturn) and nd.value is not None
                else tuple(getattr(nd, "values", ()) or ())
                if type(nd).__name__ == "IrMultiReturn"
                else ()
            )
            for v in vals:
                r = self.b.root_local(v)
                if r is not None:
                    self.returned.add(r)

    def callee(self, call):
        """Does:    finds a call's summary, its receiver's class read from the local holder it was
                 made as.
        When:    _Method._obligations_once, _Method._touches_storage and _Method._release.
        Expects: call: an IrCall.
        Returns: the summary under the holder's class, else what Summaries.callee_in answers; None
                 when neither resolves.
        Mutates: nothing.
        Fails:   returns None for a callee it cannot resolve.
        Errors:  never.
        """
        recv = getattr(call, "recv", None)
        h = self.b.root_local(recv) if recv is not None else None
        got = self.w.s.callee(call, self.holder_class.get(h))
        return got if got is not None else self.w.s.callee_in(self.b, call)

    def obligations(self):
        """Does:    lists every store of a referer into a holder in this body.
        When:    Walk.judge_class, before judging each obligation.
        Expects: nothing.
        Returns: a list of (block, index, holder, holder_fields, referer_expr, origins, add_node,
                 retained_positions, unread) tuples; empty when nothing is stored.
        Mutates: self.holders (the holders seen) and self.b.marks (what each local holder was
                 given).
        Fails:   stops after 8 rounds even if the marks are still moving, returning the last round.
        Errors:  never.

        Run to a fixed point over the holders' MARKS, what each holder was given, so a copy handed
        back by one holder and stored in another is followed to the original referent.
        """
        out: list = []
        for _round in range(8):
            out = self._obligations_once()
            self.holders = {ob[2] for ob in out}
            marks: dict = {}
            for ob in out:
                if not ob[2].startswith("."):
                    marks.setdefault(ob[2], set()).update(o for o in ob[5] if o != SELF)
            if marks == self.b.marks:
                break
            self.b.marks = marks
        return out

    def _obligations_once(self):
        """Does:    makes one pass over the CFG collecting every store of a referer into a holder.
        When:    _Method.obligations, once per round.
        Expects: nothing.
        Returns: a list of obligation tuples: a field store (`.f := w`), a chained store (`h.slot :=
                 w`) and an element store into a self field, each with fields {"*"}; and each
                 argument a call on a local or self-field receiver keeps, with the fields its
                 summary names. Empty when there are none.
        Mutates: nothing.
        Fails:   never: a call with no summary keeps every argument (marked unread) unless it is
                 declared a plain METHOD, which keeps nothing.
        Errors:  never.
        """
        out = []
        for bid, blk in self.cfg.blocks.items():
            for i, st in enumerate(blk.stmts):
                for kind, name, nd in _events(st):
                    if kind == "fieldstore":
                        # `.f := w` — the field is the holder, and only replacing the
                        # field again releases it.
                        if self._refers(nd.value):
                            out.append(
                                (
                                    bid,
                                    i,
                                    f".{name}",
                                    {"*"},
                                    nd.value,
                                    self.w.s.origin(self.b, nd.value),
                                    nd,
                                    set(),
                                    False,
                                )
                            )
                        continue
                    if kind == "chainstore":
                        # `h.slot := w` — the object `h` (or, through an alias, our own
                        # field) now keeps `w`.
                        f = self.b.alias.get(name)
                        holder = (
                            f".{f}"
                            if f is not None
                            else (name if not getattr(nd, "self_root", False) else f".{name}")
                        )
                        if self._refers(nd.value):
                            out.append(
                                (
                                    bid,
                                    i,
                                    holder,
                                    {"*"},
                                    nd.value,
                                    self.w.s.origin(self.b, nd.value),
                                    nd,
                                    set(),
                                    False,
                                )
                            )
                        continue
                    if kind == "index":
                        f = self.b.self_field(nd.target)
                        if f is not None and self._refers(nd.value):
                            out.append(
                                (
                                    bid,
                                    i,
                                    f".{f}",
                                    {"*"},
                                    nd.value,
                                    self.w.s.origin(self.b, nd.value),
                                    nd,
                                    set(),
                                    False,
                                )
                            )
                        continue
                    if kind != "call":
                        continue
                    recv = getattr(nd, "recv", None)
                    if recv is None or isinstance(_peel(recv), ir.IrSelf):
                        continue
                    s = self.callee(nd)
                    args = getattr(nd, "args", ()) or ()
                    holder = self.b.root_local(recv)
                    field_ = self.b.self_field(recv)
                    if holder is None and field_ is None:
                        continue
                    if s is None and not self.w.s.may_keep(nd, self.holder_class.get(holder)):
                        continue  # a plain METHOD keeps nothing
                    kept = s.retains if s is not None else {j: {"*"} for j in range(len(args))}
                    for j, fs in kept.items():
                        if j >= len(args):
                            continue
                        a = args[j]
                        if not self._refers(a):
                            continue
                        org = self.w.s.origin(self.b, a)
                        out.append(
                            (
                                bid,
                                i,
                                holder or f".{field_}",
                                set(fs),
                                a,
                                org,
                                nd,
                                set(kept),
                                s is None,
                            )
                        )
        return out

    def outliving_referers(self):
        """Does:    finds a referer LOCAL used or dropped after its referent dies: the
                 result of `d->keys()`, `v->view()`, `w->clone()`, or any copy, kept in a
                 variable that outlives what it borrows.
        When:    Walk.judge_class, after the obligations are judged.
        Expects: nothing.
        Returns: a list of UNSAFE Findings, at most one per referer local; parameters are skipped.
                 Empty when none outlives its owner.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Statement-granular from each death point of the referent; rebinding the referer first kills
        the stale borrow.
        """
        out = []
        for r, vals in self.b.binds.items():
            if r in self.b.params or not any(self.w.s._is_referer_binding(self.b, v) for v in vals):
                continue
            owners = set()
            for v in vals:
                owners |= {o[1] for o in self.w.s.origin(self.b, v) if o[0] == "LOCAL"}
            owners.discard(r)
            for o in sorted(owners):
                hit = self._used_after_death(r, o)
                if hit is None:
                    continue
                death, use = hit
                when = (
                    "goes out of scope"
                    if isinstance(death, ir.IrDrop)
                    else f"is freed at {_where(getattr(death, 'span', None))}"
                )
                out.append(
                    self._finding(
                        UNSAFE,
                        use,
                        r,
                        r,
                        o,
                        use,
                        f"`{r}` borrows storage owned by `{o}`, and it is "
                        f"{'dropped' if isinstance(use, ir.IrDrop) else 'used'} after `{o}` "
                        f"{when}. Keep `{r}` inside `{o}`'s scope, or make it own a copy of "
                        f"what it needs",
                    )
                )
                break
        return out

    def _used_after_death(self, r, o):
        """Does:    searches forward from each death of an owner for a read or drop of a referer
                 that borrows it.
        When:    _Method.outliving_referers, once per (referer, owner) pair.
        Expects: r: the referer local. o: the owner local.
        Returns: (death, use) for the first hit: the use is r's IrDrop when the statement drops it,
                 else the statement. None when no path reaches one.
        Mutates: nothing.
        Fails:   returns None when every path rebinds r before reading it. Exceptional edges are not
                 followed.
        Errors:  never.

        A death is a drop or a reassignment of the owner. A rebind of r whose value reads r counts
        as a use. The exit drops precede the RETURN in the IR, but the value is evaluated first
        (as the LLVM lowering orders them), so a read in a RETURN after a scope-end drop is not a
        use after the death.
        """

        def reads(stmt):
            """Does:    tests whether a statement reads or drops the referer.
            When:    _Method._used_after_death, on each statement after a death.
            Expects: stmt: a CFG statement.
            Returns: True when any node in it is a reference to r or an IrDrop of r.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return any(
                (isinstance(n, ir.IrVarRef) and n.name == r)
                or (isinstance(n, ir.IrDrop) and n.var == r)
                for n in iter_nodes(stmt)
            )

        def rebinds(stmt):
            """Does:    tests whether a statement rebinds the referer as a whole.
            When:    _Method._used_after_death, on each statement after a death.
            Expects: stmt: a CFG statement.
            Returns: True for an IrLet or a local, non-chained IrAssign to r that is not a `=@`;
                     False otherwise.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return (
                isinstance(stmt, (ir.IrLet, ir.IrAssign))
                and stmt.name == r
                and not getattr(stmt, "self_root", False)
                and not getattr(stmt, "chain", None)
                and stmt.kind != ir.AssignKind.REFBIND
            )

        for bid, blk in self.cfg.blocks.items():
            for i, st in enumerate(blk.stmts):
                death = next(
                    (nd for k, n, nd in _events(st) if k in ("drop", "assign") and n == o), None
                )
                if death is None:
                    continue
                work = [(bid, i + 1)]
                seen: set = set()
                while work:
                    cur, start = work.pop()
                    stmts = self.cfg.blocks[cur].stmts
                    killed = False
                    for st2 in stmts[start:]:
                        if rebinds(st2):
                            val = (
                                getattr(st2, "init", None)
                                if isinstance(st2, ir.IrLet)
                                else st2.value
                            )
                            if val is not None and any(
                                isinstance(n, ir.IrVarRef) and n.name == r for n in iter_nodes(val)
                            ):
                                return death, st2
                            killed = True
                            break
                        if reads(st2):
                            # The exit drops precede the RETURN in the IR, but the value
                            # is evaluated first: a read in a
                            # RETURN after a scope-end drop is not after the death.
                            if isinstance(death, ir.IrDrop) and (
                                isinstance(st2, ir.IrReturn)
                                or type(st2).__name__ == "IrMultiReturn"
                            ):
                                continue
                            use = next(
                                (
                                    n
                                    for n in iter_nodes(st2)
                                    if isinstance(n, ir.IrDrop) and n.var == r
                                ),
                                st2,
                            )
                            return death, use
                    if killed:
                        continue
                    for e in self.cfg.successors(cur):
                        if e.kind == _EXCEPTIONAL or e.dst in seen:
                            continue
                        seen.add(e.dst)
                        work.append((e.dst, 0))
        return None

    def returned_referers(self):
        """Does:    finds a referer handed back over storage this frame owns, which is freed on
                 return.
        When:    Walk.judge_class, after the obligations are judged.
        Expects: nothing.
        Returns: a list of UNSAFE Findings, holder `the caller`, one per local owner of each
                 returned referer. A returned holder is skipped: its residence was judged already.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        out = []
        for nd in self.b.nodes:
            vals = (
                (nd.value,)
                if isinstance(nd, ir.IrReturn) and nd.value is not None
                else tuple(getattr(nd, "values", ()) or ())
                if type(nd).__name__ == "IrMultiReturn"
                else ()
            )
            for v in vals:
                if not self._refers(v) or self.b.root_local(v) in self.holders:
                    continue  # a holder: its residence was judged already
                for o in self.w.s.origin(self.b, v):
                    if o[0] != "LOCAL":
                        continue
                    name = getattr(_peel(v), "name", None) or "the value"
                    out.append(
                        self._finding(
                            UNSAFE,
                            nd,
                            "the caller",
                            name,
                            o[1],
                            nd,
                            f"`{name}` is returned, but it borrows storage owned by `{o[1]}`, "
                            f"which is freed when this method returns. Return a copy that owns "
                            f"its storage, or keep `{o[1]}` alive in the caller and pass it in",
                        )
                    )
        return out

    def _refers(self, a) -> bool:
        """Does:    tests whether a value is a referer.
        When:    _Method._obligations_once and _Method.returned_referers.
        Expects: a: an IR expression; an address-of is looked through.
        Returns: True when its type carries a borrow, when it names a local bound to a referer, or
                 when it is a CREATE of a borrow-carrying class; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        e = _peel(a)
        if isinstance(e, ir.IrAddressOf):
            e = _peel(e.inner)
        t = getattr(e, "type", None)
        if t is not None and self.w.s.carries(t):
            return True
        if isinstance(e, ir.IrVarRef):
            return any(
                self.w.s._is_referer_binding(self.b, v) for v in self.b.binds.get(e.name, ())
            )
        return (
            isinstance(e, ir.IrCreate)
            and getattr(getattr(e, "cls", None), "name", None) in self.w.s.carrying
        )

    # ── the path walk ──
    def judge(self, ob):
        """Does:    judges one obligation: whether the referer leaves the holder before each local
                 referent dies, on every path.
        When:    Walk.judge_class, once per obligation.
        Expects: ob: one tuple from obligations.
        Returns: a list of Findings, one per referent that is not released first; empty when every
                 path releases.
        Mutates: self.released_by, through _walk. Writes a RESIDENCE_DISCHARGE line to stderr for
                 each discharge when EV_RESIDENCE_TRACE is set.
        Fails:   answers CANNOT_DECIDE, never SAFE, when the store goes to C storage the walk cannot
                 follow ("?"), when what the referer borrows cannot be traced, and when an UNSAFE
                 rests on a callee with no readable body that the walk assumed keeps its argument.
        Errors:  never.

        The message names the shape of the death: an unwind past the store, a holder that is
        returned, a field or caller's object still holding the copy at scope end, a local holder
        that outlives the referent's scope, or an explicit free.
        """
        bid, idx, holder, fields_, ref, origins, add, kept, unread = ob
        add_rest = tuple(a for j, a in enumerate(getattr(add, "args", ()) or ()) if j not in kept)
        key_vars = {_peel(a).name for a in add_rest if isinstance(_peel(a), ir.IrVarRef)}
        owners = [o[1] for o in origins if o[0] == "LOCAL"]
        unknown = UNKNOWN in origins
        # A field, or a parameter's object, outlives this frame: it has no death here.
        field_holder = holder.startswith(".") or holder in self.b.params
        refname = (
            getattr(_peel(ref), "name", None)
            or getattr(_peel(getattr(_peel(ref), "inner", None)), "name", None)
            or "the value"
        )
        how = (
            f"`{getattr(add.callee, 'name', '?')}`"
            if isinstance(add, ir.IrCall)
            else "a store into the field"
        )
        if "?" in fields_:
            return [
                self._finding(
                    CANNOT_DECIDE,
                    add,
                    holder,
                    refname,
                    owners[0] if owners else "?",
                    add,
                    f"`{holder}` hands `{refname}` to storage the checker cannot "
                    f"follow (C storage that is not the holder's own), so it "
                    f"cannot prove the copy is released before what it borrows "
                    f"is freed",
                )
            ]
        if unknown and not owners:
            return [
                self._finding(
                    CANNOT_DECIDE,
                    add,
                    holder,
                    refname,
                    "?",
                    add,
                    f"`{holder}` keeps `{refname}`, but what `{refname}` "
                    f"borrows could not be traced, so the walk cannot "
                    f"prove it is released before that storage is freed",
                )
            ]
        out = []
        for r in owners:
            v = self._walk(bid, idx, add, holder, fields_, add_rest, key_vars, r, field_holder)
            if v is None:
                import os

                if os.environ.get("EV_RESIDENCE_TRACE"):
                    import sys

                    sp = getattr(add, "span", None)
                    print(
                        f"RESIDENCE_DISCHARGE {'+'.join(sorted(self.released_by))} "
                        f"{getattr(sp, 'file', '?')}:{getattr(sp, 'line', '?')} "
                        f"{getattr(self.c.id, 'name', '')}.{_mname(self.m)} holder={holder} "
                        f"referent={r}",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            verdict, death = v
            if unread and verdict == UNSAFE:
                # The store rests on a callee with no readable body that MAY keep its
                # argument: the walk assumed it does. Not a proof — say so.
                verdict = CANNOT_DECIDE
            dspan = (
                getattr(death, "span", None) if death is not None else getattr(add, "span", None)
            )
            stored = (
                f"`{holder}` still holds a copy of `{refname}` (stored by "
                f"{how} at "
                f"{_where(getattr(add, 'span', None))}), and that copy borrows storage owned by `{r}`"
            )
            if isinstance(death, tuple) and death and death[0] == "unwind":
                st = death[1]
                out.append(
                    self._finding(
                        verdict,
                        add,
                        holder,
                        refname,
                        r,
                        add,
                        f"{stored}; a PANIC at {_where(getattr(st, 'span', None))} would "
                        f"unwind the frame and free `{r}` while `{holder}` still holds the "
                        f"copy. A remove or clear does not run on that path: declare "
                        f"`{holder}` after `{r}`, so it is dropped first on every path",
                    )
                )
                continue
            at = death
            scope_end = death is None or isinstance(death, ir.IrDrop)
            if verdict == UNSAFE and (
                holder in self.returned
                or isinstance(death, ir.IrReturn)
                or type(death).__name__ == "IrMultiReturn"
            ):
                at = add
                msg = (
                    f"{stored}; `{holder}` is returned here, so it outlives `{r}`, "
                    f"which is freed when this method returns"
                )
            elif verdict == UNSAFE and field_holder and scope_end:
                at = add
                what = "the field" if holder.startswith(".") else "the caller's object"
                msg = (
                    f"{stored}; `{r}` goes out of scope when this method returns, but "
                    f"{what} `{holder}` keeps the copy. Remove it from `{holder}` "
                    f"or clear `{holder}` before the method returns"
                )
            elif verdict == UNSAFE and scope_end:
                at = add
                msg = (
                    f"{stored}; `{r}` goes out of scope before `{holder}` does. "
                    f"Remove it from `{holder}` or clear `{holder}` before `{r}`'s "
                    f"scope ends, or declare `{holder}` after `{r}` so it dies first"
                )
            elif verdict == UNSAFE:
                msg = (
                    f"{stored}; `{r}` is freed here, at {_where(dspan)}. "
                    f"Remove it from `{holder}` or clear `{holder}` before this line"
                )
            else:
                at = add
                msg = (
                    f"could not prove that `{holder}` releases the copy of `{refname}` "
                    f"(stored at {_where(getattr(add, 'span', None))}) before `{r}`, "
                    f"which it borrows, is freed: the call that stores it has no "
                    f"readable body, so the walk assumes it keeps the copy"
                )
            out.append(self._finding(verdict, at or add, holder, refname, r, add, msg))
        return out

    def _finding(self, verdict, at, holder, ref, referent, add, msg):
        """Does:    builds a Finding for this member.
        When:    _Method.judge, outliving_referers and returned_referers.
        Expects: verdict: UNSAFE or CANNOT_DECIDE. at: the node to report at. holder, ref, referent:
                 names for the message. add: the store node. msg: the message.
        Returns: a Finding with at's and add's spans, the class name and the member name.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return Finding(
            verdict,
            getattr(at, "span", None),
            holder,
            ref,
            referent,
            getattr(add, "span", None),
            msg,
            getattr(self.c.id, "name", ""),
            _mname(self.m),
        )

    def _touches_storage(self, kind, nd, holder) -> bool:
        """Does:    tests whether an event is a call on the holder that stores into it or takes from
                 it: anything that can move what a key or position names.
        When:    _Method._walk_paths, to stop a later remove from pairing with the add.
        Expects: kind, nd: an event from _events. holder: the holder (a local, or `.field`).
        Returns: True for a call on the holder whose callee has no summary or retains, takes or
                 reassigns; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if kind != "call":
            return False
        recv = getattr(nd, "recv", None)
        if recv is None:
            return False
        h = self.b.root_local(recv)
        f = self.b.self_field(recv)
        if (h or ("." + f if f else None)) != holder:
            return False
        s = self.callee(nd)
        return s is None or bool(s.retains or s.takes or s.reassigns)

    def _release(self, kind, name, nd, holder, fields_, add_rest, can_pair) -> bool:
        """Does:    tests whether an event ends the referer's residence in the holder.
        When:    _Method._walk_paths, on every event after the add.
        Expects: kind, name, nd: an event from _events. holder: the holder. fields_: the fields the
                 referer went into. add_rest: the add's arguments other than the kept ones (its
                 key). can_pair: whether nothing has moved the key since the add.
        Returns: True for a drop or reassignment of a local holder, a store replacing a field
                 holder, and a call on the holder that releases all of the class's storage,
                 reassigns every field the referer went into, or is a PAIRED remove; False
                 otherwise, a callee with no summary included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A PAIRED remove takes from the same storage with the add's key, unchanged, and nothing in
        between that could move what the key names. An add with no key (`append(w)`) has nothing to
        pair with: a take of "one element" is not a take of THIS element.
        """
        if kind in ("drop", "assign") and name == holder and not holder.startswith("."):
            return True
        if kind == "fieldstore" and holder == f".{name}":
            return True  # the field is replaced
        if kind == "call":
            recv = getattr(nd, "recv", None)
            if recv is None:
                return False
            h = self.b.root_local(recv)
            f = self.b.self_field(recv)
            if (h or ("." + f if f else None)) != holder:
                return False
            s = self.callee(nd)
            if s is None:
                return False
            if "*" in fields_:
                cname = self.holder_class.get(h) or getattr(
                    getattr(nd.callee, "owner", None), "name", None
                )
                if self.w.s.releases_all(s, cname):
                    return True
            elif fields_ <= s.reassigns:
                return True
            # A PAIRED remove: the add's key, unchanged, on the same storage, with
            # nothing in between that could move what the key names. An add with no
            # key (`append(w)`) has nothing to pair with: a take of "one element" is
            # not a take of THIS element.
            if can_pair and add_rest and (s.takes & fields_ or ("*" in fields_ and s.takes)):
                return _same_args(add_rest, getattr(nd, "args", ()) or ())
        return False

    def _stmt_pad(self, st):
        """Does:    finds the cleanup pad an exception raised in a CFG statement runs.
        When:    _Method._unwind_frees_first.
        Expects: st: a CFG statement.
        Returns: (the pad's dropped names, innermost first, and the stamped statement) for the first
                 node in st that has one; None when no node does.
        Mutates: nothing.
        Fails:   returns None for a statement with no pad.
        Errors:  never.
        """
        for nd in iter_nodes(st):
            k = _node_key(nd)
            got = self.pad_of.get(k) if k is not None else None
            if got is not None:
                return got
        return None

    def _unwind_frees_first(self, st, holder, r) -> bool:
        """Does:    tests whether an exception here drops the referent before the holder lets go of
                 the copy.
        When:    _Method._walk_paths, on the add's statement and each later statement, under unwind.
        Expects: st: a CFG statement. holder: the holder. r: the referent's owner.
        Returns: True when r is in the statement's pad and the holder is dropped after it, or never
                 (a field, or the caller's object); False when there is no pad, r is not in it, or
                 the holder is dropped first.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        got = self._stmt_pad(st)
        if got is None:
            return False
        drops = got[0]
        if r not in drops:
            return False
        if holder.startswith(".") or holder in self.b.params or holder not in drops:
            return True
        return drops.index(holder) > drops.index(r)

    def _death(self, kind, name, nd, r) -> bool:
        """Does:    tests whether an event is the death of the referent's owner: it is dropped, or
                 its old value is replaced (`p = EMPTY`).
        When:    _Method._walk_paths.
        Expects: kind, name, nd: an event from _events. r: the owner's name.
        Returns: True for a "drop" or "assign" of r; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return kind in ("drop", "assign") and name == r

    def _walk(self, bid, idx, add, holder, fields_, add_rest, key_vars, r, field_holder):
        """Does:    walks the normal paths from the add first, then every unwind path (option (a):
                 safe on every path).
        When:    _Method.judge, once per local referent.
        Expects: the obligation's block, index, add node, holder, fields, add_rest and key_vars; r:
                 the referent's owner; field_holder: whether the holder outlives the frame.
        Returns: the normal walk's (verdict, death) when it finds one, since its reason is the
                 clearer one; else the unwind walk's; None when both release first.
        Mutates: self.released_by, through _walk_paths.
        Fails:   never.
        Errors:  never.
        """
        v = self._walk_paths(
            bid, idx, add, holder, fields_, add_rest, key_vars, r, field_holder, unwind=False
        )
        if v is not None:
            return v
        return self._walk_paths(
            bid, idx, add, holder, fields_, add_rest, key_vars, r, field_holder, unwind=True
        )

    def _walk_paths(
        self, bid, idx, add, holder, fields_, add_rest, key_vars, r, field_holder, unwind
    ):
        """Does:    follows every normal-flow path from the add, statement by statement, until the
                 referer is released or its referent dies.
        When:    _Method._walk, once without unwind and once with it.
        Expects: bid, idx: the add's block and statement. add: the store node. holder, fields_,
                 add_rest, key_vars: as in _release. r: the referent's owner. field_holder: whether
                 the holder outlives the frame. unwind: whether to judge each statement's pad.
        Returns: (UNSAFE, node) at the referent's death or a RETURN of the holder; (UNSAFE,
                 ("unwind", statement)) when a pad frees r first; (UNSAFE, None) when a field
                 holder's frame ends unreleased; None when every path releases first.
        Mutates: self.released_by: reset, then given "death" or "call" for each release found.
        Fails:   never: it answers only UNSAFE or None; any CANNOT_DECIDE is _Method.judge's
                 downgrade.
        Errors:  never.

        Statement-granular, like `lifetime.outlives`. NORMAL CONTROL FLOW ONLY: every call carries
        an exceptional edge to the exit, and following it would make every field holder look
        unreleased; the unwind path is judged through the pads instead.
        """
        start = self.cfg.blocks[bid].stmts
        # The add's own statement can throw after the store: its pad counts.
        if unwind and self._unwind_frees_first(start[idx], holder, r):
            return (UNSAFE, ("unwind", start[idx]))
        # Events after the add, inside its own statement and then the rest of the block.
        # A ("stmt", None, st) marker opens each later statement, for the pad check.
        evs = _events(start[idx])
        k = next((n for n, e in enumerate(evs) if e[2] is add), len(evs))
        first = evs[k + 1 :] + [
            e for st in start[idx + 1 :] for e in [("stmt", None, st)] + _events(st)
        ]
        seen: set = set()
        self.released_by = set()
        work = [(bid, first, bool(add_rest), add_rest, key_vars)]
        while work:
            cur, evlist, can_pair, rest, keys = work.pop()
            stop = False
            for kind, name, nd in evlist:
                if kind == "stmt":
                    # It can throw before its own release completes: judge its pad.
                    if unwind and self._unwind_frees_first(nd, holder, r):
                        return (UNSAFE, ("unwind", nd))
                    continue
                if kind == "assign" and name in keys:
                    can_pair = False  # the key changed
                if self._release(kind, name, nd, holder, fields_, rest, can_pair):
                    # Census only (EV_RESIDENCE_TRACE): HOW the stay ended — the
                    # holder's death, or a call (remove / clear) on a holder that
                    # outlives the referent.
                    self.released_by.add("death" if kind in ("drop", "assign") else "call")
                    stop = True
                    break
                if self._touches_storage(kind, nd, holder):
                    can_pair = False  # something moved in between
                if self._death(kind, name, nd, r):
                    return (UNSAFE, nd)
                if kind == "return":
                    v = getattr(nd, "value", None)
                    vals = (v,) if v is not None else tuple(getattr(nd, "values", ()) or ())
                    if any(self.b.root_local(x) == holder for x in vals if x is not None):
                        return (UNSAFE, nd)  # the holder leaves the frame
            if stop:
                continue
            # NORMAL CONTROL FLOW ONLY. Every call carries an exceptional edge to the
            # exit, and following it would make every field holder look unreleased —
            # the unwind leaves the method before the release statement runs. That
            # path is real (an unwind drops a local referent while a field still holds
            # its referer); the `unwind` walk judges it through each statement's pad
            # (_unwind_frees_first), not by following the exceptional edge.
            succ = [e for e in self.cfg.successors(cur) if e.kind != _EXCEPTIONAL]
            if not succ:
                if field_holder:
                    return (UNSAFE, None)  # the frame ends; the field stays
                continue
            for e in succ:
                if (e.dst, can_pair) in seen:
                    continue
                seen.add((e.dst, can_pair))
                work.append(
                    (
                        e.dst,
                        [
                            x
                            for st in self.cfg.blocks[e.dst].stmts
                            for x in [("stmt", None, st)] + _events(st)
                        ],
                        can_pair,
                        rest,
                        keys,
                    )
                )
        return None


class Walk:
    def __init__(self, classes: dict, carrying, body_of=None, interfaces=()):
        """Does:    builds the member summaries the walk judges with.
        When:    check_module; tests/test_residence.py.
        Expects: classes, carrying, body_of, interfaces: as Summaries.__init__ takes them.
        Returns: nothing.
        Mutates: self.s, the Summaries.
        Fails:   never.
        Errors:  none of its own; an error from Summaries.__init__ propagates.
        """
        self.s = Summaries(classes, carrying, body_of, interfaces)

    def judge_class(self, c, cfg_of):
        """Does:    judges every member of one class: its obligations, its returned referers and its
                 outliving referers.
        When:    check_module, once per root class.
        Expects: c: an IrClass. cfg_of: (class, member) -> IR CFG, or None to skip the member.
        Returns: a list of Findings; empty when every member is safe.
        Mutates: nothing outside the per-member _Method it builds.
        Fails:   skips a member whose CFG is None.
        Errors:  never.
        """
        out = []
        for m in _members(c):
            cfg = cfg_of(c, m)
            if cfg is None:
                continue
            meth = _Method(self, c, m, cfg)
            for ob in meth.obligations():
                out.extend(meth.judge(ob))
            out.extend(meth.returned_referers())
            out.extend(meth.outliving_referers())
        return out


def check_module(evir, cfgs=None) -> list:
    """Does:    runs the marked-holder walk over the root module and lists every refusal.
    When:    verify/driver.run_verify, which reports each finding as E3040 (or prints
             RESIDENCE_WOULD_FIRE under EV_RESIDENCE_REPORT_ONLY); tests/test_residence_kernel.py
             and tests/test_reference_flow.py.
    Expects: evir: the EvIR, with `root` and `deps`. cfgs: the driver's shared CFG cache, or None.
    Returns: a list of Findings for the root's classes; empty when nothing is refused.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; it reports nothing itself (the driver turns each finding into E3040),
             and an error from the summaries or CFG building propagates.

    The summaries read the root, its template instances, and the dependencies' bodies through the
    sidecar. `cfgs` is accepted but not used: each member's CFG is built afresh by cfg_of.
    """
    from .holder_flow import borrow_carrying_types
    from .ir_cfg import build_ir_cfg
    from .ref_lifecycle import _body_of

    root = evir.root
    deps = tuple(getattr(evir, "deps", ()) or ())
    # A dependency's class is read from the sidecar; the root's bodies are in hand.
    # Keyed by name: `classes` below keeps the root's copy of any shared name.
    root_names = {c.id.name for c in (getattr(root, "classes", ()) or ())}
    dep_names = {c.id.name for d in deps for c in (getattr(d, "classes", ()) or ())} - root_names

    def body_of(c, m):
        """Does:    reads a dependency member's body through the sidecar.
        When:    Summaries.body, through the body_of check_module hands the Walk.
        Expects: c: a class. m: one of its members.
        Returns: the sidecar body from ref_lifecycle._body_of for a class only a dependency
                 declares; None for a root class, whose body is in hand.
        Mutates: nothing.
        Fails:   returns None for a root class.
        Errors:  none of its own; an error from ref_lifecycle._body_of propagates.
        """
        if c.id.name in dep_names:
            return _body_of(evir, c.id, m, True)
        return None

    classes: dict = {}
    for mod in (root,) + deps:
        for c in getattr(mod, "classes", ()) or ():
            classes.setdefault(getattr(c.id, "name", None), c)
    carrying = borrow_carrying_types((root,) + deps, body_of=body_of)
    interfaces = [i for mod in (root,) + deps for i in (getattr(mod, "interfaces", ()) or ())]
    walk = Walk(classes, carrying, body_of, interfaces)

    def cfg_of(c, m):
        """Does:    builds a member's IR control-flow graph.
        When:    Walk.judge_class, once per member of a root class.
        Expects: c: the class (unused). m: the member.
        Returns: a new IR CFG over m's body, named by _mname.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from ir_cfg.build_ir_cfg propagates.
        """
        return build_ir_cfg(getattr(m, "body", ()) or (), _mname(m))

    out = []
    for c in getattr(root, "classes", ()) or ():
        out.extend(walk.judge_class(c, cfg_of))
    return out
