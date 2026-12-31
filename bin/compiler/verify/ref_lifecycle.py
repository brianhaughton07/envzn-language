# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/ref_lifecycle.py — the holder walk: does the object holding a
# borrow outlive what it borrows?
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.ref_lifecycle
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   One walk for every reference a field retains. A field bound `.f =@ p` from
#   a parameter cannot be judged inside its class (hazard 1, shape 1, class
#   PARAM), so it is judged at every CONSTRUCTION SITE instead:
#
#       1. SUMMARY — which parameter positions of which members are bound into a
#          retaining field, for this module and its dependencies (dependency
#          bodies via the sidecar). WHICH fields retain is the caller's
#          predicate — the only thing that differs between clients.
#       2. At each `CREATE H(arg)` / `recv->setter(arg)` reaching such a
#          position, ROOT the argument to its owner and FOLLOW the new holder
#          until it settles: a local, a moved-into receiver, a self field, or a
#          return.
#       3. DECIDE, over the CFG: the holder must never be used — and never be
#          DROPPED — after its owner is dropped. The drop counts: a holder's
#          destructor may reach its referent.
#       4. A holder RETURNED from a method is a SUMMARY on that method ("returns
#          a holder of SELF / of param i"), and each caller discharges it the
#          same way.
#
#   Anything the walk cannot prove is UNSAFE: a gap is a refusal, never a pass.
#
#   Clients: `shared_ref_flow` (SHARED MUTABLE REFERENCE fields, E3048) — SHARED
#   keeps its own entry point, and this module knows nothing about it.
# ─────────────────────────────────────────────────────────────────────────────
"""The holder walk — a retaining field's referent must outlive its holder."""

from __future__ import annotations

from dataclasses import dataclass

from ..evir import nodes as ir
from ..common.arg_op_effects import ArgOpEffect, arg_op_effect
from compiler.common.resolved_type import RefShape, TypeKind
from compiler.evir.ir_walker import iter_nodes
from .escape_flow import _peel
from .holder_flow import is_array_allocation
from .lifetime import drops_of, reachable_from

SAFE, UNSAFE = "SAFE", "UNSAFE"
# Not proven either way — a refusal, but never reported as a proven dangle.
# `Verdict.code` says why: 3045, a callee whose body could not be read decided
# it; 3046, the walk could not name the owner or follow the holder.
CANNOT_DECIDE = "CANNOT_DECIDE"
# A clone() that returns a holder over SELF or something SELF owns (E3054). Internal to
# _decide and _judge: _judge reports it as UNSAFE with its own code.
_CLONE_REFERS_INTO_SELF = "CLONE_REFERS_INTO_SELF"


@dataclass(frozen=True)
class Verdict:
    verdict: str
    reason: str
    span: object
    holder_class: str
    field: str
    site_class: str = ""  # the class whose method the site sits in
    code: int = 0  # CANNOT_DECIDE only: 3045 or 3046


# ── 1. which parameters feed a retaining field ────────────────────────────────────
def _init_key(arity: int) -> str:
    """Does:    builds the member key an INIT of a given arity is summarized under.
    When:    _members, keying INITs; _transitive_retention, _sites and walk, keying a CREATE or
             an INIT body the same way.
    Expects: arity: the INIT's parameter count, or a CREATE's argument count.
    Returns: `INIT/<arity>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"INIT/{arity}"


def _members(c):
    """Does:    lists a class's members with the keys the retention summary uses.
    When:    retention_summary, _transitive_retention, _retains and _pipe_producers_by_class.
    Expects: c: a class declaration (IrClass), from the root or a dependency.
    Returns: a generator of `(member_key, member)`: each INIT and extra INIT as
             `INIT/<arity>`, then each method under its name ("?" when it has none).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A CREATE does not record which overload it bound, but its argument count narrows it,
    and one overload that OWNS its argument (`StringIterator(char32[])`) must not inherit
    the borrow of another (`StringIterator(REFERENCE char32[], …)`). Overloads of one arity
    still union — the conservative read.
    """
    for ini in ((c.init,) if getattr(c, "init", None) is not None else ()) + tuple(
        getattr(c, "extra_inits", ()) or ()
    ):
        yield _init_key(len(getattr(ini, "params", ()) or ())), ini
    for m in getattr(c, "methods", ()) or ():
        yield getattr(m, "name", "?"), m


def _iter_stmts(body):
    """Does:    walks every statement in a body, descending into nested statement lists.
    When:    retention_summary, _transitive_retention, _creates_a_holder and
             _Keeps._keeps_param, scanning a body without a CFG.
    Expects: body: Ir* statements, or None.
    Returns: a generator of statements, each before the ones nested in it: lists of
             statements held in a field, and the bodies inside list items (IF clauses, MATCH
             arms).
    Mutates: nothing.
    Fails:   never; None yields nothing.
    Errors:  never.
    """
    import dataclasses as _dc

    for s in body or ():
        yield s
        if _dc.is_dataclass(s):
            for f in _dc.fields(s):
                v = getattr(s, f.name, None)
                if isinstance(v, (list, tuple)) and v and isinstance(v[0], ir.IrStmt):
                    yield from _iter_stmts(v)
                elif isinstance(v, (list, tuple)):
                    for x in v:  # IrIf clauses / match arms carry bodies
                        for g in _dc.fields(x) if _dc.is_dataclass(x) else ():
                            b = getattr(x, g.name, None)
                            if isinstance(b, (list, tuple)) and b and isinstance(b[0], ir.IrStmt):
                                yield from _iter_stmts(b)


def _body_of(evir, owner_id, member, is_dep: bool):
    """Does:    finds a member's body: its own, or for a dependency, the one in the sidecar.
    When:    retention_summary, _transitive_retention, _dep_return_summaries and
             _Keeps._decide; residence.check_module, for a class only a dependency declares.
    Expects: evir: the EvIR, or None. owner_id: the declaring class's TypeId. member: the INIT
             or method declaration. is_dep: True when the class comes from a dependency.
    Returns: the member's own body when it has one, when it is not a dependency's, or when
             there is no EvIR (possibly None or empty); otherwise the body evir.dep_body
             finds, an INIT or unnamed member looked up under `INIT` and its params.
    Mutates: nothing.
    Fails:   returns None when the sidecar has no body for it, or when looking it up raises
             anything: an unreadable dep body is a gap, and the caller treats the class as
             unknown.
    Errors:  never; every exception is caught.
    """
    body = getattr(member, "body", None)
    if body or not is_dep or evir is None:
        return body
    try:
        from ..evir.facts import MethodId, method_id_of

        name = getattr(member, "name", None) or "INIT"
        mid = (
            MethodId(
                owner=owner_id,
                name="INIT",
                params_declared=True,
                params=method_id_of(owner_id, member).params,
                returns=(),
            )
            if name == "INIT" or not getattr(member, "name", None)
            else method_id_of(owner_id, member)
        )
        node = evir.dep_body(mid)
    except Exception:  # an unreadable dep body is a gap →
        return None  # the caller treats the class as unknown
    return getattr(node, "body", None) if node is not None else None


def _chained_retention(evir, c, is_dep, is_retaining, by_name, out: dict) -> None:
    """Does:    records the parameters a class binds `=@` into a field of something it owns.
    When:    retention_summary, for each class of the root and the dependencies.
    Expects: evir: the EvIR. c: the IrClass. is_dep: True for a dependency's class.
             is_retaining: the summary's field predicate. by_name: `{name: IrClass or
             IrUnion}`, the root's over the dependencies'. out: the summary being built.
    Returns: nothing.
    Mutates: out: `{param_index: top field}` under the member's key, for each `.a.b =@ p`
             whose last field `is_retaining` accepts and whose `p` is a parameter the member
             does not own: SELF keeps `p` through `.a`.
    Fails:   a link whose class or field cannot be found counts as retaining: what cannot
             be read is assumed kept. A store into a UNION's arm is left out: a union with
             a REFERENCE arm carries a REFERENCE, judged by the marked-holder walk.
    Errors:  none of its own; an error from _body_of propagates.
    """
    for key, member in _members(c):
        params = [p.name for p in (getattr(member, "params", ()) or ())]
        owns = {p.name for p in (getattr(member, "params", ()) or ()) if getattr(p, "owns", False)}
        for st in _iter_stmts(_body_of(evir, c.id, member, is_dep)):
            if not (
                isinstance(st, ir.IrAssign)
                and st.self_root
                and st.chain
                and st.kind == ir.AssignKind.REFBIND
            ):
                continue
            src = _peel(st.value)
            if not (isinstance(src, ir.IrVarRef) and src.name in params and src.name not in owns):
                continue
            last = st.lhs_chain
            rt = getattr(getattr(last, "obj", None), "type", None)
            head = getattr(rt, "head", None)
            on = getattr(getattr(head, "nominal", None), "name", None) or getattr(
                getattr(rt, "decl", None), "name", None
            )
            holder = by_name.get(on)
            if isinstance(holder, ir.IrUnion):
                continue  # a UNION's REFERENCE arm: the marked-holder walk's (residence)
            fld = next(
                (
                    f
                    for f in (getattr(holder, "fields", ()) or ())
                    if f.name == getattr(last, "field", None)
                ),
                None,
            )
            if fld is None or is_retaining(fld):
                out.setdefault((c.id.name, key), {})[params.index(src.name)] = st.name


def retention_summary(evir, is_retaining) -> dict:
    """Does:    finds which parameter positions of which members are bound `=@` into a field
             `is_retaining` accepts, across the root and every dependency.
    When:    shared_ref_flow.smr_summary (SHARED MUTABLE REFERENCE fields) and
             reference_flow.reference_summary (REFERENCE fields), before walk.
    Expects: evir: the EvIR, with `root` and `deps`. is_retaining: a predicate on a field
             declaration.
    Returns: `{(class_name, member_key): {param_index: field_name}}`, with the chained
             bindings _chained_retention finds, extended by _transitive_retention. An OWNED parameter bound into a field is not retention:
             it dies with the body (a dangle, E3040 via escape_flow).
    Mutates: nothing.
    Fails:   a dependency INIT with no readable body is assumed to feed one retaining field
             with every reference-mode parameter (over-checks, never under); a dependency
             method with no readable body records nothing.
    Errors:  none of its own; an error from _transitive_retention propagates.
    """
    out: dict = {}
    mods = [(evir.root, False)] + [(d, True) for d in (getattr(evir, "deps", ()) or ())]
    by_name = {
        c.id.name: c
        for mod, _ in reversed(mods)
        for c in (*(mod.classes or ()), *(getattr(mod, "unions", ()) or ()))
    }
    for mod, is_dep in mods:
        for c in getattr(mod, "classes", ()) or ():
            _chained_retention(evir, c, is_dep, is_retaining, by_name, out)
            retaining = {f.name for f in (c.fields or ()) if is_retaining(f)}
            if not retaining:
                continue
            cname = c.id.name
            for key, member in _members(c):
                params = [p.name for p in (getattr(member, "params", ()) or ())]
                body = _body_of(evir, c.id, member, is_dep)
                if body is None and is_dep and key.startswith("INIT"):
                    # No body to read: every reference-mode parameter of a
                    # holder's INIT is assumed to feed it. Over-checks, never under.
                    for i, p in enumerate(member.params or ()):
                        if p.ref_shape is not RefShape.NONE:
                            out.setdefault((cname, key), {})[i] = next(iter(retaining))
                    continue
                for st in _iter_stmts(body):
                    if (
                        isinstance(st, ir.IrAssign)
                        and st.self_root
                        and not st.chain
                        and st.kind == ir.AssignKind.REFBIND
                        and st.name in retaining
                    ):
                        src = _peel(st.value)
                        # An OWNED parameter bound into a field is not retention:
                        # it dies with this body (a dangle, E3040 via escape_flow),
                        # so there is no obligation to pass to the caller.
                        owns = {
                            p.name
                            for p in (getattr(member, "params", ()) or ())
                            if getattr(p, "owns", False)
                        }
                        if (
                            isinstance(src, ir.IrVarRef)
                            and src.name in params
                            and src.name not in owns
                        ):
                            out.setdefault((cname, key), {})[params.index(src.name)] = st.name
    _transitive_retention(evir, mods, out)
    return out


def _parent_calls(st, out: dict):
    """Does:    lists the calls a statement makes to a parent member, with what each keeps.
    When:    _transitive_retention, for each statement of a member body.
    Expects: st: an Ir* statement. out: the retention summary so far.
    Returns: a generator of `(target, args, {param_index: field})`: an explicit `SUPER(...)`
             with the retention its parent INIT has, and each `SUPER->m(...)` call in the
             statement with the retention of the parent's `m`.
    Mutates: nothing.
    Fails:   a `SUPER(...)` whose parent INIT the analyzer could not resolve keeps every
             argument, under the field "<inherited>": what cannot be read is assumed kept.
    Errors:  never.
    """
    if isinstance(st, ir.IrSuperInit) and not st.implicit and st.args:
        if st.target is None:
            yield None, st.args, {i: "<inherited>" for i in range(len(st.args))}
        else:
            parent = getattr(st.target.owner, "name", None)
            got = out.get((parent, _init_key(len(st.args))))
            if got:
                yield st.target, st.args, got
    for nd in iter_nodes(st):
        if isinstance(nd, ir.IrCall) and getattr(nd, "is_super", False):
            cid = getattr(nd, "callee", None)
            got = out.get(
                (getattr(getattr(cid, "owner", None), "name", None), getattr(cid, "name", None))
            )
            if got:
                yield cid, tuple(getattr(nd, "args", ()) or ()), got


def _transitive_retention(evir, mods, out: dict) -> None:
    """Does:    adds to the summary every member that stores, in a SELF field, a holder built
             over one of its own parameters: it retains that parameter too.
    When:    retention_summary, after the direct bindings are recorded.
    Expects: evir: the EvIR. mods: `[(module, is_dep)]`, the root then the dependencies.
             out: the summary being built.
    Returns: nothing.
    Mutates: out: new `{param_index: field_name}` entries, repeated to a fixpoint, since a
             holder of a holder retains through both. A parameter handed to the parent's
             INIT through `SUPER(...)`, or to a parent method through `SUPER->m(...)`, is
             retained when that parent member retains it (_parent_calls), so retention
             climbs the EXTENDS chain, a dependency's parent read from its sidecar.
    Fails:   a shape it does not match is simply not recorded, and the walk then refuses the
             site — never a silent pass.
    Errors:  never.

    `RowIterator.INIT(REFERENCE IColumn[] columns)` keeps `.current := CREATE Row(columns,
    0)`, and SELF now lives only as long as `columns` does. Recorded here, for root AND
    dependencies alike, so every caller is checked. Statement-level on purpose.
    """
    changed = True
    while changed:
        changed = False
        for mod, is_dep in mods:
            for c in getattr(mod, "classes", ()) or ():
                cname = c.id.name
                for key, member in _members(c):
                    params = [p.name for p in (getattr(member, "params", ()) or ())]
                    if not params:
                        continue
                    body = _body_of(evir, c.id, member, is_dep) or ()
                    aliases = {
                        st.name: st.init
                        for st in _iter_stmts(body)
                        if isinstance(st, ir.IrLet) and st.kind == ir.AssignKind.REFBIND
                    }
                    owned_here = {
                        p.name
                        for p in (getattr(member, "params", ()) or ())
                        if getattr(p, "owns", False)
                    }
                    for st in _iter_stmts(body):
                        for _target, args, field in _parent_calls(st, out):
                            for i, fld in sorted(field.items()):
                                if i >= len(args):
                                    continue
                                owner = _owner_of(args[i])
                                if owner[0] == "LOCAL" and owner[1] in aliases:
                                    owner = _owner_of(aliases[owner[1]])
                                if (
                                    owner[0] == "PARAM"
                                    and owner[1] in params
                                    and owner[1] not in owned_here
                                ):
                                    slot = out.setdefault((cname, key), {})
                                    j = params.index(owner[1])
                                    if j not in slot:
                                        slot[j] = fld
                                        changed = True
                        if not (
                            isinstance(st, ir.IrAssign)
                            and st.self_root
                            and st.kind != ir.AssignKind.REFBIND
                        ):
                            continue  # `.f := CREATE X(p)`, or `.a.b := …` into a part
                        made = _peel(st.value)
                        if not isinstance(made, ir.IrCreate) or is_array_allocation(made):
                            continue
                        args = tuple(getattr(made, "args", ()) or ())
                        got = out.get((getattr(made.cls, "name", None), _init_key(len(args))))
                        for i in got or {}:
                            if i >= len(args):
                                continue
                            owner = _owner_of(args[i])
                            if owner[0] == "LOCAL" and owner[1] in aliases:
                                owner = _owner_of(aliases[owner[1]])
                            if (
                                owner[0] == "PARAM"
                                and owner[1] in params
                                and owner[1] not in owned_here
                            ):
                                slot = out.setdefault((cname, key), {})
                                j = params.index(owner[1])
                                if j not in slot:
                                    slot[j] = st.name
                                    changed = True


# ── 2. owners and holders ────────────────────────────────────────────────────
def _owner_of(arg):
    """Does:    names the storage an argument expression borrows from.
    When:    _transitive_retention, _placement, _through_aliases, _dep_return_summaries and
             walk, rooting an argument or a receiver.
    Expects: arg: an IR expression.
    Returns: `(kind, name)`: ("FIELD", "<self>") for `self`; ("FIELD", f) for a self field or
             a field chain rooted at `self`; ("STATIC", key or name) for an IDENTITY static or
             a class CONSTANT; ("TEMP_OWNER", None) for a CREATE or a call returning a new
             owned value (EP6); ("PARAM", p) or ("LOCAL", x) for a variable. Indexing roots to
             the container, and a field chain not rooted at `self` roots like its root.
    Mutates: nothing.
    Fails:   returns ("UNKNOWN", None) for any other shape or variable binding.
    Errors:  never.
    """
    cur = _peel(arg)
    while isinstance(cur, (ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt)):
        cur = _peel(cur.obj)
    if isinstance(cur, ir.IrSelf):
        return ("FIELD", "<self>")  # a sibling call's receiver: SELF
    # A value MADE in this expression — a
    # CREATE, or a call that returns a new owned value rather than a borrow — is a
    # temporary with no name and no scope. It dies when the statement ends.
    if isinstance(cur, ir.IrStaticValue) and isinstance(cur.value, ir.IrStringLit):
        # A lent String literal is stored as a static (#706) but judged as the literal it
        # was: the language does not promise it lives for the program (Option A).
        return _owner_of(cur.value)
    if isinstance(cur, ir.IrStaticValue):
        return ("STATIC", cur.key)  # an IDENTITY static: lives for the program
    if isinstance(cur, (ir.IrCreate, ir.IrIdentityThroughLens)) or (
        isinstance(cur, ir.IrCall) and not getattr(cur, "returns_reference", False)
    ):
        return ("TEMP_OWNER", None)
    if isinstance(cur, ir.IrVarRef):
        if cur.binding is ir.Binding.PARAM:
            return ("PARAM", cur.name)
        if cur.binding is ir.Binding.SELF_FIELD:
            return ("FIELD", cur.name)
        if cur.binding is ir.Binding.LOCAL:
            return ("LOCAL", cur.name)
        if cur.binding is ir.Binding.CONSTANT:
            return ("STATIC", cur.name)  # a class CONSTANT: lives for the program
        return ("UNKNOWN", None)
    if isinstance(cur, ir.IrFieldRead):
        root = cur
        while isinstance(root, ir.IrFieldRead):
            last, root = root, _peel(root.obj)
        if isinstance(root, ir.IrSelf):
            return ("FIELD", last.field)
        return _owner_of(root)
    return ("UNKNOWN", None)


def _parents(stmt) -> "_Parents":
    """Does:    lists every call and CREATE argument in a statement with the node it sits in and
             its position.
    When:    _fate, for each statement it scans; _dep_return_summaries and walk, for each site.
    Expects: stmt: an Ir* statement.
    Returns: a _Parents table; each argument appears twice, peeled and as written.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Looked up by object IDENTITY (`is`), not by `id()`: IR nodes are frozen dataclasses,
    so two equal `x` references would collide as dict keys, and the compiler keeps `id()`
    off nodes (test_nid_grep_zero).
    """
    out = _Parents()
    for nd in iter_nodes(stmt):
        if isinstance(nd, (ir.IrCall, ir.IrCreate)):
            for i, a in enumerate(getattr(nd, "args", ()) or ()):
                out.rows.append((_peel(a), nd, i))
                out.rows.append((a, nd, i))
    return out


class _Parents:
    """(child, parent, index) rows with an identity lookup. A statement holds a
    handful of arguments, so a linear scan is the whole cost."""

    __slots__ = ("rows",)

    def __init__(self) -> None:
        """Does:    starts an empty table of argument rows.
        When:    _parents.
        Expects: nothing.
        Returns: nothing.
        Mutates: self.rows, set to an empty list.
        Fails:   never.
        Errors:  never.
        """
        self.rows: list = []

    def get(self, node):
        """Does:    finds the call or CREATE a node is an argument of, by identity.
        When:    _placement and _fate.
        Expects: node: an IR expression from the same statement.
        Returns: `(parent, index)` for the first row whose child is node.
        Mutates: nothing.
        Fails:   returns None when node is not an argument.
        Errors:  never.
        """
        for child, parent, i in self.rows:
            if child is node:
                return (parent, i)
        return None


def _is(expr, node) -> bool:
    """Does:    tells whether an expression is a node, as written or once peeled.
    When:    _placement and _fate, matching a value to its slot.
    Expects: expr: an IR expression, or None. node: the node looked for.
    Returns: True when expr, or its peeled form, is node by identity.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return expr is node or _peel(expr) is node


def _placement(stmt, node, parents):
    """Does:    finds where the value of a node (a construction or a holder read) goes in a
             statement.
    When:    _fate, for a holder handed on; _dep_return_summaries and walk, for the holder a
             site makes; and itself, for a CREATE nested in another.
    Expects: stmt: the statement. node: the value's node in it. parents: _parents(stmt).
    Returns: ("LOCAL", x) for a declaration, a bare-local assignment, a store into a part
             of local x (`x.a.b := v`), or the one object slot of a multi-value
             assignment; ("FIELD", f) for a self field or a store into a part
             of one; ("RETURN", None) for a RETURN or any slot of a multi-value RETURN;
             ("RECV_<kind>", name) for an argument of a call, after its receiver's owner
             (`RECV_FIELD <self>` with no receiver); the placement
             of the enclosing CREATE for a CREATE argument; ("TEMP", None) for the receiver of
             another call, or a multi-value assignment with no object slot.
    Mutates: nothing.
    Fails:   returns ("UNKNOWN", None) for any other placement, a multi-value assignment
             with several object slots or a REFERENCE slot among them.
    Errors:  never.
    """
    if isinstance(stmt, ir.IrLet) and _is(stmt.init, node):
        return ("LOCAL", stmt.name)
    if (
        isinstance(stmt, ir.IrAssign)
        and stmt.self_root
        and not stmt.chain
        and _is(stmt.value, node)
    ):
        return ("FIELD", stmt.name)
    if (
        isinstance(stmt, ir.IrAssign)
        and not stmt.self_root
        and not stmt.chain
        and _is(stmt.value, node)
    ):
        return ("LOCAL", stmt.name)
    if isinstance(stmt, ir.IrReturn) and _is(stmt.value, node):
        return ("RETURN", None)
    if isinstance(stmt, ir.IrMultiReturn) and any(_is(v, node) for v in stmt.values or ()):
        return ("RETURN", None)  # one slot of a multi-value RETURN
    if isinstance(stmt, ir.IrMultiAssign) and _is(stmt.rhs, node):
        # `l, n := f()`: a holder is in a slot that can hold an object; with exactly one
        # such slot it is that local, with several the walk cannot tell which
        named = [
            sl
            for sl in stmt.slots
            if not sl.is_discard
            and getattr(sl.type, "kind", None)
            not in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.STATUS)
        ]
        if len(named) == 1 and not named[0].is_reference:
            return ("LOCAL", named[0].name)
        return ("TEMP", None) if not named and stmt.slots else ("UNKNOWN", None)
    # Stored INTO a part of a local or a self field (`copy.store.obj := v`): the value
    # lives as long as the object it was stored into, so it is placed in that root.
    if isinstance(stmt, ir.IrAssign) and stmt.chain and _is(stmt.value, node):
        return ("FIELD" if stmt.self_root else "LOCAL", stmt.name)
    hit = parents.get(node)
    if hit is not None:
        parent, i = hit
        if isinstance(parent, ir.IrCall):
            # Handed to a method: it lives as long as the RECEIVER keeps it.
            kind, name = _owner_of(parent.recv) if parent.recv is not None else ("FIELD", "<self>")
            return ("RECV_" + kind, name)
        if isinstance(parent, ir.IrCreate) and not is_array_allocation(parent):
            return _placement(stmt, parent, parents)
    # The RECEIVER of another call in this statement (`s->view(0, n)->copy()`):
    # a temporary, gone when the statement ends.
    for nd in iter_nodes(stmt):
        if isinstance(nd, ir.IrCall) and nd.recv is not None and _is(nd.recv, node):
            return ("TEMP", None)
    return ("UNKNOWN", None)


def _fate(cfg, name, keeps=None, _seen=frozenset()):
    """Does:    finds where a local's object ends up: moved on, or staying put.
    When:    _decide, for the owner local (is it moved into SELF?) and for a local holder.
    Expects: cfg: the method's IrCfg. name: the local, or a pipe temp. keeps: a _Keeps, or
             None. _seen: the locals already followed, internal to the recursion.
    Returns: from the first use that moves it: ("RETURN", None) when returned, alone or in
             a slot of a multi-value RETURN; ("FIELD", f) when stored by value in a self
             field; the _placement of an argument whose
             operation TRANSFERs it; for a pipe temp, the fate of the locals its
             `$RETURNED` read binds (_fate_of_bound). ("LOCAL", name) when nothing moves it.
    Mutates: nothing; `keeps` may update its own cache and `unknown_hit`.
    Fails:   never.
    Errors:  none of its own; an error from `keeps` propagates.

    A holder moved into a parameter the callee does NOT keep (`keeps`) ends inside the
    call, so it stays put: its last use is the call, which the lifetime check already sees.

    A PIPE TEMP is read only through `$RETURNED`, and a read that binds new locals
    (`Lens l, int64 n := $RETURNED`) hands the result on: the temp's fate is those locals'
    fate, and when none of them moves, the holder is the first class-typed one.
    """
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrDrop):
                continue
            parents = _parents(st)
            for nd in iter_nodes(st):
                if not _reads_local(nd, name):
                    continue
                if isinstance(nd, ir.IrPipeRead):
                    bound = _pipe_bound_locals(st, nd)
                    if bound:
                        return _fate_of_bound(cfg, bound, keeps, _seen | {name})
                if isinstance(st, ir.IrReturn) and _is(st.value, nd):
                    return ("RETURN", None)
                if isinstance(st, ir.IrMultiReturn) and any(_is(v, nd) for v in st.values or ()):
                    return ("RETURN", None)
                if (
                    isinstance(st, ir.IrAssign)
                    and st.self_root
                    and not st.chain
                    and _is(st.value, nd)
                    and st.kind != ir.AssignKind.REFBIND
                ):
                    return ("FIELD", st.name)
                hit = parents.get(nd)
                if hit is not None:
                    parent, i = hit
                    ops = getattr(parent, "arg_ops", ()) or ()
                    if i < len(ops) and arg_op_effect(ops[i]) is ArgOpEffect.TRANSFER:
                        if (
                            isinstance(parent, ir.IrCall)
                            and keeps is not None
                            and not keeps(cfg, parent, i)
                        ):
                            continue
                        return _placement(st, nd, parents)
    return ("LOCAL", name)


def _pipe_bound_locals(stmt, read) -> list:
    """Does:    lists the locals a `$RETURNED` read binds in its statement.
    When:    _fate, following a pipe temp.
    Expects: stmt: the statement. read: an IrPipeRead in it.
    Returns: `[(name, type)]`: each fresh or existing slot of an IrMultiAssign whose rhs is
             the read, or the one local of an IrLet / bare-local IrAssign it initialises;
             empty when the read binds nothing.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(stmt, ir.IrMultiAssign) and _is(stmt.rhs, read):
        return [(sl.name, sl.type) for sl in stmt.slots if not sl.is_discard and sl.name]
    if isinstance(stmt, ir.IrLet) and _is(stmt.init, read) and stmt.kind != ir.AssignKind.REFBIND:
        return [(stmt.name, stmt.type)]
    if (
        isinstance(stmt, ir.IrAssign)
        and not stmt.self_root
        and not stmt.chain
        and _is(stmt.value, read)
    ):
        return [(stmt.name, None)]
    return []


def _fate_of_bound(cfg, bound, keeps, seen):
    """Does:    finds the fate of a result a `$RETURNED` read bound into locals.
    When:    _fate, following a pipe temp.
    Expects: cfg: the method's IrCfg. bound: _pipe_bound_locals' list. keeps: a _Keeps, or
             None. seen: the locals already followed.
    Returns: the first bound local's fate that moves it on; otherwise ("LOCAL", name) for
             the first class-typed bound local (the first bound local when none is typed).
    Mutates: nothing; `keeps` may update its own cache.
    Fails:   never.
    Errors:  none of its own; an error from _fate propagates.
    """
    for nm, _t in bound:
        if nm in seen:
            continue
        f = _fate(cfg, nm, keeps, seen)
        if f != ("LOCAL", nm):
            return f
    holder_kinds = (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)
    typed = [nm for nm, t in bound if getattr(t, "kind", None) in holder_kinds]
    return ("LOCAL", (typed or [bound[0][0]])[0])


# ── 3. the lifetime comparison, holder form ──────────────────────────────────
def _touches(stmt, name) -> bool:
    """Does:    tells whether a statement drops or reads a local.
    When:    holder_outlives, looking for the holder after its owner's drop.
    Expects: stmt: an Ir* statement. name: the local.
    Returns: for an IrDrop, whether it drops name; otherwise whether any variable read in it
             is named name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(stmt, ir.IrDrop):
        return getattr(stmt, "var", None) == name
    return any(_reads_local(nd, name) for nd in iter_nodes(stmt))


def _reads_local(nd, name) -> bool:
    """Does:    tells whether a node reads a local by name: a variable read, or a pipe read
             (`$RETURNED`) of the pipe temp of that name.
    When:    _touches and _fate.
    Expects: nd: an IR node. name: the local.
    Returns: True for an IrVarRef named name or an IrPipeRead whose temp is name.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if isinstance(nd, ir.IrVarRef):
        return nd.name == name
    return isinstance(nd, ir.IrPipeRead) and getattr(nd, "temp_name", None) == name


_TERMINATORS = (ir.IrReturn, ir.IrMultiReturn)


def _after_exit_drops(rest):
    """Does:    removes, from what follows an owner's drop, the terminator that drop belongs to.
    When:    holder_outlives, on the rest of the owner's drop block.
    Expects: rest: the statements after the owner's IrDrop in its block.
    Returns: rest as a list, without the RETURN or multi-RETURN that ends its run of drops;
             unchanged when none does. The drops themselves stay in: a holder dropped after
             its owner is still a finding.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A RETURN's exit drops sit before it in the IR, but its value is computed first and the
    drops run after — the only order that is not itself a use-after-free, and the one the
    C++ backend has always had. So `RETURN (p->len())` reads `p` before its owner goes.
    """
    k = next((i for i, st in enumerate(rest) if not isinstance(st, ir.IrDrop)), len(rest))
    if k < len(rest) and isinstance(rest[k], _TERMINATORS):
        return list(rest[:k]) + list(rest[k + 1 :])
    return list(rest)


def holder_outlives(cfg, owner: str, holder: str) -> str:
    """Does:    tells whether a holder is used or DROPPED after a drop of its owner.
    When:    _decide, when both the owner and the holder are locals.
    Expects: cfg: the method's IrCfg. owner, holder: local names.
    Returns: UNSAFE when the holder is touched after the owner's first drop in a block
             (a RETURN's own operand excepted), or in a block reachable from there before the
             holder is bound again; SAFE otherwise.
    Mutates: nothing.
    Fails:   returns CANNOT_DECIDE when the owner has no drop: a gap, never a pass.
    Errors:  never.
    """
    odrops = drops_of(cfg, owner)
    if not odrops:
        return CANNOT_DECIDE  # no drop to compare against: a gap
    for d in odrops:
        blk = cfg.blocks[d]
        at = next(
            i
            for i, s in enumerate(blk.stmts)
            if isinstance(s, ir.IrDrop) and getattr(s, "var", None) == owner
        )
        rest = blk.stmts[at + 1 :]
        if any(_touches(s, holder) for s in _after_exit_drops(rest)):
            return UNSAFE
        kill = _rebinds(cfg, holder)
        later = set()
        for e in cfg.successors(d):
            later |= {e.dst} if e.dst in kill else reachable_from(cfg, e.dst, kill)
        for b in later:
            stmts = cfg.blocks[b].stmts
            if any(_touches(s, holder) for s in stmts[: kill.get(b, len(stmts))]):
                return UNSAFE
    return SAFE


def _declaration(cfg, name):
    """Does:    finds where a local is declared.
    When:    _declared_within.
    Expects: cfg: the method's IrCfg. name: the local.
    Returns: `(block, index)` of its only declaration: an IrLet, or a fresh slot of an
             IrMultiAssign; None when it has none or more than one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    found = []
    for bid, b in cfg.blocks.items():
        for i, st in enumerate(b.stmts):
            if isinstance(st, ir.IrLet) and st.name == name:
                found.append((bid, i))
            elif isinstance(st, ir.IrMultiAssign) and any(
                sl.name == name and not sl.is_existing and not sl.is_discard for sl in st.slots
            ):
                found.append((bid, i))
    return found[0] if len(found) == 1 else None


def _dominates(cfg, first, second) -> bool:
    """Does:    tells whether every path from the entry to one statement passes another.
    When:    _declared_within.
    Expects: cfg: the method's IrCfg. first, second: `(block, index)` positions.
    Returns: True when `first` comes before `second` in one block, or `second`'s block cannot
             be reached from the entry without passing `first`'s block.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if first[0] == second[0]:
        return first[1] < second[1]
    seen, todo = {first[0]}, [cfg.entry]
    while todo:
        b = todo.pop()
        if b in seen:
            continue
        if b == second[0]:
            return False
        seen.add(b)
        todo.extend(e.dst for e in cfg.successors(b))
    return True


def _moved_into_a_local(cfg, name) -> bool:
    """Does:    tells whether a local's value is moved or copied whole into another local.
    When:    _declared_within.
    Expects: cfg: the method's IrCfg. name: the local.
    Returns: True when an IrLet, a bare-local IrAssign or an IrMultiAssign takes the local
             itself (not a value computed from it) as its value, other than a `=@` binding.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrLet) and st.kind != ir.AssignKind.REFBIND:
                src = st.init
            elif (
                isinstance(st, ir.IrAssign)
                and not st.self_root
                and not st.chain
                and st.kind != ir.AssignKind.REFBIND
            ):
                src = st.value
            elif isinstance(st, ir.IrMultiAssign):
                src = st.rhs
            else:
                continue
            got = _peel(src) if src is not None else None
            if isinstance(got, ir.IrVarRef) and got.name == name:
                return True
    return False


def _declared_within(cfg, owner: str, holder: str) -> bool:
    """Does:    tells whether a holder local dies no later than an owner local that has no
             drop, by scope.
    When:    _decide, when holder_outlives cannot compare drops because the owner has none.
    Expects: cfg: the method's IrCfg. owner, holder: local names.
    Returns: True when the owner has no drop, each has exactly one declaration, the owner's
             declaration precedes the holder's on every path, and the holder is never moved
             whole into another local; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A local with no drop (a value class with nothing to free) lives to the end of the scope
    that declares it. A local declared after it on every path is declared in that scope or
    one nested in it, so it is destroyed first. The holder's escapes by RETURN, field store
    or argument are _fate's; a move into another local, which could live longer, is refused
    here.
    """
    if drops_of(cfg, owner):
        return False
    od, hd = _declaration(cfg, owner), _declaration(cfg, holder)
    if od is None or hd is None or not _dominates(cfg, od, hd):
        return False
    return not _moved_into_a_local(cfg, holder)


def _rebinds(cfg, name: str) -> dict:
    """Does:    finds, in each block, the first statement that binds a local.
    When:    holder_outlives, as the kill set for the holder.
    Expects: cfg: the method's IrCfg. name: the local.
    Returns: `{block: index}` of the first declaration of, or assignment to, the bare local.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Across a loop's back edge the next iteration declares a NEW holder, and a use of that
    one is not a use of the holder whose owner just died. Statements before the binding in
    its block still count.
    """
    out: dict = {}
    for bid, b in cfg.blocks.items():
        for i, st in enumerate(b.stmts):
            if (isinstance(st, ir.IrLet) and st.name == name) or (
                isinstance(st, ir.IrAssign)
                and st.name == name
                and not st.self_root
                and not st.chain
            ):
                out[bid] = i
                break
    return out


# ── 4. the walk ──────────────────────────────────────────────────────────────
def _owned_by_self(cls, ok, okind) -> bool:
    """Does:    says whether an owner names SELF or something SELF owns.
    When:    _decide, judging a holder a clone() returns (the Cloneable.clone contract).
    Expects: cls: the class. ok, okind: the owner pair, after _through_aliases.
    Returns: True for SELF and for a field SELF owns; False for a REFERENCE field (its
             referent is not SELF's), and for any owner that is not SELF's.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if ok == "SELF" or (ok == "FIELD" and okind in (None, "<self>")):
        return True
    if ok != "FIELD":
        return False
    for f in getattr(cls, "fields", ()) or ():
        if f.name == okind:
            return f.ref_shape is RefShape.NONE or bool(getattr(f, "is_strong_smr", False))
    return True


def _is_clone_contract(cls, mid) -> bool:
    """Does:    says whether a method implements the language-defined Cloneable.clone().
    When:    walk, once per method, to apply the clone() contract (I.K, E3054).
    Expects: cls: the method's class. mid: its MethodId.
    Returns: True for a `clone` taking no argument on a class that has Cloneable among its
             interfaces, its own or inherited (its lens closure, else its IMPLEMENTS).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if getattr(mid, "name", None) != "clone" or (getattr(mid, "params", ()) or ()):
        return False
    lenses = getattr(cls, "lens_closure", None) or getattr(cls, "implements", ()) or ()
    return any(
        _base_name(
            getattr(t, "name", None)  # a TypeId (IMPLEMENTS)
            or getattr(getattr(getattr(t, "head", None), "nominal", None), "name", None)
            or getattr(getattr(t, "decl", None), "name", None)  # a ResolvedType (lens closure)
        )
        == "Cloneable"
        for t in lenses
    )


def _calls_clone(call) -> bool:
    """Does:    says whether a call is a clone() under the Cloneable.clone contract.
    When:    walk, for a RETURNED site inside a clone() implementation.
    Expects: call: the IrCall.
    Returns: True for a `clone` call with no arguments: by the contract its result carries
             only the REFERENCEs its receiver holds, never one into the receiver.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    cid = getattr(call, "callee", None)
    return getattr(cid, "name", None) == "clone" and not (getattr(call, "args", ()) or ())


def _sole_creation(cfg, name):
    """Does:    names the one class a local is ever made as.
    When:    walk, for a clone() called on a local through an interface.
    Expects: cfg: the method's IrCfg. name: the local.
    Returns: the class name of the CREATE that initializes its only declaration, when no
             other statement writes the local.
    Mutates: nothing.
    Fails:   returns None when the local has no single CREATE declaration, or is written
             again (assigned, or a slot of a multi-assignment).
    Errors:  never.
    """
    made = None
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrLet) and st.name == name:
                init = _peel(st.init)
                if made is not None or not isinstance(init, ir.IrCreate):
                    return None
                made = getattr(getattr(init, "cls", None), "name", None)
            elif isinstance(st, ir.IrAssign) and not st.self_root and st.name == name:
                return None
            elif isinstance(st, ir.IrMultiAssign) and any(sl.name == name for sl in st.slots):
                return None
    return made


def _type_holds_no_reference(rt, decls, seen) -> bool:
    """Does:    tells whether one field type can carry no REFERENCE.
    When:    _holds_no_reference, for each field; _self_referring_fields, for the fields of
             a class whose body cannot be read.
    Expects: rt: the field's ResolvedType. decls: as _holds_no_reference. seen: the bare
             class names already being checked.
    Returns: True for a primitive, enumeration or status, an array of such, or a class that
             holds no REFERENCE.
    Mutates: seen, through _holds_no_reference.
    Fails:   returns False for any other kind.
    Errors:  never.
    """
    kind = getattr(rt, "kind", None)
    if kind in (TypeKind.PRIMITIVE, TypeKind.ENUM, TypeKind.STATUS):
        return True
    if kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY):
        args: tuple = tuple(getattr(rt, "args", ()) or ())
        return bool(args) and _type_holds_no_reference(args[0], decls, seen)
    if kind in (TypeKind.CLASS, TypeKind.VALUE_CLASS):
        head = getattr(rt, "head", None)
        cn = getattr(getattr(head, "nominal", None), "name", None) or getattr(
            getattr(rt, "decl", None), "name", None
        )
        return bool(cn) and _holds_no_reference(cn, decls, seen)
    return False


def _holds_no_reference(name, decls, _seen=None) -> bool:
    """Does:    tells whether a class holds no REFERENCE, through any field it owns.
    When:    walk, for the class a clone() is called on through an interface;
             _type_holds_no_reference, for a class-typed field.
    Expects: name: a class name. decls: `{bare name: [IrClass, ...]}` over the root and its
             dependencies.
    Returns: True when every class declared under the name, and each class it extends, has
             only fields _type_holds_no_reference accepts, none of them a REFERENCE.
    Mutates: nothing.
    Fails:   returns False for a REFERENCE field, an interface, a type parameter or any other
             field type, and for a class it cannot find: an unread class may hold one.
    Errors:  never.
    """
    seen = set() if _seen is None else _seen
    bare = _base_name(name)
    if bare in seen:
        return True  # already being checked further up
    seen.add(bare)
    found = decls.get(bare)
    if not found:
        return False
    for c in found:
        for f in getattr(c, "fields", ()) or ():
            if f.ref_shape is not RefShape.NONE or not _type_holds_no_reference(
                f.type, decls, seen
            ):
                return False
        up = _parent_name(c)
        if up and not _holds_no_reference(up, decls, seen):
            return False
    return True


def _top_self_field(expr):
    """Does:    names the field of SELF an expression is rooted in.
    When:    _self_referring_fields and _clone_carries, reading a field use.
    Expects: expr: an IR expression.
    Returns: the field name for a self field, or a field chain or index rooted at one.
    Mutates: nothing.
    Fails:   returns None for anything not rooted in a field of SELF.
    Errors:  never.
    """
    k, n = _owner_of(expr)
    return n if k == "FIELD" and n not in (None, "<self>") else None


def _scan_self_referring(cls, cfg, summary, returns, keeps, out: set) -> None:
    """Does:    adds the fields one method body makes refer into another part of SELF.
    When:    _self_referring_fields, for each body of the class and of each class it extends.
    Expects: cls: the class the body belongs to. cfg: the body's IrCfg. summary, returns:
             the retention and returned-holder summaries. keeps: a _Keeps. out: the set to
             fill.
    Returns: nothing.
    Mutates: out: each field that receives a holder over SELF or a field SELF owns (stored
             in, or kept by, the field), or that is `=@`-bound to a field of SELF; `keeps`
             may update its own cache.
    Fails:   never.
    Errors:  none of its own; an error from the walk's helpers propagates.
    """
    for b in cfg.blocks.values():
        for st in b.stmts:
            if (
                isinstance(st, ir.IrAssign)
                and st.kind is ir.AssignKind.REFBIND
                and st.self_root
                and _top_self_field(st.value) is not None
            ):
                out.add(st.name)
    for st, nd, got, _hcls, kind in _sites(cfg, summary, returns):
        parents = _parents(st)
        if kind == "RETURNED":
            recv = _owner_of(nd.recv) if nd.recv is not None else ("FIELD", "<self>")
            owners = [recv]
            if got[0] != "SELF":
                args = getattr(nd, "args", ()) or ()
                owners += [_owner_of(a) for a in args]
            holders = [_placement(st, nd, parents)]
        elif kind == "CREATE":
            args = getattr(nd, "args", ()) or ()
            owners = [_owner_of(args[i]) for i in got if i < len(args)]
            holders = [_placement(st, nd, parents)]
        else:
            args = getattr(nd, "args", ()) or ()
            owners = [_owner_of(args[i]) for i in got if i < len(args)]
            holders = [_owner_of(nd.recv) if nd.recv is not None else ("FIELD", "<self>")]
        for hk, hn in holders:
            if hk == "LOCAL":
                hk, hn = _fate(cfg, hn, keeps)
            if hk not in ("FIELD", "RECV_FIELD") or hn in (None, "<self>"):
                continue
            for owner in owners:
                ok, okind = _through_aliases(cfg, owner)
                if ok in ("FIELD", "SELF", "UNKNOWN") and (
                    ok == "UNKNOWN" or _owned_by_self(cls, ok, okind)
                ):
                    out.add(hn)


def _route_from_node(cfg, st, nd, keeps, seen) -> bool:
    """Does:    tells whether the value of one expression may end up in a method's result.
    When:    walk, for a holder over SELF made inside a clone(); _route_from_local, for each
             read of a local it follows.
    Expects: cfg: the method's IrCfg. st: the statement holding nd. nd: the expression.
             keeps: a _Keeps, or None. seen: the locals already followed.
    Returns: True when it is returned, stored (by value, into a part, or by index) into a
             local that is, kept by a call on such a local or on anything it owns, passed
             to a CREATE whose object is, or stored where the walk cannot place it.
    Mutates: seen.
    Fails:   returns False for a value kept by SELF or a parameter's object, handed to a
             call that does not keep it, read as a receiver, or only read.
    Errors:  none of its own; an error from `keeps` propagates.
    """
    if isinstance(st, ir.IrMultiReturn):
        return True
    if isinstance(st, ir.IrIndexAssign) and any(n is nd for n in iter_nodes(st.value)):
        k, n = _owner_of(st.target)
        return k == "UNKNOWN" or (k == "LOCAL" and _route_from_local(cfg, n, keeps, seen))
    parents = _parents(st)
    hit = parents.get(nd)
    if hit is not None and isinstance(hit[0], ir.IrCall) and keeps is not None:
        if keeps(cfg, hit[0], hit[1]) is False:
            return False  # the callee does not keep it
    k, n = _placement(st, nd, parents)
    if k == "RETURN":
        return True
    if k in ("LOCAL", "RECV_LOCAL"):
        return _route_from_local(cfg, n, keeps, seen)
    if k == "UNKNOWN":
        # a store the walk cannot place may land in the result; a plain read does not
        return isinstance(st, (ir.IrLet, ir.IrAssign, ir.IrMultiAssign))
    return False


def _route_from_local(cfg, name, keeps, seen) -> bool:
    """Does:    tells whether what a local holds may end up in a method's result.
    When:    _route_from_node, following a value into a local, or into an object a local
             owns; walk, for the receiver a holder over SELF was handed to.
    Expects: cfg: the method's IrCfg. name: the local. keeps: a _Keeps, or None. seen: the
             locals already followed.
    Returns: True when any read of the local carries it onward (_route_from_node) to the
             result.
    Mutates: seen: adds name.
    Fails:   returns False for a local already followed.
    Errors:  none of its own; an error from `keeps` propagates.
    """
    if name in seen:
        return False
    seen.add(name)
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrDrop) or (
                isinstance(st, ir.IrLet) and st.kind == ir.AssignKind.REFBIND
            ):
                continue
            for nd in iter_nodes(st):
                if _reads_local(nd, name) and _route_from_node(cfg, st, nd, keeps, seen):
                    return True
    return False


def _clone_route_verdict(cfg, cls, owner, st, nd, keeps, v, why, code, holder=None):
    """Does:    refuses a holder over SELF, made inside a clone(), that may reach the copy.
    When:    walk, for each site in a clone() its own judgement found SAFE.
    Expects: cfg: the clone()'s IrCfg. cls: its class. owner: the site's owner pair. st, nd:
             the statement and the node whose value is the holder, or nd None when the
             holder is a receiver, given as `holder`. keeps: a _Keeps. v, why, code: the
             verdict so far.
    Returns: `(UNSAFE, reason, 3054)` when the owner is SELF or a field SELF owns and the
             holder may end up in the result (_route_from_node, _route_from_local); the
             verdict given otherwise.
    Mutates: nothing; `keeps` may update its own cache.
    Fails:   never.
    Errors:  none of its own; an error from `keeps` propagates.
    """
    ok, okind = _through_aliases(cfg, owner)
    if ok not in ("FIELD", "SELF") or not _owned_by_self(cls, ok, okind):
        return v, why, code
    if nd is not None:
        reaches = _route_from_node(cfg, st, nd, keeps, set())
    else:
        hk, hn = holder or ("UNKNOWN", None)
        reaches = hk == "LOCAL" and _route_from_local(cfg, hn, keeps, set())
    if not reaches:
        return v, why, code
    where = "SELF" if okind in (None, "<self>") else f"`.{okind}`, which SELF owns"
    return (
        UNSAFE,
        (
            f"this clone() puts into the copy it returns an object holding a REFERENCE into "
            f"{where}; a clone may carry only the REFERENCEs SELF's own REFERENCE fields hold"
        ),
        3054,
    )


def _parent_name(c):
    """Does:    names the class a class extends.
    When:    _holds_no_reference and _self_referring_fields, walking up a class's ancestors.
    Expects: c: an IrClass.
    Returns: its EXTENDS TypeId's name.
    Mutates: nothing.
    Fails:   returns None when it extends nothing.
    Errors:  never.
    """
    return getattr(getattr(c, "extends", None), "name", None)


def _self_referring_fields(cls, cfgs, summary, returns, keeps, evir, decls) -> set:
    """Does:    finds the fields of a class that may hold a REFERENCE into another part of
             the same object, its own and those it inherits.
    When:    walk, after its last round, for each class with a clone() implementation.
    Expects: cls: the class. cfgs: `{MethodId: IrCfg}` for the root. summary, returns: the
             retention and returned-holder summaries. keeps: a _Keeps. evir: the EvIR.
             decls: `{bare name: [IrClass, ...]}` over the root and its dependencies.
    Returns: the names of the fields any body of the class, or of a class it extends, makes
             refer into SELF (_scan_self_referring). An ancestor is the class its EXTENDS
             names exactly (a template's instance), else every class of that bare name; a
             dependency ancestor's bodies are read from its sidecar.
    Mutates: nothing; `keeps` may update its own cache.
    Fails:   where a body cannot be read, every field of that class that can carry a
             REFERENCE is taken to refer into SELF; an ancestor that cannot be found adds
             "<inherited>", which stands for every inherited field.
    Errors:  none of its own; an error from the walk's helpers propagates.
    """
    from .ir_cfg import build_ir_cfg

    out: set = set()
    root_ids = {getattr(m, "owner", None) for m in (cfgs or {})}
    chain, seen, up = [cls], {cls.id.name}, _parent_name(cls)
    while up and up not in seen:
        seen.add(up)
        # the exact class (a template's instance included) first; by bare name otherwise
        exact = [c for c in decls.get(_base_name(up), ()) if c.id.name == up]
        found = exact[:1] or decls.get(_base_name(up))
        if not found:
            out.add("<inherited>")
            break
        chain += found
        up = _parent_name(found[0])
    for c in chain:
        if c.id in root_ids:
            for mid, cfg in (cfgs or {}).items():
                if getattr(mid, "owner", None) == c.id:
                    _scan_self_referring(c, cfg, summary, returns, keeps, out)
            continue
        for _key, m in _members(c):
            if getattr(m, "is_abstract", False):
                continue
            body = _body_of(evir, c.id, m, True)
            if body:
                cfg = build_ir_cfg(body, method_name=getattr(m, "name", None) or "INIT")
                _scan_self_referring(c, cfg, summary, returns, keeps, out)
            else:
                out |= {
                    f.name
                    for f in getattr(c, "fields", ()) or ()
                    if f.ref_shape is not RefShape.NONE
                    or not _type_holds_no_reference(f.type, decls, set())
                }
    return out


def _clone_carries(cfg, fields, own=frozenset()):
    """Does:    finds a read, in a clone() body, of a field that may hold a REFERENCE into
             SELF.
    When:    walk, for each clone() implementation of a class with such fields.
    Expects: cfg: the clone()'s IrCfg. fields: the names _self_referring_fields found; with
             "<inherited>" among them, any field not in `own` counts. own: the names of the
             fields the class itself declares.
    Returns: `(node, field)` for the first expression rooted in one of those fields: a copy
             or clone of it carries that REFERENCE into the original.
    Mutates: nothing.
    Fails:   returns None when the body reads none of them.
    Errors:  never.
    """
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrDrop):
                continue
            for nd in iter_nodes(st):
                if isinstance(nd, (ir.IrVarRef, ir.IrFieldRead)):
                    f = _top_self_field(nd)
                    if f in fields or ("<inherited>" in fields and f not in own and f):
                        return nd, f
    return None


def _field_order(cls):
    """Does:    lists a class's field names in declaration order.
    When:    _decide, comparing an owner field's and a holder field's drop order.
    Expects: cls: a class declaration.
    Returns: the names, empty when it has no fields.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return [f.name for f in (getattr(cls, "fields", ()) or ())]


def _through_aliases(cfg, owner):
    """Does:    follows an owner that is a `REFERENCE` local back to what it was bound to.
    When:    _decide, before the owner is judged.
    Expects: cfg: the method's IrCfg. owner: an `(kind, name)` pair from _owner_of.
    Returns: the owner of the `=@` chain's source; the input unchanged when it is not a LOCAL.
    Mutates: nothing.
    Fails:   stops, keeping the current owner, when a local has no `=@` binding, is bound to
             sources that do not agree, or the chain loops: its own scope is then the bound.
    Errors:  never.

    `temp =@ .data` owns nothing; the borrow's real source is whatever it was bound to.
    """
    seen: set = set()
    while owner[0] == "LOCAL" and owner[1] not in seen:
        seen.add(owner[1])
        srcs = set()
        for b in cfg.blocks.values():
            for st in b.stmts:
                if (
                    isinstance(st, ir.IrLet)
                    and st.name == owner[1]
                    and st.kind == ir.AssignKind.REFBIND
                ):
                    srcs.add(_owner_of(st.init))
                elif (
                    isinstance(st, ir.IrAssign)
                    and st.name == owner[1]
                    and not st.self_root
                    and not st.chain
                    and st.kind == ir.AssignKind.REFBIND
                ):
                    srcs.add(_owner_of(st.value))
        if len(srcs) != 1:
            break
        owner = srcs.pop()
    return owner


def _retains(cls, member_key, pname, summary) -> bool:
    """Does:    tells whether a parameter of a member is recorded as retained.
    When:    _decide, when a PARAM owner's holder is stored in SELF.
    Expects: cls: the class declaration. member_key: the member's summary key. pname: the
             parameter name. summary: the retention summary, or None.
    Returns: True when the summary maps that parameter's position for the member; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    got = (summary or {}).get((cls.id.name, member_key)) or {}
    for key, member in _members(cls):
        if key == member_key:
            names = [p.name for p in (getattr(member, "params", ()) or ())]
            if pname in names and names.index(pname) in got:
                return True
    return False


def _decide(
    cfg,
    cls,
    owner,
    holder,
    member_key,
    returns: dict,
    summary=None,
    keeps=None,
    owned=frozenset(),
    defer_kept=False,
    clone_contract=False,
):
    """Does:    judges one owner and holder: may the holder outlive what it borrows?
    When:    _judge, for every site; _dep_return_summaries, only for the summaries it
             records; and itself, after following a moved holder.
    Expects: cfg: the method's IrCfg. cls: its class. owner, holder: `(kind, name)` pairs.
             member_key: the method's summary key. returns: the returned-holder summaries.
             summary: the retention summary, or None. keeps: a _Keeps, or None. owned: this
             body's OWNED parameters: each is a local of the body,
             dropped when it returns, not the caller's. defer_kept: True for the REFERENCE
             walk.
    Returns: `(verdict, reason)`. SAFE for a static owner, a holder that is a temporary, a
             holder kept by a receiver under `defer_kept`, a PARAM or SELF/field owner whose
             holder is RETURNed (the obligation passes to callers), a PARAM owner held
             locally or by a SELF that retains it too, a SELF/field owner held in the frame,
             an owner field declared before its holder field, and a local holder declared
             within the scope of a local owner that has no drop (_declared_within). UNSAFE for a temporary
             owner held past its statement, a PARAM or LOCAL owner whose holder leaves the
             frame, two fields not provably in order, or a local holder holder_outlives
             refuses. _CLONE_REFERS_INTO_SELF when clone_contract is True (the method is a
             Cloneable.clone()) and the holder it returns is over SELF or a field SELF owns.
    Mutates: returns: ("PARAM", name) or ("SELF", None) recorded for this member when the
             holder is RETURNed; `keeps`' own cache.
    Fails:   returns CANNOT_DECIDE when the owner or holder cannot be named or followed, or a
             local owner has no drop.
    Errors:  none of its own; an error from `keeps` propagates.

    A holder over a frame local, handed to a receiver that KEEPS it (`a->add(w)`): the
    question is not whether the receiver outlives the local — a collection may — but
    whether the holder's STAY in it ends first. That is the marked-holder walk's rule
    (verify/residence.py, I.I.v(e)); SHARED is excluded from it, so only the REFERENCE walk defers
    (E3048 keeps its own judgement).
    """
    ok, okind = _through_aliases(cfg, owner)
    if ok == "PARAM" and okind in owned:
        ok = "LOCAL"
    # An owner local that is itself moved into SELF lives as long as SELF.
    if ok == "LOCAL":
        fk, fname = _fate(cfg, okind, keeps)
        if fk in ("FIELD", "RECV_FIELD"):
            ok, okind = "SELF", None
    hk, hname = holder
    if hk == "LOCAL":
        hk2, hname2 = _fate(cfg, hname, keeps)
        if (hk2, hname2) != ("LOCAL", hname):
            return _decide(
                cfg,
                cls,
                (ok, okind),
                (hk2, hname2),
                member_key,
                returns,
                summary,
                keeps,
                owned,
                defer_kept,
                clone_contract,
            )
    # A holder over a frame local, handed to a receiver that KEEPS it (`a->add(w)`):
    # the question is no longer whether the receiver outlives the local — a collection
    # may — but whether the holder's STAY in it ends first, by a
    # remove, a release-all or the receiver's death. That is the marked-holder walk's
    # rule (verify/residence.py, I.I.v(e)), which judges this same store; judging the
    # receiver's whole life here refused a collection emptied in time.
    # REFERENCE walk only (`defer_kept`): residence excludes SHARED, so a SHARED holder
    # handed over here would be judged by nobody — E3048 keeps its own judgement.
    if defer_kept and ok == "LOCAL" and hk in ("RECV_LOCAL", "RECV_FIELD", "RECV_PARAM"):
        return SAFE, (
            f"kept by `{hname}`: whether it leaves `{hname}` before "
            f"`{okind}` dies is judged by the marked-holder walk"
        )
    if hk in ("RECV_LOCAL",):
        hk = "LOCAL"
    if hk in ("RECV_PARAM",):
        hk = "PARAM_OBJ"

    if ok == "STATIC":
        return SAFE, f"`{okind}` is a class constant or a static and outlives every holder"
    if ok == "TEMP_OWNER":
        if hk == "TEMP":
            return SAFE, "the holder and its temporary source die in the same statement"
        if hk != "UNKNOWN":
            return UNSAFE, (
                "the source is a temporary, which is destroyed at the end "
                "of this statement while the holder lives on"
            )
    if ok == "UNKNOWN" or hk == "UNKNOWN":
        return CANNOT_DECIDE, "the walk cannot name the owner or follow the holder"
    if hk == "TEMP":
        # The owner was just read in this very statement, so it is alive for all
        # of it; the temporary holder dies when the statement ends.
        return SAFE, "a temporary holder dies with its statement"
    if ok == "PARAM":
        if hk in ("LOCAL",):
            return SAFE, "the argument outlives this call"
        if hk == "RETURN":
            returns[(cls.id.name, member_key)] = ("PARAM", okind)
            return SAFE, "obligation passed to callers"
        if hk in ("FIELD", "RECV_FIELD") and _retains(cls, member_key, okind, summary):
            return SAFE, "SELF retains the parameter too — obligation passed to callers"
        return UNSAFE, (
            f"the holder outlives this call ({hk.lower()}) but the "
            f"parameter `{okind}` it points at is only guaranteed for the call"
        )
    if ok == "LOCAL":
        if hk == "LOCAL":
            v = holder_outlives(cfg, okind, hname)
            if v == CANNOT_DECIDE and _declared_within(cfg, okind, hname):
                return SAFE, (
                    f"`{okind}` has no drop and lives to the end of its scope, and "
                    f"`{hname}` is declared after it in that scope and never moved out"
                )
            if v == CANNOT_DECIDE:
                return v, f"the walk cannot find where `{okind}` is dropped"
            return v, (
                f"`{hname}` is used or dropped after `{okind}` is dropped"
                if v == UNSAFE
                else "owner declared first"
            )
        return UNSAFE, (
            f"the holder leaves this method ({hk.lower()}) but `{okind}` is dropped when it returns"
        )
    # ok is FIELD / SELF — the owner lives as long as SELF
    if hk in ("LOCAL", "PARAM_OBJ"):
        return SAFE, "SELF outlives the method frame"
    if hk == "RETURN":
        if clone_contract and _owned_by_self(cls, ok, okind):
            return _CLONE_REFERS_INTO_SELF, (
                f"this clone() returns an object holding a REFERENCE into "
                f"{'SELF' if okind in (None, '<self>') else f'`.{okind}`, which SELF owns'}; "
                f"a clone may carry only the REFERENCEs SELF's own REFERENCE fields hold"
            )
        returns[(cls.id.name, member_key)] = ("SELF", None)
        return SAFE, "obligation passed to callers"
    if hk in ("FIELD", "RECV_FIELD"):
        order = _field_order(cls)
        if (
            ok == "FIELD"
            and okind in order
            and hname in order
            and order.index(okind) < order.index(hname)
        ):
            return SAFE, "the owner field is declared first, so it is dropped last"
        return UNSAFE, (
            "both live in SELF, but the owner is not provably declared "
            "before the holder (fields drop in reverse declaration order)"
        )
    return CANNOT_DECIDE, "the walk cannot follow the holder"


def _sites(cfg, summary, returns):
    """Does:    finds every site in a CFG where a borrow enters a holder.
    When:    _dep_return_summaries and walk.
    Expects: cfg: the method's IrCfg. summary: the retention summary. returns: the
             returned-holder summaries.
    Returns: a generator of `(stmt, node, got, holder_class, kind)`: kind CREATE for a
             non-array CREATE whose INIT retains, and CALL for a call whose method retains
             (got is `{param_index: field}`); kind RETURNED for a call that returns a holder
             (got is its returned-holder summary). Drop statements are skipped.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrDrop):
                continue
            for nd in iter_nodes(st):
                if isinstance(nd, ir.IrCreate) and not is_array_allocation(nd):
                    cn = getattr(getattr(nd, "cls", None), "name", None)
                    got = summary.get((cn, _init_key(len(getattr(nd, "args", ()) or ()))))
                    if got:
                        yield st, nd, got, cn, "CREATE"
                elif isinstance(nd, ir.IrCall):
                    cid = getattr(nd, "callee", None)
                    on = getattr(getattr(cid, "owner", None), "name", None)
                    mn = getattr(cid, "name", None)
                    got = summary.get((on, mn))
                    if got:
                        yield st, nd, got, on, "CALL"
                    r = returns.get((on, mn))
                    if r is not None:
                        yield st, nd, r, on, "RETURNED"


def _creates_a_holder(body, holders) -> bool:
    """Does:    tells whether a body CREATEs an object of a holder class anywhere.
    When:    _dep_return_summaries, as the cheap gate in front of building a CFG.
    Expects: body: Ir* statements. holders: the holder class names.
    Returns: True when a non-array CREATE of a holder class is found; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A body with no such CREATE cannot return a holder it made, so only the bodies that pass
    are walked.
    """
    for st in _iter_stmts(body):
        for nd in iter_nodes(st):
            if (
                isinstance(nd, ir.IrCreate)
                and not is_array_allocation(nd)
                and getattr(getattr(nd, "cls", None), "name", None) in holders
            ):
                return True
    return False


def _dep_return_summaries(evir, summary, returns) -> None:
    """Does:    records returned-holder summaries for DEPENDENCY methods.
    When:    walk, before its first round.
    Expects: evir: the EvIR. summary: the retention summary. returns: the table to fill.
    Returns: nothing.
    Mutates: returns: `(class, method) -> ("SELF", None) | ("PARAM", name)` from each body
             CREATE that reaches a RETURN, or `("SELF_AND_ARGS", ref positions[, "unread"])`
             for a method with no readable body.
    Fails:   skips a method that returns nothing, an abstract one, a readable one that
             CREATEs no holder, and an unreadable one whose return type names no holder class,
             unless its module's sidecar is loaded and it returns a class or interface.
    Errors:  none of its own; an error building a CFG propagates.

    `MessageBroker.subscribe` is the kernel's; its callers are everywhere. The dep's own
    verdicts were checked when it was built; here only its summary is wanted.

    WHICH METHODS. A method returns a holder when its BODY
    does — it CREATEs a holder class and that object (directly, or through the
    local it initialises) reaches the RETURN — whatever its DECLARED return type
    says. The declared type used to be the gate, and it let the whole iterator
    family through: `String.iterator()` declares the INTERFACE `ValueIterator OF
    char32` but returns a `StringIterator` whose INIT binds `.data =@` the String,
    so `ds->toString()->iterator()` handed its caller an iterator over a temporary
    that was already gone, and the build was clean. So every method whose body
    CREATEs a holder is walked, and `_decide` records a summary only for the
    CREATEs that actually reach a RETURN — what the holder borrows (SELF, or which
    parameter) comes from the holder INIT's retention summary and the CREATE's own
    arguments (`.data` → SELF), exactly as for a method that names the holder
    class in its signature.

    The no-body fallback below stays keyed on the DECLARED holder return: a method
    whose body cannot be read and whose signature names no holder class is not
    assumed to return one. Assuming it would flag every interface-returning method
    of every dependency built without a sidecar; such a method was never summarised
    before this change either, so this widens coverage and narrows nothing.
    """
    from .ir_cfg import build_ir_cfg

    holders = {k[0] for k in summary}
    for dep in getattr(evir, "deps", ()) or ():
        for c in getattr(dep, "classes", ()) or ():
            for m in getattr(c, "methods", ()) or ():
                rt = getattr(m, "return_type", None)
                head = getattr(rt, "head", None) if rt is not None else None
                rname = getattr(getattr(head, "nominal", None), "name", None) or getattr(
                    getattr(rt, "decl", None), "name", None
                )
                if rt is None:
                    continue  # returns nothing: no holder leaves
                body = _body_of(evir, c.id, m, True)
                if not body:
                    # NO BODY, NO PROOF. A dependency
                    # method whose body cannot be read, and whose result is an
                    # object that could hold a borrow (a holder class, or any class
                    # or interface: `String.iterator()` returns one through an
                    # interface), is assumed to hold the receiver AND every
                    # reference-mode argument. That over-checks and never
                    # under-checks. It is UNREAD, so a dangle it finds is
                    # CANNOT_DECIDE (E3045, "the callee cannot be read"), never a
                    # proof (E3040); a safe placement stays safe. This used to be a
                    # silent skip for every non-holder return type. An abstract
                    # method has no body by definition and is resolved at the call.
                    #
                    # ONLY WHEN THE SIDECAR IS THERE. A module whose sidecar this
                    # build holds should have every concrete body; a miss there is
                    # a seam defect, and the census measures zero. A
                    # build that loaded NO sidecar for the module (a single-file
                    # build; sidecars are opt-in) keeps the declared-holder rule
                    # below, or every class-returning kernel call — `("$1")->
                    # format(…)` — would be refused.
                    if getattr(m, "is_abstract", False):
                        continue
                    loaded = getattr(c.id, "module", None) in (
                        getattr(evir, "sidecars", None) or {}
                    )
                    unread = loaded and getattr(rt, "kind", None) in (
                        TypeKind.CLASS,
                        TypeKind.INTERFACE,
                    )
                    if rname not in holders and not unread:
                        continue  # no sidecar, no holder: no claim
                    refs = tuple(
                        i for i, p in enumerate(m.params or ()) if p.ref_shape is not RefShape.NONE
                    )
                    returns[(c.id.name, m.name)] = (
                        ("SELF_AND_ARGS", refs, "unread") if unread else ("SELF_AND_ARGS", refs)
                    )
                    continue
                if not _creates_a_holder(body, holders):
                    continue
                cfg = build_ir_cfg(body, method_name=m.name)
                for st, nd, got, hcls, kind in _sites(cfg, summary, returns):
                    if kind != "CREATE":
                        continue
                    parents = _parents(st)
                    for i in got:
                        args = getattr(nd, "args", ()) or ()
                        if i < len(args):
                            _decide(
                                cfg,
                                c,
                                _owner_of(args[i]),
                                _placement(st, nd, parents),
                                m.name,
                                returns,
                            )


def _base_name(name) -> str:
    """Does:    reduces a type's name to its bare declared name.
    When:    _holder_interfaces and _interface_return_summaries, comparing names across
             modules and instantiations.
    Expects: name: a TypeId name such as `ENVZN:ReferenceIterator[ENVZN:BinaryWord]`, or None.
    Returns: the name without its module prefix and type arguments (`ReferenceIterator`);
             "" for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return str(name or "").split("[", 1)[0].rsplit(":", 1)[-1].rsplit("::", 1)[-1]


def _holder_interfaces(mods, holders) -> set:
    """Does:    finds every interface a value of a holder class can be seen through.
    When:    _interface_return_summaries, once per walk.
    Expects: mods: the root and dependency IrModules. holders: the bare names of the holder
             classes.
    Returns: the bare names of each interface a holder class, or any class it extends,
             implements, closed upward over the interfaces those extend. Every class
             declared under a holder's bare name, in any module, is followed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Read across instantiations by bare name: an interface instantiated at one argument is
    taken to be the same interface at any other, which over-checks and never under-checks.
    """
    parent: dict = {}
    implements: dict = {}
    extends: dict = {}
    for mod in mods:
        for c in getattr(mod, "classes", ()) or ():
            cn = _base_name(c.id.name)
            up = _base_name(getattr(getattr(c, "extends", None), "name", None))
            parent.setdefault(cn, set())
            if up:
                parent[cn].add(up)
            implements.setdefault(cn, set()).update(
                _base_name(t.name) for t in (getattr(c, "implements", ()) or ())
            )
        for itf in getattr(mod, "interfaces", ()) or ():
            extends.setdefault(_base_name(itf.id.name), set()).update(
                _base_name(t.name) for t in (getattr(itf, "extends", ()) or ())
            )
    out: set = set()
    # Every class recorded under a bare name counts: two modules may each declare one.
    seen: set = set()
    work = list(holders)
    while work:
        cur = work.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out |= implements.get(cur, set())
        work.extend(parent.get(cur, ()))
    todo = list(out)
    while todo:
        for up in extends.get(todo.pop(), ()):
            if up not in out:
                out.add(up)
                todo.append(up)
    return out


def _interface_return_summaries(evir, summary, returns) -> None:
    """Does:    records an assumed returned-holder summary for every interface method, in the
             root and in each dependency, and every ABSTRACT class method, whose declared
             result may be a holder: a holder class, or an interface some holder class is
             seen through.
    When:    walk, after _dep_return_summaries and before its first round.
    Expects: evir: the EvIR. summary: the retention summary. returns: the table to fill.
    Returns: nothing.
    Mutates: returns: `(interface, method) -> ("SELF_AND_ARGS", ref positions, "unread")`
             for each such method not already summarised.
    Fails:   skips a method that returns nothing, a REFERENCE (a reference to an element, not a
             holder the method made), a class that is not a holder, and an interface no
             holder class implements.
    Errors:  never.

    An interface method has no body, so nothing shows that its result does not hold the
    receiver or a reference-mode argument. It is assumed to hold all of them: that
    over-checks and never under-checks. The summary is UNREAD, so a dangle it finds is
    CANNOT_DECIDE (E3045, the callee cannot be read), never a proof (E3040), and a safe
    placement stays safe.

    A result that could only refer into the receiver (an iterator) is assumed too: kept in
    the frame it is safe, and handed back it binds the caller to the receiver. A clone()
    result is narrowed in walk, by the Cloneable.clone contract (I.K): it refers where its
    receiver refers, and a receiver made as a class holding no REFERENCE refers nowhere.
    """
    mods = [getattr(evir, "root", None), *(getattr(evir, "deps", ()) or ())]
    holders = {_base_name(k[0]) for k in summary}
    seen_through = _holder_interfaces(mods, holders)
    for mod in mods:
        bodiless = [(itf, m) for itf in getattr(mod, "interfaces", ()) or () for m in itf.methods]
        bodiless += [
            (c, m)
            for c in getattr(mod, "classes", ()) or ()
            for m in getattr(c, "methods", ()) or ()
            if getattr(m, "is_abstract", False)
        ]
        for itf, m in bodiless:
            rt = getattr(m, "return_type", None)
            kind = getattr(rt, "kind", None)
            if kind not in (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE):
                continue  # no result, or a returned REFERENCE
            head = getattr(rt, "head", None)
            rname = _base_name(
                getattr(getattr(head, "nominal", None), "name", None)
                or getattr(getattr(rt, "decl", None), "name", None)
            )
            pool = seen_through if kind is TypeKind.INTERFACE else holders
            if rname not in pool or (itf.id.name, m.name) in returns:
                continue
            refs = tuple(
                i for i, p in enumerate(m.params or ()) if p.ref_shape is not RefShape.NONE
            )
            returns[(itf.id.name, m.name)] = ("SELF_AND_ARGS", refs, "unread")


def _param_index(evir, owner_name, call, pname):
    """Does:    finds the position of a named parameter in the method a call resolves to.
    When:    walk, translating a ("PARAM", name) returned-holder summary to an argument.
    Expects: evir: the EvIR. owner_name: the callee's class. call: the IrCall. pname: the
             parameter name the summary records.
    Returns: the index, from the first method of that class (root, then dependencies) with
             the call's name and arity that has the parameter.
    Mutates: nothing.
    Fails:   returns None when no such method is found.
    Errors:  never.
    """
    mname = getattr(getattr(call, "callee", None), "name", None)
    mods = [getattr(evir, "root", None)] + list(getattr(evir, "deps", ()) or ())
    for mod in mods:
        for c in getattr(mod, "classes", ()) or ():
            if c.id.name != owner_name:
                continue
            for m in getattr(c, "methods", ()) or ():
                names = [p.name for p in (m.params or ())]
                if (
                    m.name == mname
                    and pname in names
                    and len(names) == len(getattr(call, "args", ()) or ())
                ):
                    return names.index(pname)
    return None


class _Keeps:
    """Does a call KEEP what is passed in argument position `i`? Read from the
    callee's BODY: it keeps the argument when it stores it (or an `=@` alias of it)
    in a field, returns it, hands it to a CREATE, or passes it to a parameter that
    owns or is already recorded as retained. Anything else ends inside the call —
    `StringKeyedDictionary.insert(BinaryWord)` copies the key's bytes into its
    own pool and keeps nothing.

    WHICH BODY: the class named on the receiver's CREATE when
    the receiver is a local whose one binding is that CREATE, else the static
    owner's. A body that cannot be read — an interface method included — keeps."""

    def __init__(self, evir, summary) -> None:
        """Does:    sets up the keeps oracle over the root and its dependencies.
        When:    walk, once per walk.
        Expects: evir: the EvIR. summary: the retention summary.
        Returns: nothing.
        Mutates: self: evir, summary, the `(module, is_dep)` list, an unbuilt method index, an
                 empty cache, and `unknown_hit` False.
        Fails:   never.
        Errors:  never.
        """
        self.evir, self.summary = evir, summary
        self.mods = [(evir.root, False)] + [(d, True) for d in (getattr(evir, "deps", ()) or ())]
        self._idx = None
        self.cache: dict = {}
        # Set when an answer came from a body that could not be read (or no class
        # to read it from). The walk then reports CANNOT_DECIDE, not a proof.
        self.unknown_hit = False

    @property
    def idx(self):
        """Does:    builds, on first use, the method index used to resolve a callee's parameters.
        When:    _keeps_param, resolving a call that receives the parameter.
        Expects: nothing.
        Returns: shape_queries.index_methods over every module.
        Mutates: self._idx, on first use.
        Fails:   never.
        Errors:  none of its own; an error from index_methods propagates.
        """
        if self._idx is None:
            from ..evir import shape_queries as sq

            self._idx = sq.index_methods(tuple(m for m, _ in self.mods))
        return self._idx

    def _concrete(self, cfg, call):
        """Does:    finds the class named on the CREATE that binds the call's receiver AT THIS CALL.
        When:    __call__, choosing whose body to read.
        Expects: cfg: the method's IrCfg. call: the IrCall.
        Returns: the class name, when every declaration of the receiver that reaches the call
                 binds a CREATE of one class.
        Mutates: nothing.
        Fails:   returns None when the receiver is not a local, the local is ever reassigned, the
                 call is not found in the CFG, or the reaching bindings disagree or are not CREATEs.
        Errors:  never.

        Two sibling scopes may each declare the name (`DataFrame.groupBy` declares `seen` in
        both arms of an IF), so the binding is the one whose block reaches the call's.
        """
        cur = _peel(call.recv) if call.recv is not None else None
        if not (isinstance(cur, ir.IrVarRef) and cur.binding is ir.Binding.LOCAL):
            return None
        lets, use = [], None
        for bid, b in cfg.blocks.items():
            for k, st in enumerate(b.stmts):
                if (
                    isinstance(st, ir.IrAssign)
                    and st.name == cur.name
                    and not st.self_root
                    and not st.chain
                ):
                    return None
                if isinstance(st, ir.IrLet) and st.name == cur.name:
                    lets.append((bid, k, st))
                if use is None and any(nd is call for nd in iter_nodes(st)):
                    use = (bid, k)
        if use is None:
            return None
        names = set()
        for bid, k, st in lets:
            if (bid == use[0] and k < use[1]) or (
                bid != use[0] and use[0] in reachable_from(cfg, bid)
            ):
                made = _peel(st.init)
                names.add(
                    getattr(made.cls, "name", None)
                    if isinstance(made, ir.IrCreate) and not is_array_allocation(made)
                    else None
                )
        return names.pop() if len(names) == 1 else None

    def __call__(self, cfg, call, i: int) -> bool:
        """Does:    tells whether a call KEEPS what is passed in argument position i.
        When:    _fate, for an argument whose operation transfers it.
        Expects: cfg: the calling method's IrCfg. call: the IrCall. i: the argument position.
        Returns: the cached answer from _decide; True (kept) when the callee has no name or owner,
                 or when the answer is unknown.
        Mutates: self.cache; self.unknown_hit, set when the answer was unknown.
        Fails:   an unknown answer is treated as kept, and flagged, so the walk reports
                 CANNOT_DECIDE rather than a proof.
        Errors:  never.
        """
        callee = getattr(call, "callee", None)
        mname = getattr(callee, "name", None)
        static = getattr(getattr(callee, "owner", None), "name", None)
        if not mname or not static:
            return True
        concrete = self._concrete(cfg, call)
        key = (concrete or ("*", static), mname, i, len(call.args or ()))
        if key not in self.cache:
            self.cache[key] = self._decide(concrete, static, mname, i, len(call.args or ()))
        answer = self.cache[key]
        if answer is None:  # unknown: assume kept, and say so
            self.unknown_hit = True
            return True
        return answer

    def _decide(self, concrete, static, mname, i, arity) -> "bool | None":
        """Does:    reads the callee's body to decide whether it keeps a parameter.
        When:    __call__, on a cache miss.
        Expects: concrete: the class from the receiver's CREATE, or None. static: the callee's
                 declared owner. mname: the method. i: the argument position. arity: the call's
                 argument count.
        Returns: True when a matching method (by name and arity) on the class keeps parameter i;
                 False when every matching body was read and none keeps it.
        Mutates: nothing.
        Fails:   returns None (unknown) when no matching method is found (an interface has no
                 body to read) or a matching body cannot be read.
        Errors:  never.
        """
        # The class is the one named on the receiver's CREATE, else the static
        # owner itself. An interface has no body to read, so it keeps (a refusal).
        name = concrete or static
        owners = [
            (c, d)
            for mod, d in self.mods
            for c in (getattr(mod, "classes", ()) or ())
            if c.id.name == name
        ]
        """True keeps, False does not, None unknown (no body, or no class)."""
        found, unread = False, False
        for c, is_dep in owners:
            for m in getattr(c, "methods", ()) or ():
                if m.name != mname or len(m.params or ()) != arity:
                    continue
                found = True
                body = _body_of(self.evir, c.id, m, is_dep)
                if body is None:
                    unread = True
                elif self._keeps_param(body, m.params[i].name):
                    return True
        return None if (unread or not found) else False

    def _keeps_param(self, body, pname: str) -> bool:
        """Does:    tells whether a body keeps a parameter or an `=@` alias of it.
        When:    _decide, on each matching method body.
        Expects: body: the callee's statements. pname: the parameter.
        Returns: True when the parameter, or an alias of it, is assigned to a self field,
                 returned, passed to a non-array CREATE, or passed to a call whose parameter owns
                 it, cannot be resolved, or is recorded as retained; False otherwise.
        Mutates: nothing; may build the method index on first use.
        Fails:   never.
        Errors:  none of its own; an error from shape_queries propagates.
        """
        from ..evir import shape_queries as sq

        derived = {pname}
        grew = True
        while grew:  # `=@` aliases of the parameter
            grew = False
            for st in _iter_stmts(body):
                if (
                    isinstance(st, ir.IrLet)
                    and st.kind == ir.AssignKind.REFBIND
                    and st.name not in derived
                    and any(
                        isinstance(n, ir.IrVarRef) and n.name in derived
                        for n in iter_nodes(st.init)
                    )
                ):
                    derived.add(st.name)
                    grew = True

        def named(e) -> bool:
            """Does:    tells whether an expression names the parameter or one of its aliases.
            When:    _keeps_param, on each value it inspects.
            Expects: e: an IR expression, or None.
            Returns: True for a variable read of a name in `derived`, once peeled.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            e = _peel(e)
            return isinstance(e, ir.IrVarRef) and e.name in derived

        for st in _iter_stmts(body):
            if isinstance(st, ir.IrAssign) and st.self_root and named(st.value):
                return True
            if isinstance(st, ir.IrReturn) and st.value is not None and named(st.value):
                return True
            if isinstance(st, ir.IrMultiReturn) and any(named(v) for v in st.values or ()):
                return True
            for nd in iter_nodes(st):
                args = tuple(getattr(nd, "args", ()) or ())
                if (
                    isinstance(nd, ir.IrCreate)
                    and not is_array_allocation(nd)
                    and any(named(a) for a in args)
                ):
                    return True
                if isinstance(nd, ir.IrCall):
                    for j, a in enumerate(args):
                        if not named(a):
                            continue
                        params = sq.resolve_params(nd.callee, self.idx)
                        if params is None or j >= len(params) or params[j].owns:
                            return True
                        on = getattr(getattr(nd.callee, "owner", None), "name", None)
                        if j in ((self.summary or {}).get((on, nd.callee.name)) or {}):
                            return True
        return False


def _judge(
    cfg,
    cls,
    owner,
    holder,
    key,
    returns,
    summary,
    keeps,
    owned=frozenset(),
    unread=False,
    defer_kept=False,
    clone_contract=False,
):
    """Does:    runs _decide and attaches the diagnostic code the verdict's honesty needs.
    When:    walk, for every owner and holder at every site.
    Expects: as _decide, plus unread: True when the returned-holder summary was assumed for a
             dependency method with no readable body.
    Returns: `(verdict, reason, code)`: a clone() returning a holder into SELF is UNSAFE with
             3054; an UNSAFE that rests on an unread body (`unread`, or a
             callee whose keeping could not be read) becomes CANNOT_DECIDE with 3045, since it
             is not a proof; the walk's own CANNOT_DECIDE gets 3046; anything else gets 0.
    Mutates: keeps.unknown_hit, reset before deciding; `returns`, through _decide.
    Fails:   never.
    Errors:  none of its own; an error from _decide propagates.
    """
    keeps.unknown_hit = False
    v, why = _decide(
        cfg, cls, owner, holder, key, returns, summary, keeps, owned, defer_kept, clone_contract
    )
    if v == _CLONE_REFERS_INTO_SELF:
        return UNSAFE, why, 3054
    if v == UNSAFE and unread:
        return (
            CANNOT_DECIDE,
            why + " — assumed, because the called method's body cannot be read",
            3045,
        )
    if v == UNSAFE and keeps.unknown_hit:
        return (
            CANNOT_DECIDE,
            why + " — but only if a callee keeps the holder, and its body cannot be read",
            3045,
        )
    if v == CANNOT_DECIDE:
        return v, why, 3046
    return v, why, 0


def _pipe_producers_by_class(classes) -> dict:
    """Does:    lists, for each root class, every pipe temp and the call that produced it.
    When:    walk, once, before its first round.
    Expects: classes: `{TypeId: IrClass}` for the root.
    Returns: `{TypeId: ((temp name, IrCall), …)}` over every INIT and method body.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from .refwalk.origin import pipe_producers

    out: dict = {}
    for cid, c in classes.items():
        pairs: list = []
        for _key, d in _members(c):
            pairs.extend(pipe_producers(getattr(d, "body", ()) or ()).items())
        out[cid] = tuple(pairs)
    return out


def _call_result_placement(stmt, call, parents, producers):
    """Does:    finds where a call's result goes, including a result no statement binds.
    When:    walk, for the holder a RETURNED site makes.
    Expects: stmt: the statement. call: the IrCall. parents: _parents(stmt). producers: the
             class's `(temp name, IrCall)` pairs from _pipe_producers_by_class.
    Returns: _placement's answer when it names one. For a call that is its statement's whole
             expression: ("LOCAL", temp) when it produced a pipe temp (`IF d->remove(q)`,
             `WHILE (it->next())`), which is then followed like any local, its `$RETURNED`
             reads included; ("TEMP", None) when its result is discarded.
    Mutates: nothing.
    Fails:   returns ("UNKNOWN", None) where _placement does and the call is not the whole
             statement.
    Errors:  never.
    """
    got = _placement(stmt, call, parents)
    if got != ("UNKNOWN", None) or not (isinstance(stmt, ir.IrExprStmt) and _is(stmt.expr, call)):
        return got
    temp = next((t for t, c in producers if c is call), None)
    return ("LOCAL", temp) if temp else ("TEMP", None)


def _held_for(cfg, owner, holder, producers, keeps):
    """Does:    narrows a pipe-temp holder to a temporary for an owner with no drop.
    When:    walk, for each owner of a RETURNED site.
    Expects: cfg: the method's IrCfg. owner: an `(kind, name)` pair. holder: the site's
             placement. producers: the class's `(temp name, IrCall)` pairs. keeps: a _Keeps.
    Returns: ("TEMP", None) when the holder is a pipe temp whose result no `$RETURNED` read
             binds into a local and the owner, followed through its aliases, is a local
             with no drop (a value-class local, which lives to its scope's end); the holder
             unchanged otherwise.
    Mutates: nothing; `keeps` may update its own cache.
    Fails:   never.
    Errors:  none of its own; an error from _fate propagates.

    A pipe temp lives only inside its IF or WHILE, so an owner declared before it, which
    no drop ends early, outlives it. An owner with a drop keeps the drop-order check.
    """
    if holder[0] != "LOCAL" or not any(t == holder[1] for t, _c in producers):
        return holder
    if _fate(cfg, holder[1], keeps) != holder:
        return holder
    ok, oname = _through_aliases(cfg, owner)
    if ok == "LOCAL" and oname and not drops_of(cfg, oname):
        return ("TEMP", None)
    return holder


def walk(evir, cfgs, summary, defer_kept=False) -> list:
    """Does:    judges every binding site in the root module that the summary names.
    When:    shared_ref_flow.check_module (SHARED, E3048) and reference_flow.check_module
             (`defer_kept` True), each with its own retention summary.
    Expects: evir: the EvIR. cfgs: `{MethodId: IrCfg}` for the root. summary: the retention
             summary. defer_kept: True only for the REFERENCE walk, never the SHARED one: a
             holder kept by a receiver is the marked-holder walk's to judge
             (verify/residence.py).
    Returns: a list of Verdicts, one per owner and retained position at each site, from the
             last round of returned-holder summaries (to a fixpoint, at most 4 rounds); empty
             when the summary is empty. Only bodies of root classes are walked.
    Mutates: nothing outside its own tables.
    Fails:   a site the walk cannot follow is a CANNOT_DECIDE Verdict, never left out.
    Errors:  none of its own; it reports nothing (its callers turn verdicts into
             diagnostics), and an error from the walk's helpers propagates.
    """
    if not summary:
        return []
    classes = {c.id: c for c in (getattr(evir.root, "classes", ()) or ())}
    keeps = _Keeps(evir, summary)
    from .ir_cfg import owned_params_by_key

    owned = owned_params_by_key(evir.root)
    returns: dict = {}
    producers = _pipe_producers_by_class(classes)
    decls: dict = {}
    for mod in (getattr(evir, "root", None), *(getattr(evir, "deps", ()) or ())):
        for c in getattr(mod, "classes", ()) or ():
            decls.setdefault(_base_name(c.id.name), []).append(c)
    _dep_return_summaries(evir, summary, returns)
    _interface_return_summaries(evir, summary, returns)
    out: list = []
    for _round in range(4):  # returned-holder summaries: to a fixpoint
        before = dict(returns)
        out = []
        for mid, cfg in (cfgs or {}).items():
            cls = classes.get(getattr(mid, "owner", None))
            if cls is None:
                continue
            key = (
                _init_key(len(getattr(mid, "params", ()) or ()))
                if str(getattr(mid, "name", "")).startswith("INIT")
                else mid.name
            )
            # the clone() contract is a REFERENCE rule: the SHARED walk (E3048) skips it
            in_clone = defer_kept and _is_clone_contract(cls, mid)
            for st, nd, got, hcls, kind in _sites(cfg, summary, returns):
                parents = _parents(st)
                if kind == "RETURNED":
                    # `h := recv->make()` — the result holds a REFERENCE into SELF (the
                    # receiver) or into argument i.
                    what, detail = got[0], got[1]
                    unread = len(got) > 2 and got[2] == "unread"
                    recv = _owner_of(nd.recv) if nd.recv is not None else ("FIELD", "<self>")
                    made = (
                        _sole_creation(cfg, recv[1])
                        if unread and recv[0] == "LOCAL" and _calls_clone(nd)
                        else None
                    )
                    if made and _holds_no_reference(made, decls):
                        # a clone carries only the REFERENCEs its receiver holds, and this
                        # receiver is made as a class that holds none
                        why = f"a clone of `{_base_name(made)}`, which holds no REFERENCE"
                        out.append(Verdict(SAFE, why, nd.span, hcls, "<returned>", cls.id.name, 0))
                        continue
                    args = getattr(nd, "args", ()) or ()
                    if what == "SELF":
                        owners = [recv]
                    elif what == "PARAM":
                        # the callee's parameter NAME → the argument in that position
                        i = _param_index(evir, hcls, nd, detail)
                        owners = (
                            [_owner_of(args[i])]
                            if i is not None and i < len(args)
                            else [("UNKNOWN", None)]
                        )
                    else:  # SELF_AND_ARGS
                        owners = [recv] + [_owner_of(args[i]) for i in detail if i < len(args)]
                    holder = _call_result_placement(st, nd, parents, producers.get(cls.id, ()))
                    for owner in owners:
                        v, why, code = _judge(
                            cfg,
                            cls,
                            owner,
                            _held_for(cfg, owner, holder, producers.get(cls.id, ()), keeps),
                            key,
                            returns,
                            summary,
                            keeps,
                            owned.get(mid, frozenset()),
                            unread=unread,
                            defer_kept=defer_kept,
                            # a clone's result refers where its receiver refers, never
                            # into it: handing it back passes the obligation on (I.K)
                            clone_contract=in_clone and not _calls_clone(nd),
                        )
                        if in_clone and not _calls_clone(nd) and v == SAFE:
                            v, why, code = _clone_route_verdict(
                                cfg, cls, owner, st, nd, keeps, v, why, code
                            )
                        out.append(Verdict(v, why, nd.span, hcls, "<returned>", cls.id.name, code))
                    continue
                for i, fld in sorted(got.items()):
                    args = getattr(nd, "args", ()) or ()
                    if i >= len(args):
                        continue
                    owner = _owner_of(args[i])
                    holder = (
                        _placement(st, nd, parents)
                        if kind == "CREATE"
                        else (_owner_of(nd.recv) if nd.recv is not None else ("FIELD", "<self>"))
                    )
                    v, why, code = _judge(
                        cfg,
                        cls,
                        owner,
                        holder,
                        key,
                        returns,
                        summary,
                        keeps,
                        owned.get(mid, frozenset()),
                        defer_kept=defer_kept,
                        clone_contract=in_clone,
                    )
                    if in_clone and v == SAFE:
                        v, why, code = _clone_route_verdict(
                            cfg,
                            cls,
                            owner,
                            st,
                            nd if kind == "CREATE" else None,
                            keeps,
                            v,
                            why,
                            code,
                            holder,
                        )
                    out.append(Verdict(v, why, nd.span, hcls, fld, cls.id.name, code))
        if returns == before:
            break
    # The clone() contract, at depth: a field of SELF that holds a REFERENCE into another
    # part of SELF hands that REFERENCE to any copy made from it, so the copy refers into
    # the original. A clone() that reads such a field is refused (I.K).
    if defer_kept:
        for mid, cfg in (cfgs or {}).items():
            cls = classes.get(getattr(mid, "owner", None))
            if cls is None or not _is_clone_contract(cls, mid):
                continue
            inner = _self_referring_fields(cls, cfgs, summary, returns, keeps, evir, decls)
            own = frozenset(f.name for f in getattr(cls, "fields", ()) or ())
            hit = _clone_carries(cfg, inner, own) if inner else None
            if hit is not None:
                nd, f = hit
                why = (
                    f"`.{f}` holds a REFERENCE into another part of SELF, and this clone() "
                    f"copies it, so the copy refers into the original"
                )
                out.append(Verdict(UNSAFE, why, nd.span, cls.id.name, f, cls.id.name, 3054))
    return out
