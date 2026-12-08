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
#   keeps its own entry point, and this module knows nothing about it. Moved
#   here unchanged from `shared_ref_flow` on 2026-09-29, the predicate aside.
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
    When:    retention_summary, _transitive_retention and _retains.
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
        # DEAD-CANDIDATE 2026-10-24 gh #486: the seam keys both sides by
        # `evir.facts.seam_key`, so the owner-home retry below can find nothing the
        # first lookup missed. Kept readable until a full green run proves it.
        # if node is None:
        #     node = evir.dep_body(_rehomed(mid, getattr(evir.root, "name", None)))
    except Exception:  # an unreadable dep body is a gap →
        return None  # the caller treats the class as unknown
    return getattr(node, "body", None) if node is not None else None


# DEAD-CANDIDATE 2026-10-24 gh #486: the #248 bridge, superseded by `evir.facts.seam_key`
# (one key rule in SidecarIndex for both sides of the seam). Unreferenced.
# def _rehomed(mid, consumer):
#     """`mid` with every type the CONSUMING module minted handed back to the owner's
#     module — the key the owner's sidecar was written under.
#
#     TODO(gh #248, seam — for Brian): a template instance in a dependency method's
#     signature reaches this build with `TypeId.module` forced to the CONSUMING
#     module (the monomorphizer's provenance rule: `String.iterator()` RETURNS
#     `ENVZN:ValueIterator[char32]` @ module `refFromTemporaryIterator`), while the
#     dependency's sidecar keyed the same method when IT was the consumer
#     (@ module `ENVZN`). The full-signature `MethodId` then misses, `dep_body`
#     answers None, and every dependency method that mentions an instance type has
#     no readable body here — the holder walk silently skipped `String.iterator()`
#     for exactly this reason. The real fix belongs at the seam (`evir/`: one rule
#     for an instance's `module` in both the sidecar key and the lowered tier); this
#     bridge only retries the lookup under the owner's home, still routed by
#     `mid.owner.module` and still matched on the WHOLE signature, so it can find no
#     body the owner's sidecar does not hold under that exact signature."""
#     import dataclasses as _dc
#     from ..common.resolved_type import ResolvedType
#     home = getattr(getattr(mid, "owner", None), "module", None)
#     if not consumer or not home or consumer == home:
#         return mid
#
#     def fix(t):
#         if not isinstance(t, ResolvedType):
#             return t
#         decl = t.decl
#         if decl is not None and getattr(decl, "module", None) == consumer:
#             decl = _dc.replace(decl, module=home)
#         return _dc.replace(t, decl=decl, args=tuple(fix(a) for a in (t.args or ())))
#
#     return _dc.replace(mid, params=tuple(fix(t) for t in (mid.params or ())),
#                        returns=tuple(fix(t) for t in (mid.returns or ())))


def retention_summary(evir, is_retaining) -> dict:
    """Does:    finds which parameter positions of which members are bound `=@` into a field
             `is_retaining` accepts, across the root and every dependency.
    When:    shared_ref_flow.smr_summary (SHARED MUTABLE REFERENCE fields) and
             reference_flow.reference_summary (REFERENCE fields), before walk.
    Expects: evir: the EvIR, with `root` and `deps`. is_retaining: a predicate on a field
             declaration.
    Returns: `{(class_name, member_key): {param_index: field_name}}`, extended by
             _transitive_retention. An OWNED parameter bound into a field is not retention:
             it dies with the body (a dangle, E3040 via escape_flow).
    Mutates: nothing.
    Fails:   a dependency INIT with no readable body is assumed to feed one retaining field
             with every reference-mode parameter (over-checks, never under); a dependency
             method with no readable body records nothing.
    Errors:  none of its own; an error from _transitive_retention propagates.
    """
    out: dict = {}
    mods = [(evir.root, False)] + [(d, True) for d in (getattr(evir, "deps", ()) or ())]
    for mod, is_dep in mods:
        for c in getattr(mod, "classes", ()) or ():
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


def _transitive_retention(evir, mods, out: dict) -> None:
    """Does:    adds to the summary every member that stores, in a SELF field, a holder built
             over one of its own parameters: it retains that parameter too.
    When:    retention_summary, after the direct bindings are recorded.
    Expects: evir: the EvIR. mods: `[(module, is_dep)]`, the root then the dependencies.
             out: the summary being built.
    Returns: nothing.
    Mutates: out: new `{param_index: field_name}` entries, repeated to a fixpoint, since a
             holder of a holder retains through both.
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
                    for st in _iter_stmts(body):
                        if not (
                            isinstance(st, ir.IrAssign)
                            and st.self_root
                            and not st.chain
                            and st.kind != ir.AssignKind.REFBIND
                        ):
                            continue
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
                            owned_here = {
                                p.name
                                for p in (getattr(member, "params", ()) or ())
                                if getattr(p, "owns", False)
                            }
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
    # EP6 (evir-reference-walk-design.md §4): a value MADE in this expression — a
    # CREATE, or a call that returns a new owned value rather than a borrow — is a
    # temporary with no name and no scope. It dies when the statement ends.
    if isinstance(cur, ir.IrStaticValue):
        return ("STATIC", cur.key)  # an IDENTITY static (A13): lives for the program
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
    Returns: ("LOCAL", x) for a declaration or a bare-local assignment; ("FIELD", f) for a
             self field; ("RETURN", None); ("RECV_<kind>", name) for an argument of a call,
             after its receiver's owner (`RECV_FIELD <self>` with no receiver); the placement
             of the enclosing CREATE for a CREATE argument; ("TEMP", None) for the receiver of
             another call.
    Mutates: nothing.
    Fails:   returns ("UNKNOWN", None) for any other placement.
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


def _fate(cfg, name, keeps=None):
    """Does:    finds where a local's object ends up: moved on, or staying put.
    When:    _decide, for the owner local (is it moved into SELF?) and for a local holder.
    Expects: cfg: the method's IrCfg. name: the local. keeps: a _Keeps, or None.
    Returns: from the first use that moves it: ("RETURN", None) when returned; ("FIELD", f)
             when stored by value in a self field; the _placement of an argument whose
             operation TRANSFERs it. ("LOCAL", name) when nothing moves it.
    Mutates: nothing; `keeps` may update its own cache and `unknown_hit`.
    Fails:   never.
    Errors:  none of its own; an error from `keeps` propagates.

    A holder moved into a parameter the callee does NOT keep (`keeps`) ends inside the
    call, so it stays put: its last use is the call, which the lifetime check already sees.
    """
    for b in cfg.blocks.values():
        for st in b.stmts:
            if isinstance(st, ir.IrDrop):
                continue
            parents = _parents(st)
            for nd in iter_nodes(st):
                if not (isinstance(nd, ir.IrVarRef) and nd.name == name):
                    continue
                if isinstance(st, ir.IrReturn) and _is(st.value, nd):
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
    return any(isinstance(nd, ir.IrVarRef) and nd.name == name for nd in iter_nodes(stmt))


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
):
    """Does:    judges one owner and holder: may the holder outlive what it borrows?
    When:    _judge, for every site; _dep_return_summaries, only for the summaries it
             records; and itself, after following a moved holder.
    Expects: cfg: the method's IrCfg. cls: its class. owner, holder: `(kind, name)` pairs.
             member_key: the method's summary key. returns: the returned-holder summaries.
             summary: the retention summary, or None. keeps: a _Keeps, or None. owned: this
             body's OWNED parameters (param-modes Phase 2): each is a local of the body,
             dropped when it returns, not the caller's. defer_kept: True for the REFERENCE
             walk.
    Returns: `(verdict, reason)`. SAFE for a static owner, a holder that is a temporary, a
             holder kept by a receiver under `defer_kept`, a PARAM or SELF/field owner whose
             holder is RETURNed (the obligation passes to callers), a PARAM owner held
             locally or by a SELF that retains it too, a SELF/field owner held in the frame,
             and an owner field declared before its holder field. UNSAFE for a temporary
             owner held past its statement, a PARAM or LOCAL owner whose holder leaves the
             frame, two fields not provably in order, or a local holder holder_outlives
             refuses.
    Mutates: returns: ("PARAM", name) or ("SELF", None) recorded for this member when the
             holder is RETURNed; `keeps`' own cache.
    Fails:   returns CANNOT_DECIDE when the owner or holder cannot be named or followed, or a
             local owner has no drop.
    Errors:  none of its own; an error from `keeps` propagates.

    A holder over a frame local, handed to a receiver that KEEPS it (`a->add(w)`): the
    question is no longer whether the receiver outlives the local — a collection may
    (Brian, 2026-11-16) — but whether the holder's STAY in it ends first. That is the
    marked-holder walk's rule (verify/residence.py, I.I.v(e)); SHARED is excluded from it,
    so only the REFERENCE walk defers (E3048 keeps its own judgement).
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
            )
    # A holder over a frame local, handed to a receiver that KEEPS it (`a->add(w)`):
    # the question is no longer whether the receiver outlives the local — a collection
    # may (Brian, 2026-11-16) — but whether the holder's STAY in it ends first, by a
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

    WHICH METHODS (gh #248, 2026-10-24). A method returns a holder when its BODY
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
                # DEAD-CANDIDATE 2026-10-24 gh #248 — the declared-return gate. It
                # skipped every method that returns a holder through an interface
                # (`String.iterator() RETURNS ValueIterator OF char32`); the body
                # gate below replaces it. Kept readable until the full suite runs.
                # if rname not in holders:
                #     continue
                if rt is None:
                    continue  # returns nothing: no holder leaves
                body = _body_of(evir, c.id, m, True)
                if not body:
                    # NO BODY, NO PROOF (gh #486/#488, 2026-10-25). A dependency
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
                    # a seam defect (#486, #488), and the census measures zero. A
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

    WHICH BODY (Brian, 2026-09-29): the class named on the receiver's CREATE when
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
):
    """Does:    runs _decide and attaches the diagnostic code the verdict's honesty needs.
    When:    walk, for every owner and holder at every site.
    Expects: as _decide, plus unread: True when the returned-holder summary was assumed for a
             dependency method with no readable body.
    Returns: `(verdict, reason, code)`: an UNSAFE that rests on an unread body (`unread`, or a
             callee whose keeping could not be read) becomes CANNOT_DECIDE with 3045, since it
             is not a proof; the walk's own CANNOT_DECIDE gets 3046; anything else gets 0.
    Mutates: keeps.unknown_hit, reset before deciding; `returns`, through _decide.
    Fails:   never.
    Errors:  none of its own; an error from _decide propagates.
    """
    keeps.unknown_hit = False
    v, why = _decide(cfg, cls, owner, holder, key, returns, summary, keeps, owned, defer_kept)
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
    _dep_return_summaries(evir, summary, returns)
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
            for st, nd, got, hcls, kind in _sites(cfg, summary, returns):
                parents = _parents(st)
                if kind == "RETURNED":
                    # `h := recv->make()` — the result holds a borrow of SELF (the
                    # receiver) or of argument i.
                    what, detail = got[0], got[1]
                    unread = len(got) > 2 and got[2] == "unread"
                    recv = _owner_of(nd.recv) if nd.recv is not None else ("FIELD", "<self>")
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
                    holder = _placement(st, nd, parents)
                    for owner in owners:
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
                            unread=unread,
                            defer_kept=defer_kept,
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
                    )
                    out.append(Verdict(v, why, nd.span, hcls, fld, cls.id.name, code))
        if returns == before:
            break
    return out
