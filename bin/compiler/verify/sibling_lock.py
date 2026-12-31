# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/sibling_lock.py — rule A: a borrow into the instance's own
# owning fields locks what it names (I.I.vi(e), gh #737, gh #735).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── The rule ─────────────────────────────────────────────────────────────────
#   "once any member of the class binds a reference field into a place reached
#   through the instance's own owning fields — `.cur =@ .buf`, or `.w := CREATE
#   Window(.buf)` where `Window`'s `INIT` keeps that argument — that place, and
#   every place above it on its chain, may not be replaced, moved out of or
#   cleared by any member of the class or of a class that extends it, except by
#   an `INIT` before the bind (`E6087`)."
#
#   The loan walk (loan_flow) follows a borrow through ONE method's flow, so a
#   holder that is a field of SELF — alive for the instance's whole lifetime, and
#   bound in one member while its referent is replaced in another — is outside it
#   (`_field_bind` skips a self-rooted `.f =@ src` on purpose). This rule is not a
#   flow question at all: it is a property of the CLASS, so it is decided per class
#   from every member body at once.
#
#   Two phases:
#     LOCKS  — per class, every `.h =@ <self place>` and every `.h := CREATE W(…)`
#              whose INIT keeps an argument that is a self place: (holder, place).
#              A place counts only when every hop on its chain is an OWNING field or
#              a cell of one; a place reached through a REFERENCE field belongs to
#              some other object, and replacing the reference field frees nothing.
#              A parent declared in a dependency contributes its locks too: its class is
#              rebuilt from the dependency's `.evir` sidecar, every member's body included.
#     STORES — in every member of the class and of each class that extends it, a
#              statement that replaces (`:=` / `=` / `= EMPTY`), moves out of, or
#              hands as a MUTABLE REFERENCE argument a locked place or any place
#              above it is E6087. A store strictly BELOW a locked place leaves the
#              object the holder names alive, and is not refused. A method call on
#              the place (`.buf->modify()`) is in-place mutation, the loan walk's
#              concern, not a store.
#   The INIT exception: inside an INIT, a store whose top-level statement precedes
#   the first statement that binds the place (directly, by a SUPER(…) whose parent
#   INIT binds it, or by a call to a member of the class that binds it, each followed
#   through further SELF calls to a fixpoint) is the ordinary
#   `.buf := CREATE …  .cur =@ .buf` and is accepted.
#   A bind source that is a REFERENCE local is re-rooted through every binding that
#   local has in the member (`REFERENCE P p =@ .buf  .r =@ p` locks `.buf`).
# ─────────────────────────────────────────────────────────────────────────────
"""verify: rule A — a reference field bound into SELF's owning fields locks that place."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.common.dataclass_fields import fields_of, is_dataclass
from compiler.common.resolved_type import RefShape, TypeKind

from ..evir import nodes as ir
from compiler.evir.shape_peel import peel as _peel
from .loan_flow import _gap_mutation_key, _key_steps, _loan_source_key
from .retention_flow import _call_lookup, _iter_body_stmts


@dataclass(frozen=True)
class Lock:
    """One holder field of a class that refers into a place of the same instance."""

    holder: str  # the holder field's key, `self.cur`
    place: str  # the locked place's key, `self.buf` / `self.buf.x`
    member: str  # the member that binds it (`INIT`, `INIT#1`, a method name)
    owner: str  # the class whose member binds it


@dataclass(frozen=True)
class SiblingStore:
    """One statement that replaces, moves out of or hands mutably a locked place."""

    node: object  # the statement, whose span is reported
    site_class: str
    member: str
    target: str  # the key the statement writes
    lock: Lock
    how: str  # "replaced", "moved out of", "passed as a MUTABLE REFERENCE"


# ── places ───────────────────────────────────────────────────────────────────


def _owned_place_key(expr) -> str | None:
    """Does:    keys a place rooted at SELF whose every hop is an owning field or a cell of one.
    When:    _locks_of (a bind's source, a kept CREATE argument) and _moved_place (a move's
             source).
    Expects: expr: an IR expression, already peeled by the caller when it should be.
    Returns: the place's key (`self.buf`, `self.buf.x`, `self.arr[#*]`); None for a place not
             rooted at SELF, one reached through a REFERENCE field, or one the walk cannot key.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    e = ir.as_index(expr)
    while True:
        if isinstance(e, ir.IrFieldRead):
            t = getattr(e, "type", None)
            if t is not None and (
                t.kind is TypeKind.REFERENCE
                or getattr(t, "ref_shape", RefShape.NONE) is not RefShape.NONE
            ):
                return None
            e = ir.as_index(e.obj)
            continue
        if isinstance(e, (ir.IrIndex, ir.IrMultiIndex)):
            e = ir.as_index(e.obj)
            continue
        if isinstance(e, ir.IrVarRef) and e.binding == ir.Binding.SELF_FIELD:
            t = getattr(e, "type", None)
            if t is not None and (
                t.kind is TypeKind.REFERENCE
                or getattr(t, "ref_shape", RefShape.NONE) is not RefShape.NONE
            ):
                return None
            break
        if isinstance(e, ir.IrSelf):
            break
        return None
    key = _loan_source_key(expr)
    if key is None or not key.startswith("self.") and not key.startswith("self["):
        return None
    return key


def _step_eq(a: str, b: str) -> bool:
    """Does:    tests whether two key steps name the same place, an unknown index `[#*]`
             matching any index.
    When:    _at_or_above.
    Expects: a, b: steps from loan_flow._key_steps.
    Returns: True when they match.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if a == b:
        return True
    return a.startswith("[") and b.startswith("[") and ("[#*]" in (a, b))


def _at_or_above(target: str, place: str) -> bool:
    """Does:    tests whether a written place is the locked place or a place above it on its
             chain, so writing it frees the object the holder names.
    When:    check_module, for every store, move and MUTABLE REFERENCE argument.
    Expects: target: the written key. place: the locked key.
    Returns: True when `target`'s steps are a prefix of `place`'s.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    ts, ps = _key_steps(target), _key_steps(place)
    return len(ts) <= len(ps) and all(_step_eq(a, b) for a, b in zip(ts, ps))


# ── members and the class family ─────────────────────────────────────────────


def _members(c) -> list:
    """Does:    lists a class's members as (member name, body, is_init).
    When:    _locks_of and check_module.
    Expects: c: an IrClass.
    Returns: the primary INIT as `INIT`, each extra INIT as `INIT#<n>`, each method by name,
             then the CLEANUP body as `CLEANUP` when it has one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    if getattr(c, "init", None) is not None:
        out.append(("INIT", c.init.body, True))
    for i, ei in enumerate(getattr(c, "extra_inits", ()) or ()):
        out.append((f"INIT#{i + 1}", ei.body, True))
    for m in getattr(c, "methods", ()) or ():
        out.append((getattr(m, "name", "?"), getattr(m, "body", ()), False))
    if getattr(c, "cleanup", ()):
        out.append(("CLEANUP", c.cleanup, False))
    return out


def _base_name(tid) -> str | None:
    """Does:    names a class for matching an EXTENDS edge: the TypeId's name up to any `<`.
    When:    _Family.parent.
    Expects: tid: a TypeId, or None.
    Returns: the name; None for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = getattr(tid, "name", None)
    return None if name is None else name.split("<", 1)[0]


def _ckey(c):
    """Does:    names a class by its TypeId, for memo and visited-set keys.
    When:    every per-class memo and cycle guard in this module.
    Expects: c: an IrClass (from the module or rebuilt from a dependency sidecar).
    Returns: its `id` TypeId (frozen, hashable; equal for the same class however reached).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return c.id


def _extends_tid(c):
    """Does:    reads a class's EXTENDS edge with its module attached.
    When:    _Family.parent.
    Expects: c: an IrClass.
    Returns: the structured edge's TypeId (`extends_resolved`) when computed and present,
             else the `extends` TypeId; None for a class with no parent.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    res = getattr(c, "extends_resolved", None)
    if res:
        decl = getattr(res[0], "decl", None)
        if decl is not None:
            return decl
    return getattr(c, "extends", None)


class _Family:
    """Finds a class's parent: in the module, or in a dependency, whose class is rebuilt from
    its `.evir` sidecar with EVERY member's body (`.headers` publishes neither a PRIVATE
    method nor a CLEANUP, so the dependency's header-lowered IrClass is not enough)."""

    def __init__(self, module, evir) -> None:
        """Does:    indexes the module's classes by base name, for parent lookups.
        When:    check_module.
        Expects: module: the root IrModule. evir: the EvIR, or None (no dependency is read).
        Returns: nothing.
        Mutates: self.
        Fails:   never.
        Errors:  never.
        """
        self.classes = list(getattr(module, "classes", ()) or ())
        self.by_name = {_base_name(getattr(c, "id", None)): c for c in self.classes}
        self.root_name = getattr(module, "name", None)
        self.evir = evir
        self._deps: dict = {}

    def _dep_class(self, mod: str, name: str):
        """Does:    rebuilds one dependency class with every member's body, from its sidecar.
        When:    parent, for an EXTENDS edge into a dependency.
        Expects: mod: the dependency module's name. name: the class's base name.
        Returns: the IrClass (memoized); None when there is no sidecar for `mod` or it
                 declares no such class.
        Mutates: self._deps.
        Fails:   a member whose body the sidecar does not hold keeps an empty body (measured
                 2026-12-17: none in the kernel's sidecar, 1818 members, PRIVATE / INTERNAL /
                 extra INITs / CLEANUP included).
        Errors:  none of its own; a sidecar decode error propagates.
        """
        key = (mod, name)
        if key in self._deps:
            return self._deps[key]
        import dataclasses

        from .ref_lifecycle import _body_of

        idx = (getattr(self.evir, "sidecars", None) or {}).get(mod)
        decl = idx.declared_class(name) if idx is not None else None
        if decl is not None:

            def filled(member):
                """Does:    gives a member its body from the sidecar.
                When:    _dep_class, per INIT and method.
                Expects: member: a bodiless IrInit / IrMethod.
                Returns: the member with its body.
                Mutates: nothing.
                Fails:   keeps the member as it is when the sidecar holds no body.
                Errors:  never.
                """
                body = _body_of(self.evir, decl.id, member, True)
                return dataclasses.replace(member, body=tuple(body)) if body else member

            decl = dataclasses.replace(
                decl,
                init=filled(decl.init) if decl.init is not None else None,
                extra_inits=tuple(filled(e) for e in decl.extra_inits or ()),
                methods=tuple(filled(m) for m in decl.methods or ()),
            )
        self._deps[key] = decl
        return decl

    def parent(self, c):
        """Does:    finds a class's direct parent.
        When:    ancestors.
        Expects: c: an IrClass.
        Returns: the parent IrClass, from the module or a dependency's sidecar; None for no
                 parent, or one neither can supply.
        Mutates: as _dep_class.
        Fails:   never.
        Errors:  none of its own.
        """
        tid = _extends_tid(c)
        if tid is None:
            return None
        name = _base_name(tid)
        mod = getattr(tid, "module", None)
        if mod and mod != self.root_name and self.evir is not None:
            dep = self._dep_class(mod, name)
            if dep is not None:
                return dep
        return self.by_name.get(name)

    def ancestors(self, c) -> list:
        """Does:    lists a class's ancestors, nearest first, across module boundaries.
        When:    check_module and _init_binds.
        Expects: c: an IrClass.
        Returns: the ancestor IrClasses.
        Mutates: as _dep_class.
        Fails:   never; a cycle ends the walk.
        Errors:  none of its own.
        """
        out: list = []
        seen = {_ckey(c)}
        cur = self.parent(c)
        while cur is not None and _ckey(cur) not in seen:
            seen.add(_ckey(cur))
            out.append(cur)
            cur = self.parent(cur)
        return out


# ── phase 1: LOCKS ───────────────────────────────────────────────────────────


def _holder_key(stmt) -> str | None:
    """Does:    keys the SELF field a `=@` or a store writes, when it is rooted at SELF.
    When:    _binds_in.
    Expects: stmt: an IrAssign.
    Returns: `self.<name>[.<chain>]`; None when the target is not rooted at SELF.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if stmt.lhs_chain is not None:
        k = _loan_source_key(stmt.lhs_chain)
        return k if k is not None and k.startswith("self") else None
    if stmt.self_root or stmt.binding == ir.Binding.SELF_FIELD:
        return "self." + ".".join([stmt.name, *stmt.chain])
    return None


def _local_env(body) -> dict:
    """Does:    maps each REFERENCE local of one member body to every source it is bound to.
    When:    _locks_of and check_module, once per member.
    Expects: body: the member's statements.
    Returns: `{local name: [source expression, …]}`: a `REFERENCE T p =@ src` and every bare
             `p =@ src` rebind, nested bodies included, so a local bound in both arms of an IF
             names either source.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Flow-insensitive on purpose: rule A is a property of the class, and a local that MAY name a
    place SELF owns locks that place wherever the bind into the field sits.
    """
    env: dict = {}
    for st in _iter_body_stmts(body):
        if isinstance(st, ir.IrLet) and st.kind == ir.AssignKind.REFBIND:
            env.setdefault(st.name, []).append(st.init)
        elif (
            isinstance(st, ir.IrAssign)
            and st.kind == ir.AssignKind.REFBIND
            and not st.self_root
            and not st.chain
            and st.lhs_chain is None
            and st.binding == ir.Binding.LOCAL
            and isinstance(st.name, str)
        ):
            env.setdefault(st.name, []).append(st.value)
    return env


def _is_ref_hop(t) -> bool:
    """Does:    tests whether a field hop's type is a REFERENCE (it names an object SELF does
             not own).
    When:    _places.
    Expects: t: a ResolvedType, or None.
    Returns: True for a REFERENCE type or any non-NONE ref shape.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return t is not None and (
        t.kind is TypeKind.REFERENCE or getattr(t, "ref_shape", RefShape.NONE) is not RefShape.NONE
    )


def _places(expr, env: dict, seen: frozenset = frozenset()) -> set:
    """Does:    keys every SELF-owned place a bind source may name, re-rooting a REFERENCE local
             through its own bindings in the member (chains of locals followed).
    When:    _binds_in.
    Expects: expr: the source expression. env: _local_env of the member. seen: the locals
             already being followed (cycle guard).
    Returns: the place keys; empty when no binding reaches a place SELF owns.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    expr = _peel(expr)
    direct = _owned_place_key(expr)
    if direct is not None:
        return {direct}
    steps: list = []
    e = ir.as_index(expr)
    while True:
        if isinstance(e, ir.IrFieldRead):
            if _is_ref_hop(getattr(e, "type", None)):
                return set()
            steps.append(f".{e.field}")
            e = _peel(ir.as_index(e.obj))
            continue
        if isinstance(e, ir.IrIndex):
            ix = e.index
            steps.append(f"[#{ix.value}]" if isinstance(ix, ir.IR_INTEGER_LITERALS) else "[#*]")
            e = _peel(ir.as_index(e.obj))
            continue
        if isinstance(e, ir.IrMultiIndex):
            lits = [ix for ix in e.indices if isinstance(ix, ir.IR_INTEGER_LITERALS)]
            coords = ",".join(f"#{ix.value}" for ix in lits)
            steps.append(f"[{coords}]" if len(lits) == len(e.indices) else "[#*]")
            e = _peel(ir.as_index(e.obj))
            continue
        break
    if not (isinstance(e, ir.IrVarRef) and e.binding == ir.Binding.LOCAL):
        return set()
    if e.name in seen or e.name not in env:
        return set()
    suffix = "".join(reversed(steps))
    out: set = set()
    for src in env[e.name]:
        out.update(p + suffix for p in _places(src, env, seen | {e.name}))
    return out


def _binds_in(stmt, retaining: dict | None, env: dict | None = None) -> list:
    """Does:    lists the (holder, place) locks one statement makes.
    When:    _locks_of, and check_module's INIT bind index.
    Expects: stmt: one IR statement. retaining: the retention summary, or None. env: the
             member's REFERENCE locals (_local_env), or None.
    Returns: [(holder key, place key)]: one per place a `.h =@ src` may name, one per place a
             kept argument may name for `.h := CREATE W(…)` (or `=`); empty otherwise. A source
             that is a REFERENCE local is re-rooted through its bindings in the member.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(stmt, ir.IrAssign) or not isinstance(stmt.name, str):
        return []
    holder = _holder_key(stmt)
    if holder is None:
        return []
    env = env or {}
    if stmt.kind == ir.AssignKind.REFBIND:
        return [(holder, p) for p in sorted(_places(stmt.value, env))]
    val = _peel(getattr(stmt, "value", None))
    if not isinstance(val, ir.IrCreate) or not retaining:
        return []
    got, args, _recv, _on_self = _call_lookup(val, retaining)
    out: list = []
    for j in sorted(got or ()):
        if j < len(args):
            out.extend((holder, p) for p in sorted(_places(args[j], env)))
    return out


def _locks_of(c, retaining: dict | None) -> list:
    """Does:    collects the locks a class's own members make.
    When:    check_module.
    Expects: c: an IrClass. retaining: the retention summary, or None.
    Returns: the Locks, one per (holder, place, member).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    cname = getattr(getattr(c, "id", None), "name", None) or "?"
    out: list = []
    seen: set = set()
    for mname, body, _is_init in _members(c):
        env = _local_env(body)
        for st in _iter_body_stmts(body):
            for holder, place in _binds_in(st, retaining, env):
                k = (holder, place, mname)
                if k not in seen:
                    seen.add(k)
                    out.append(Lock(holder, place, mname, cname))
    return out


# ── phase 2: STORES ──────────────────────────────────────────────────────────


def _expr_nodes(stmt) -> list:
    """Does:    lists the expression nodes of one statement, not descending into the
             statements nested in it (those are visited on their own).
    When:    _writes_of, for the calls and CREATEs a statement makes.
    Expects: stmt: one IR statement.
    Returns: the nodes, the statement itself first.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    todo = [stmt]
    while todo:
        n = todo.pop()
        if not is_dataclass(n) or isinstance(n, type):
            continue
        if n is not stmt and isinstance(n, ir.IrStmt):
            continue
        out.append(n)
        for f in fields_of(n):
            v = getattr(n, f.name)
            for x in v if isinstance(v, (tuple, list)) else (v,):
                if is_dataclass(x) and not isinstance(x, type):
                    todo.append(x)
    return out


_OWNING_KINDS = (
    TypeKind.CLASS,
    TypeKind.INTERFACE,
    TypeKind.VALUE_CLASS,
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)


def _moved_place(expr) -> str | None:
    """Does:    keys the self place an ownership transfer takes, when its source is a bare place.
    When:    _writes_of, on a `:=` source, a RETURN value and an owning argument.
    Expects: expr: the transferred expression, NOT peeled: a borrow wrapper (a REFERENCE
             return) or an IrDuplicate (a copy) is no move.
    Returns: the place's key; None for anything else.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    e = ir.as_index(expr)
    if not isinstance(e, (ir.IrFieldRead, ir.IrVarRef, ir.IrIndex, ir.IrMultiIndex)):
        return None
    t = getattr(e, "type", None)
    if t is None or t.kind not in _OWNING_KINDS:
        return None
    return _owned_place_key(e)


def _writes_of(stmt, returns_reference: bool) -> list:
    """Does:    lists the places one statement replaces, moves out of, or hands mutably.
    When:    check_module.
    Expects: stmt: one IR statement. returns_reference: the member returns a REFERENCE, so
             its RETURN lends rather than moves.
    Returns: [(key, how)].
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: list = []
    if isinstance(stmt, (ir.IrAssign, ir.IrIndexAssign)) and stmt.kind != ir.AssignKind.REFBIND:
        if isinstance(stmt, ir.IrIndexAssign):
            k = _loan_source_key(stmt.target)
        else:
            m = _gap_mutation_key(stmt)
            k = m[0] if m is not None else None
        if k is not None and k.startswith("self"):
            out.append((k, "replaced"))
    if isinstance(stmt, ir.IrLet) and stmt.kind == ir.AssignKind.DEEP:
        k = _moved_place(stmt.init)
        if k is not None:
            out.append((k, "moved out of"))
    if isinstance(stmt, ir.IrAssign) and stmt.kind == ir.AssignKind.DEEP:
        k = _moved_place(stmt.value)
        if k is not None:
            out.append((k, "moved out of"))
    if isinstance(stmt, ir.IrReturn) and stmt.value is not None and not returns_reference:
        k = _moved_place(stmt.value)
        if k is not None:
            out.append((k, "moved out of"))
    for n in _expr_nodes(stmt):
        if isinstance(n, ir.IrCall):
            params = tuple(getattr(getattr(n, "callee", None), "params", ()) or ())
        elif isinstance(n, ir.IrCreate):
            params = tuple(getattr(n, "init_params", None) or ())
        else:
            continue
        ops = tuple(getattr(n, "arg_ops", ()) or ())
        for i, a in enumerate(getattr(n, "args", ()) or ()):
            pt = params[i] if i < len(params) else None
            op = ops[i] if i < len(ops) else ""
            if pt is not None and pt.kind is TypeKind.REFERENCE:
                if getattr(pt, "ref_shape", None) is RefShape.MUTABLE:
                    k = _owned_place_key(_peel(a))
                    if k is not None:
                        out.append((k, "passed as a MUTABLE REFERENCE"))
                continue
            if op == "MOVE" or (pt is not None and pt.kind in _OWNING_KINDS):
                k = _moved_place(a)
                if k is not None:
                    out.append((k, "moved out of"))
    return out


def _self_callees(body) -> set:
    """Does:    names the members a body calls on SELF (`m()`, `SUPER->m()`), nested bodies
             included.
    When:    _transitive_binders.
    Expects: body: a member's statements.
    Returns: the callee names.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set = set()
    for st in _iter_body_stmts(body):
        for n in _expr_nodes(st):
            if isinstance(n, ir.IrCall) and n.kind in (ir.CallKind.SELF, ir.CallKind.SUPER):
                name = getattr(getattr(n, "callee", None), "name", None)
                if name:
                    out.add(name)
    return out


def _transitive_binders(family: list, own: dict) -> dict:
    """Does:    closes each member's bound places over its SELF calls, to a fixpoint.
    When:    check_module, once per class.
    Expects: family: the class then its ancestors (a dependency's rebuilt from its sidecar). own: `{_ckey(class): [Lock]}`.
    Returns: `{member name: places it binds, directly or through further SELF calls}` over
             the methods of the whole family (an override and the method it overrides union).
    Mutates: nothing.
    Fails:   never; a call cycle stops growing once nothing changes.
    Errors:  never.
    """
    binds: dict = {}
    calls: dict = {}
    for k in family:
        for lk in own[_ckey(k)]:
            binds.setdefault(lk.member, set()).add(lk.place)
        for mname, body, is_init in _members(k):
            if not is_init:
                calls.setdefault(mname, set()).update(_self_callees(body))
    changed = True
    while changed:
        changed = False
        for m, callees in calls.items():
            cur = binds.setdefault(m, set())
            for callee in callees:
                extra = binds.get(callee, set()) - cur
                if extra:
                    cur |= extra
                    changed = True
    return binds


def _super_arity(st) -> int:
    """Does:    reads how many arguments a SUPER(…) passes, to pick the parent INIT it runs.
    When:    _init_binds and _bind_points.
    Expects: st: an IrSuperInit.
    Returns: the target INIT's parameter count when the target is recorded, else the
             argument count.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    target = getattr(st, "target", None)
    params = getattr(target, "params", None)
    return len(params) if params is not None else len(getattr(st, "args", ()) or ())


def _init_binds(
    k,
    arity: int | None,
    family_of,
    binders: dict,
    retaining: dict | None,
    stack: frozenset = frozenset(),
) -> set:
    """Does:    lists every place the INIT(s) of a class that a SUPER(…) runs bind, through SELF
             calls and their own SUPER(…).
    When:    _bind_points, for a SUPER(…) in a subclass INIT; itself, up the chain.
    Expects: k: the class. arity: the SUPER(…)'s argument count (only INITs of that arity are
             read; None reads them all). family_of: maps a class to its ancestors. binders:
             _transitive_binders for the subclass being checked. retaining: the summary.
             stack: the classes already being followed (cycle guard).
    Returns: the place keys.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if _ckey(k) in stack:
        return set()
    inits = [k.init] if getattr(k, "init", None) is not None else []
    inits += list(getattr(k, "extra_inits", ()) or ())
    out: set = set()
    parents = family_of(k)
    for ini in inits:
        if arity is not None and len(getattr(ini, "params", ()) or ()) != arity:
            continue
        body = getattr(ini, "body", ()) or ()
        env = _local_env(body)
        for st in _iter_body_stmts(body):
            out.update(p for _h, p in _binds_in(st, retaining, env))
            if isinstance(st, ir.IrSuperInit) and parents:
                out |= _init_binds(
                    parents[0], _super_arity(st), family_of, binders, retaining, stack | {_ckey(k)}
                )
        for callee in _self_callees(body):
            out |= binders.get(callee, set())
    return out


def _bind_points(body, places: set, binders: dict, retaining: dict | None, super_binds) -> dict:
    """Does:    finds, in an INIT body, the first top-level statement that binds each place.
    When:    check_module, for the INIT exception.
    Expects: body: the INIT's statements. places: the locked keys to look for. binders:
             _transitive_binders over the class family. retaining: the summary.
             super_binds: maps an IrSuperInit to the places the parent INIT it runs binds,
             transitively.
    Returns: `{place: top-level index}` for each place this INIT binds: directly, by a
             SUPER(…), or by a call to a SELF member that binds it directly or through
             further SELF calls.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    env = _local_env(body)
    first: dict = {}
    for i, top in enumerate(body or ()):
        got: set = set()
        for st in _iter_body_stmts([top]):
            got.update(p for _h, p in _binds_in(st, retaining, env))
            if isinstance(st, ir.IrSuperInit):
                got.update(super_binds(st))
            for n in _expr_nodes(st):
                if isinstance(n, ir.IrCall) and n.kind in (ir.CallKind.SELF, ir.CallKind.SUPER):
                    got.update(binders.get(getattr(n.callee, "name", None), ()))
        for p in got & places:
            first.setdefault(p, i)
    return first


def check_module(module, retaining: dict | None = None, evir=None) -> list:
    """Does:    decides rule A (I.I.vi(e)) for every class of one module.
    When:    verify/driver.run_verify, which reports each result as E6087; tests
             (test_sibling_lock).
    Expects: module: an IrModule. retaining: the retention summary run_verify hands the loan
             walk (which INIT parameters a class keeps), or None. evir: the EvIR, whose
             dependency sidecars supply a parent class declared in a dependency, or None.
    Returns: the SiblingStores, in class and member order; one per statement and lock place.
    Mutates: nothing.
    Fails:   never; without `evir`, a class whose parent is in a dependency sees only the
             locks of its in-module family.
    Errors:  never.
    """
    fam = _Family(module, evir)
    own: dict = {}

    def locks_of(k) -> list:
        """Does:    memoizes _locks_of per class object (root or rebuilt dependency class).
        When:    check_module.
        Expects: k: an IrClass.
        Returns: its Locks.
        Mutates: own.
        Fails:   never.
        Errors:  none of its own.
        """
        if _ckey(k) not in own:
            own[_ckey(k)] = _locks_of(k, retaining)
        return own[_ckey(k)]

    out: list = []
    for c in fam.classes:
        family = [c, *fam.ancestors(c)]
        locks = [lk for k in family for lk in locks_of(k)]
        if not locks:
            continue
        cname = getattr(getattr(c, "id", None), "name", None) or "?"
        places = {lk.place for lk in locks}
        binders = _transitive_binders(family, own)

        def super_binds(st, family=family, binders=binders, c=c) -> set:
            """Does:    lists what the parent INIT a SUPER(…) runs binds.
            When:    _bind_points, at each IrSuperInit of this class's INITs.
            Expects: st: the IrSuperInit.
            Returns: the place keys; empty for a class with no known parent.
            Mutates: as _Family.ancestors.
            Fails:   never.
            Errors:  none of its own.
            """
            if len(family) < 2:
                return set()
            return _init_binds(
                family[1],
                _super_arity(st),
                fam.ancestors,
                binders,
                retaining,
                frozenset({_ckey(c)}),
            )

        rets = {
            getattr(m, "name", "?"): getattr(getattr(m, "return_type", None), "kind", None)
            is TypeKind.REFERENCE
            for m in getattr(c, "methods", ()) or ()
        }
        for mname, body, is_init in _members(c):
            first = _bind_points(body, places, binders, retaining, super_binds) if is_init else {}
            for i, top in enumerate(body or ()):
                for st in _iter_body_stmts([top]):
                    for target, how in _writes_of(st, rets.get(mname, False)):
                        for lk in locks:
                            if not _at_or_above(target, lk.place):
                                continue
                            if is_init and i < first.get(lk.place, len(body)):
                                continue
                            out.append(SiblingStore(st, cname, mname, target, lk, how))
                            break
    return out


def detail_of(s: SiblingStore) -> str:
    """Does:    words the E6087 detail for one refused statement.
    When:    verify/driver.run_verify.
    Expects: s: a SiblingStore.
    Returns: the detail line, in the shape of the loan walk's E6087 detail.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    what = (
        f"`{s.target}` is {s.how}"
        if s.target == s.lock.place
        else f"`{s.target}`, which holds `{s.lock.place}`, is {s.how}"
    )
    return (
        f"`{s.lock.place}` is borrowed by `{s.lock.holder}`, which is still live here: "
        f"{what} while that reference field of the same instance refers into it "
        f"(bound in `{s.lock.owner}.{s.lock.member}`; I.I.vi(e))"
    )
