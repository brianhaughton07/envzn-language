# ─────────────────────────────────────────────────────────────────────────────
# compiler/verify/holder_flow.py — who holds a borrow, and what does it borrow?
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.verify.holder_flow
#
# NO CLASS IS SPECIAL. An earlier sketch keyed the lifetime walk
# to "view classes" — a list of 15 names. That is a hack: the names were only ever a
# SYMPTOM of a structural property, and a list rots the moment someone writes the
# sixteenth class.
#
# THE PROPERTY: a class with a REFERENCE data field HOLDS a borrow, and its own
# lifetime is therefore a bound on that borrow's. Measured over the kernel, the
# classes with a REFERENCE field are EXACTLY the 15 the name-list contained —
# confirming the list was a description of the structure, never a definition of it.
#
# THE MECHANISM, equally general: any method that stores a reference PARAMETER into a
# field binds that reference's required lifetime to the HOLDER's. INIT is not
# special; a setter does it too. `MethodContract.param_escapes` already records
# exactly this, per parameter, for any method — the kernel simply happens to contain
# 15 capturing INITs and 0 capturing setters today. The code must not notice that.
#
# So the walk BACKS UP: it finds the reference handed in, sees the callee store it in
# a field, and then tracks the HOLDER OBJECT from creation to destruction, because
# that object's lifetime is what the borrow must survive within.
# ─────────────────────────────────────────────────────────────────────────────
"""Holder discovery — which locals hold a borrow, and of what."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.common.resolved_type import RefShape, TypeKind
from ..evir import nodes as ir
from .escape_flow import _peel, _root_name


@dataclass(frozen=True)
class HolderBinding:
    """`holder` (a local) holds a borrow whose owner is `owner` (a local name).

    `owner is None` means the borrow was rooted somewhere this body cannot name — a
    temporary, or SELF. Recorded rather than dropped: a holder with an unnameable
    owner is the EP6 shape, not a non-finding.
    """

    holder: str
    owner: "str | None"
    site: object


def reference_field_classes(module) -> set:
    """Does:    finds the classes that declare a REFERENCE data field, or a field of a union
             with a REFERENCE arm.
    When:    tests/test_holder_flow.py; no caller in the compiler (borrow_carrying_types asks
             the wider question).
    Expects: module: an IrModule with `classes` and `unions`.
    Returns: a set of class TypeIds; empty when no class holds one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    STRUCTURAL, and the whole point. Any such class is suspicious and its field's ORIGIN must
    be traced — which is what makes this a property the analyzer can check rather than a list
    someone has to maintain. A UNION field holds a REFERENCE when one of its arms is one
    (`FormatArgument`'s `FormatValue` borrows the text it formats).
    """
    # A UNION field holds a REFERENCE when one of its arms is one (`FormatArgument`'s
    # `FormatValue` borrows the text it formats): the field stores the borrow as much
    # as a REFERENCE field does, so its class's origin is traced the same way.
    ref_unions = {
        u.id
        for u in getattr(module, "unions", ()) or ()
        if any(
            getattr(getattr(a, "type", None), "kind", None) is TypeKind.REFERENCE
            for a in getattr(u, "fields", ()) or ()
        )
    }
    out = set()
    for c in getattr(module, "classes", ()) or ():
        for f in getattr(c, "fields", ()) or ():
            t = getattr(f, "type", None)
            if (
                getattr(t, "kind", None) is TypeKind.REFERENCE
                or getattr(t, "decl", None) in ref_unions
            ):
                out.add(c.id)
                break
    return out


def captured_indices(contract) -> set:
    """Does:    lists the parameter positions a callee stores into one of its fields.
    When:    holder_bindings, for each construction and call; tests/test_holder_flow.py.
    Expects: contract: a MethodContract with `param_escapes`.
    Returns: a set of the indices whose `param_escapes` flag is set; empty when none is, or
             when the contract has no flags.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Reads `param_escapes`, which is per-parameter and method-agnostic: an INIT and a setter
    are the same question asked of different members.
    """
    pe = getattr(contract, "param_escapes", ()) or ()
    return {i for i, v in enumerate(pe) if v}


def holder_bindings(cfg, contract_of) -> list:
    """Does:    lists every (holder, owner) pair a body creates by handing a borrow to a
             callee that captures it.
    When:    tests/test_holder_flow.py; no caller in the compiler.
    Expects: cfg: the method's IrCfg. contract_of: a function from a callee MethodId or a
             created class to its MethodContract, or None.
    Returns: a list of HolderBinding in block order; [] when nothing is captured.
    Mutates: nothing.
    Fails:   a callee with no contract captures nothing; an array allocation is not a
             construction; an owner that is not a named local is recorded as None.
    Errors:  none of its own; an error from contract_of propagates.

    Three shapes, all derived from the same fact — the callee captures argument i:

      1. `h := CREATE V(a)`     — V's INIT captures a; the holder is `h`
      2. `recv->setter(a)`      — the callee captures a into ITS field; holder `recv`
      3. `h := recv->make(a)`   — handled by (1) inside `make`, surfaced through its
                                  summary; not re-derived here
    """
    out: list = []
    for b in cfg.blocks.values():
        for s in b.stmts:
            val = getattr(s, "init", None)
            if val is None and isinstance(s, ir.IrAssign):
                val = getattr(s, "value", None)
            name = getattr(s, "name", None)

            # (1) construction — the holder is the thing being bound
            inner = _peel(val) if val is not None else None
            if isinstance(inner, ir.IrCreate) and name and not is_array_allocation(inner):
                c = contract_of(inner.cls)
                for i in captured_indices(c) if c else ():
                    args = getattr(inner, "args", ()) or ()
                    if i < len(args):
                        out.append(HolderBinding(name, _root_name(args[i]), s))

            # (2) a call that captures into the RECEIVER's field — setter shape
            if isinstance(inner, ir.IrCall):
                c = contract_of(getattr(inner, "callee", None))
                idx = captured_indices(c) if c else ()
                if idx:
                    holder = _root_name(getattr(inner, "recv", None))
                    args = getattr(inner, "args", ()) or ()
                    for i in idx:
                        if holder and i < len(args):
                            out.append(HolderBinding(holder, _root_name(args[i]), s))
    return out


def field_borrow_origins(cfg, params: tuple = ()) -> dict:
    """Does:    maps each field a body rebinds with `=@` to the origin of its LAST rebind.
    When:    tests/test_holder_flow.py and test_borrow_carrying_types.py; no caller in the
             compiler.
    Expects: cfg: the method's IrCfg. params: the method's parameter names, in order.
    Returns: `{field_name: origin}`, where origin is `("PARAM", i)` (the field borrows
             parameter i: the holder's bound is the CALLER's argument, discharged at each call
             site), `("SELF", None)` (the receiver's own storage), `("LOCAL", name)` (a frame
             local: UNSAFE on its face, the frame ends and the field does not) or
             `("UNKNOWN", None)` (a source this body cannot name: a temporary, EP6); {} when
             the body rebinds no field.
    Mutates: nothing.
    Fails:   an empty dict means "un-evidenced here", not "borrows nothing": the caller must
             not read it as safety.
    Errors:  never.

    THE `=@` IS THE EVIDENCE. `param_escapes` says only THAT some
    parameter is stored; the rebind statement says WHICH field takes WHICH source, and that is
    what the walk has to back up from. `ArrayIterator.INIT` is the shape:

        .source =@ source          // REFERENCE rebind
    """
    out: dict = {}
    for field, origin in _iter_field_origins(cfg, params):
        out[field] = origin  # the LAST rebind in body order, as it always was
    return out


def field_borrow_origin_sets(cfg, params: tuple = ()) -> dict:
    """Does:    maps each field a body rebinds with `=@` to the origins of EVERY rebind of it.
    When:    borrow_carrying_types, for every member of a class with a REFERENCE field;
             residence, reading an INIT's field origins; tests/test_borrow_carrying_types.py.
    Expects: cfg: the method's IrCfg. params: the method's parameter names, in order.
    Returns: `{field_name: {origin, ...}}`, origins as in field_borrow_origins; {} when the
             body rebinds no field.
    Mutates: nothing.
    Fails:   an empty dict means "un-evidenced here", not "borrows nothing".
    Errors:  never.

    `field_borrow_origins` keeps one answer per field, which is the right shape for a walk
    that follows a single rebind. A question of the form "can this field EVER borrow from
    outside the object?" needs every one: a body that rebinds `.r` from a parameter in one arm
    and from SELF in the next still lets the parameter's borrow in, and a dict that kept only
    the later SELF would say it never does.
    """
    out: dict = {}
    for field, origin in _iter_field_origins(cfg, params):
        out.setdefault(field, set()).add(origin)
    return out


def _iter_field_origins(cfg, params: tuple = ()):
    """Does:    yields `(field, origin)` for each `.field =@ src` in block order: the one
             reading both field_borrow_origins and field_borrow_origin_sets are built from.
    When:    field_borrow_origins and field_borrow_origin_sets.
    Expects: cfg: the method's IrCfg. params: the method's parameter names, in order.
    Returns: a generator of `(dotted field path, origin)`; SELF for SELF, a self-field, or a
             field or element read rooted at SELF; PARAM for a root that is a parameter;
             LOCAL for any other named root; UNKNOWN when the source has no named root.
    Mutates: nothing.
    Fails:   a source it cannot root is UNKNOWN, a refusal under THE RULING.
    Errors:  never.

    ORDER MATTERS. `_root_name` returns None for a chain rooted at SELF, so testing it first
    buried every self-rooted rebind under UNKNOWN: the owning `ByteBufferIterator.INIT(...)`
    does `.data =@ .owned` — a field borrowing ANOTHER FIELD of the same object, which is SELF
    and safe, not unknowable. Five of the kernel's rebinds read that way before this was
    reordered. A field or element read is SELF only when its chain ROOTS at SELF: read as "any
    field read" it filed `.cursorRef =@ sourceHeadNode.next` (OwnedListIterator: a LOCAL's
    field) under SELF.
    """

    by_name = {p: i for i, p in enumerate(params)}
    for b in cfg.blocks.values():
        for s in b.stmts:
            if not (
                isinstance(s, ir.IrAssign)
                and getattr(s, "self_root", False)
                and s.kind == ir.AssignKind.REFBIND
            ):
                continue
            field = ".".join([s.name, *(s.chain or ())])
            src = _peel(s.value)
            if isinstance(src, ir.IrSelf):
                yield field, ("SELF", None)
                continue
            # ORDER MATTERS. `_root_name` returns None for a chain rooted at SELF,
            # so testing it first buried every self-rooted rebind under UNKNOWN:
            # the owning `ByteBufferIterator.INIT(...)` does `.data =@ .owned` — a field
            # borrowing ANOTHER FIELD of the same object, which is SELF and safe,
            # not unknowable. Five of the kernel's rebinds read that way before this
            # was reordered, and "unknown" is a refusal under THE RULING.
            if isinstance(src, ir.IrVarRef) and src.binding == ir.Binding.SELF_FIELD:
                yield field, ("SELF", None)
                continue
            # A field or element read is SELF only when its chain ROOTS at SELF. Read
            # as "any field read" it filed `.cursorRef =@ sourceHeadNode.next`
            # (OwnedListIterator: a LOCAL's field) under SELF — harmless while nothing
            # judged by it, wrong the moment `borrow_carrying_types` asks whether the
            # borrow can come from outside the object.
            if isinstance(src, (ir.IrFieldRead, ir.IrIndex, ir.IrProvenReadAt)) and _roots_at_self(
                src
            ):
                yield field, ("SELF", None)
                continue
            root = _root_name(s.value)
            if root is None:
                yield field, ("UNKNOWN", None)
            elif root in by_name:
                yield field, ("PARAM", by_name[root])
            else:
                yield field, ("LOCAL", root)


def is_array_allocation(node) -> bool:
    """Does:    tests whether an IrCreate ALLOCATES AN ARRAY (`T[] xs := CREATE(n)`) rather
             than constructing an object.
    When:    holder_bindings and borrow_carrying_types.built_inside; ref_lifecycle, at each
             CREATE it reads as a construction.
    Expects: node: an IR node.
    Returns: True for an IrCreate whose type kind is ARRAY, SSO_ARRAY, NDARRAY or
             FIXED_NDARRAY; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The IR spells it with `cls` set to the ELEMENT class and `args` the size, so read as a
    construction it is `CREATE T(n)`: an element whose INIT borrows its first argument then
    made every holder of such elements look like it borrowed its own size — `Array[T]` of a
    reference-holding T was refused at `Array.clone()`'s `CREATE Array[T](len)` for exactly
    that. Its TYPE says which it is.
    """
    t = getattr(node, "type", None)
    return isinstance(node, ir.IrCreate) and getattr(t, "kind", None) in (
        TypeKind.ARRAY,
        TypeKind.SSO_ARRAY,
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    )


def _roots_at_self(expr) -> bool:
    """Does:    tests whether a field or element chain begins at SELF (`.a.b`, `.data[i]`,
             `self.x`).
    When:    _iter_field_origins, before falling back to the root name;
             borrow_carrying_types.built_inside, for each borrowed argument.
    Expects: expr: an IR expression.
    Returns: True when the chain, seen through shape transitions, field, index and element
             reads, ends at SELF or a self-field; False at any other leaf.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    cur = expr
    while True:
        cur = _peel(cur)
        if isinstance(cur, ir.IrSelf):
            return True
        if isinstance(cur, ir.IrVarRef):
            return cur.binding == ir.Binding.SELF_FIELD
        if isinstance(
            cur,
            (ir.IrFieldRead, ir.IrIndex, ir.IrMultiIndex, ir.IrProvenReadAt, ir.IrProvenWriteAt),
        ):
            cur = cur.obj
        elif isinstance(cur, ir.IrElementRef):
            cur = cur.recv
        else:
            return False


# ── borrow-carrying types (the marked-holder walk) ─────────────────────────────────
#
# THE QUESTION the marked-holder walk asks of every value: can it carry a borrow of
# storage that lives OUTSIDE the object? `reference_field_classes` answers a
# narrower one — "does the class DECLARE a REFERENCE field" — and is kept as is.
#
# Three corrections to that narrower answer, each measured:
#   * a REFERENCE field bound only from the object's own storage (`.data =@ .owned`)
#     borrows nothing from outside; the field-drop-order check owns that case;
#   * a SHARED reference is co-owned and proven by E3048 on its own entry
#     (`shared_ref_flow`) — counting it here would make the whole
#     concurrency stack (Channel, Future, WorkerPool, MessageBroker) look like views;
#   * a type that HOLDS such a type carries it too — a field, an array element, a type
#     argument — unless every construction of that field is built from the holder's
#     own storage (Channel's condition variable over Channel's own lock).
#
# NO CLASS IS NAMED. A body the walk cannot read is not evidence of safety: a REFERENCE
# field with no visible `=@`, or a held field with no visible construction, counts.


def _type_mentions(t, names: set) -> bool:
    """Does:    tests whether a type names one of a set of types: itself, or any type
             argument at any depth.
    When:    borrow_carrying_types, for each non-REFERENCE field of a class.
    Expects: t: a ResolvedType, or None. names: a set of type names (`TypeId.name`).
    Returns: True when the type's or any argument's `decl.name` is in `names`; False
             otherwise, and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if t is None:
        return False
    d = getattr(t, "decl", None)
    if d is not None and getattr(d, "name", None) in names:
        return True
    return any(_type_mentions(a, names) for a in (getattr(t, "args", ()) or ()))


def _members(c):
    """Does:    lists a class's members that have bodies: INIT, extra INITs, then methods.
    When:    borrow_carrying_types.bodies.
    Expects: c: an IrClass.
    Returns: a list of members, INIT first when there is one.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out = [c.init] if getattr(c, "init", None) is not None else []
    out += list(getattr(c, "extra_inits", ()) or ())
    out += list(getattr(c, "methods", ()) or ())
    return out


def _is_shared(f) -> bool:
    """Does:    tests whether a field is a SHARED reference.
    When:    borrow_carrying_types, leaving SHARED fields out of the direct check.
    Expects: f: an IrField.
    Returns: True when the field's `ref_shape`, or its type's, is RefShape.SHARED; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = getattr(f, "type", None)
    return (
        getattr(f, "ref_shape", None) is RefShape.SHARED
        or getattr(t, "ref_shape", None) is RefShape.SHARED
    )


def borrow_carrying_types(modules, body_of=None) -> frozenset:
    """Does:    names every class that can carry a borrow of storage outside itself.
    When:    residence, building the marked-holder walk's input over the root and its
             dependencies; tests/test_borrow_carrying_types.py.
    Expects: modules: the IrModules whose classes are judged (the root and its deps).
             body_of(cls, member): the member's body when the class's own copy has none (a
             dependency read through its `.evir` sidecar), or None to use `member.body`.
    Returns: a frozenset of class names (`TypeId.name`): the directly carrying classes plus
             every class with a field, element or type argument of a carrying type that is
             not built from its own storage, and every class that extends a carrying class.
    Mutates: nothing.
    Fails:   a body the walk cannot read is not evidence of safety: a REFERENCE field with no
             visible `=@`, or a held field with no visible construction, counts as carrying.
    Errors:  none of its own; an error from body_of or the CFG build propagates.

    Direct: a non-SHARED REFERENCE field whose rebinds are not all SELF, or any field of a
    union with a REFERENCE arm. A SHARED reference is co-owned and proven by E3048 on its own
    (shared_ref_flow). Transitive: iterated to a fixpoint.
    """
    from .ir_cfg import build_ir_cfg

    classes: dict = {}
    ref_unions: set = set()
    for mod in modules:
        for u in getattr(mod, "unions", ()) or ():
            if any(
                getattr(getattr(a, "type", None), "kind", None) is TypeKind.REFERENCE
                for a in getattr(u, "fields", ()) or ()
            ):
                ref_unions.add(getattr(u.id, "name", None))
        for c in getattr(mod, "classes", ()) or ():
            classes.setdefault(getattr(c.id, "name", None), c)

    def body(c, m):
        """Does:    picks the body to read for one member.
        When:    borrow_carrying_types.bodies.
        Expects: c: an IrClass. m: one of its members.
        Returns: body_of's answer when it is non-empty; else the member's own body, or ().
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from body_of propagates.
        """
        got = body_of(c, m) if body_of is not None else None
        return got if got else (getattr(m, "body", ()) or ())

    def bodies(c):
        """Does:    yields each member of a class with the body to read for it.
        When:    borrow_carrying_types, for the direct check; built_inside, for constructions.
        Expects: c: an IrClass.
        Returns: a generator of `(member, body)` in _members order.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error from body_of propagates.
        """
        for m in _members(c):
            yield m, body(c, m)

    # ── direct: a REFERENCE field (or REFERENCE union arm) that can be rooted outside ──
    outside_params: dict = {}  # class -> {param index of an INIT a field borrows}
    direct: set = set()
    for n, c in classes.items():
        refs = [
            f.name
            for f in (c.fields or ())
            if getattr(f.type, "kind", None) is TypeKind.REFERENCE and not _is_shared(f)
        ]
        unions = [
            f.name
            for f in (c.fields or ())
            if getattr(getattr(f.type, "decl", None), "name", None) in ref_unions
        ]
        if not refs and not unions:
            continue
        origins: dict = {}
        for m, b in bodies(c):
            params = tuple(p.name for p in (getattr(m, "params", ()) or ()))
            sets = field_borrow_origin_sets(build_ir_cfg(b, getattr(m, "name", "INIT")), params)
            for f, os_ in sets.items():
                origins.setdefault(f, set()).update(os_)
                if m is c.init or m in (getattr(c, "extra_inits", ()) or ()):
                    outside_params.setdefault(n, set()).update(i for k, i in os_ if k == "PARAM")
        if unions or any(not origins.get(f) or {k for k, _ in origins[f]} - {"SELF"} for f in refs):
            direct.add(n)

    # ── transitive: a held field / element / type argument of a borrow-carrying type ──
    def built_inside(c, field: str, held: set) -> bool:
        """Does:    tests whether every construction of a field is built from the holder's own
                 storage.
        When:    borrow_carrying_types, before marking a class carrying through a held field.
        Expects: c: the holding IrClass. field: the field's name. held: the carrying set so far
                 (not read).
        Returns: True only when the field is assigned at least once, and every assignment is a
                 CREATE of a DIRECTLY carrying class whose INIT-borrowed arguments all root at
                 SELF; False otherwise.
        Mutates: nothing.
        Fails:   one unreadable construction, or none at all, answers False: not inside.
        Errors:  never.
        """
        seen = False
        for _m, b in bodies(c):
            for s in b:
                for nd in _walk(s):
                    if not (
                        isinstance(nd, ir.IrAssign)
                        and nd.self_root
                        and nd.name == field
                        and not nd.chain
                        and nd.kind != ir.AssignKind.REFBIND
                    ):
                        continue
                    seen = True
                    made = _peel(nd.value)
                    cname = getattr(getattr(made, "cls", None), "name", None)
                    if (
                        not isinstance(made, ir.IrCreate)
                        or is_array_allocation(made)
                        or cname not in direct
                    ):
                        return False
                    args = getattr(made, "args", ()) or ()
                    idx = outside_params.get(cname)
                    if idx is None:
                        return False
                    if any(i >= len(args) or not _roots_at_self(args[i]) for i in idx):
                        return False
        return seen

    carrying = set(direct)
    changed = True
    while changed:
        changed = False
        for n, c in classes.items():
            if n in carrying:
                continue
            # a child carries whatever its parent's fields carry: it holds them too
            if getattr(getattr(c, "extends", None), "name", None) in carrying:
                carrying.add(n)
                changed = True
                continue
            for f in c.fields or ():
                if getattr(f.type, "kind", None) is TypeKind.REFERENCE:
                    continue
                if _type_mentions(f.type, carrying) and not built_inside(c, f.name, carrying):
                    carrying.add(n)
                    changed = True
                    break
    return frozenset(carrying)


def _walk(stmt):
    """Does:    iterates every IR node under a statement.
    When:    borrow_carrying_types.built_inside, for each statement of a body.
    Expects: stmt: an IR statement.
    Returns: an iterator over the statement and its nested nodes, from ir_walker.iter_nodes.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from iter_nodes propagates.
    """
    from compiler.evir.ir_walker import iter_nodes

    return iter_nodes(stmt)
