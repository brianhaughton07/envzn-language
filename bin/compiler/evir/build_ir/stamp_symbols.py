# compiler/evir/build_ir/stamp_symbols.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Stamp the method SYMBOL (constitution II.D(c)) on every definition and every
call that names one — translate request method_symbol.

One producer, `common/method_symbol.method_symbol`, renders both sides from
(owner, member, params, returns), so a call carries exactly the symbol of the
overload it resolved to:

    IrMethod.symbol / IrMethodSig.symbol   a method, on a class or an interface
    IrInit.symbol                           member `_init`, returns `void`
    IrCall.callee.symbol                    the overload the call resolved to
    IrCreate.init_symbol                    the INIT a CREATE calls
    IrSuperInit.target.symbol               the parent INIT a SUPER calls
    IrPanic.init_symbol                     the INIT the raised error is built with
    IrStringLit.init_symbol                 the literal constructor of a String literal
    IrIndex.symbol                          the `__op_index__` a CLASS / String subscript calls
    IrDuplicate.clone_symbol                the `clone` an owning operand deep-copies through
    IrSynchronized .acquire_symbol, .release_symbol  the target's `acquire()` / `release()`
    IrClass / IrStruct .symbol, .drop_symbol  the type symbol and its `_drop` (when it has one)
    IrClass.type_hash, .backs               the descriptor hash; the primitive a value class backs
    IrClass / IrInterface .lens_closure     every interface it has, transitively (EvType lens list)
    IrInterface .symbol, .type_hash         as on a class

The drop a body CALLS is stamped where the drop is made (`drop_insertion`), the
only place that knows a borrow's release from an owner's teardown.

Runs on the final tree. Identity-preserving: a subtree that needs no stamp comes
back as the same object.
"""

from __future__ import annotations

import dataclasses as dc

from compiler.common import primitives
from compiler.common.method_symbol import (
    method_symbol,
    type_name_hash,
    type_owner_symbol,
    type_symbol,
)
from compiler.common.resolved_type import KERNEL_MODULE, TypeKind

from .. import nodes as ir
from ..ir_walker import _is_ir_node, child_field_names

_OWNERS = tuple(
    c
    for c in (
        getattr(ir, n, None)
        for n in ("IrClass", "IrInterface", "IrNamespace", "IrConversions", "IrStruct")
    )
    if c is not None
)


def _returns(m):
    return (m.return_type,) + tuple(p.type for p in (m.extra_returns or ()))


def _callee_symbol(mid, defining=None):
    """A MethodId with its symbol, or unchanged when it names no declared owner
    (a FOREIGN bind or a free function: its name is the C symbol itself).

    The symbol names the class that DEFINES the method. A call's `owner` is the
    receiver's static class, so `queue->append(v)` says Queue while `append` is
    Array's; `defining` walks EXTENDS from the receiver to the first class that
    declares that exact signature (own class first, so an override names itself)."""
    if mid is None or mid.owner is None or getattr(mid, "symbol", None):
        return mid
    # A call through a type parameter (`a->isLessThan(b)` with `a: T` in a generic
    # body) names no defining class: which method it calls is decided per instance,
    # and the instance's own call carries that symbol. Rendered from the MethodId it
    # read `<template>:T.isLessThan(&T)->(void)`, a false return (REQUEST_intrinsic_calls).
    if getattr(mid.owner, "module", None) == "<template>":
        return mid
    owner, stamped = defining(mid) if defining is not None else (mid.owner, None)
    return dc.replace(
        mid, symbol=stamped or method_symbol(owner, mid.name, mid.params, mid.returns)
    )


class _Hierarchy:
    """Every class, interface and namespace of the module and its dependencies, by
    owner symbol, with the signatures each declares — where an inherited method
    lives, and the symbol its own build stamped on it.

    Keyed by name and parameter TYPES without their mode marks, because a call into
    a DEPENDENCY loses the mode: its MethodId params come from `.headers`, where
    `REFERENCE` is a flag on the parameter rather than on its TypeRef. The
    definition carries the mode, so its stamped symbol is taken whole (L15: the
    dependent READS the symbol). When two definitions differ only in a parameter's
    mode the key is ambiguous and the call keeps the symbol rendered from its own
    MethodId."""

    def __init__(self, modules):
        self.by_sym = {}
        self.structs = {}
        self._drops: dict = {}
        for mod in modules:
            nested = [
                n
                for top in (
                    list(getattr(mod, "classes", ()) or ())
                    + list(getattr(mod, "namespaces", ()) or ())
                )
                for n in (getattr(top, "nested_types", ()) or ())
            ]
            for st in list(getattr(mod, "structs", ()) or ()) + nested:
                if isinstance(st, ir.IrStruct):
                    self.structs.setdefault(type_owner_symbol(st.id), st)
            tops = (
                list(getattr(mod, "classes", ()) or ())
                + list(getattr(mod, "interfaces", ()) or ())
                + list(getattr(mod, "namespaces", ()) or ())
            )
            for c in tops:
                key = type_owner_symbol(c.id)
                if key in self.by_sym:
                    continue
                sigs: dict = {}
                for m in getattr(c, "methods", ()) or ():
                    full = getattr(m, "symbol", None) or method_symbol(
                        c.id, m.name, tuple(p.type for p in m.params), _returns(m)
                    )
                    sigs.setdefault(_unmarked(m.name, (p.type for p in m.params)), []).append(full)
                self.by_sym[key] = (c, sigs)

    def defining(self, mid):
        """(defining type's TypeId, that definition's symbol or None)."""
        want = _unmarked(mid.name, mid.params)
        seen = set()
        cur = type_owner_symbol(mid.owner)
        while cur in self.by_sym and cur not in seen:
            seen.add(cur)
            c, sigs = self.by_sym[cur]
            hits = sigs.get(want)
            if hits:
                return c.id, (hits[0] if len(hits) == 1 else None)
            ext = getattr(c, "extends", None)
            cur = type_owner_symbol(ext) if ext is not None and not isinstance(ext, tuple) else None
        return mid.owner, None

    def named(self, owner_tid, name, params=None):
        """The symbols of method `name` on the first class of the EXTENDS chain from
        `owner_tid` that declares one ([] when none does). `params`, when given,
        keeps only the overload taking exactly those parameter types."""
        seen = set()
        want = None if params is None else _unmarked(name, params)[1]
        cur = type_owner_symbol(owner_tid)
        while cur in self.by_sym and cur not in seen:
            seen.add(cur)
            c, sigs = self.by_sym[cur]
            hits = [
                sym
                for (n, ps), syms in sigs.items()
                if n == name and (want is None or ps == want)
                for sym in syms
            ]
            if hits:
                return hits
            ext = getattr(c, "extends", None)
            cur = type_owner_symbol(ext) if ext is not None and not isinstance(ext, tuple) else None
        return []

    def literal_init(self):
        """The symbol of `String`'s literal constructor, `INIT(char32[] origin,
        int64 length)` — the one INIT taking an owned char32 array and an int64.
        None when String is not in sight (a module that never names the kernel)."""
        if "literal_init" in self._drops:
            return self._drops["literal_init"]
        found = None
        hit = self.by_sym.get(f"{KERNEL_MODULE}:String")
        if hit is not None:
            c = hit[0]
            for init in ([c.init] if getattr(c, "init", None) else []) + list(
                getattr(c, "extra_inits", ()) or ()
            ):
                ts = [p.type for p in init.params]
                if (
                    len(ts) == 2
                    and ts[0] is not None
                    and ts[0].kind in _ARRAY_OWNED
                    and _elem_name(ts[0]) == "char32"
                    and _prim_name(ts[1]) == "int64"
                ):
                    found = init.symbol or method_symbol(c.id, "_init", tuple(ts), ())
                    break
        self._drops["literal_init"] = found
        return found

    def has_drop(self, decl) -> bool:
        """Does this declared type own a teardown? A heap CLASS always does; a
        VALUE_CLASS or STRUCT does when one of its fields owns (Brian, 2026-10-28)."""
        key = type_owner_symbol(decl)
        if key in self._drops:
            return self._drops[key]
        self._drops[key] = False  # a cycle owns nothing new
        hit = self.by_sym.get(key)
        node = hit[0] if hit is not None else self.structs.get(key)
        verdict = False
        if isinstance(node, ir.IrClass) and not node.is_value_class:
            verdict = True
        elif node is not None and isinstance(node, (ir.IrClass, ir.IrStruct)):
            verdict = any(_field_owns(f, self) for f in node.fields)
        self._drops[key] = verdict
        return verdict


_ARRAY_OWNED = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.SSO_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)


def _prim_name(t):
    return (
        t.decl.name
        if t is not None and t.kind is TypeKind.PRIMITIVE and t.decl is not None
        else None
    )


def _elem_name(t):
    inner = t.args[0] if getattr(t, "args", None) else None
    return _prim_name(inner)


def _unref(t):
    while t is not None and t.kind is TypeKind.REFERENCE:
        t = t.args[0] if t.args else None
    return t


def _field_owns(f, h) -> bool:
    """An owning field: not a REFERENCE field, not a CONSTANT, and either an owning
    handle or a value class / struct that itself has a drop."""
    from ..shape_queries import is_owning_handle

    if getattr(f, "is_constant", False) or getattr(f, "ref_shape", None) not in (
        None,
        ir.RefShape.NONE,
    ):
        return False
    t = f.type
    if is_owning_handle(t):
        return True
    return (
        t is not None
        and t.kind in (TypeKind.VALUE_CLASS, TypeKind.STRUCT)
        and t.decl is not None
        and h.has_drop(t.decl)
    )


def _backs(cid) -> str | None:
    """The primitive whose backing class is this kernel class (`Number` → number)."""
    if getattr(cid, "module", None) != KERNEL_MODULE:
        return None
    for p in primitives.PRIMITIVES:
        if getattr(p, "backing_class", None) == cid.name:
            return p.name
    return None


def _type_facts(node, h) -> dict:
    """symbol / drop_symbol (+ type_hash / backs / lens_closure on a class; symbol /
    type_hash / lens_closure on an interface)."""
    sym = type_owner_symbol(node.id)
    if isinstance(node, ir.IrInterface):
        return {
            "symbol": sym,
            "type_hash": type_name_hash(node.id),
            "lens_closure": _lens_closure(node, h),
            **_display_names(sym),
        }
    out: dict[str, object] = {
        "symbol": sym,
        "drop_symbol": method_symbol(node.id, "_drop", (), ()) if h.has_drop(node.id) else None,
    }
    if isinstance(node, ir.IrClass):
        out["type_hash"] = type_name_hash(node.id)
        out["backs"] = _backs(node.id)
        out["lens_closure"] = _lens_closure(node, h)
        out.update(_display_names(sym))
    return out


def _display_names(sym: str) -> dict:
    """The type as IDENTITY names it, short and qualified, from its symbol — a
    template instance's symbol arrives as its `_EV_I…` identifier and is decoded
    first. The descriptor's display names (§2.8)."""
    from compiler.common.instance_names import symbol_of_identifier, written_type

    if sym.startswith("_EV_I") and not sym.startswith("_EV_IN"):
        sym = symbol_of_identifier(sym)
    return {
        "display_name": written_type(sym, qualified=False),
        "display_fullname": written_type(sym),
    }


def _edge_decl(rt, h):
    """The IrClass / IrInterface an edge names, from this module or a dependency:
    by its full symbol (an instance, `ENVZN:Iterator[ENVZN:Path]`), else by its
    declaration (a template's own edge, `Hasher[K]` → `ENVZN:Hasher`)."""
    if rt is None or rt.decl is None:
        return None
    hit = h.by_sym.get(type_symbol(rt)) or h.by_sym.get(type_owner_symbol(rt.decl))
    return hit[0] if hit is not None else None


def _lens_closure(node, h) -> tuple:
    """Every interface `node` has transitively — its own IMPLEMENTS (a class) or
    parents (an interface), each followed depth-first by that interface's parents,
    then (a class) its EXTENDS parent's closure — once each by type symbol, in that
    order. The EvType lens list (LENS_LOWERING_DESIGN §2.1)."""
    out: list = []
    seen: set = set()

    def add_iface(rt, depth):
        key = type_symbol(rt)
        if key in seen or depth > 64:
            return
        seen.add(key)
        out.append(rt)
        decl = _edge_decl(rt, h)
        if isinstance(decl, ir.IrInterface):
            for p in decl.extends_resolved or ():
                add_iface(p, depth + 1)

    def walk(n, depth):
        if depth > 64:
            return
        if isinstance(n, ir.IrInterface):
            for p in n.extends_resolved or ():
                add_iface(p, depth + 1)
            return
        for i in n.implements_resolved or ():
            add_iface(i, depth + 1)
        for e in n.extends_resolved or ():
            parent = _edge_decl(e, h)
            if isinstance(parent, ir.IrClass):
                walk(parent, depth + 1)

    walk(node, 0)
    return tuple(out)


def _unmarked(name, types) -> tuple:
    return (name, ",".join(type_symbol(t) for t in types))


_ARRAY_KINDS = None


def _on_native_array(call) -> bool:
    """A call on native array storage (`.data->length()`) is an array intrinsic:
    no Envzn method defines it, so it has no method symbol. (Its MethodId names
    the ELEMENT class as owner, which is why it must be excluded by receiver.)"""
    global _ARRAY_KINDS
    if _ARRAY_KINDS is None:
        from compiler.common.resolved_type import TypeKind

        _ARRAY_KINDS = (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.NDARRAY,
            TypeKind.FIXED_NDARRAY,
        )
    t = getattr(getattr(call, "recv", None), "type", None)
    while t is not None and getattr(t, "kind", None) is not None and t.kind.name == "REFERENCE":
        t = t.args[0] if t.args else None
    return t is not None and t.kind in _ARRAY_KINDS


def _stamp(node, owner, h):
    if isinstance(node, _OWNERS):
        owner = getattr(node, "id", owner)
    changes = {}
    for field_name in child_field_names(type(node)):  # only fields that can hold a node
        v = getattr(node, field_name)
        if isinstance(v, tuple):
            nv = tuple(_stamp(x, owner, h) if _is_ir_node(x) else x for x in v)
            if any(a is not b for a, b in zip(nv, v)):
                changes[field_name] = nv
        elif _is_ir_node(v):
            nv = _stamp(v, owner, h)
            if nv is not v:
                changes[field_name] = nv
    if isinstance(node, (ir.IrClass, ir.IrStruct, ir.IrInterface)):
        changes.update(_type_facts(node, h))
    if owner is not None and isinstance(node, (ir.IrMethod, ir.IrMethodSig)):
        changes["symbol"] = method_symbol(
            owner, node.name, tuple(p.type for p in node.params), _returns(node)
        )
    elif owner is not None and isinstance(node, ir.IrInit):
        changes["symbol"] = method_symbol(owner, "_init", tuple(p.type for p in node.params), ())
    # DEAD-CANDIDATE 2026-11-06 — every array is NativeArray[T] / NativeNdArray[T] (§19.12),
    # so a call on one is that class's method and names it (REQUEST_intrinsic_calls). The
    # receiver exclusion it had (`_on_native_array`) is dead; remove after a clean full run.
    #     elif isinstance(node, ir.IrCall) and not _on_native_array(node):
    elif isinstance(node, ir.IrCall):
        c = _callee_symbol(node.callee, h.defining)
        if c is not node.callee:
            changes["callee"] = c
    elif isinstance(node, (ir.IrCreate, ir.IrPanic)) and node.init_params is not None:
        changes["init_symbol"] = method_symbol(node.cls, "_init", node.init_params, ())
    elif isinstance(node, ir.IrStringLit) and _is_string(node.type):
        sym = h.literal_init()
        if sym is not None:
            changes["init_symbol"] = sym
    elif isinstance(node, ir.IrIndex) and node.container in (
        ir.ContainerKind.OP_INDEX,
        ir.ContainerKind.STRING,
    ):
        sym = _op_index_symbol(node, h)
        if sym is not None:
            changes["symbol"] = sym
    elif isinstance(node, ir.IrDuplicate):
        t = _unref(getattr(node.value, "type", None))
        if t is not None and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE) and t.decl is not None:
            clones = h.named(t.decl, "clone", ())
            if len(clones) == 1:
                changes["clone_symbol"] = clones[0]
    elif isinstance(node, ir.IrSynchronized):
        t = _unref(getattr(node.mutex, "type", None))
        if t is not None and t.decl is not None:
            acq, rel = h.named(t.decl, "acquire", ()), h.named(t.decl, "release", ())
            if len(acq) == 1 and len(rel) == 1:
                changes["acquire_symbol"], changes["release_symbol"] = acq[0], rel[0]
    elif isinstance(node, ir.IrSuperInit) and node.target is not None:
        t = _callee_symbol(node.target)
        if t is not node.target:
            changes["target"] = t
    return dc.replace(node, **changes) if changes else node


def _is_string(t) -> bool:
    return (
        t is not None
        and t.decl is not None
        and t.decl.name == "String"
        and t.decl.module == KERNEL_MODULE
    )


def _op_index_symbol(node, h):
    """The `__op_index__` the receiver's class declares: the only one, or the one
    whose parameter is the index's type (an overload by key type)."""
    t = _unref(getattr(node.obj, "type", None))
    if t is None or t.decl is None:
        return None
    hits = h.named(t.decl, "__op_index__")
    if len(hits) == 1:
        return hits[0]
    idx_t = getattr(node.index, "type", None)
    exact = h.named(t.decl, "__op_index__", (idx_t,)) if idx_t is not None else []
    return exact[0] if len(exact) == 1 else None


def stamp_symbols(root, deps=()):
    """Every definition and call site in `root` (deps are already stamped by
    their own build; they are read only to find where an inherited method lives)."""
    h = _Hierarchy([root] + list(deps or ()))
    changes = {}
    for field_name in child_field_names(type(root)):  # only fields that can hold a node
        v = getattr(root, field_name)
        if isinstance(v, tuple):
            nv = tuple(_stamp(x, None, h) if _is_ir_node(x) else x for x in v)
            if any(a is not b for a, b in zip(nv, v)):
                changes[field_name] = nv
    return dc.replace(root, **changes) if changes else root


def stamp_dep_lens_closures(root, deps=()):
    """The lens list on every class and interface of `deps`. A dependency lowered
    from its program here (not read from its `.evir`) carries no stamps, and the
    emitter's flat base list reads a parent's closure to leave out the interfaces
    the parent already carries (LENS_LOWERING_DESIGN.md Phase 2, flat lenses)."""
    h = _Hierarchy([root] + list(deps or ()))
    out = []
    for d in deps or ():
        classes = tuple(
            c if c.lens_closure is not None else dc.replace(c, lens_closure=_lens_closure(c, h))
            for c in d.classes
        )
        ifaces = tuple(
            i if i.lens_closure is not None else dc.replace(i, lens_closure=_lens_closure(i, h))
            for i in (getattr(d, "interfaces", ()) or ())
        )
        out.append(dc.replace(d, classes=classes, interfaces=ifaces))
    return tuple(out)
