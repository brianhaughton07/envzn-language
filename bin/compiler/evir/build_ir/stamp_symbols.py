# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/stamp_symbols.py — the method SYMBOL on every definition and call.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""Stamp the method SYMBOL (constitution II.D(c)) on every definition and every
call that names one.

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
    IrConvert .parts_symbol, .init_symbol   INTO decimal128: its parts helper and Decimal128's INIT
    IrIndex.symbol                          the `__op_index__` a CLASS / String subscript calls
    IrDuplicate.clone_symbol                the `clone` an owning operand deep-copies through
    IrSynchronized .acquire_symbol, .release_symbol  the target's `acquire()` / `release()`
    IrClass / IrStruct .symbol, .drop_symbol  the type symbol and its `_drop` (when it has one)
    IrClass.type_hash, .backs               the descriptor hash; the primitive a value class backs
    IrClass / IrInterface .lens_closure     every interface it has, transitively (EvType lens list)
    IrInterface .symbol, .type_hash         as on a class
    IrLambda.symbol                         `<type>._lambda<n>(params)->(returns)`, n per type, pre-order

The drop a body CALLS is stamped where the drop is made (`drop_insertion`), the
only place that knows a borrow's release from an owner's teardown.

Runs on the final tree. Identity-preserving: a subtree that needs no stamp comes
back as the same object.
"""

from __future__ import annotations

import dataclasses as dc

from compiler.common import primitives
from compiler.common.conversions import DECIMAL_PARSE_FN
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
    """Does:    lists a method's return types: its `return_type`, then each `extra_returns`
             parameter's type.
    When:    _Hierarchy.__init__ and _stamp, rendering a method's symbol.
    Expects: m: an IrMethod, IrMethodSig or other node with `return_type` and
             `extra_returns`.
    Returns: a tuple whose first item is `m.return_type`, which may be None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (m.return_type,) + tuple(p.type for p in (m.extra_returns or ()))


def _callee_symbol(mid, defining=None):
    """Does:    gives a MethodId the symbol of the method it names.
    When:    _stamp, on each IrCall's callee (with _Hierarchy.defining) and on an
             IrSuperInit's target (without).
    Expects: mid: a MethodId, or None. defining: a callable taking the MethodId and answering
             (defining TypeId, that definition's symbol or None), or None to name `mid.owner`
             itself.
    Returns: a copy of `mid` carrying `symbol`: the defining method's own stamped symbol when
             `defining` found exactly one, else one rendered by method_symbol from the defining
             owner and mid's name, params and returns.
    Mutates: nothing.
    Fails:   returns `mid` unchanged when it is None, when it names no declared owner (a
             FOREIGN bind or a free function: its name is the C symbol itself), when it
             already carries a symbol, and when its owner's module is `<template>`.
    Errors:  none of its own; whatever `defining` or method_symbol raises propagates.

    The symbol names the class that DEFINES the method. A call's `owner` is the
    receiver's static class, so `queue->append(v)` says Queue while `append` is
    Array's; `defining` walks EXTENDS from the receiver to the first class that
    declares that exact signature (own class first, so an override names itself).
    """
    if mid is None or mid.owner is None or getattr(mid, "symbol", None):
        return mid
    # A call through a type parameter (`a->isLessThan(b)` with `a: T` in a generic
    # body) names no defining class: which method it calls is decided per instance,
    # and the instance's own call carries that symbol. Rendered from the MethodId it
    # read `<template>:T.isLessThan(&T)->(void)`, a false return.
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
        """Does:    indexes every class, interface, namespace and struct of `modules` by owner
                 symbol, with the method symbols each declares.
        When:    stamp_symbols and stamp_dep_lens_closures, once per call, over the root module
                 and its dependencies.
        Expects: modules: IrModules, the root first; a module may lack any of its `classes`,
                 `interfaces`, `namespaces` or `structs` lists.
        Returns: nothing.
        Mutates: self.by_sym, {owner symbol: (declaration, {_unmarked key: [symbols]})} over the
                 classes, interfaces and namespaces, the first module to name an owner winning; a
                 method's own stamped symbol is kept, else one is rendered. self.structs, {owner
                 symbol: IrStruct} over the top-level structs and those nested in classes and
                 namespaces. self._drops, set empty: the cache has_drop and literal_init fill.
        Fails:   never.
        Errors:  none of its own; an error from method_symbol or type_owner_symbol propagates.
        """
        self.by_sym = {}
        self.structs = {}
        self._drops: dict = {}
        self._lambdas: dict = {}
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

    def next_lambda(self, owner):
        """Does:    hands out the next lambda index of a type.
        When:    _stamp, on reaching an IrLambda, before its children.
        Expects: owner: the enclosing type's TypeId, or None above every type.
        Returns: 0 for a type's first lambda, then 1, 2, ...: counted per concrete type (an
                 instance is its own type), in the order the walk reaches them.
        Mutates: self._lambdas, {owner symbol: lambdas counted}.
        Fails:   never.
        Errors:  none of its own; an error from type_owner_symbol propagates.
        """
        key = type_owner_symbol(owner) if owner is not None else ""
        n = self._lambdas.get(key, 0)
        self._lambdas[key] = n + 1
        return n

    def defining(self, mid):
        """Does:    finds the class that defines the method a MethodId names, walking EXTENDS
                 up from `mid.owner`.
        When:    _stamp, handed to _callee_symbol for each IrCall's callee.
        Expects: mid: a MethodId with an owner.
        Returns: (defining type's TypeId, that definition's symbol or None) for the first class
                 whose signatures hold mid's name and unmarked parameter types. The symbol is None
                 when two definitions share that key (they differ only in a parameter's mode).
        Mutates: nothing.
        Fails:   answers (mid.owner, None) when no class on the walk declares the signature, or
                 the owner is not indexed. The walk ends at a cycle, and at an `extends` held as
                 a tuple.
        Errors:  none of its own; an error from type_owner_symbol or type_symbol propagates.
        """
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
        """Does:    lists the symbols of method `name` on the nearest declaration that declares
                 one: the owner, then up its EXTENDS edges (a class's one parent, an interface's
                 parents in order), nearest first.
        When:    _stamp (an IrDuplicate's `clone`, an IrSynchronized's `acquire` and `release`)
                 and _op_index_symbol (`__op_index__`).
        Expects: owner_tid: a TypeId or declaration that type_owner_symbol accepts. name: the
                 method name. params: parameter types, to keep only the overload taking exactly
                 those, or None to keep every overload.
        Returns: the matching symbols of that nearest declaration; [] when none does. Two
                 parents at the same distance that both declare it answer with both, so a
                 caller wanting one symbol sees the ambiguity.
        Mutates: nothing.
        Fails:   returns [] when nothing reachable declares it and when the owner is not
                 indexed; a declaration reached twice (a diamond, a cycle) is searched once.
        Errors:  none of its own; an error from type_owner_symbol or type_symbol propagates.
        """
        seen: set = set()
        want = None if params is None else _unmarked(name, params)[1]
        # Breadth-first, one distance at a time. An interface's EXTENDS is a tuple:
        # `INTERFACE Shape EXTENDS Cloneable` inherits `Cloneable.clone`, which a
        # DUPLICATE of a Shape dispatches through (translate/REQUEST_synthesized_clone).
        level = [type_owner_symbol(owner_tid)]
        while level:
            hits: list = []
            parents: list = []
            for cur in level:
                if cur not in self.by_sym or cur in seen:
                    continue
                seen.add(cur)
                c, sigs = self.by_sym[cur]
                hits += [
                    sym
                    for (n, ps), syms in sigs.items()
                    if n == name and (want is None or ps == want)
                    for sym in syms
                    if sym not in hits
                ]
                ext = getattr(c, "extends", None)
                for e in ext if isinstance(ext, tuple) else (ext,) if ext is not None else ():
                    parents.append(type_owner_symbol(e))
            if hits:
                return hits
            level = parents
        return []

    def empty_init(self, decl):
        """Does:    finds the symbol of a class's no-argument INIT: the one that builds an
                 always-present field's empty value.
        When:    _stamp, on each always-present IrField.
        Expects: decl: the field type's TypeId.
        Returns: the INIT's stamped symbol, or one rendered by method_symbol when it has none;
                 None when the class is not in sight or declares no INIT without parameters.
        Mutates: self._drops[("empty_init", owner symbol)], caching the answer (None included).
        Fails:   returns None as above.
        Errors:  none of its own; an error from method_symbol or type_owner_symbol propagates.
        """
        key = ("empty_init", type_owner_symbol(decl))
        if key in self._drops:
            return self._drops[key]
        found = None
        hit = self.by_sym.get(key[1])
        if hit is not None:
            c = hit[0]
            for init in ([c.init] if getattr(c, "init", None) else []) + list(
                getattr(c, "extra_inits", ()) or ()
            ):
                if not init.params:
                    found = init.symbol or method_symbol(decl, "_init", (), ())
                    break
        self._drops[key] = found
        return found

    def decimal_init(self):
        """Does:    finds the symbol of `Decimal128`'s `INIT(int128 coeff, int32 exp)`: the one a
                 conversion INTO decimal128 builds its value with.
        When:    _stamp, on each IrConvert whose conv_fn is DECIMAL_PARSE_FN.
        Expects: nothing.
        Returns: the INIT's stamped symbol, or one rendered by method_symbol when it has none;
                 None when Decimal128 is not in sight or declares no such INIT.
        Mutates: self._drops["decimal_init"], caching the answer (None included).
        Fails:   returns None as above.
        Errors:  none of its own; an error from method_symbol propagates.
        """
        if "decimal_init" in self._drops:
            return self._drops["decimal_init"]
        found = None
        hit = self.by_sym.get(f"{KERNEL_MODULE}:Decimal128")
        if hit is not None:
            c = hit[0]
            for init in ([c.init] if getattr(c, "init", None) else []) + list(
                getattr(c, "extra_inits", ()) or ()
            ):
                ts = [p.type for p in init.params]
                names = [getattr(getattr(t, "decl", None), "name", None) for t in ts]
                if names == ["int128", "int32"]:
                    found = init.symbol or method_symbol(c.id, "_init", tuple(ts), ())
                    break
        self._drops["decimal_init"] = found
        return found

    def literal_init(self):
        """Does:    finds the symbol of `String`'s literal constructor, `INIT(char32[] origin,
                 int64 length)`: the one INIT taking an owned char32 array and an int64.
        When:    _stamp, on each IrStringLit whose type is the kernel's String.
        Expects: nothing.
        Returns: the INIT's stamped symbol, or one rendered by method_symbol when it has none;
                 None when String is not in sight (a module that never names the kernel) or
                 declares no such INIT.
        Mutates: self._drops["literal_init"], caching the answer (None included), so later calls
                 return it without searching.
        Fails:   returns None as above.
        Errors:  none of its own; an error from method_symbol propagates.
        """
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
        """Does:    decides whether a declared type owns a teardown. A heap CLASS always does; a
                 VALUE_CLASS or STRUCT does when one of its fields owns.
        When:    _type_facts (a type's `drop_symbol`) and _field_owns (a value-class or struct
                 field).
        Expects: decl: a TypeId or declaration that type_owner_symbol accepts.
        Returns: True or False.
        Mutates: self._drops[owner symbol], the cached verdict. It is set False before the fields
                 are walked, so a cycle owns nothing new.
        Fails:   answers False for a type it does not index, for an interface or namespace, and
                 for a type reached again through a cycle.
        Errors:  none of its own; an error from type_owner_symbol propagates.
        """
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
    """Does:    names a bare primitive type.
    When:    _Hierarchy.literal_init and _elem_name.
    Expects: t: a ResolvedType, or None.
    Returns: the primitive's declared name; None for None, for a non-PRIMITIVE kind, and for
             a type with no declaration.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    return (
        t.decl.name
        if t is not None and t.kind is TypeKind.PRIMITIVE and t.decl is not None
        else None
    )


def _elem_name(t):
    """Does:    names the primitive element type of an array type.
    When:    _Hierarchy.literal_init, testing a parameter for `char32[]`.
    Expects: t: a ResolvedType.
    Returns: the first type argument's primitive name; None when `t` has no type arguments
             or the first is not a primitive.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    inner = t.args[0] if getattr(t, "args", None) else None
    return _prim_name(inner)


def _unref(t):
    """Does:    strips the REFERENCE layers off a type.
    When:    _stamp (an IrDuplicate's operand, an IrSynchronized's mutex) and
             _op_index_symbol (the subscript's receiver).
    Expects: t: a ResolvedType, or None.
    Returns: the first non-REFERENCE type inside `t`; `t` itself when it is not a reference.
    Mutates: nothing.
    Fails:   returns None for None and for a REFERENCE with no type argument.
    Errors:  never.
    """
    while t is not None and t.kind is TypeKind.REFERENCE:
        t = t.args[0] if t.args else None
    return t


def _field_owns(f, h) -> bool:
    """Does:    decides whether a field owns what it holds: not a REFERENCE field, not a
             CONSTANT, and either an owning handle or a value class / struct that itself has
             a drop.
    When:    _Hierarchy.has_drop, over a value class's or struct's fields.
    Expects: f: an IrField. h: the _Hierarchy, for the nested has_drop question.
    Returns: True or False.
    Mutates: h._drops, through has_drop's cache.
    Fails:   never.
    Errors:  none of its own; an error from is_owning_handle or has_drop propagates.
    """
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
    """Does:    names the primitive whose backing class is this kernel class (`Number` ->
             number).
    When:    _type_facts, for each IrClass's `backs`.
    Expects: cid: the class's TypeId.
    Returns: the primitive's name; None when `cid` is not in the kernel module or backs no
             primitive.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  never.
    """
    if getattr(cid, "module", None) != KERNEL_MODULE:
        return None
    for p in primitives.PRIMITIVES:
        if getattr(p, "backing_class", None) == cid.name:
            return p.name
    return None


def _type_facts(node, h) -> dict:
    """Does:    computes the type-level stamps of a class, struct or interface.
    When:    _stamp, on each IrClass, IrStruct and IrInterface.
    Expects: node: the IrClass, IrStruct or IrInterface. h: the _Hierarchy.
    Returns: the fields to replace, as a dict. An interface: `symbol`, `type_hash`,
             `lens_closure` and the display names. A class: `symbol`, `drop_symbol` (None when
             it owns no teardown), `cleanup_symbol`, `cleanup_chain`, `type_hash`, `backs`,
             `lens_closure` and the display names.
             A struct: `symbol` and `drop_symbol` only.
    Mutates: h._drops, through has_drop's cache.
    Fails:   never.
    Errors:  none of its own; an error from a symbol or name helper propagates.
    """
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
        out["cleanup_symbol"] = _cleanup_symbol(node)
        out["cleanup_chain"] = _cleanup_chain(node, h)
        out["type_hash"] = type_name_hash(node.id)
        out["backs"] = _backs(node.id)
        out["lens_closure"] = _lens_closure(node, h)
        out.update(_display_names(sym))
    return out


def _cleanup_symbol(node) -> str | None:
    """Does:    names a class's own CLEANUP body as a function on `self`.
    When:    _type_facts, for each IrClass; _cleanup_chain, for each class of the chain.
    Expects: node: an IrClass.
    Returns: `<class symbol>._cleanup(void)->(void)`; None when the class declares no CLEANUP.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  none of its own; an error from method_symbol propagates.
    """
    return method_symbol(node.id, "_cleanup", (), ()) if node.cleanup else None


def _cleanup_chain(node, h) -> tuple[str, ...]:
    """Does:    lists the CLEANUP symbols of a class's EXTENDS chain, most-derived first: the
             order its teardown runs them.
    When:    _type_facts, for each IrClass.
    Expects: node: an IrClass whose `extends_resolved` is stamped. h: the _Hierarchy.
    Returns: one symbol per class of the chain that declares a CLEANUP, `node` first; () when
             none does.
    Mutates: nothing.
    Fails:   the walk stops 64 levels deep, or at a parent the hierarchy does not index.
    Errors:  none of its own; an error from method_symbol propagates.
    """
    out: list[str] = []
    k = node
    for _ in range(64):
        if not isinstance(k, ir.IrClass):
            break
        sym = _cleanup_symbol(k)
        if sym is not None:
            out.append(sym)
        parents = k.extends_resolved or ()
        k = _edge_decl(parents[0], h) if parents else None
    return tuple(out)


def _display_names(sym: str) -> dict:
    """Does:    renders the type's display names, short and qualified, as IDENTITY names it:
             the descriptor's display names.
    When:    _type_facts, for each class and interface.
    Expects: sym: the type's owner symbol. A template instance's symbol arrives as its
             `_EV_I…` identifier (not `_EV_IN…`) and is decoded first.
    Returns: {"display_name": the short name, "display_fullname": the qualified name}.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from symbol_of_identifier or written_type propagates.
    """
    from compiler.common.instance_names import symbol_of_identifier, written_type

    if sym.startswith("_EV_I") and not sym.startswith("_EV_IN"):
        sym = symbol_of_identifier(sym)
    return {
        "display_name": written_type(sym, qualified=False),
        "display_fullname": written_type(sym),
    }


def _edge_decl(rt, h):
    """Does:    finds the IrClass / IrInterface a supertype edge names, from this module or a
             dependency: by its full symbol (an instance, `ENVZN:Iterator[ENVZN:Path]`), else
             by its declaration (a template's own edge, `Hasher[K]` -> `ENVZN:Hasher`).
    When:    _lens_closure's add_iface and walk, following an edge.
    Expects: rt: the edge's ResolvedType, or None. h: the _Hierarchy.
    Returns: the declaration; None when `rt` is None, has no declaration, or names a type the
             hierarchy does not index.
    Mutates: nothing.
    Fails:   returns None as above.
    Errors:  none of its own; an error from type_symbol or type_owner_symbol propagates.
    """
    if rt is None or rt.decl is None:
        return None
    hit = h.by_sym.get(type_symbol(rt)) or h.by_sym.get(type_owner_symbol(rt.decl))
    return hit[0] if hit is not None else None


def _lens_closure(node, h) -> tuple:
    """Does:    lists every interface `node` has transitively: its own IMPLEMENTS (a class) or
             parents (an interface), each followed depth-first by that interface's parents,
             then (a class) its EXTENDS parent's closure. Each appears once by type symbol, in
             that order. The EvType lens list.
    When:    _type_facts, for each class and interface of the module; stamp_dep_lens_closures,
             for those of the dependencies.
    Expects: node: an IrClass or IrInterface. h: the _Hierarchy.
    Returns: a tuple of interface ResolvedTypes; () when it has none.
    Mutates: nothing.
    Fails:   the walk stops 64 levels deep, leaving any deeper interface out; a parent the
             hierarchy does not index contributes its edge but not its own parents.
    Errors:  none of its own; an error from type_symbol propagates.
    """
    out: list = []
    seen: set = set()

    def add_iface(rt, depth):
        """Does:    appends one interface to the closure, then its parents, depth-first.
        When:    walk, for a class's IMPLEMENTS and an interface's parents; itself, for each
                 parent.
        Expects: rt: the interface edge's ResolvedType. depth: the nesting depth so far.
        Returns: nothing.
        Mutates: `out` and `seen` of the enclosing _lens_closure.
        Fails:   does nothing when the interface is already in the closure or `depth` passes 64.
        Errors:  none of its own; an error from type_symbol propagates.
        """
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
        """Does:    adds a declaration's interfaces to the closure: an interface's parents; a
                 class's IMPLEMENTS, then its EXTENDS parents' closures.
        When:    _lens_closure, on `node`; itself, for each EXTENDS parent class.
        Expects: n: an IrClass or IrInterface. depth: the nesting depth so far.
        Returns: nothing.
        Mutates: `out` and `seen` of the enclosing _lens_closure, through add_iface.
        Fails:   does nothing when `depth` passes 64; skips an EXTENDS parent that is not an
                 indexed IrClass.
        Errors:  none of its own; an error from add_iface propagates.
        """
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
    """Does:    builds the key a signature is matched by: the method name and its parameter
             types' symbols, comma-joined.
    When:    _Hierarchy.__init__ (indexing each declared method), defining and named.
    Expects: name: the method name. types: an iterable of parameter ResolvedTypes.
    Returns: (name, "<type symbol>,<type symbol>,..."); the second item is "" for no
             parameters.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from type_symbol propagates.
    """
    return (name, ",".join(type_symbol(t) for t in types))


# DEAD-CANDIDATE 2026-12-03 — _on_native_array has no caller in compiler/, evc or tests: every
# array is NativeArray[T] / NativeNdArray[T], so a call on one names that class's method. The
# _ARRAY_KINDS cache was read only by it. Remove after a clean full run:
# _ARRAY_KINDS = None
#
#
# def _on_native_array(call) -> bool:
#     """Does:    tests whether a call is on native array storage (`.data->length()`): an array
#              intrinsic, which no Envzn method defines, so it has no method symbol.
#     When:    no caller in compiler/ or evc.
#     Expects: call: an IrCall.
#     Returns: True when the receiver's type, REFERENCE layers stripped, is an array kind;
#              False otherwise, including a call with no receiver.
#     Mutates: the module global _ARRAY_KINDS, filled on the first call.
#     Fails:   never.
#     Errors:  never.
#
#     (Its MethodId names the ELEMENT class as owner, which is why it must be excluded
#     by receiver.)
#     """
#     global _ARRAY_KINDS
#     if _ARRAY_KINDS is None:
#         from compiler.common.resolved_type import TypeKind
#
#         _ARRAY_KINDS = (
#             TypeKind.ARRAY,
#             TypeKind.FIXED_ARRAY,
#             TypeKind.SSO_ARRAY,
#             TypeKind.NDARRAY,
#             TypeKind.FIXED_NDARRAY,
#         )
#     t = getattr(getattr(call, "recv", None), "type", None)
#     while t is not None and getattr(t, "kind", None) is not None and t.kind.name == "REFERENCE":
#         t = t.args[0] if t.args else None
#     return t is not None and t.kind in _ARRAY_KINDS


def _stamp(node, owner, h):
    """Does:    stamps one node and its subtree with every symbol fact this pass owns.
    When:    stamp_symbols, on each node child of the root; itself, on each child node.
    Expects: node: an IR node. owner: the TypeId of the enclosing class, interface,
             namespace, conversions host or struct, or None above them. h: the _Hierarchy.
    Returns: a copy carrying the new stamps and stamped children; `node` itself when nothing
             changed. It stamps a method's and an INIT's `symbol`, a call's callee, a CREATE's
             or PANIC's `init_symbol`, a String literal's `init_symbol`, a CLASS or String
             subscript's `symbol`, a DUPLICATE's `clone_symbol`, a SYNCHRONIZED's acquire and
             release symbols, a SUPER INIT's target, a conversion INTO decimal128's
             `parts_symbol` and `init_symbol`, a lambda's `symbol`, and _type_facts on each
             type.
    Mutates: h._drops, through has_drop's cache; h._lambdas, through next_lambda.
    Fails:   leaves a stamp off when its source is absent or ambiguous: no unique `clone`,
             `acquire`/`release` or `__op_index__`, no String literal INIT, a CREATE with no
             `init_params`, a method or INIT with no enclosing owner, or a decimal parts helper
             or Decimal128 INIT out of sight or not unique.
    Errors:  none of its own; an error from a symbol helper propagates.
    """
    if isinstance(node, _OWNERS):
        owner = getattr(node, "id", owner)
    changes = {}
    # A lambda's index is taken BEFORE its children are walked, so an outer lambda
    # is numbered ahead of the lambdas inside it (pre-order).
    lambda_index = h.next_lambda(owner) if isinstance(node, ir.IrLambda) else None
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
    elif isinstance(node, ir.IrCall):
        c = _callee_symbol(node.callee, h.defining)
        if c is not node.callee:
            changes["callee"] = c
    elif isinstance(node, (ir.IrCreate, ir.IrPanic)) and node.init_params is not None:
        changes["init_symbol"] = method_symbol(node.cls, "_init", node.init_params, ())
    elif isinstance(node, ir.IrField) and _always_present(node):
        sym = h.empty_init(node.type.decl)
        if sym is not None:
            changes["empty_init"] = sym
    elif isinstance(node, ir.IrStringLit) and _is_string(node.type):
        sym = h.literal_init()
        if sym is not None:
            changes["init_symbol"] = sym
    elif isinstance(node, ir.IrConvert) and node.conv_fn == DECIMAL_PARSE_FN:
        host, _, member = node.conv_ns.rpartition("::")
        hit = h.by_sym.get(f"{node.conv_module}:{host}")
        helpers = h.named(hit[0].id, member) if hit is not None else []
        if len(helpers) == 1:
            changes["parts_symbol"] = helpers[0]
        sym = h.decimal_init()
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
    elif lambda_index is not None and owner is not None and node.symbol is None:
        changes["symbol"] = method_symbol(
            owner,
            f"_lambda{lambda_index}",
            tuple(p.type for p in node.param_types),
            (node.return_type,),
        )
    return dc.replace(node, **changes) if changes else node


def _always_present(f) -> bool:
    """Does:    tests whether a field is always present: an owning field of a bare kernel
             member of GROUP Text (I.E(e.i)), read as its empty value until assigned.
    When:    _stamp, on each IrField.
    Expects: f: an IrField.
    Returns: True for a non-REFERENCE field whose type is a non-parametric, non-REFERENCE kernel
             CLASS named in primitives.always_present_type_names(); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    t = f.type
    return bool(
        f.ref_shape is ir.RefShape.NONE
        and t is not None
        and t.kind is TypeKind.CLASS
        and t.ref_shape is ir.RefShape.NONE
        and not t.args
        and t.decl is not None
        and t.decl.module == KERNEL_MODULE
        and t.decl.name in primitives.always_present_type_names()
    )


def _is_string(t) -> bool:
    """Does:    tests whether a type is the kernel's String.
    When:    _stamp, on each IrStringLit.
    Expects: t: a ResolvedType, or None.
    Returns: True when its declaration is `String` in the kernel module; False otherwise,
             including None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return (
        t is not None
        and t.decl is not None
        and t.decl.name == "String"
        and t.decl.module == KERNEL_MODULE
    )


def _op_index_symbol(node, h):
    """Does:    finds the `__op_index__` the receiver's class declares: the only one, or the
             one whose parameter is the index's type (an overload by key type).
    When:    _stamp, on each IrIndex whose container is OP_INDEX or STRING.
    Expects: node: the IrIndex. h: the _Hierarchy.
    Returns: that method's symbol.
    Mutates: nothing.
    Fails:   returns None when the receiver's type or declaration is unknown, when the class
             declares no `__op_index__`, and when the overloads do not single one out.
    Errors:  none of its own; an error from _Hierarchy.named propagates.
    """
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
    """Does:    stamps the method SYMBOL on every definition and every call site in `root`, and
             the type facts on every class, struct and interface.
    When:    build_ir's driver, after stamp_param_slots and every pass that builds a call or
             settles a callee, and before stamp_dep_lens_closures.
    Expects: root: the module's IrModule. deps: the dependency IrModules, read only to find
             where an inherited method lives: a dependency method stamped by its own build
             gives its symbol whole; one with no symbol has one rendered for the lookup.
    Returns: a copy of `root` with its stamped children; `root` itself when nothing changed.
    Mutates: nothing.
    Fails:   never; a stamp whose source is ambiguous is left off (see _stamp).
    Errors:  none of its own; an error from a symbol helper propagates.
    """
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
    """Does:    fills the lens list on every class and interface of `deps` that has none.
    When:    build_ir's driver, right after stamp_symbols.
    Expects: root: the module's IrModule, indexed so a dependency's edge can name it. deps:
             the dependency IrModules, or None.
    Returns: a tuple of copies of `deps`, in order, each with its classes and interfaces
             replaced; a class or interface already carrying `lens_closure` is kept as is.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error from _lens_closure propagates.

    A dependency lowered from its program here (not read from its `.evir`) carries no
    stamps, and the emitter's flat base list reads a parent's closure to leave out the
    interfaces the parent already carries (flat lenses).
    """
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
