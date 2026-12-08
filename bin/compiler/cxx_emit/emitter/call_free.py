# compiler/cxx_emit/emitter/call_free.py — CallFreeMixin: a call of a class method,
# spelled as the C call it lowers to.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# LENS_LOWERING_DESIGN.md §2.7, Phase 3 step 5. A class method is a free function
# whose first parameter is `self` (decl_method), so a call of one is
# `_EV_F<class>_<m>_<hash>(self, args)`. Which function a call reaches is the
# call rule (Brian, 2026-11-10, "re-emit, self-calls dispatch"): a method the
# object's class decides (`evir/lens.is_dispatched`) goes to its dispatcher, any
# other straight to the function. The overload was resolved upstream
# (`IrCall.callee`, a full MethodId); this finds the declaration it names.
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.method_symbol import type_owner_symbol, type_symbol
from compiler.common.resolved_type import TypeId, TypeKind
from compiler.evir import nodes as ir
from compiler.evir.flatten import has_free_functions
from compiler.cxx_emit.emitter import dispatch


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


def _params_key(params) -> tuple:
    return tuple(type_symbol(getattr(p, "type", p)) for p in params)


class CallFreeMixin(_MixinBase):
    # ── the qualified door: every lookup below names a type by its identity ──
    # Two modules may each declare a `TextColumn` (Data, mda); a bare name cannot
    # tell them apart, so every lookup here resolves a type by its §9 symbol
    # (`Data:TextColumn`), the key `flat_plan` walks (Brian, 2026-11-11).

    def _type_node(self, key):
        """The class or interface `key` names: a declaration, a TypeId, or a
        `<module>:<name>` symbol. Never a bare name."""
        if key is None:
            return None
        if isinstance(key, (ir.IrClass, ir.IrInterface)):
            return key
        if isinstance(key, TypeId):
            for sym in self._tid_keys(key):
                node = self._class_by_symbol.get(sym) or self._iface_by_symbol.get(sym)
                if node is not None:
                    return node
            return None
        assert ":" in key, f"a type lookup by bare name ({key!r}); qualify it"
        return self._class_by_symbol.get(key) or self._iface_by_symbol.get(key)

    def _tid_keys(self, tid) -> tuple:
        """The symbols a TypeId may be indexed under: its §9 symbol, its
        `<module>:<identifier>` (a renamed instance view), and, for an owner a call
        spells module-qualified (`Json::Codec`, gh #147), `Json:Codec`."""
        keys = [type_owner_symbol(tid), f"{tid.module}:{tid.name}"]
        head, sep, last = tid.name.rpartition("::")
        if sep and head in self._module_names:
            keys.append(f"{head}:{last}")
        return tuple(keys)

    def _owner_symbol_of(self, tid) -> str:
        """The symbol `_method_params` holds a TypeId's methods under."""
        node = self._type_node(tid)
        if node is not None:
            return self._qual(node)
        keys = self._tid_keys(tid)
        return next((k for k in keys if k in self._param_owners), keys[0])

    def _class_node(self, key):
        node = self._type_node(key)
        return node if isinstance(node, ir.IrClass) else None

    def _iface_node(self, key):
        node = self._type_node(key)
        return node if isinstance(node, ir.IrInterface) else None

    @staticmethod
    def _qual(node) -> str:
        return getattr(node, "symbol", None) or type_owner_symbol(node.id)

    def _parent_node(self, c):
        """`c`'s EXTENDS parent, by the edge's own symbol (as `flat_plan` walks it:
        `extends_resolved` is the structured edge, never the fused `extends`)."""
        er = c.extends_resolved
        return self._class_by_symbol.get(type_symbol(er[0])) if er else None

    def _iface_parents_of(self, node) -> list:
        return [
            p
            for p in (
                self._iface_node(edge.decl)
                for edge in node.extends_resolved or ()
                if edge.decl is not None
            )
            if p is not None
        ]

    # DEAD-CANDIDATE 2026-11-11 — the decision moved upstream to
    # evir/flatten.has_free_functions (emitter-purity gate, Brian chose option a);
    # remove after a clean full-suite run.
    # def _has_free_functions(self, c) -> bool:
    #     """Does class `c` lower its methods to free functions? Every class does but
    #     a C++ template (its members instantiate lazily) and a SINGLETON (until its
    #     instance is an explicit global, worklist S1)."""
    #     return isinstance(c, ir.IrClass) and not c.type_params

    def _class_method_target(self, e, start=None):
        """(declaring IrClass, IrMethod) of the class method `e` calls, or None
        when the callee is not a class method this module can see. The search
        starts at the callee's owner (else `start`) and climbs the EXTENDS chain:
        an inherited method is declared above the class it is called on."""
        c = self._class_node(e.callee.owner if e.callee.owner is not None else start)
        want = _params_key(e.callee.params)
        seen: set = set()
        while c is not None and self._qual(c) not in seen:
            seen.add(self._qual(c))
            hits = [m for m in c.methods if m.name == e.callee.name]
            exact = [m for m in hits if _params_key(m.params) == want]
            if exact:
                return c, exact[0]
            if len(hits) == 1 and len(hits[0].params) == len(e.args):
                return c, hits[0]
            c = self._parent_node(c)
        return None

    def _extends_or_is(self, sub, sup) -> bool:
        """Is `sup` `sub` or on its EXTENDS chain?"""
        seen: set = set()
        want = self._qual(sup)
        c = sub
        while c is not None and self._qual(c) not in seen:
            if self._qual(c) == want:
                return True
            seen.add(self._qual(c))
            c = self._parent_node(c)
        return False

    def _slot_callee(self, c, m, host=None) -> "str | None":
        """The function a call of `m` (declared on `c`) reaches on a receiver whose
        static class is `host` (default `c`): its dispatcher when the object's class
        decides it, else `host`'s own copy of the slot (§2.4: every class holds every
        slot of its chain)."""
        if dispatch.is_dispatched(m, c) and not c.is_final:
            if getattr(m, "is_mirror_accessor", False):
                return None  # a dispatched mirror: its two dispatchers, by form (5d)
            return dispatch.dispatcher_name(
                dispatch.owner_symbol(c), m.name, dispatch.method_sym(m, c)
            )
        if m.is_abstract:
            return None
        return dispatch.function_name(dispatch.owner_symbol(host or c), m)

    def _free_callee(self, e, start=None) -> "str | None":
        """The function a call of a class method reaches: the method's dispatcher
        when the object's class decides it, else the method's own free function.
        None when the call is not one (the caller keeps its member spelling)."""
        hit = self._class_method_target(e, start)
        if hit is None:
            return None
        c, m = hit
        host = self._class_node(start)
        # The host holds the slot only if `c` is on its EXTENDS chain; a receiver
        # narrowed by `WHEN x IS C` keeps its lens type while the call resolved on C.
        if host is None or not has_free_functions(host) or not self._extends_or_is(host, c):
            host = c
        if not has_free_functions(c):
            return None
        return self._slot_callee(c, m, host)

    def _free_call(self, fn: str, recv: str, args: str) -> str:
        return f"{fn}({recv}{', ' + args if args else ''})"

    def _free_recv(self, recv_str: str) -> str:
        """The `self` argument for a receiver expression (`_ev_self`, EV_handles.hpp)."""
        return f"_ev_self({recv_str})"

    def _is_class_receiver(self, recv) -> bool:
        t = getattr(recv, "type", None)
        if t is not None and t.kind is TypeKind.REFERENCE:
            t = t.inner
        # A `T[]` / `T[N]` is the NativeArray instance it lowers to: its methods are
        # that class's, free functions like any other.
        # A value-class-backed primitive (`number`, `complex`, `decimal128`) is its
        # backing class (I.D.i(g)).
        if t is not None and t.kind is TypeKind.PRIMITIVE:
            return getattr(t, "backing", None) is not None
        return t is not None and t.kind in (
            TypeKind.CLASS,
            TypeKind.VALUE_CLASS,
            TypeKind.ARRAY,
            TypeKind.SSO_ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.NDARRAY,
        )

    def _narrowed_bound(self, recv) -> "TypeId | None":
        """The class or interface a `WHEN x IS / IMPLEMENTS C` arm narrowed `recv`
        to (its TypeId), when `recv` is that arm's subject."""
        name = getattr(recv, "name", None)
        return self._when_bound_ids.get(name) if name else None

    def _receiver_class_start(self, recv) -> "TypeId | None":
        t = recv.type.inner if recv.type.kind is TypeKind.REFERENCE else recv.type
        if t.kind is TypeKind.PRIMITIVE and getattr(t, "backing", None) is not None:
            return t.backing
        return t.decl if getattr(t, "decl", None) is not None else None

    def _method_by_name(self, type_key, mname: str, nargs: int):
        """(declaring node, IrMethod) for the nearest `mname` of arity `nargs` on a
        class's EXTENDS chain or an interface's ancestors, else None. `type_key`
        is anything `_type_node` takes."""
        start = self._type_node(type_key)
        if isinstance(start, ir.IrClass):
            seen: set = set()
            c = start
            while c is not None and self._qual(c) not in seen:
                seen.add(self._qual(c))
                hits = [m for m in c.methods if m.name == mname and len(m.params) == nargs]
                if len(hits) == 1:
                    return c, hits[0]
                c = self._parent_node(c)
            return None
        queue = [start] if isinstance(start, ir.IrInterface) else []
        seen_i: set = set()
        while queue:
            node = queue.pop(0)
            if self._qual(node) in seen_i:
                continue
            seen_i.add(self._qual(node))
            ihits = [m for m in node.methods if m.name == mname and len(m.params) == nargs]
            if len(ihits) == 1:
                return node, ihits[0]
            queue.extend(self._iface_parents_of(node))
        return None

    def _call_by_name(
        self, type_key, mname: str, recv: str, sep: str, args: str, nargs: int
    ) -> str:
        """A call the emitter spells by name, on a receiver of class or interface
        `type_key`, as the function it lowers to (Phase 3)."""
        iface = self._iface_node(type_key)
        if iface is not None:
            hit = self._method_by_name(iface, mname, nargs)
            if hit is not None and not iface.type_params:
                node, m = hit
                if getattr(m, "is_mirror_accessor", False):
                    fn = dispatch.function_name(dispatch.owner_symbol(iface), m)
                else:
                    fn = dispatch.dispatcher_name(
                        dispatch.owner_symbol(node), m.name, dispatch.method_sym(m, node)
                    )
                return self._free_call(fn, self._free_recv(recv), args)
            return f"{recv}{sep}{mname}({args})"
        return self._named_member_call(type_key, mname, recv, sep, args, nargs)

    def _named_member_call(
        self, cls_key, mname: str, recv: str, sep: str, args: str, nargs: int
    ) -> str:
        """A call the emitter spells by name (`OPERATOR []` as `__op_index__`, a
        bounds-checked `subscript`), as the function it lowers to. The method is the
        nearest of that name and arity up the class's EXTENDS chain."""
        host = self._class_node(cls_key)
        hit = self._method_by_name(host, mname, nargs) if host is not None else None
        if hit is not None and has_free_functions(hit[0]):
            fn = self._slot_callee(hit[0], hit[1], host)
            if fn is not None:
                return self._free_call(fn, self._free_recv(recv), args)
        return f"{recv}{sep}{mname}({args})"

    def _iface_call(self, e, recv_str: str, args: str) -> "str | None":
        """A call through an interface lens: its dispatcher (the nearest interface
        declaring the method, as the interface's own declaration names it), a
        mirror's overload pair, or `ev_clone` for a clone. None when no interface
        this module can see declares it."""
        t = e.recv.type.inner if e.recv.type.kind is TypeKind.REFERENCE else e.recv.type
        # Where the method lives, nearest first: the interface a `WHEN x IMPLEMENTS
        # I` arm narrowed the receiver to (the receiver keeps its own static type),
        # the receiver's interface, the callee's owner.
        cands = [
            self._iface_node(self._narrowed_bound(e.recv)),
            self._iface_node(t.decl)
            if t.kind is TypeKind.INTERFACE and getattr(t, "decl", None)
            else None,
            self._iface_node(e.callee.owner),
        ]
        for static in cands:
            if static is None or static.type_params:
                continue
            got = self._iface_call_on(static, e, recv_str, args)
            if got is not None:
                return got
        return None

    def _iface_call_on(self, static, e, recv_str: str, args: str) -> "str | None":
        if e.callee.name == "clone" and not e.args:
            return f"ev_clone({self._free_recv(recv_str)})"
        want = _params_key(e.callee.params)
        queue = [static]
        seen: set = set()
        while queue:
            node = queue.pop(0)
            if self._qual(node) in seen:
                continue
            seen.add(self._qual(node))
            hits = [m for m in node.methods if m.name == e.callee.name]
            hit = next((m for m in hits if _params_key(m.params) == want), None)
            if hit is None and len(hits) == 1 and len(hits[0].params) == len(e.args):
                hit = hits[0]
            if hit is not None:
                if getattr(hit, "is_mirror_accessor", False):
                    fn = dispatch.function_name(dispatch.owner_symbol(static), hit)
                else:
                    fn = dispatch.dispatcher_name(
                        dispatch.owner_symbol(node), hit.name, dispatch.method_sym(hit, node)
                    )
                return self._free_call(fn, self._free_recv(recv_str), args)
            queue.extend(self._iface_parents_of(node))
        return None

    def _narrowed_arg_widens(self, slot_t, arg) -> bool:
        """Is `arg` the subject of a runtime `WHEN x IS C` arm, passed to a lens
        slot other than C? Its IR type is still the lens it was narrowed from, but
        inside the arm it is spelled as the narrowed `C*` (`_ev_narrow_x`), so the
        widening back to a lens must be stated like any other (X25)."""
        name = getattr(arg, "name", None)
        if not isinstance(name, str) or not self._inline_renames.get(name, "").startswith(
            "_ev_narrow_"
        ):
            return False
        bound = self._class_node(self._narrowed_bound(arg))
        st = slot_t
        while st is not None and st.kind is TypeKind.REFERENCE:
            st = st.inner
        if bound is None or st is None or st.decl is None:
            return False
        return st.kind in (TypeKind.INTERFACE, TypeKind.CLASS) and st.decl != bound.id

    def _lens_widens(self, slot_t, value_t) -> bool:
        """Does binding a value of `value_t` to a pointer slot of `slot_t` widen a
        class into one of its lenses (an interface, a parent class)? C++ related
        those through bases; Phase 3 has none, so the bind names the conversion
        (`ENVZN::_ev_as_lens`): the object's own address, the widening the analyzer
        proved (X25)."""

        def referent(t):
            while t is not None and t.kind is TypeKind.REFERENCE:
                t = t.inner
            return t

        st, vt = referent(slot_t), referent(value_t)
        if st is None or vt is None or st.decl is None or vt.decl is None:
            return False
        if st.kind not in (TypeKind.INTERFACE, TypeKind.CLASS):
            return False
        return st.decl != vt.decl  # TypeIds: (name, module)
