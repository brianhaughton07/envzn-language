# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/call_free.py — CallFreeMixin: a call of a class method,
# spelled as the C call it lowers to.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A class method is a free function
# whose first parameter is `self` (decl_method), so a call of one is
# `_EV_F<class>_<m>_<hash>(self, args)`. Which function a call reaches is the
# call rule ("re-emit, self-calls dispatch"): a method the
# object's class decides (`evir/lens.is_dispatched`) goes to its dispatcher, any
# other straight to the function. The overload was resolved upstream
# (`IrCall.callee`, a full MethodId); this finds the declaration it names.
# ────────────────────────────────────────────────────────────────────────────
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
    """Does:    keys a parameter list by its types' symbols, to match an overload.
    When:    _class_method_target and _iface_call_on here, and inline._inline_target.
    Expects: params: a sequence of parameters (each with a `type`) or of ResolvedTypes.
    Returns: a tuple of type symbols, one per parameter; () for none.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return tuple(type_symbol(getattr(p, "type", p)) for p in params)


class CallFreeMixin(_MixinBase):
    # ── the qualified door: every lookup below names a type by its identity ──
    # Two modules may each declare a `TextColumn` (Data, mda); a bare name cannot
    # tell them apart, so every lookup here resolves a type by its symbol
    # (`Data:TextColumn`), the key `flat_plan` walks.

    def _type_node(self, key):
        """Does:    finds the class or interface `key` names. Never by a bare name.
        When:    _class_node, _iface_node, _owner_symbol_of and _method_by_name.
        Expects: key: a declaration, a TypeId, a `<module>:<name>` symbol, or None.
        Returns: the IrClass or IrInterface; a declaration comes back as itself; None for None
                 or for a key no class or interface of this build is indexed under. A TypeId is
                 tried under each of its _tid_keys.
        Mutates: nothing.
        Fails:   returns None when nothing matches.
        Errors:  AssertionError when `key` is a bare name with no `:`: a compiler bug, never a
                 user error.
        """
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
        """Does:    lists the symbols a TypeId may be indexed under.
        When:    _type_node and _owner_symbol_of.
        Expects: tid: a TypeId.
        Returns: its symbol and its `<module>:<identifier>` (a renamed instance view), then,
                 for an owner a call spells module-qualified (`Json::Codec`) whose head
                 names a module of this build, `Json:Codec`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        keys = [type_owner_symbol(tid), f"{tid.module}:{tid.name}"]
        head, sep, last = tid.name.rpartition("::")
        if sep and head in self._module_names:
            keys.append(f"{head}:{last}")
        return tuple(keys)

    def _owner_symbol_of(self, tid) -> str:
        """Does:    names the symbol `_method_params` holds a TypeId's methods under.
        When:    _call_owner_class (call_core).
        Expects: tid: a TypeId.
        Returns: the declaration's own symbol when this build has it; else the first of its
                 _tid_keys that `_param_owners` holds, else its symbol.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        node = self._type_node(tid)
        if node is not None:
            return self._qual(node)
        keys = self._tid_keys(tid)
        return next((k for k in keys if k in self._param_owners), keys[0])

    def _class_node(self, key):
        """Does:    finds the class `key` names.
        When:    _emit_call_raw_nonforeign, _value_class_has_lens, and this mixin's call lookups
                 (_class_method_target, _free_callee, _named_member_call, _narrowed_arg_widens).
        Expects: key: anything _type_node takes.
        Returns: the IrClass; None when `key` names an interface or nothing.
        Mutates: nothing.
        Fails:   returns None when `key` names no class.
        Errors:  AssertionError from _type_node on a bare name: a compiler bug, never a user error.
        """
        node = self._type_node(key)
        return node if isinstance(node, ir.IrClass) else None

    def _iface_node(self, key):
        """Does:    finds the interface `key` names.
        When:    _emit_call_raw_nonforeign, _interface_ancestors, and this mixin's interface
                 lookups (_call_by_name, _iface_call, _iface_parents_of).
        Expects: key: anything _type_node takes.
        Returns: the IrInterface; None when `key` names a class or nothing.
        Mutates: nothing.
        Fails:   returns None when `key` names no interface.
        Errors:  AssertionError from _type_node on a bare name: a compiler bug, never a user error.
        """
        node = self._type_node(key)
        return node if isinstance(node, ir.IrInterface) else None

    @staticmethod
    def _qual(node) -> str:
        """Does:    names a class or interface by its qualified symbol.
        When:    every chain walk here, as its visited-set key, and _callee_method,
                 _call_owner_class and _nested_type_names.
        Expects: node: an IrClass or IrInterface.
        Returns: the node's `symbol` when it has one, else its id's owner symbol.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return getattr(node, "symbol", None) or type_owner_symbol(node.id)

    def _parent_node(self, c):
        """Does:    finds `c`'s EXTENDS parent by the edge's own symbol, as `flat_plan` walks it:
                 `extends_resolved` is the structured edge, never the fused `extends`.
        When:    the EXTENDS-chain walks here, and _callee_method, _class_bases and
                 _nested_type_names.
        Expects: c: an IrClass.
        Returns: the parent IrClass; None when `c` extends nothing or its parent is not a
                 class this build indexes.
        Mutates: nothing.
        Fails:   returns None when the parent is not found.
        Errors:  never.
        """
        er = c.extends_resolved
        return self._class_by_symbol.get(type_symbol(er[0])) if er else None

    def _iface_parents_of(self, node) -> list:
        """Does:    lists the interfaces an interface EXTENDS directly.
        When:    the breadth-first interface walks in _method_by_name and _iface_call_on, and
                 _callee_method.
        Expects: node: an IrInterface.
        Returns: the parent IrInterfaces in edge order; an edge with no declaration, or one
                 that names no interface of this build, is left out.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [
            p
            for p in (
                self._iface_node(edge.decl)
                for edge in node.extends_resolved or ()
                if edge.decl is not None
            )
            if p is not None
        ]

    def _class_method_target(self, e, start=None):
        """Does:    finds the class method a call names, and the class that declares it.
        When:    _free_callee and _emit_call_raw_nonforeign.
        Expects: e: an IrCall whose callee is a resolved MethodId. start: the class the search
                 starts at when the callee has no owner, or None.
        Returns: `(declaring IrClass, IrMethod)`; None when the callee is not a class method
                 this module can see. The search starts at the callee's owner (else `start`)
                 and climbs the EXTENDS chain, since an inherited method is declared above the
                 class it is called on. At each class an exact parameter-type match wins, else
                 the only method of that name when its arity matches the call's.
        Mutates: nothing.
        Fails:   returns None when no class on the chain declares it.
        Errors:  never.
        """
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
        """Does:    tests whether `sup` is `sub` or on its EXTENDS chain.
        When:    _free_callee, deciding whether the receiver's class holds the method's slot.
        Expects: sub: an IrClass. sup: an IrClass.
        Returns: True when it is, else False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
        """Does:    names the function a call of `m` (declared on `c`) reaches on a receiver whose
                 static class is `host`.
        When:    _free_callee and _named_member_call, and decl_class (_clone_hook, and `sub`).
        Expects: c: the declaring IrClass. m: its IrMethod. host: the receiver's static class
                 (default `c`).
        Returns: the method's dispatcher when the object's class decides it and `c` is not
                 FINAL; else `host`'s own copy of the slot (every class holds every slot
                 of its chain). None for a dispatched mirror accessor (its two dispatchers are
                 chosen by form, 5d) and for an ABSTRACT method that is not dispatched.
        Mutates: nothing.
        Fails:   returns None in the two cases above.
        Errors:  never.
        """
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
        """Does:    names the function a call of a class method reaches: the method's dispatcher
                 when the object's class decides it, else the method's own free function.
        When:    _emit_call_raw_nonforeign (each call form) and _emit_pipe_call.
        Expects: e: an IrCall. start: the receiver's static class, or None.
        Returns: the function's name; None when the call is not one (the caller keeps its
                 member spelling), or when the declaring class has no free functions.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.

        The host holds the slot only if the declaring class is on its EXTENDS chain; a receiver
        narrowed by `WHEN x IS C` keeps its lens type while the call resolved on C, so the
        declaring class stands in as host then.
        """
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
        """Does:    spells a call of a free function on a receiver: `fn(recv, args)`.
        When:    _emit_call_raw_nonforeign, _call_by_name, _named_member_call and _iface_call_on.
        Expects: fn: the function's name. recv: the `self` argument's C++ text. args: the other
                 arguments as one C++ text, or "".
        Returns: the call text, with no trailing comma when `args` is empty.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{fn}({recv}{', ' + args if args else ''})"

    def _free_recv(self, recv_str: str) -> str:
        """Does:    spells the `self` argument for a receiver expression (`_ev_self`,
                 EV_handles.hpp).
        When:    _emit_call_raw_nonforeign, _call_by_name, _named_member_call and _iface_call_on.
        Expects: recv_str: the receiver's C++ text.
        Returns: `_ev_self(<recv_str>)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"_ev_self({recv_str})"

    def _is_class_receiver(self, recv) -> bool:
        """Does:    tests whether a receiver's methods are a class's, and so free functions.
        When:    _emit_call_raw_nonforeign.
        Expects: recv: the receiver IR expression; one REFERENCE layer of its type is peeled.
        Returns: True for a CLASS or VALUE CLASS, for an array or N-D array (a `T[]` / `T[N]` is
                 the NativeArray instance it lowers to), and for a value-class-backed primitive
                 (`number`, `complex`, `decimal128`), which is its backing class (I.D.i(g));
                 False otherwise and when it has no type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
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
        """Does:    finds the class or interface a `WHEN x IS / IMPLEMENTS C` arm narrowed `recv`
                 to, when `recv` is that arm's subject.
        When:    _emit_call_raw_nonforeign, _iface_call and _narrowed_arg_widens.
        Expects: recv: an IR expression.
        Returns: the bound's TypeId from `_when_bound_ids`; None when `recv` has no name or is no
                 arm's subject.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
        name = getattr(recv, "name", None)
        return self._when_bound_ids.get(name) if name else None

    def _receiver_class_start(self, recv) -> "TypeId | None":
        """Does:    finds the declaration a receiver's method search starts at.
        When:    _e_IrCall, _emit_call_raw_nonforeign and _emit_set_op.
        Expects: recv: an IR expression with a type; one REFERENCE layer is peeled.
        Returns: the backing class's TypeId for a value-class-backed primitive; else the type's
                 declaration TypeId; None when it has none.
        Mutates: nothing.
        Fails:   returns None for a type with no declaration.
        Errors:  never.
        """
        t = recv.type.inner if recv.type.kind is TypeKind.REFERENCE else recv.type
        if t.kind is TypeKind.PRIMITIVE and getattr(t, "backing", None) is not None:
            return t.backing
        return t.decl if getattr(t, "decl", None) is not None else None

    def _method_by_name(self, type_key, mname: str, nargs: int):
        """Does:    finds the nearest method `mname` of arity `nargs` on a class's EXTENDS chain or
                 an interface's ancestors.
        When:    _call_by_name, _named_member_call and _s_IrLoop_form.
        Expects: type_key: anything _type_node takes. mname: the method's name. nargs: its
                 parameter count.
        Returns: `(declaring node, IrMethod)`; None when none is found or `type_key` names
                 neither a class nor an interface. A level holding two methods of that name and
                 arity is passed over, and the walk climbs on; an interface's ancestors are
                 searched breadth-first.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  AssertionError from _type_node on a bare name: a compiler bug, never a user error.
        """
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
        """Does:    spells a call the emitter makes by name, on a receiver of class or interface
                 `type_key`, as the function it lowers to.
        When:    _e_IrCall, _emit_set_op, _emit_main and _s_IrLoop_form.
        Expects: type_key: anything _type_node takes. mname: the method's name. recv: the
                 receiver's C++ text. sep: the member separator (`->` or `.`). args: the
                 arguments as one C++ text. nargs: the argument count.
        Returns: for an interface, the dispatcher's call (a mirror accessor's interface
                 function) on `_ev_self(recv)`; the member spelling `recv<sep>mname(args)` when
                 the interface is a template or does not declare the method. Anything else
                 goes to _named_member_call.
        Mutates: nothing.
        Fails:   falls back to the member spelling as above.
        Errors:  none of its own; _type_node's AssertionError propagates.
        """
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
        """Does:    spells a call the emitter makes by name (`OPERATOR []` as `__op_index__`, a
                 bounds-checked `subscript`) as the function it lowers to.
        When:    _call_by_name for a class, and _e_IrIndex.
        Expects: cls_key: anything _type_node takes. mname, recv, sep, args, nargs: as for
                 _call_by_name.
        Returns: the free function's call on `_ev_self(recv)` for the nearest method of that
                 name and arity up the class's EXTENDS chain; the member spelling
                 `recv<sep>mname(args)` when there is no such class or method, when its class
                 has no free functions, or when _slot_callee gives None.
        Mutates: nothing.
        Fails:   falls back to the member spelling as above.
        Errors:  none of its own; _type_node's AssertionError propagates.
        """
        host = self._class_node(cls_key)
        hit = self._method_by_name(host, mname, nargs) if host is not None else None
        if hit is not None and has_free_functions(hit[0]):
            fn = self._slot_callee(hit[0], hit[1], host)
            if fn is not None:
                return self._free_call(fn, self._free_recv(recv), args)
        return f"{recv}{sep}{mname}({args})"

    def _iface_call(self, e, recv_str: str, args: str) -> "str | None":
        """Does:    spells a call through an interface lens: its dispatcher (the nearest interface
                 declaring the method, as the interface's own declaration names it), a mirror's
                 overload pair, or `ev_clone` for a clone.
        When:    _emit_call_raw_nonforeign.
        Expects: e: an IrCall with a typed receiver. recv_str: the receiver's C++ text. args:
                 the arguments as one C++ text.
        Returns: the call text; None when no interface this module can see declares it.
                 Candidates are tried nearest first: the interface a `WHEN x IMPLEMENTS I` arm
                 narrowed the receiver to (the receiver keeps its own static type), the
                 receiver's interface, the callee's owner. A template interface is skipped.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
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
        """Does:    spells a call through one interface: searches it and its ancestors,
                 breadth-first, for the method.
        When:    _iface_call, for each candidate interface.
        Expects: static: the IrInterface to search from. e: the IrCall. recv_str: the
                 receiver's C++ text. args: the arguments as one C++ text.
        Returns: `ev_clone(_ev_self(recv))` for a zero-argument clone(), without searching; else
                 the call of the declaring interface's dispatcher, or, for a mirror accessor,
                 of `static`'s own interface function, on `_ev_self(recv)`. An exact
                 parameter-type match wins, else the only method of that name when its arity
                 matches. None when no interface on the walk declares it.
        Mutates: nothing.
        Fails:   returns None as above.
        Errors:  never.
        """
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
        """Does:    tests whether `arg` is the subject of a runtime `WHEN x IS C` arm, passed to a
                 lens slot other than C.
        When:    the `arg` helper inside _emit_args (call_core), choosing whether to state a
                 lens widening.
        Expects: slot_t: the parameter's type. arg: the argument IR expression.
        Returns: True when `arg` is renamed to an `_ev_narrow_` local, its arm narrowed it to a
                 class, and the slot (REFERENCE layers peeled) is an interface or class other
                 than that one; else False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Its IR type is still the lens it was narrowed from, but inside the arm it is spelled as
        the narrowed `C*` (`_ev_narrow_x`), so the widening back to a lens must be stated like
        any other (X25).
        """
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
        """Does:    tests whether binding a value of `value_t` to a pointer slot of `slot_t` widens
                 a class into one of its lenses (an interface, a parent class).
        When:    the `arg` helper inside _emit_args (call_core), _s_IrLet and _s_IrAssign.
        Expects: slot_t: the slot's type, or None. value_t: the value's type, or None.
        Returns: True when, REFERENCE layers peeled, the slot is an interface or class and its
                 declaration differs from the value's; False otherwise and when either is None
                 or has no declaration. It does not check that the two are related: the
                 analyzer proved the widening (X25).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        There are no C++ bases to relate those, so the bind names the conversion
        (`ENVZN::_ev_as_lens`): the object's own address.
        """

        def referent(t):
            """Does:    peels every REFERENCE layer off a type.
            When:    _lens_widens, for the slot type and the value type.
            Expects: t: a ResolvedType, or None.
            Returns: the innermost non-REFERENCE type; None for None.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            while t is not None and t.kind is TypeKind.REFERENCE:
                t = t.inner
            return t

        st, vt = referent(slot_t), referent(value_t)
        if st is None or vt is None or st.decl is None or vt.decl is None:
            return False
        if st.kind not in (TypeKind.INTERFACE, TypeKind.CLASS):
            return False
        return st.decl != vt.decl  # TypeIds: (name, module)
