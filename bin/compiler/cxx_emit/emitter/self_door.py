# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/self_door.py — SelfDoorMixin: the one place the
# emitter spells the self receiver.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A self call, a SUPER call, a field of SELF and the receiver itself are spelled
# here and nowhere else: methods are free functions on `self`, so every site asks
# here, and only here says `this`.
#
# The door spells; it does not decide. Whether a call binds to an inline splice's
# receiver, or which body a SUPER call reaches, is the caller's question (and
# the flattening plan's). A VALUE CLASS's, a STRUCT's and a UNION's C++
# special members keep their own `*this`: they are members by nature.
# ────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.evir.nodes import IrClass


class SelfDoorMixin:
    _inline_recv: str | None
    _inline_recv_sep: str
    _cur_class: IrClass | None
    # Set while a class method's body is emitted as its free function:
    # the object is the function's first parameter, `_self` — a leading
    # underscore, so no Envzn name can collide with it (I.B(d.i)).
    _free_self: bool = False

    def _this(self) -> str:
        """Does:    spells the object a member body runs on, outside any inline splice.
        When:    every other door here that names the object, and directly from
                 _emit_borrow_arg (a SELF argument), emit_class (the cleanup calls) and
                 _dispatch_call.
        Expects: nothing.
        Returns: `_self` while a class method's body is emitted as its free function
                 (`_free_self` set), else `this`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return "_self" if self._free_self else "this"

    def _forward_to(self, fn: str, args: str) -> str:
        """Does:    spells a member's call of the free function its body became: `fn(this, args)`.
        When:    emit_class, for each INIT member, which forwards to `_ev_init`. The member
                 stays as a forwarder until call sites call `fn` directly.
        Expects: fn: the free function's C++ name. args: the forwarded arguments as one C++
                 text, or "" for none.
        Returns: the call text, with `this` always first and no trailing comma when `args` is
                 empty.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{fn}(this{', ' + args if args else ''})"

    def _self_ref(self) -> str:
        """Does:    spells SELF as an expression.
        When:    _e_IrSelf, _recv_form (a call's receiver) and _emit_inline_splice (a splice with
                 no explicit receiver).
        Expects: nothing.
        Returns: the inline splice's receiver inside an inlined body, else `_this()`'s spelling.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self._inline_recv or self._this()

    def _self_member(self, member: str) -> str:
        """Does:    spells a field of SELF, spliced or not.
        When:    _s_IrAssign, for an assignment to a SELF field.
        Expects: member: the field's C++ name.
        Returns: `_self_ref()` joined to `member` by the splice's separator
                 (`_inline_recv_sep`).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{self._self_ref()}{self._inline_recv_sep}{member}"

    def _this_member(self, member: str) -> str:
        """Does:    spells a field of the object the member body runs on, never a splice's.
        When:    emit_class, for the cleanup's `_classname` test.
        Expects: member: the field's C++ name.
        Returns: `<this or _self>-><member>`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{self._this()}->{member}"

    def _self_ptr(self, *, spliced: bool = False) -> str:
        """Does:    spells SELF as the pointer a class method's free function takes.
        When:    _self_call, when the call reaches a free function.
        Expects: spliced: True to take the inline splice's receiver.
        Returns: `_ev_self(<splice receiver>)` when spliced, else `_this()`'s spelling.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if spliced:
            return f"_ev_self({self._inline_recv})"
        return self._this()

    def _self_call(
        self, name: str, args: str, *, spliced: bool = False, fn: "str | None" = None
    ) -> str:
        """Does:    spells a call of a sibling method on SELF.
        When:    _emit_call_raw_nonforeign (an implicit-self call, spliced or not) and
                 _emit_pipe_call.
        Expects: name: the method's C++ name. args: the arguments as one C++ text, or "".
                 spliced: True to bind the call to the inline splice's receiver. fn: the free
                 function (or dispatcher) the call reaches, or None.
        Returns: `fn(<self pointer>, args)` when `fn` is given; else the member call on the
                 splice's receiver when spliced; a bare `name(args)` when there is no current
                 class, since a NAMESPACE has no object; else `<this>->name(args)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if fn is not None:
            ptr = self._self_ptr(spliced=spliced)
            return f"{fn}({ptr}{', ' + args if args else ''})"
        if spliced:
            return f"{self._inline_recv}{self._inline_recv_sep}{name}({args})"
        if self._cur_class is None:
            return f"{name}({args})"
        return f"{self._this()}->{name}({args})"

    def _this_call(self, name: str, args: str) -> str:
        """Does:    spells a call on the object the member body runs on, never a splice's.
        When:    _dispatch_call (a dispatcher with no free function) and _emit_pipe_call.
        Expects: name: the method's C++ name. args: the arguments as one C++ text.
        Returns: `<this or _self>->name(args)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{self._this()}->{name}({args})"

    def _super_call(self, parent: str, name: str, args: str) -> str:
        """Does:    spells `SUPER->m(args)`: the parent's body of `m`, bypassing any override.
        When:    _emit_call_raw_nonforeign, for a SUPER call.
        Expects: parent: the parent class's C++ name. name: the method's C++ name. args: the
                 arguments as one C++ text.
        Returns: `<this or _self>->Parent::name(args)`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return f"{self._this()}->{parent}::{name}({args})"
