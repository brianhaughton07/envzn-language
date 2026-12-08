# compiler/cxx_emit/emitter/self_door.py — SelfDoorMixin: the one place the
# emitter spells the self receiver.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# LENS_LOWERING_DESIGN.md Phase 3, step 4 (F6). A self call, a SUPER call, a
# field of SELF and the receiver itself were spelled in a dozen places, each with
# its own `this->`. Phase 3 changes that spelling once, when methods become free
# functions on `self`; so every site asks here, and only here says `this`.
#
# The door spells; it does not decide. Whether a call binds to an inline splice's
# receiver, or which body a SUPER call reaches, is the caller's question (and
# step 3's flattening plan). A VALUE CLASS's, a STRUCT's and a UNION's C++
# special members keep their own `*this` (X27): they are members by nature.
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler.evir.nodes import IrClass


class SelfDoorMixin:
    _inline_recv: str | None
    _inline_recv_sep: str
    _cur_class: IrClass | None
    # Set while a class method's body is emitted as its free function (Phase 3,
    # step 5): the object is the function's first parameter, `_self` — a leading
    # underscore, so no Envzn name can collide with it (I.B(d.i)).
    _free_self: bool = False

    def _this(self) -> str:
        """The object a member body runs on, outside any inline splice."""
        return "_self" if self._free_self else "this"

    def _forward_to(self, fn: str, args: str) -> str:
        """A member's call of the free function its body became: `fn(this, args)`.
        (The member stays as a forwarder until call sites call `fn` directly.)"""
        return f"{fn}(this{', ' + args if args else ''})"

    def _self_ref(self) -> str:
        """SELF as an expression: the splice's receiver inside an inlined body,
        else the object the member body runs on."""
        return self._inline_recv or self._this()

    def _self_member(self, member: str) -> str:
        """A field of SELF, spliced or not."""
        return f"{self._self_ref()}{self._inline_recv_sep}{member}"

    def _this_member(self, member: str) -> str:
        """A field of the object the member body runs on, never a splice's."""
        return f"{self._this()}->{member}"

    def _self_ptr(self, *, spliced: bool = False) -> str:
        """SELF as the pointer a class method's free function takes."""
        if spliced:
            return f"_ev_self({self._inline_recv})"
        return self._this()

    def _self_call(
        self, name: str, args: str, *, spliced: bool = False, fn: "str | None" = None
    ) -> str:
        """A call of a sibling method on SELF. `spliced` binds it to the inline
        splice's receiver; a NAMESPACE has no object, so its sibling call is bare.
        `fn` is the free function (or dispatcher) the call reaches (Phase 3)."""
        if fn is not None:
            ptr = self._self_ptr(spliced=spliced)
            return f"{fn}({ptr}{', ' + args if args else ''})"
        if spliced:
            return f"{self._inline_recv}{self._inline_recv_sep}{name}({args})"
        if self._cur_class is None:
            return f"{name}({args})"
        return f"{self._this()}->{name}({args})"

    def _this_call(self, name: str, args: str) -> str:
        """A call on the object the member body runs on, never a splice's."""
        return f"{self._this()}->{name}({args})"

    def _super_call(self, parent: str, name: str, args: str) -> str:
        """`SUPER->m(args)`: the parent's body of `m`, bypassing any override."""
        return f"{self._this()}->{parent}::{name}({args})"
