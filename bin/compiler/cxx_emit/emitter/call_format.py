# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/call_format.py — CallFormatMixin — the bare-String type tests.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class CallFormatMixin(_MixinBase):
    def _is_string(self, e) -> bool:
        """Does:    asks whether an expression's type is a bare `String`.
        When:    call_core._e_IrCall, choosing the parenthesized `String.isEmpty()` form
                 for its receiver.
        Expects: e: an IR expression; one with no `type` attribute counts as not a String.
        Returns: True for a bare String, per _is_string_type; False otherwise.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        t = getattr(e, "type", None)
        return self._is_string_type(t)

    def _is_string_type(self, t) -> bool:
        """Does:    asks whether a type is a bare `String`: a CLASS, not a wrapper, not an
                 array — the by-value `_ev_unique<String>` parameter/value shape,
                 distinct from `String[]`.
        When:    _is_string, and _emit_method_call_arg (call_args) when it decides whether
                 an argument for a String parameter is moved.
        Expects: t: a ResolvedType, or None.
        Returns: True when the type is the String class itself; False for None, a wrapper,
                 an array or any other type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (
            t is not None
            and not t.is_wrapper
            and t.kind is TypeKind.CLASS
            and t.decl is not None
            and t.decl.name == "String"
        )
