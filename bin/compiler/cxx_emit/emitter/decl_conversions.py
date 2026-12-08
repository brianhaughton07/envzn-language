# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_conversions.py — DeclConversionsMixin — AS/INTO conversion-operator emit.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.common.resolved_type import TypeKind
from compiler.evir import nodes as ir


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class DeclConversionsMixin(_MixinBase):
    def emit_conversions(self, c: ir.IrConversions) -> str:
        """Does:    emits a CONVERSIONS host as a C++ namespace: its constants, then its
                 helpers, then its AS / INTO operators, each a free function because the
                 host has no instance (build_ir already routes a helper's implicit-self
                 calls as free calls, _conv_host).
        When:    _emit_decls for a module's declarations, and kernel_emit for a kernel
                 header.
        Expects: c: the host's IrConversions, with constants, helpers and operators
                 lowered.
        Returns: the namespace's C++ text.
        Mutates: clears the emitter's current class type parameters and field renames,
                 since a host has neither.
        Fails:   never.
        Errors:  never.
        """
        self._cur_class_tparams = ()
        self._cur_field_renames = {}
        # `c.id` was re-derived here as `self.u.type_id(c.name)` — the node
        # carries its identity now, so the mint is gone.
        dummy = ir.IrClass(id=c.id, fields=(), init=None, extra_inits=(), methods=(), span=c.span)
        lines = [f"namespace {c.name} {{"]
        # CONSTANT data first — an operator or helper body may read it.
        for f in c.constants:
            lines.append(self._emit_constant_field(f))
        for h in c.helpers:  # IrConversions node — its own field, not the AST host's
            lines.append(self.emit_method(h, dummy, free_fn=True))
        for op in c.operators:
            m = ir.IrMethod(
                name=self._conv_fn_name(op),
                params=(op.from_param,),
                return_type=op.return_type,
                return_name=op.return_name,
                body=op.body,
                is_pipe_return=op.is_pipe_return,
                extra_returns=op.extra_returns,
                span=op.span,
            )
            lines.append(
                self.emit_method(m, dummy, free_fn=True, frame_name=self._conv_frame_name(c, op))
            )
        lines.append("}")
        return "\n".join(lines)

    def _conv_frame_name(self, c, op) -> str:
        """Does:    names a conversion operator's STACKTRACE frame as its source reads,
                 `Host.INTO T` or `Host.AS T`, rather than by its C++ function name
                 (Brian, 2026-11-12).
        When:    emit_conversions, for each operator.
        Expects: c: the IrConversions host. op: one of its IrConversionOps.
        Returns: the frame name, with `[]` after an array target (`TextConverter.INTO
                 ByteBuffer`); "?" stands in for a target with no declaration.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        t = op.return_type
        is_arr = t is not None and t.kind in (
            TypeKind.ARRAY,
            TypeKind.FIXED_ARRAY,
            TypeKind.SSO_ARRAY,
        )
        nt = t.inner if (is_arr and t is not None) else t
        name = nt.decl.name if (nt is not None and nt.decl is not None) else "?"
        return f"{c.name}.{op.kind} {name}{'[]' if is_arr else ''}"

    def _conv_fn_name(self, op) -> str:
        """Does:    names a conversion operator's C++ free function,
                 `_cv_<kind>__<source>__<target>`.
        When:    emit_conversions, defining each operator. The name must equal the one
                 build_ir._conv_fn_name gives the call site, or the call names a function
                 that does not exist.
        Expects: op: an IrConversionOp whose parameter and return types are resolved.
        Returns: the name, e.g. `_cv_into__char32____String` for `char32[] INTO String`.
        Mutates: nothing.
        Fails:   never; an unresolved type contributes `_`.
        Errors:  never.
        """
        from compiler.common.conversions import conversion_type_token

        def _san(s):
            """Does:    replaces every character that is not a letter or digit with `_`.
            When:    _conv_fn_name, for the source and target tokens.
            Expects: s: a type token, or None or "".
            Returns: the token, legal inside a C++ identifier; `_` for an empty one.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            return "".join(ch if ch.isalnum() else "_" for ch in (s or "?"))

        def _tok(t):
            """Does:    turns a ResolvedType into the conversion registry's type token.
            When:    _conv_fn_name, for the operator's parameter type and return type.
            Expects: t: a ResolvedType, or None.
            Returns: conversion_type_token's token (`char32[]`, `String`), reading an
                     array's element name from `t.inner`, since an array type has no
                     declaration; "?" for None or a type with no name.
            Mutates: nothing.
            Fails:   never.
            Errors:  never.
            """
            if t is None:
                return "?"
            is_arr = t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY)
            # An ARRAY ResolvedType carries no decl (decl=None); its element name is
            # on t.inner. Read the element so a `char32[]` source tokenizes to
            # `char32[]` (→ _cv_into__char32____String), matching build_ir's
            # AST-based _conv_fn_name and the call site — NOT `_cv_into_____String`.
            nm_t = t.inner if (is_arr and t.inner is not None) else t
            nm = nm_t.decl.name if (nm_t is not None and nm_t.decl is not None) else None
            return conversion_type_token(nm, is_arr) or "?"

        src = _tok(getattr(op.from_param, "type", None))
        tgt = _tok(op.return_type)
        return f"_cv_{op.kind.lower()}__{_san(src)}__{_san(tgt)}"
