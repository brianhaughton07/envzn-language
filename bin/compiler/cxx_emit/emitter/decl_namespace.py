# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/decl_namespace.py — DeclNamespaceMixin — NAMESPACE emit.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# A NAMESPACE is its own EvIR construct (IrNamespace), not an IrClass with a
# flag. It lowers to a C++ `namespace Name { … }` of free `inline` functions
# plus CONSTANT data — no backing struct, no instance. A `Name.method(...)`
# call lowers to `Name::method(...)` (call_core), a constant read to
# `Name::CONST` (expr_ref).
# ────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.evir import nodes as ir


if TYPE_CHECKING:
    from compiler.cxx_emit.emitter._surface import EmitterSurface

    _MixinBase = EmitterSurface
else:
    _MixinBase = object


class DeclNamespaceMixin(_MixinBase):
    def _ns_reset(self) -> None:
        """Does:    clears any class context left over from the last class emitted, since a
                 namespace member belongs to no class.
        When:    _ns_decl_lines and _ns_def_lines, before they emit any member.
        Expects: nothing.
        Returns: nothing.
        Mutates: self._cur_class_tparams (emptied), self._cur_class (None) and
                 self._cur_field_renames (emptied).
        Fails:   never.
        Errors:  never.
        """
        # Clear any leaked class context before emitting namespace members.
        self._cur_class_tparams = ()
        self._cur_class = None
        self._cur_field_renames = {}

    def _ns_decl_lines(self, ns: ir.IrNamespace) -> list:
        """Does:    builds a namespace's inner DECLARATION lines, without the `namespace { }`
                 wrapper: its nested enums and structs, its CONSTANT data, then a forward
                 declaration of each free function.
        When:    emit_namespace and emit_namespace_decl.
        Expects: ns: the IrNamespace, with nested types, constants and methods lowered.
        Returns: the lines, in that order; an empty list for an empty namespace.
        Mutates: the emitter's class context, cleared by _ns_reset.
        Fails:   never.
        Errors:  none of its own; an error emitting a member propagates.

        Safe to emit before the module's classes — a class may read `Name::CONST` or
        call `Name::fn(...)`, and a CONSTANT is a primitive/String literal that never
        references a class.
        """
        self._ns_reset()
        lines = []
        # PRIVATE nested enums/structs (e.g. UTFCodec's DFA tables) lead.
        for nd in ns.nested_types:
            if isinstance(nd, ir.IrEnum):  # isinstance, not a name string — mypy narrows it
                lines.append(self.emit_enum(nd))
            else:
                lines.append(self.emit_struct(nd))
        # CONSTANT data (Math.PI, prime tables, …) — static constexpr lines.
        for f in ns.constants:
            lines.append(self._emit_constant_field(f))
        # Free-function forward declarations.
        for m in ns.methods:
            lines.append(self.emit_method(m, ns, free_fn=True, decl_only=True))
        return lines

    def _ns_def_lines(self, ns: ir.IrNamespace) -> list:
        """Does:    builds a namespace's inner free-function DEFINITION lines (bodies, no
                 wrapper).
        When:    emit_namespace and emit_namespace_defs.
        Expects: ns: the IrNamespace, with its methods lowered.
        Returns: one definition per method; an empty list when it has none.
        Mutates: the emitter's class context, cleared by _ns_reset.
        Fails:   never.
        Errors:  none of its own; an error emitting a method propagates.

        Must be emitted *after* the module's classes — a namespace body may call a
        sibling class's method, so the class must be complete first.
        """
        self._ns_reset()
        return [self.emit_method(m, ns, free_fn=True) for m in ns.methods]

    def emit_namespace(self, ns: ir.IrNamespace) -> str:
        """Does:    emits a namespace as ONE C++ block, `namespace Name { nested; constants;
                 fn-decls; fn-defs; }`: the declaration lines, then the definition lines.
        When:    kernel_emit._render_kernel_header, for the kernel's per-namespace header.
        Expects: ns: the IrNamespace, fully lowered.
        Returns: the block's C++ text, declarations and definitions together.
        Mutates: the emitter's class context, cleared by _ns_reset.
        Fails:   never.
        Errors:  none of its own; an error emitting a member propagates.
        """
        inner = self._ns_decl_lines(ns) + self._ns_def_lines(ns)
        return "\n".join([f"namespace {ns.id.name} {{", *inner, "}"])

    def emit_namespace_decl(self, ns: ir.IrNamespace) -> str:
        """Does:    emits a namespace's DECLARATION half, `namespace Name { nested;
                 constants; fn-decls; }`.
        When:    _emit_decls (shell), for each module namespace, BEFORE the module's
                 classes: a class may call a namespace free function.
        Expects: ns: the IrNamespace, fully lowered.
        Returns: the block's C++ text; an empty namespace yields an empty block.
        Mutates: the emitter's class context, cleared by _ns_reset.
        Fails:   never.
        Errors:  none of its own; an error emitting a member propagates.
        """
        return "\n".join([f"namespace {ns.id.name} {{", *self._ns_decl_lines(ns), "}"])

    def emit_namespace_defs(self, ns: ir.IrNamespace) -> str:
        """Does:    emits a namespace's DEFINITION half, `namespace Name { fn-defs; }`.
        When:    _emit_decls (shell), for each module namespace, AFTER the module's
                 classes: a namespace body may call a sibling
                 class's method.
        Expects: ns: the IrNamespace, fully lowered.
        Returns: the block's C++ text; "" when the namespace has no methods, so a
                 constants-only namespace emits no second block (its output stays
                 byte-identical to the pre-split form).
        Mutates: the emitter's class context, cleared by _ns_reset.
        Fails:   never.
        Errors:  none of its own; an error emitting a method propagates.
        """
        if not ns.methods:
            return ""
        return "\n".join([f"namespace {ns.id.name} {{", *self._ns_def_lines(ns), "}"])
