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
        # Clear any leaked class context before emitting namespace members.
        self._cur_class_tparams = ()
        self._cur_class = None
        self._cur_field_renames = {}

    def _ns_decl_lines(self, ns: ir.IrNamespace) -> list:
        """Inner DECLARATION lines (no `namespace { }` wrapper): nested types,
        CONSTANT data, and free-function forward-declarations. Safe to emit
        before the module's classes — a class may read `Name::CONST` or call
        `Name::fn(...)`, and a CONSTANT is a primitive/String literal that never
        references a class."""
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
        """Inner free-function DEFINITION lines (bodies, no wrapper). Must be
        emitted *after* the module's classes — a namespace body may call a
        sibling class's method (Bug #235), so the class must be complete first."""
        self._ns_reset()
        return [self.emit_method(m, ns, free_fn=True) for m in ns.methods]

    def emit_namespace(self, ns: ir.IrNamespace) -> str:
        """IrNamespace → `namespace Name { constants; inline fn-decls; inline
        fn-defs; }` in ONE block — the combined form (used by the kernel's
        per-namespace-header path). Byte-identical to the pre-split output:
        decl lines (nested, constants, fn-decls) then def lines (fn-defs)."""
        inner = self._ns_decl_lines(ns) + self._ns_def_lines(ns)
        return "\n".join([f"namespace {ns.id.name} {{", *inner, "}"])

    def emit_namespace_decl(self, ns: ir.IrNamespace) -> str:
        """The DECLARATION half — `namespace Name { nested; constants; fn-decls; }`
        — emitted BEFORE the module's classes (Bug #235 split)."""
        return "\n".join([f"namespace {ns.id.name} {{", *self._ns_decl_lines(ns), "}"])

    def emit_namespace_defs(self, ns: ir.IrNamespace) -> str:
        """The DEFINITION half — `namespace Name { fn-defs; }` — emitted AFTER the
        module's classes (Bug #235 split). Returns "" when the namespace has no
        methods, so a constants-only namespace emits no second block (its output
        stays byte-identical to the pre-split form)."""
        if not ns.methods:
            return ""
        return "\n".join([f"namespace {ns.id.name} {{", *self._ns_def_lines(ns), "}"])
