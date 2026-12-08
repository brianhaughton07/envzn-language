# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/_surface.py — _BuilderSurface: a TYPE_CHECKING-only declaration
# of the fused _Builder surface that the lowering mixins share through `self`.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# `_Builder` (builder.py) is one class composed from three mixins
# (StmtLoweringMixin, ExprLoweringMixin, TypeInferenceMixin); each mixin method
# freely reaches sibling-mixin methods and `_Builder.__init__` state via `self`
# (`self.u`, `self._type_params`, `self.lower_expr(...)`, `self._lit(...)`, …).
# At runtime the MRO fuses them so every reference resolves; but mypy checks each
# mixin in ISOLATION, where those names are undefined — ~30 false-positive
# `attr-defined` errors. The error-bearing mixins declare `_BuilderSurface` as
# their base *under TYPE_CHECKING only* (runtime base stays `object`), so mypy
# resolves the shared surface while behaviour / MRO / emitted C++ are byte-for-
# byte unchanged. (Mirrors cxx_emit/emitter/_surface.py.)
#
# NEVER instantiated; exists ONLY for the type checker. Keep in sync with the
# real definitions in builder.py (__init__ + dispatchers) and lower_expr.py;
# each member is copied from its actual site (cited inline).
# ────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from compiler.evir.nodes import IrExpr, IrStmt
    from compiler.common.resolved_type import ResolvedType
    from compiler.common.type_universe import TypeUniverse

    class _BuilderSurface:
        """Type-only view of the combined `_Builder` surface the lowering mixins
        reach through `self`. Not a runtime base — see module docstring."""

        # ── core handle + per-construction state (builder.py:35-46 __init__) ──
        u: TypeUniverse
        _type_params: tuple[str, ...]
        _scope: dict
        _scope_frames: list[list[str]]
        _params: set[str]  # membership only — NEVER iterate (non-deterministic)
        _param_order: tuple[str, ...]  # declaration order — iterate THIS
        _param_by_name: dict  # #48: name -> lowered IrParam (value_shape ctx)
        _ref_locals: set  # #48: `=@` REFBIND local names (BORROW subjects)
        _flipped_locals: set  # L-8 mode flip: locals now read as a borrowed handle
        _const_owner: Any  # the TypeId of the class a type is written in, or None
        _union_owning_arms: dict[str, set]  # {union: {owning arm}} — a write constructs in place
        _fields: dict[str, ResolvedType]
        _class_methods: dict
        _class_decls: dict
        _method_overloads: dict  # {class: {name: [MethodDecl,…]}} — resolve_overload
        _tp_implements: dict[str, str]
        _op_overloads: dict  # set on the builder in driver.py:46
        _snap_return_names: set[str]  # builder.py:242 (per-method)
        _foreign_binds: dict  # {name: ForeignDecl} — builder.py:97, set in driver.py:78
        _lambda_param_types: (
            dict  # Phase 4d.1: {param name: declared LAMBDA arg types} — builder.py:_enter
        )
        _const_field_names: set[str]  # builder.py:252 (per-class)

        # ── cross-mixin methods (copied from their defining site) ─────────────
        def lower_stmt(self, s) -> IrStmt: ...  # builder.py:449
        def lower_expr(
            self, e, ctx_type: ResolvedType | None = None
        ) -> IrExpr: ...  # builder.py:524
        def _lit(self, name) -> ResolvedType: ...  # lower_expr.py:53
        def recorded_call(self, call) -> Any: ...  # builder.py (Phase 8 step 18)
        # type_inference.py — read by debug_dump.py, which names each callee by its declaration
        def resolve_typeref(self, tref) -> ResolvedType: ...  # type_inference.py:426
        def _decl_param_types(self, decl) -> tuple: ...  # type_inference.py
        def _decl_return_types(self, decl) -> tuple: ...  # type_inference.py
