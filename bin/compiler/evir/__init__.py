# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/ — the EvIR analyzer→emitter boundary.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The EvIR is the typed, validated bridge between the analyzer and every later
# stage. The package holds the node set and its containers (`nodes`, `facts`,
# `module`); `build_ir/`, the construction pass that lowers an analyzed program
# into them (entered through `driver.lower_program`); the shared queries the later
# stages read instead of re-deriving (`shape_queries`, `value_shape`, `shape_peel`,
# `blittability`, `lens`, `arg_ops`, `ir_walker`); and the `.evir` sidecar codec
# and readers (`serialize`, `sidecar_index`, `sidecar_registry`). `verify/` and
# `cxx_emit/` import it; it imports neither.
#
# Public surface (definitional):
#   resolved_type : ResolvedType, TypeKind, RefShape, Adjective, TypeId, Dim
#                   (from common/)
#   type_universe : TypeUniverse (+ the *Info decl records) (from common/)
#   facts         : AnalysisFacts, MethodId, NarrowFact, MoveFact, …
#   nodes         : every Ir* node + the IrExprNode / IrStmtNode unions
#   module        : EvIR, IrModule, BuildTarget
# ─────────────────────────────────────────────────────────────────────────────
from . import facts, nodes, module
from compiler.common import resolved_type
from compiler.common import type_universe

from compiler.common.resolved_type import ResolvedType, TypeKind, RefShape, Adjective, TypeId, Dim
from compiler.common.type_universe import TypeUniverse
from .facts import AnalysisFacts, MethodId
from .module import EvIR, IrModule, BuildTarget

__all__ = [
    "resolved_type",
    "type_universe",
    "facts",
    "nodes",
    "module",
    "ResolvedType",
    "TypeKind",
    "RefShape",
    "Adjective",
    "TypeId",
    "Dim",
    "TypeUniverse",
    "AnalysisFacts",
    "MethodId",
    "EvIR",
    "IrModule",
    "BuildTarget",
]
