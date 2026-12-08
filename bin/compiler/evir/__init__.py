# ─────────────────────────────────────────────────────────────────────────────
# compiler.evir — the EvIR analyzer→emitter boundary (IR/LLVM transition Step 2).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# STEP 45 (this commit): the DEFINITIONAL layer only — the frozen dataclasses
# (`ResolvedType`, the `Ir*` node set + unions, `TypeUniverse`, `AnalysisFacts`,
# `EvIR`/`IrModule`/`BuildTarget`). Nothing in the live pipeline constructs or
# consumes these yet, so this package is INERT: importing it has zero build
# impact, golden stays byte-identical, and the `evir` emit-backend still raises
# the `evir_not_ready` stub.
#
# Later steps fill the package in (kept OUT until then so the surface stays
# definition-only and the build stays untouched):
#   • step 46 — build_ir.py     (the terminal construction pass)
#   • step 49 — emitter.py + type_lowering.py + names.py + lowering_env.py
#
# Design: evir-step2-design/DESIGN.md (10 sections). The dataclasses here are the
# landed form of that design's skeleton/evir/ package.
#
# Public surface (definitional):
#   resolved_type : ResolvedType, TypeKind, RefShape, Adjective, TypeId, Dim
#   type_universe : TypeUniverse (+ the *Info decl records)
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
