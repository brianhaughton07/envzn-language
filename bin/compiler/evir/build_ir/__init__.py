# ────────────────────────────────────────────────────────────────────────────
# compiler.evir.build_ir — the terminal build_ir construction pass (split into a
# package 2026-06-18; was a single 2470-line module). Public surface unchanged:
# `build_ir`, `IrBuildError`, plus the symbols tests / cxx_emit reach by name
# (`resolve_typeref`, `_Builder`, `_build_type_universe`).
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from .driver import build_ir
from .errors import IrBuildError
from compiler.common.type_resolution import resolve_typeref, _build_type_universe
from .builder import _Builder

__all__ = ["build_ir", "IrBuildError", "resolve_typeref", "_build_type_universe", "_Builder"]
