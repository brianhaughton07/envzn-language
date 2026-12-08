# compiler/analyze/__init__.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""compiler.analyze — the analyze phase: symbol tables, Phase-1 expr typing,
the declarative diagnostic-pass pipeline, and the ~42 per-family
`*_diagnostics` modules (clone / reference / foreign-bind / ARC / …).

The analyze phase decorates the AST and produces diagnostics + side-tables
(program.symbols, program.expr_types, ARC tables, …) that the emit phase
reads. It depends on the shared root (ast_nodes / ces / analyzer_support /
primitives) and on compiler.parse for the AST shape; it does not import the
emitter.
"""
