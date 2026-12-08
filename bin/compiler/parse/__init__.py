# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/__init__.py — the parse phase package
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""compiler.parse — the parse phase: tokenizer + recursive-descent parser.

Holds `tokens` (TK enum, KEYWORDS, Token, tokenize) and `parser` (Parser,
parse). The parse phase turns Envzn source into an AST and rejects
syntactic errors only; it imports nothing from the analyze, evir or
cxx_emit phases (only from `compiler.common`: ces, primitives, ast_nodes).
"""
