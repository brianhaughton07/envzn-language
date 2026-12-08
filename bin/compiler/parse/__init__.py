# compiler/parse/__init__.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""compiler.parse — the parse phase: tokenizer + recursive-descent parser.

Holds `tokens` (TK enum, KEYWORDS, Token, tokenize) and `parser` (Parser,
parse). The parse phase turns Envzn source into an AST and rejects
syntactic errors only; it has zero outward dependency on the analyze or
emit phases (only on the shared root: ces / primitives / ast_nodes).
"""
