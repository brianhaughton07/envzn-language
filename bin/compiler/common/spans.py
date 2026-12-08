# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/spans.py — uniform source-span access
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.spans
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Uniform source-span access for AST nodes. `Parser.spanned()` stamps
#   `line` / `col` / `end_line` / `end_col` on the nodes it builds from the
#   token stream; this module reads them back in one shape and gives nodes
#   written after parsing the position of the source they stand for. A reader
#   calls `span_of(node)` instead of a scattered `getattr(node, "line", …)`.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   class Span            — a 1-based source range (line / col / known / is_point)
#   span_of(node)         — a node's Span; tests only (diagnostics use ces.span_of)
#   has_span(node)        — does a node carry a line; tests only
#   stamp_like(node, src) — copy src's position onto a synthesized node;
#                           analyze and build_ir call it
#   module_location(m, f) — `ENVZN:Array.ev`, a file named by its module
#   is_module_location(p) — is a span file such a name
# ─────────────────────────────────────────────────────────────────────────────
"""Uniform source-span access for AST nodes."""

from __future__ import annotations

from typing import NamedTuple


class Span(NamedTuple):
    """A 1-based source RANGE.

    ONE CANONICAL RANGE SPAN is the goal, and `evir.nodes.Span` is it. This stays
    a distinct NamedTuple only because it is the *analyze-side* view and carries
    no `file`; the two can merge once the reporter takes a span at all. The FIELD
    NAMES are deliberately the same so the merge is a deletion, not a translation.

    `line`/`col` are read-only aliases for `start_line`/`start_col`, matching
    `evir.nodes.Span`; `known` keeps its meaning (a start line was found).
    """

    start_line: int = 0
    start_col: int = 0
    end_line: int = 0
    end_col: int = 0

    @property
    def line(self) -> int:
        """Does:    reads the range's start line under the short name `line`.
        When:    tests (test_spans, test_span_range_model) and any reader written against
                 `evir.nodes.Span`, which has the same alias; no caller in the compiler
                 reads a spans.Span today.
        Expects: nothing.
        Returns: start_line; 0 when the line is unknown.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.start_line

    @property
    def col(self) -> int:
        """Does:    reads the range's start column under the short name `col`.
        When:    tests and any reader written against `evir.nodes.Span`, which has the same
                 alias; no caller in the compiler reads a spans.Span today.
        Expects: nothing.
        Returns: start_col; 0 when the column is unknown.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.start_col

    @property
    def known(self) -> bool:
        """Does:    tells whether a start line was found for the node.
        When:    tests/test_spans.py, checking which node types carry a span.
        Expects: nothing.
        Returns: True when start_line is above 0; False for the all-zero unknown span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.start_line > 0

    @property
    def is_point(self) -> bool:
        """Does:    tells whether the range starts and ends at the same line and column.
        When:    tests/test_span_range_model.py; no caller in the compiler.
        Expects: nothing.
        Returns: True when (end_line, end_col) equals (start_line, start_col), which includes
                 the all-zero unknown span; False for a real range.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (self.end_line, self.end_col) == (self.start_line, self.start_col)


def span_of(node) -> Span:
    """Does:    reads the source range of any AST node, uniformly.
    When:    tests/test_spans.py and tests/test_span_range_model.py; no caller in the
             compiler (the diagnostics import ces.span_of, a different function).
    Expects: node: any AST node; a coordinate it does not carry reads as 0.
    Returns: a Span of the node's line, col, end_line and end_col. An unpopulated end
             collapses to the start, i.e. a point.
    Mutates: nothing.
    Fails:   never; a node with no coordinates yields the all-zero Span, whose `known`
             is False.
    Errors:  never.

    Callers never branch on which node types happen to carry a span today.
    """
    _line = getattr(node, "line", 0) or 0
    _col = getattr(node, "col", 0) or 0
    return Span(
        start_line=_line,
        start_col=_col,
        end_line=getattr(node, "end_line", 0) or _line,
        end_col=getattr(node, "end_col", 0) or _col,
    )


def has_span(node) -> bool:
    """Does:    tells whether a node carries a known source line.
    When:    tests/test_spans.py; no caller in the compiler.
    Expects: node: any AST node, or any object.
    Returns: True when `node.line` is present and non-zero; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return bool(getattr(node, "line", 0))


_STAMP_FIELDS = ("source_file", "line", "col", "end_line", "end_col")


def stamp_like(node, src):
    """Does:    gives a SYNTHESIZED AST node the position of the source node it stands for.
    When:    nodes written after parsing: analyze (expr_typing, loop_elision,
             hotloop_diagnostics) and build_ir (lower_expr, lower_stmt, debug_dump).
    Expects: node: the synthesized AST node. src: the source node it was derived from,
             or None.
    Returns: `node`, so the call can wrap a construction.
    Mutates: node: each of source_file, line, col, end_line and end_col that `node`
             declares is set from `src`, when `src` holds a non-empty value for it.
    Fails:   does nothing when `src` is None or has no line; a field `src` lacks or holds
             as 0 or "" is left as it was.
    Errors:  never.

    `Parser.spanned()` stamps a node from the token stream; a node written after
    parsing (the analyzer's `IntLit(0)` affine offset, a loop-elision start
    `VarRef`, build_ir's authored zero) has no tokens, so without this it reaches
    the EvIR as `Span('', 0, 0)` and every diagnostic or miss on it reports
    `:0:0`. The position it inherits is the one a reader would open: the source
    expression it was derived from.

    Same two rules as `spanned()`: write only fields the node declares, and stamp
    `source_file` WITH the coordinates, never one without the other (a line with
    no file is the half-stamp that silently drops `#line` directives).
    """
    if src is None or not getattr(src, "line", 0):
        return node
    for f in _STAMP_FIELDS:
        if hasattr(node, f):
            v = getattr(src, f, None)
            if v:
                setattr(node, f, v)
    return node


def module_location(module: str, relative: str) -> str:
    """Does:    names a source file by its module and its path within that module.
    When:    driver/kernel_paths._published_source_path, for a template whose source is not
             on this machine (the kernel's, read from the staged lib/).
    Expects: module: the module's name. relative: the file's path relative to the module's
             source base.
    Returns: `<module>:<relative>`, e.g. `ENVZN:Array.ev`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"{module}:{relative}"


def is_module_location(path: str) -> bool:
    """Does:    tells whether a span's file is a module-qualified name, not a filesystem path.
    When:    every consumer that would resolve a span file against the filesystem:
             cxx_emit's PANIC site path; tests.
    Expects: path: a span file, or "".
    Returns: True for `<identifier>:<relative path>` with a module identifier of two or more
             characters (so a drive letter is never one); False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    import re

    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]+:(?![/\\])", path or ""))
