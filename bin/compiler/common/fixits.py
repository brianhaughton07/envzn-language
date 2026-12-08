# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/fixits.py — machine-applicable edits
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""Machine-applicable edits.

A NEUTRAL home, and the neutrality is the whole reason this module exists.

`FixIt` would sit naturally in `evir/nodes.py`, beside `Span`/`LabeledSpan`/
`Diagnostic`. But fix-its are produced where diagnostics FIRE — in `parse/` and
`analyze/` — and `parse/` imports nothing from `evir` today. Having the parser
reach into the IR package to describe a text edit would invert the pipeline
layering (parse runs *before* evir) for a type that has nothing to do with the
IR. So the class lives here, in a module that depends on nothing, and
`evir/nodes.py` re-exports it — one class, no inversion, and an import from
`evir.nodes` still resolves.

`FixSpan` exists for the same reason. A producer in `parse/` holds a TOKEN, not
an `Ir*` node, and should not have to build an IR `Span` to say "delete these
four columns". Anything exposing `start_line`/`start_col`/`end_line`/`end_col`
works — `ces` reads the fix by `getattr`, never by type — so an IR `Span` is
equally acceptable where one is already in hand.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FixSpan:
    """The text a fix replaces: 1-based line, 1-based code-point column.

    Same coordinate convention as every other span in the compiler. The end is
    EXCLUSIVE, matching `Token.end_col`, so a one-character token at column 5
    is `start_col=5, end_col=6` and a zero-width insertion point is
    `start_col == end_col`.
    """

    start_line: int = 0
    start_col: int = 0
    end_line: int = 0
    end_col: int = 0

    @classmethod
    def of_token(cls, tok) -> "FixSpan":
        """Does:    builds the span of one token's exact extent, the common case for a parse fix.
        When:    delete and replace_token, building a fix over one token.
        Expects: tok: a token, or anything with `line` / `col` and optionally `end_line` /
                 `end_col`; read by getattr, never by type.
        Returns: a FixSpan. A missing `end_line` or `end_col` falls back to the start, giving a
                 zero-width span; a token with no position at all gives the all-zero span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return cls(
            getattr(tok, "line", 0),
            getattr(tok, "col", 0),
            getattr(tok, "end_line", 0) or getattr(tok, "line", 0),
            getattr(tok, "end_col", 0) or getattr(tok, "col", 0),
        )


@dataclass(frozen=True)
class FixIt:
    """Replace `span`'s text with `replacement`.

    The STRUCTURED form of the catalog's `corrected` string, which is prose and
    cannot be applied. Deliberately a single replacement: a fix needing more
    than one edit is out of scope until something demands it.

    An empty `replacement` is a DELETION, which is a real and common fix (a
    stray `;`, a `?` suffix) — not a missing value. `title` is what a code-action
    menu shows, so it reads as an imperative: "remove the semicolon".
    """

    span: object = None  # FixSpan, or an IR Span — duck-typed
    replacement: str = ""
    title: str = ""


def delete(tok, what: str) -> FixIt:
    """Does:    builds the fix that deletes one token, the most common mechanical fix in the
             parser.
    When:    the parser's stray-token diagnostics: _parse_param_unspanned and _consume_opt_q
             (decl_method), _parse_typeref_inner (typeref), _parse_field_decl_unspanned
             (decl_class), _parse_foreign_decl_unspanned (decl_toplevel) and
             _parse_stmt_dispatch (stmt_simple).
    Expects: tok: the token to remove. what: the token's name in words (`semicolon`),
             spliced into the title.
    Returns: a FixIt over the token's extent with an empty replacement, titled
             `remove the <what>`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return FixIt(span=FixSpan.of_token(tok), replacement="", title=f"remove the {what}")


def wrap_node(node, before: str, after: str, title: str, path: str = ""):
    """Does:    builds the fix that wraps a spanned AST node in `before` / `after`, for
             example parenthesising it.
    When:    expr_diagnostics._walk_expr, attaching `parenthesise the complex literal` to
             E2120.
    Expects: node: an AST node carrying `line` / `col` / `end_line` / `end_col`. before,
             after: the text placed on each side. title: the code-action title. path: the
             source file the node came from, or "".
    Returns: a FixIt replacing the node's text with `before + text + after`, or None.
    Mutates: the shared source PROVIDER's line cache, filled the first time a file is read.
    Fails:   returns None when the wrap cannot be built: no path, a span that is missing,
             multi-line or empty, a line that cannot be read, or an end column past the
             line's end. The caller then reports with no fix. That is the correct
             degradation: a diagnostic must never fail while reporting a failure, and a
             half-built edit is worse than none.
    Errors:  never.

    A wrap is logically TWO insertions, but `FixIt` is deliberately a single
    replacement (see the class docstring), so the original text is read back and
    re-emitted between the delimiters. Reading source at a fire site is safe
    here because the renderer already does it through the same provider and the
    same 1-based code-point coordinates — there is no second convention.
    """
    from compiler.common.diagnostic_render import PROVIDER

    sl = getattr(node, "line", 0) or 0
    sc = getattr(node, "col", 0) or 0
    el = getattr(node, "end_line", 0) or 0
    ec = getattr(node, "end_col", 0) or 0
    # Single-line spans only: a multi-line wrap would have to re-emit interior
    # lines and re-indent them, which is a formatter's job, not a fix-it's.
    if not (sl and sc and el == sl and ec > sc):
        return None
    text = PROVIDER.line(path, sl) if path else None
    if text is None or ec - 1 > len(text):
        return None
    inner = text[sc - 1 : ec - 1]
    if not inner:
        return None
    return FixIt(span=FixSpan(sl, sc, el, ec), replacement=f"{before}{inner}{after}", title=title)


def delete_through(start, end_node, title: str):
    """Does:    builds the fix that deletes from `start` up to where `end_node` begins.
    When:    parse_not, offering `remove the double negation` with W10018 for `NOT NOT x`.
    Expects: start: the token the deletion starts at. end_node: the node whose first column
             ends it (exclusive). title: the code-action title.
    Returns: a FixIt with an empty replacement over that one-line range, or None.
    Mutates: nothing.
    Fails:   returns None when either end lacks a position, they straddle lines, or the end
             is not after the start, since a multi-line deletion here would silently eat an
             intervening comment.
    Errors:  never.

    For a fix like `NOT NOT x` -> `x`, the text to remove is not a token and not
    a whole node — it is the GAP between the outer operator and the surviving
    operand. Expressing that as one exclusive range keeps `FixIt` a single
    replacement and keeps whitespace handling out of the caller.
    """
    sl = getattr(start, "line", 0) or 0
    sc = getattr(start, "col", 0) or 0
    el = getattr(end_node, "line", 0) or 0
    ec = getattr(end_node, "col", 0) or 0
    if not (sl and sc and el == sl and ec > sc):
        return None
    return FixIt(span=FixSpan(sl, sc, el, ec), replacement="", title=title)


def replace_token(tok, text: str, what: str) -> FixIt:
    """Does:    builds the fix that swaps one token's text for `text`.
    When:    no caller in the compiler today. The E6090 site in decl_toplevel once offered
             `IMPLEMENTS -> EXTENDS` through it, and dropped it.
    Expects: tok: the token to replace. text: its replacement. what: the token's name in
             words, spliced into the title.
    Returns: a FixIt over the token's extent, titled `replace the <what> with`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return FixIt(span=FixSpan.of_token(tok), replacement=text, title=f"replace the {what} with")
