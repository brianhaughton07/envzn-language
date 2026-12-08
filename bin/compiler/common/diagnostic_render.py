# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/diagnostic_render.py — source frame and caret for a diagnostic
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""Source frame + caret for a diagnostic.

Two pieces `ces.py` does not have: access to source text, and the arithmetic to
put a caret under the right character.

THREE DISTINCT COLUMN COORDINATES (all three diverge on one real line,
`\tString s = "😀漢"  int32 bad = noSuchName`):

    code-point  30   what the lexer counts and a Span stores
    UTF-16      31   what LSP requires (`positionEncoding`, LSP 3.17)
    display     39   where the caret goes — tabs to the next multiple of 8,
                     East-Asian Wide / emoji glyphs two cells each

Columns are populated, so the divergence is live: using the stored column directly as a caret
offset misplaces the caret on any line containing a tab or a wide character.

Nothing here decides legality or raises. A diagnostic must not fail while
reporting a failure, so every function degrades rather than throwing: an
unreadable file yields no frame and the caller falls back to the point form.
"""

from __future__ import annotations

import os
import sys
import unicodedata

TAB_STOP = 8

# ── colour ───────────────────────────────────────────────────────────────────
#
# OFF unless stderr is a real terminal. Every harness in the repo captures
# through a pipe — golden, the battery, negatives, the render golden — so a
# colour that ignored this would embed escape sequences in four baselines and
# make `code in out` substring checks fragile. TTY-gating is what lets colour be
# added without re-baselining anything.
#
# `NO_COLOR` (no-color.org) and a `TERM` of `dumb` both force it off; `FORCE_COLOR`
# forces it on, which is how a CI that renders ANSI can opt back in.


def _colour_enabled() -> bool:
    """Does:    decides whether diagnostic output may carry ANSI colour.
    When:    paint, on every call.
    Expects: nothing; reads the NO_COLOR, FORCE_COLOR and TERM environment variables and stderr.
    Returns: False when NO_COLOR is set (to anything); True when FORCE_COLOR is non-empty; False
             when TERM is `dumb`; otherwise whether stderr is a terminal.
    Mutates: nothing.
    Fails:   returns False when asking stderr whether it is a terminal raises.
    Errors:  never.
    """
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM", "") == "dumb":
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:
        return False


# An aligned table: its columns are how it reads, so the formatter leaves it alone.
# fmt: off
_C = {
    "gutter": "\033[38;5;244m",     # the │ ╭ ╰ frame furniture — recessive
    "caret":  "\033[1;31m",         # the ^ — the one thing the eye must find
    "path":   "\033[38;5;250m",
    "reset":  "\033[0m",
}
# fmt: on


def paint(part: str, text: str) -> str:
    """Does:    wraps text in the ANSI colour for one part of a frame, when colour is on.
    When:    frame, for the gutter furniture, the path and the caret.
    Expects: part: "gutter", "caret" or "path"; any other name gets no colour code but still the
             reset. text: the text to colour.
    Returns: the coloured text; `text` untouched when it is empty or colour is off.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not text or not _colour_enabled():
        return text
    return f"{_C.get(part, '')}{text}{_C['reset']}"


class SourceProvider:
    """`path -> lines`, with an in-memory override for unsaved buffers.

    The override is what lets the LSP render a buffer the user is still
    typing into, which is the whole reason this is a class and not a function.
    """

    def __init__(self) -> None:
        """Does:    creates an empty provider: no buffer overrides and no cached files.
        When:    once at import, for the module-wide PROVIDER; tests build their own.
        Expects: nothing.
        Returns: nothing.
        Mutates: self._overrides and self._cache, both set to empty dicts.
        Fails:   never.
        Errors:  never.
        """
        self._overrides: dict[str, list[str]] = {}
        self._cache: dict[str, list[str]] = {}

    def set_buffer(self, path: str, text: str) -> None:
        """Does:    records an editor's current, possibly unsaved, contents for a path.
        When:    the LSP hook for a buffer the user is still typing into; today only tests call it.
        Expects: path: the file path the diagnostics name. text: the buffer's whole text.
        Returns: nothing.
        Mutates: self._overrides[path], set to the text's lines; it wins over the file on disk.
        Fails:   never.
        Errors:  never.
        """
        self._overrides[path] = text.splitlines()

    def forget(self, path: str) -> None:
        """Does:    drops both the override and the cached lines for a path.
        When:    tests, after set_buffer; meant for the LSP when a buffer closes.
        Expects: path: a file path; one the provider never saw is fine.
        Returns: nothing.
        Mutates: self._overrides and self._cache, each losing the path's entry if present.
        Fails:   never.
        Errors:  never.
        """
        self._overrides.pop(path, None)
        self._cache.pop(path, None)

    def line(self, path: str, line_1based: int) -> str | None:
        """Does:    returns one source line of a file, from the buffer override, the cache or disk.
        When:    frame; common/diagnostic_json._pos; common/fixits.wrap_node.
        Expects: path: a file path, or "". line_1based: the line number, counting from 1.
        Returns: the line's text without its newline; None for an empty path, a line number <= 0 or
                 past the end, or a file that cannot be read or decoded as UTF-8.
        Mutates: self._cache: a file read from disk is cached by path for later calls.
        Fails:   returns None rather than raising, so a diagnostic never fails while reporting a
                 failure.
        Errors:  never.
        """
        if not path or line_1based <= 0:
            return None
        src = self._overrides.get(path)
        if src is None:
            src = self._cache.get(path)
        if src is None:
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    src = fh.read().splitlines()
            except (OSError, UnicodeDecodeError):
                return None
            self._cache[path] = src
        return src[line_1based - 1] if line_1based <= len(src) else None


# One provider per process; the LSP replaces or seeds it.
PROVIDER = SourceProvider()


def _char_width(ch: str) -> int:
    """Does:    counts the display cells one character takes.
    When:    display_col, for every character before the caret.
    Expects: ch: a single character.
    Returns: 0 for a combining mark, 2 for an East-Asian Wide or Fullwidth character, else 1.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_col(line: str, index: int) -> int:
    """Does:    converts a code-point index on a line to the display column where the caret goes.
    When:    frame, for the caret's start and its width.
    Expects: line: the source line. index: a 0-based code-point index into it.
    Returns: the 0-based display column: a tab advances to the next multiple of TAB_STOP (8), a
             character counts its _char_width.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    col = 0
    for ch in line[:index]:
        col = (col // TAB_STOP + 1) * TAB_STOP if ch == "\t" else col + _char_width(ch)
    return col


def utf16_col(line: str, index: int) -> int:
    """Does:    converts a code-point index on a line to an LSP column: UTF-16 code units before it.
    When:    common/diagnostic_json._pos, for a diagnostic's LSP range.
    Expects: line: the source line. index: a 0-based code-point index into it.
    Returns: the count of UTF-16 code units in `line[:index]`; an astral character counts 2.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return len(line[:index].encode("utf-16-le")) // 2


def expand_tabs(line: str) -> str:
    """Does:    replaces each tab with spaces to the next tab stop, so the frame and the caret share
             one coordinate space.
    When:    frame, for the source row.
    Expects: line: the source line.
    Returns: the line with every tab expanded to TAB_STOP (8) columns.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `width` counts CHARACTERS EMITTED, which is not the same as the number of chunks
    appended: one tab appends a single 8-space element. Using the chunk count as the
    tab-stop base made the second tab on a line 7 wide instead of 8, so a
    doubly-indented line rendered one column narrower than `display_col` computed:
    the frame and the caret disagreed by exactly one, and only ever on lines with
    more than one tab.
    """
    out: list[str] = []
    width = 0
    for ch in line:
        if ch == "\t":
            pad = TAB_STOP - (width % TAB_STOP)
            out.append(" " * pad)
            width += pad
        else:
            out.append(ch)
            width += 1
    return "".join(out)


def frame(
    path: str,
    line: int,
    col: int,
    end_line: int,
    end_col: int,
    label: str = "",
    provider: SourceProvider | None = None,
) -> list[str]:
    """Does:    draws the source frame for one span: a path row, the source line, and a caret row
             under the span.
    When:    ces.Compiler._frame_rows, when a diagnostic is rendered with its source.
    Expects: path: the source file. line, col: the 1-based start line and code-point column.
             end_line, end_col: the span's end, 0 when unknown. label: text after the carets, or "".
             provider: the SourceProvider to read from, or None for PROVIDER.
    Returns: the frame's rows: carets across the span on one line; to the end of the line, plus a "…
             through line N" row, for a multi-line span; one caret for an unknown or zero-width end.
             [] when the line cannot be read or `col` is not positive.
    Mutates: the provider's cache, when the line is read from disk (SourceProvider.line).
    Fails:   returns [] rather than a partial frame, so the caller keeps its point rendering: a
             frame is an enhancement and its absence must never lose information.
    Errors:  never.

    `col`/`end_col` are code-point columns as a Span stores them. The caret is placed
    by DISPLAY column, which is why the source line is needed and not just the
    numbers.

    An unknown end used to fall in with the multi-line case and underline to end of
    line, because `end_line == 0` is not `== line`. The caret then claimed an extent
    the span does not assert: `0x` inside a call underlined `0x)`, swallowing a paren
    that is not part of the literal. It read as correct on any error that happens to
    sit at end of line, which is why it survived review. The render-golden pins both.
    """
    p = provider or PROVIDER
    text = p.line(path, line)
    if text is None or col <= 0:
        return []
    gutter = str(line)
    pad = " " * len(gutter)
    start = display_col(text, col - 1)
    if end_line == line and end_col > col:
        width = max(1, display_col(text, end_col - 1) - start)
    elif end_line > line:
        # A genuine multi-line span: underline this line to its end, and say so
        # in the trailing row below.
        width = max(1, display_col(text, len(text)) - start)
    else:
        # UNKNOWN or zero-width end — a point. One caret, never more.
        #
        # This branch used to fall in with the multi-line case and underline to
        # end of line, because `end_line == 0` is not `== line`. The caret then
        # claimed an extent the span does not assert: `0x` inside a call
        # underlined `0x)`, swallowing a paren that is not part of the literal.
        # It read as correct on any error that happens to sit at end of line,
        # which is why it survived review — the two shapes are indistinguishable
        # there. The render-golden pins both.
        width = 1
    bar = paint("gutter", "│")
    rows = [
        f"{pad} {paint('gutter', '╭─')} {paint('path', f'{path}:{line}:{col}')}",
        f"{gutter} {bar} {expand_tabs(text)}",
        f"{pad} {bar} {' ' * start}{paint('caret', '^' * width)}" + (f" {label}" if label else ""),
    ]
    if end_line > line:
        rows.append(f"{pad} {bar} … through line {end_line}")
    rows.append(f"{pad} {paint('gutter', '╰─')}")
    return rows


def display_location(path: str, line: int, col: int, end_line: int, end_col: int) -> str:
    """Does:    renders a span as the human-facing location string.
    When:    ces.Compiler._display_location, beside the location key a diagnostic carries.
    Expects: path: the source file. line, col: the start. end_line, end_col: the end, 0 when
             unknown.
    Returns: `f.ev:12:5` for an unknown or zero-width end; `f.ev:12:5-9` for a span on one line;
             `f.ev:12:5-14:3` for a span across lines.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    DELIBERATELY SEPARATE from `ces.Compiler`'s `location`, which is the KEY for
    `--from-log` replay and `.evrc` pre-answers. Widening that key would
    silently invalidate every stored answer, so the range is rendered beside it and
    never through it.
    """
    base = f"{path}:{line}:{col}"
    if not end_line or (end_line == line and end_col <= col):
        return base
    if end_line == line:
        return f"{base}-{end_col}"
    return f"{base}-{end_line}:{end_col}"
