# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/shell.py — the Parser class and the `parse` entry
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Recursive-descent parser entry. Consumes a Token stream from
#   `compiler.parse.tokens` and produces an AST rooted at a `Program` node
#   (`compiler.common.ast_nodes`). The parser package is the sole source of
#   truth for Envzn syntax acceptance.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `parse(tokens, headers_mode=, source_file=, single_file_mode=)` builds a
#   `Parser`, runs `parse_program`, and returns the `Program`.
#
#   `Parser` is composed from seven mixins (decl_toplevel, decl_class,
#   decl_method, typeref, stmt_simple, stmt_control, expr). This file holds
#   its one-per-compile state: the token stream and cursor; user-declared
#   GROUP names (`_user_group_names`, checked with
#   `primitives.BAKED_GROUP_NAMES` to refuse CREATE on a GROUP type); the
#   depth counters and stacks that gate diagnostics (`_loop_depth`,
#   `_method_depth`, `_cleanup_depth`, `_nest_depth`, `_open_scopes`,
#   `_label_stack`); and `_file_placement_rule` for I.N.g file placement.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `parse_X`   — grammar productions (parse_program, parse_class,
#                 parse_method, parse_expr, parse_stmt, …).
#   `_parse_X`  — internal helpers (typerefs, lookaheads, dispatchers).
#   `_consume_X` / `_expect_X` — token-stream navigation primitives.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   class Parser
#     __init__(...)
#     spanned(node, start_tok)          — stamp a node's source span
#     peek() / peek_ahead(offset) / advance() / expect(kind, value)
#   parse(tokens, ...)                  — public entry
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.parse.parser.shell — the Parser class and the `parse` entry."""

from __future__ import annotations

from compiler.parse.tokens import TK, Token
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING, TypeVar  # noqa: F401

_SpannedT = TypeVar("_SpannedT")  # see `spanned`
from .decl_toplevel import DeclToplevelMixin
from .decl_class import DeclClassMixin
from .decl_method import DeclMethodMixin
from .typeref import TypeRefMixin
from .stmt_simple import StmtSimpleMixin
from .stmt_control import StmtControlMixin
from .expr import ExprMixin


class Parser(
    DeclToplevelMixin,
    DeclClassMixin,
    DeclMethodMixin,
    TypeRefMixin,
    StmtSimpleMixin,
    StmtControlMixin,
    ExprMixin,
):
    def __init__(
        self,
        tokens: list[Token],
        headers_mode: bool = False,
        source_file: str = "",
        single_file_mode: bool = False,
    ):
        """Does:    sets up a parser over one file's token stream, with the cursor at the first
                 token and every piece of parse-time lexical state empty.
        When:    parse, once per file; driver/kernel_paths, to read a dependency's `.headers` file
                 (headers_mode=True); tests that drive the parser directly.
        Expects: tokens: the lexer's output for one file, ending in an EOF token. headers_mode: True
                 when parsing a `.headers` file. source_file: the file's absolute path, or "".
                 single_file_mode: True for a `--single` build.
        Returns: nothing.
        Mutates: self: sets the token list, the cursor and every depth counter, stack and flag the
                 productions read.
        Fails:   never.
        Errors:  never.
        """
        self.tokens = tokens
        self.pos = 0
        self.headers_mode = headers_mode
        self.source_file = source_file
        # Structured type-args from EXTENDS / IMPLEMENTS tails, drained by
        # `_parent_generic_args`. See decl_method.py.
        self._parent_args_sink: list = []
        self.single_file_mode = single_file_mode
        # Depth counters for style detectors 10015 (loop nesting ≥ 4) and 10023
        # (nested lambda). Each respective parser increments at entry and
        # decrements in a finally block so depth is correct even on parse error.
        self._loop_depth = 0
        self._lambda_depth = 0
        # The LEXICALLY enclosing LABEL names, outermost-first. Pushed by
        # parse_label_stmt for its statement's extent and popped in a finally, so
        # it is accurate even when the inner parse raises. Sits beside the depth
        # counters for the same reason they do: it is parse-time lexical state
        # that later phases cannot reconstruct from the tree alone.
        self._label_stack: list[str] = []
        # Structural-nesting guard. A single shared counter tracks
        # current parse-tree depth across the three unbounded recursive-descent
        # axes — expressions (parse_expr, re-entered per `(`), statement blocks
        # (parse_block, per `{`), and types (parse_typeref, per `[`). Each axis
        # increments on entry and decrements in a finally, and trips E1118 once
        # it crosses `_MAX_NEST_DEPTH` — a clean fatal at the parser instead of
        # a raw CPython RecursionError traceback. The bound is far above any
        # real program yet comfortably below the raised recursion limit (set in
        # the entry script) so this guard fires before the interpreter's.
        self._nest_depth = 0
        # AMB-009 (I.C.c): the line span (open_line, close_line) of the most
        # recently parsed brace block, recorded by parse_block. A continuation
        # keyword (ELSE/RECOVER/FINALLY/DO-loop tail) reads it via
        # _check_continuation_layout to enforce the next-line-after-multiline rule.
        self._last_block_span: tuple[int, int] | None = None
        # File-content placement rule for the current source file
        # ('interfaces' / 'structs' / 'regular' / None). Set by parse_program
        # before any decl is dispatched; consumed by _check_decl_placement.
        self._file_placement_rule: str | None = None
        # Instance-method/INIT body depth — used by 1029 (SELF
        # outside a method body) gate. Incremented around parse_method/
        # parse_init body parses; SELF in parse_primary fires 1029 when 0.
        self._method_depth = 0
        # Parent class name (or None) of the class whose body is
        # currently being parsed — used by 4026 (SUPER non-subclass) gate.
        # Set by parse_class around the body-parse loop, restored on exit.
        self._class_extends: str | None = None
        # Depth of CLEANUP-block nesting — used by the 3022
        # (RETURN inside CLEANUP) gate.
        self._cleanup_depth = 0
        # Stack of currently-open block scopes — pushed when
        # `parse_block` consumes a `{`, popped on the matching `}`.
        # Each entry is `(open_line, open_col, scope_kind)`. The
        # statement-dispatch check for a class-leader keyword (METHOD,
        # PRIVATE METHOD, INIT, CLEANUP, FOREIGN, FOREIGN_TYPE,
        # ABSTRACT/FINAL/OVERRIDE-prefixed METHOD) fires E1117 with the
        # topmost (most recently opened) scope as the pointer when a
        # mid-method dispatch sees one of those keywords — the canonical
        # "the parser drifted upward because an inner block ate the
        # outer `}`" pattern.
        self._open_scopes: list[tuple[int, int, str, Token]] = []
        # Current method's named-return count — used by 7025
        # (RETURN must use parens when method has named returns) gate.
        self._cur_named_returns = 0
        # User-declared GROUP names seen so far — consulted by 2016
        # ("CREATE on a GROUP type is illegal"). Combined with the
        # compiler-baked groups (Numeric, Foreign_*) at check time.
        self._user_group_names: set[str] = set()
        # True while parsing the body of a PRIMITIVE declaration.
        # Gates the `METHOD [T] name(...)` syntax — type-param brackets
        # between METHOD and the name parse only when this flag is set;
        # CLASS-context method decls continue to reject method-level
        # generics.
        self._in_primitive_decl: bool = False

    def spanned(self, node: _SpannedT, start_tok: Token) -> _SpannedT:
        """Does:    stamps `node` with the source range from `start_tok` to the last consumed token,
                 filling only the coordinates and `source_file` the node declares and has left
                 empty.
        When:    the parser's construction sites (about 130 across parse/parser/), after the node's
                 tokens have been consumed, and the entry-level wrappers parse_typeref, parse_class,
                 parse_method and parse_field_decl.
        Expects: node: a freshly built AST node. start_tok: the node's first Token, or an
                 already-spanned node whose `line`/`col` start the range (the leftmost child of a
                 composite expression).
        Returns: `node` itself, so a call can wrap a construction: `return self.spanned(X(...), t)`.
        Mutates: node: its empty `line`, `col`, `end_line`, `end_col` and `source_file` fields; a
                 field already set is kept.
        Fails:   a node that declares none of the fields is returned unchanged.
        Errors:  never.

        Called AFTER the node's tokens have been consumed, so `tokens[pos-1]` is its last token
        and the end comes from that token's RECORDED `end_line`/`end_col` — never
        derived from text, which is unrecoverable for string/char/hex literals.

        Three shapes are load-bearing, each learned the hard way:

        (i) IT STAMPS `source_file` TOO, not just the coordinates. `parse_stmt`'s
            back-fill couples `line` and `source_file` under ONE `if line == 0`
            guard, so pre-stamping only `line` made that guard skip, left
            `source_file` empty, and silently dropped `#line` directives —
            67/158 kernel headers drifted, visible to golden alone.
            A partial stamp is unsafe.

        (ii) TypeVar, not `Any`: wrapping a construction site must not erase the
            call site's declared return type (`parse_return -> ReturnStmt |
            MultiReturnStmt`). Annotating `Any` cost the mypy ratchet a segment.

        (iii) WRITE ONLY FIELDS THE NODE DECLARES. 49 of 103 AST dataclasses
            carry no `line`; `col`/`end_*` now live on `_NodeMeta` but `line`
            does not. Probing per field lets nodes gain coordinates
            incrementally without this factory tracking which have arrived.
        """
        # `start_tok` may be a TOKEN or an already-spanned NODE. A composite
        # expression starts where its LEFTMOST CHILD starts, not at a token —
        # `a + b` begins at `a`, and there is no token for "the whole sum". So
        # a caller passes the child and the range composes.
        if not isinstance(start_tok, Token):
            _sl = getattr(start_tok, "line", 0) or 0
            _sc = getattr(start_tok, "col", 0) or 0
            start_tok = Token(TK.EOF, "", _sl, _sc, end_line=_sl, end_col=_sc)
        end = self.tokens[self.pos - 1] if self.pos > 0 else start_tok
        for _f, _v in (
            ("line", start_tok.line),
            ("col", start_tok.col),
            ("end_line", end.end_line or end.line),
            ("end_col", end.end_col or end.col),
            ("source_file", self.source_file),
        ):
            # FILL ONLY WHAT IS EMPTY. An entry-level wrapper (parse_typeref,
            # parse_class, parse_method, parse_field_decl) sees a COARSER extent
            # than a construction site inside it, and a construction site that
            # already stamped precisely must win. Same rule as `parse_stmt`'s
            # back-fill. It also means a node carrying a hand-set `line` — e.g.
            # `InitDecl(..., line=_init_decl_line)` — keeps it rather than being
            # silently re-pointed at the wrapper's start token.
            if hasattr(node, _f) and not getattr(node, _f, 0):
                setattr(node, _f, _v)
        return node

    def peek(self) -> Token:
        """Does:    returns the token under the cursor without consuming it.
        When:    every production in the parser, to decide what comes next.
        Expects: nothing.
        Returns: the current Token; at the end of the stream, the lexer's closing EOF token.
        Mutates: nothing.
        Fails:   never while the cursor stays on or before EOF, which every production keeps it.
        Errors:  IndexError if the cursor has been advanced past EOF: a compiler bug, never a user
                 error.
        """
        return self.tokens[self.pos]

    def peek_ahead(self, offset: int = 1) -> Token:
        """Does:    returns the token `offset` places past the cursor without consuming anything.
        When:    lookahead decisions throughout the parser (statement dispatch, typeref and
                 multi-assign lookaheads, modifier prefixes).
        Expects: offset: how far past the cursor to look; 1 is the next token.
        Returns: that Token; the stream's last token (EOF) when the offset runs past the end.
        Mutates: nothing.
        Fails:   never; reading past the end yields EOF rather than raising.
        Errors:  never.
        """
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

    def advance(self) -> Token:
        """Does:    consumes the token under the cursor and moves the cursor one place on.
        When:    every production in the parser, and expect.
        Expects: nothing.
        Returns: the Token that was under the cursor.
        Mutates: self.pos: incremented by one.
        Fails:   never while the cursor stays on or before EOF.
        Errors:  IndexError if the cursor is already past EOF: a compiler bug, never a user error.
        """
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def expect(self, kind: TK, value: str | None = None) -> Token:
        """Does:    consumes the next token and checks it is of kind `kind` and, when given, has
                 text `value`.
        When:    every production that requires a specific token next; it is also the parser's
                 backtracking primitive, since speculative parses catch its SyntaxError and rewind.
        Expects: kind: the required token kind. value: the required token text, or None for any.
        Returns: the consumed Token.
        Mutates: self.pos: advanced by one, also when the check fails.
        Fails:   never quietly.
        Errors:  SyntaxError when the kind or the text does not match, carrying the six-element
                 location tuple (file, line, col, None, end_line, end_col); a reserved word where
                 a name is required is named as reserved. It reports no diagnostic itself: one
                 that escapes to parse/driver becomes E1032.

        DELIBERATELY UNCODED (tried and reverted): reporting here logged a diagnostic for every
        abandoned speculative parse, and the kernel produced three spurious errors. The location,
        start and end, rides on SyntaxError's own second argument. The comments in the body say
        why the raise stays a literal `raise SyntaxError(...)` rather than a helper.
        """
        t = self.advance()
        # DELIBERATELY UNCODED — do not wire a diagnostic here (tried and
        # reverted). `expect` is the parser's BACKTRACKING primitive, not a
        # user-facing failure: callers speculatively parse, catch this
        # SyntaxError and rewind. Reporting here logged a diagnostic for every
        # abandoned attempt — the KERNEL, which compiles clean, produced three
        # spurious errors the moment it was wired. A raise that a caller
        # routinely swallows is control flow, and only the raises that ESCAPE
        # to the top level are user-facing.
        #
        # The raise stays uncoded, but it CARRIES its location, via SyntaxError's
        # OWN second argument `(filename, lineno, offset, text)`. A swallowed raise pays one tuple;
        # an ESCAPING one reaches the parse driver's catch (`parse/driver.py`) with a real line AND
        # column instead of a line scraped back out of the message text, which
        # is what puts the caret under the offending token. Attaching data is
        # not reporting: nothing is logged, counted or printed here.
        #
        # Written as a literal `raise SyntaxError(...)` deliberately. Wrapping it
        # in a helper (`raise _located(SyntaxError(...), t)`) reads better and is
        # WRONG: `run_diagnostic_protocol.py:_raised_name` resolves the callee of
        # the raise, so the wrapper would drop both sites out of CHECK A's count
        # — a gate bypass dressed as a refactor, and the ratchet would have
        # accepted it silently as an improvement.
        # The location tuple is the SIX-element form (3.10+):
        # `(filename, lineno, offset, text, end_lineno, end_offset)`. The START
        # puts the caret under the offending token; the END is there because a
        # start alone renders as a ONE-COLUMN point, and E1032 would be a
        # user-facing diagnostic with no range. `Token` carries
        # `end_line`/`end_col`, so the extent is in hand at every one of these
        # raises.
        #
        # Still a LITERAL `raise SyntaxError(...)`, for the reason above: a
        # helper would change the callee `run_diagnostic_protocol.py:_raised_name`
        # resolves, dropping both sites out of CHECK A's count — a gate bypass
        # dressed as a refactor.
        if t.kind != kind:
            # A reserved word where a name belongs (`ENUM Mode { NONE }`): say it is reserved,
            # which is the whole problem, rather than naming two token kinds.
            got = (
                f"the reserved word {t.value!r}, which cannot be used as a name"
                if kind == TK.IDENT and t.kind == TK.KEYWORD
                else f"{t.kind.value} ({t.value!r})"
            )
            raise SyntaxError(
                f"Line {t.line}: expected {kind.value} but got {got}",
                (self.source_file, t.line, t.col, None, t.end_line or t.line, t.end_col or t.col),
            )
        # Same reason as above — backtracking primitive, deliberately uncoded.
        if value is not None and t.value != value:
            raise SyntaxError(
                f"Line {t.line}: expected {value!r} but got {t.value!r}",
                (self.source_file, t.line, t.col, None, t.end_line or t.line, t.end_col or t.col),
            )
        return t


def parse(
    tokens: list[Token],
    headers_mode: bool = False,
    source_file: str = "",
    single_file_mode: bool = False,
) -> Program:
    """Does:    parses one file's token stream into a Program.
    When:    parse/driver.parse_source_files, once per module source file;
             driver/single_file.compile_file for `--single`; driver/mono_oracle, reading a
             producer's source.
    Expects: tokens: the lexer's output for one file. headers_mode: True when parsing a `.headers`
             file. source_file: the file's absolute path, or "". single_file_mode: True for a
             `--single` build.
    Returns: the Program built by Parser.parse_program.
    Mutates: nothing outside the Parser it builds.
    Fails:   never quietly.
    Errors:  none of its own; parse_program's SyntaxError and the fatal E#### diagnostics the
             productions report propagate.
    """
    return Parser(
        tokens,
        headers_mode=headers_mode,
        source_file=source_file,
        single_file_mode=single_file_mode,
    ).parse_program()
