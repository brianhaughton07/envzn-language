# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/driver.py — the parse stage's driver
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The parse stage's driver: a module's `.ev` files in, parsed Programs out. Owns tokenizing and
parsing each file, reporting a parser escape as the located E1032, and merging the per-file Programs
into one. Finding the files is the build's job (driver/source_files.py). The module-structure
checks that run on each parsed file are the analyzer's; the build hands them in as
`after_each_file`, so this stage imports nothing from analyze/ and the diagnostics keep their
order."""

from __future__ import annotations

import re
import sys

from compiler.common import ces
from compiler.common.ast_nodes import (
    ClassDecl,
    EnumDecl,
    GroupDecl,
    InterfaceDecl,
    Program,
    StructDecl,
)
from compiler.parse.parser import parse
from compiler.parse.tokens import tokenize


def parse_source_files(source_files, *, after_each_file=None) -> "list[Program]":
    """Does:    tokenizes and parses each `.ev` file in the order given, one Program per file.
    When:    driver/module_build.compile_module, which passes the analyzer's per-file
             module-structure checks as `after_each_file`; tests (test_path_validity_proofs,
             test_templates_names).
    Expects: source_files: an iterable of `Path`s to `.ev` files. after_each_file: a callable
             `(source_file, program)` run right after each file parses and before the next is
             read, or None when there are no per-file checks to run.
    Returns: the parsed Programs, in the same order as `source_files`.
    Mutates: nothing of its own; `after_each_file` may report diagnostics.
    Fails:   never quietly: a file that does not parse ends the build.
    Errors:  E1032, fatal, through _report_parse_escape when the parser raises SyntaxError, so
             the build fails with status 1. An OSError reading a file and anything
             `after_each_file` raises propagate.

    Each file is parsed under its absolute path, so `#line` directives and CES diagnostics are
    editor-clickable from the terminal. Running `after_each_file` between files means a fatal
    per-file check stops the build at the same point it always has.
    """
    programs = []
    for source_file in source_files:
        # Absolute path so `#line` directives + CES diagnostics are
        # editor-clickable from the terminal. source_file is a Path; str() is absolute.
        absolute_path = str(source_file.resolve())
        try:
            program = parse(
                tokenize(source_file.read_text(), source_file=absolute_path),
                source_file=absolute_path,
            )
        except SyntaxError as syntax_error:
            # A parser grammar mismatch must surface as a clean, located error —
            # never an uncaught Python traceback, and never as bare prose. This is
            # the escape hatch `expect` names — the one place a parser
            # SyntaxError becomes user-facing — so it reports through CES as
            # E1032. A parse failure stops the build with status 1.
            error_line, error_column = _syntax_error_location(syntax_error)
            _report_parse_escape(absolute_path, error_line, error_column, syntax_error)
        # A caller with no per-file checks to run (anything but the module build)
        # passes none.
        if after_each_file is not None:
            after_each_file(source_file, program)
        programs.append(program)
    return programs


def _syntax_error_location(exc: SyntaxError) -> tuple[int, int]:
    """Does:    finds the line and column of an escaping parser `SyntaxError`.
    When:    parse_source_files and driver/single_file.compile_file, just before
             _report_parse_escape.
    Expects: exc: the SyntaxError the parser raised.
    Returns: `(line, col)`: `lineno` / `offset` when set, else the numbers read from the
             message (`Line 64: ...` or `... at line 64, col 9`); 0 for either one not found.
    Mutates: nothing.
    Fails:   an unknown location degrades to `0, 0`; a located-nowhere diagnostic still beats
             prose.
    Errors:  never.

    `expect` in `parse/parser/shell.py` stamps `lineno`/`offset` on the raises that matter most
    (`expect`, the backtracking primitive whose escapes are the user-facing ones). The parser
    has ~200 other `raise SyntaxError` sites, most of which spell the line into the message
    instead, so the message is the fallback rather than the contract.
    """
    line = int(getattr(exc, "lineno", 0) or 0)
    col = int(getattr(exc, "offset", 0) or 0)
    if not line:
        m = re.search(r"\bline (\d+)", str(exc), re.IGNORECASE)
        if m:
            line = int(m.group(1))
    if not col:
        m = re.search(r"\bcol (\d+)", str(exc), re.IGNORECASE)
        if m:
            col = int(m.group(1))
    return line, col


class _SyntaxErrorSpan:
    """A span carrier for an escaping parser `SyntaxError`.

    The reporter takes `at=<node>` and reads its coordinates by `getattr`, never
    by type. A SyntaxError is not a node and there is no AST to point at — the
    file did not parse — so this carries the four numbers the protocol needs and
    nothing else.
    """

    __slots__ = ("line", "col", "end_line", "end_col")

    def __init__(self, line: int = 0, col: int = 0, end_line: int = 0, end_col: int = 0) -> None:
        """Does:    stores the four span coordinates of an escaping SyntaxError.
        When:    _report_parse_escape, building the `at=` it hands to report_fatal.
        Expects: line, col: the start, 1-based, or 0 when unknown. end_line, end_col: the end, or 0.
        Returns: nothing.
        Mutates: self: sets `line`, `col`, `end_line`, `end_col`.
        Fails:   never.
        Errors:  never.
        """
        self.line = line
        self.col = col
        self.end_line = end_line
        self.end_col = end_col


def _report_parse_escape(path: str, line: int, col: int, exc: SyntaxError) -> None:
    """Does:    reports an escaping parse failure as E1032 and ends the build with status 1.
    When:    parse_source_files and driver/single_file.compile_file, when the parser raises
             SyntaxError.
    Expects: path: the absolute source path. line, col: from _syntax_error_location. exc: the
             SyntaxError; its `end_lineno` / `end_offset` widen the caret when set.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E1032, fatal, so the build fails: a RecoverableError from report_fatal is caught
             and the build exits with status 1 (a file that does not parse leaves nothing to
             recover into). With no CES engine (direct library or unit-test use), the located
             prose goes to stderr and the build exits with status 1.

    The one site where a parser `SyntaxError` becomes user-facing (`expect`'s own comment
    draws that line). `detail` carries the parser's specific text, with its `Line N:` prefix
    removed, so the catalog message can stay generic. It ends the build exactly as the bare
    `print` + `sys.exit(1)` it replaced did.
    """
    # `str(exc)` appends Python's own " (line N)" once `lineno` is set, on top of
    # the parser's "Line N:" prefix — the location twice, in two spellings, next
    # to a location line that already states it. `msg` is the raw text.
    detail = getattr(exc, "msg", None) or str(exc)
    detail = re.sub(r"^Line \d+:\s*", "", detail)
    # E1032 reports a span, not a one-column point: with only a line/col and no
    # `at=`, `_frame_rows` would draw a single `^` with no extent, and
    # `_display_location` would have no range to widen to. `expect` carries the
    # offending token's END through SyntaxError's six-element location tuple, so
    # the caret covers the whole token.
    #
    # `at=` is duck-typed — `ces.span_of` reads `.line/.col/.end_line/.end_col`
    # off anything — so a plain carrier is enough here and no AST node has to be
    # reconstructed from an exception.
    at = _SyntaxErrorSpan(
        line=line,
        col=col,
        end_line=int(getattr(exc, "end_lineno", 0) or 0) or line,
        end_col=int(getattr(exc, "end_offset", 0) or 0) or col,
    )
    if ces._ces:
        try:
            ces._ces.report_fatal(1032, path, line, col, detail=detail, at=at)
        except ces.RecoverableError:
            pass
        sys.exit(1)
    # No CES engine (direct library / unit-test use): keep the located prose.
    print(f"\nerror: parse error in {path}\n  {exc}", file=sys.stderr)
    sys.exit(1)


def _merge_programs(programs: list[Program]) -> Program:
    """Does:    concatenates per-file Programs into one: classes, enums, interfaces, structs,
             unions, groups, FOREIGN declarations, FOREIGN constants and type binds,
             conversions, ALIASes and PRIMITIVE blocks.
    When:    driver/module_build.compile_module, after the per-file checks and the file-scoped
             ALIAS rewrite, to hand one Program to the analyzer.
    Expects: programs: the module's parsed Programs, one per file.
    Returns: a new Program holding every input's declarations, in input order; an empty
             Program for an empty list.
    Mutates: nothing; the input Programs are read, not changed.
    Fails:   never.
    Errors:  never.
    """
    classes: list[ClassDecl] = []
    enums: list[EnumDecl] = []
    interfaces: list[InterfaceDecl] = []
    structs: list[StructDecl] = []
    unions: list = []
    groups: list[GroupDecl] = []
    # The merged program must carry the FOREIGN declarations so
    # the emitter can tell a `FOREIGN BIND` call site (lowered to a direct
    # `::name(...)` C call) from a legacy `FOREIGN` one.
    foreigns: list = []
    foreign_constants: list = []
    foreign_type_binds: list = []
    conversions: list = []
    aliases: list = []
    # PRIMITIVE blocks (`PRIMITIVE opaque { }`, `PRIMITIVE Number { }`) carry
    # METHOD declarations, and this merge dropped the list entirely — so every
    # method a primitive declares ceased to exist the moment a module's files
    # were joined. `opaque->loaded` is declared in opaque.ev and called 16 times
    # in Formatter.ev, and after the merge nothing in the program says it exists.
    # Every other decl list here is carried; this one was simply missed.
    primitives_: list = []
    for p in programs:
        classes.extend(p.classes)
        enums.extend(p.enums)
        interfaces.extend(p.interfaces)
        structs.extend(p.structs)
        unions.extend(getattr(p, "unions", []) or [])
        groups.extend(p.groups)
        foreigns.extend(getattr(p, "foreigns", []))
        primitives_.extend(getattr(p, "primitives", []) or [])
        foreign_constants.extend(getattr(p, "foreign_constants", []))
        foreign_type_binds.extend(getattr(p, "foreign_type_binds", []))
        conversions.extend(getattr(p, "conversions", []) or [])
        # Carry aliases through the merge (already rewritten per-file; kept so
        # the second-pass existence check in _validate_namespaces can validate each
        # ALIAS target against the dep universe).
        aliases.extend(getattr(p, "aliases", []) or [])
    return Program(
        classes,
        enums,
        interfaces,
        structs,
        groups,
        aliases=aliases,
        foreigns=foreigns,
        foreign_constants=foreign_constants,
        foreign_type_binds=foreign_type_binds,
        conversions=conversions,
        unions=unions,
        primitives=primitives_,
    )
