# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/stmt_simple.py — statement dispatch, RETURN, calls, locals, assignment
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   StmtSimpleMixin: the statement dispatcher and the straight-line
#   statements — RETURN, call statements, local declarations, and every
#   assignment form.
#   One of the seven mixins that `shell.Parser` composes. It reads and writes the shared
#   parser state through `self` (typed for mypy by `_surface.ParserSurface`).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   class StmtSimpleMixin
#     parse_stmt() / _parse_stmt_dispatch()
#     _parse_keyword_leading_stmt() / _parse_brace_leading_stmt()
#     _reject_lowercase_keyword() / _parse_ident_leading_stmt()
#     parse_return() / parse_call()
#     _lookahead_is_typeref_start() / _parse_local_typeref_with_reference()
#     parse_vardecl() / _peek_past_chained_brackets()
#     parse_indexed_assign()
#     _scan_existing_multi_assign_lookahead() / _parse_single_return_discard()
#     _parse_discard_leading_multi_assign() / _parse_existing_multi_assign()
#     parse_assign() / parse_compound_assign() / parse_self_assign()
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.parse.parser.stmt_simple — statement dispatch and straight-line statements."""

from __future__ import annotations
import sys

from compiler.common import ces
from compiler.common import primitives
from compiler.common.ces import CompilerInvariantError
from compiler.parse.tokens import TK
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING
from .support import _RESERVED_UNIMPLEMENTED_KEYWORDS

if TYPE_CHECKING:
    from ._surface import ParserSurface

    _MixinBase = ParserSurface
else:
    _MixinBase = object


class StmtSimpleMixin(_MixinBase):
    # ── Statements ───────────────────────────────────────────────────────────

    def parse_stmt(self) -> Stmt:
        # P1a: capture source line + file for #line-directive injection at
        # emit time. Set on the result via a thin wrapper so downstream
        # parse_<x>() methods don't each have to remember to populate.
        """Does:    parses one statement and back-fills its line, source file and span.
        When:    parse_block, for each statement of a block; _parse_cstyle_for, for the step
                 clause of a C-style FOR.
        Expects: nothing; the cursor is at the statement's first token.
        Returns: the parsed Stmt, or whatever _parse_stmt_dispatch returned when it is None.
        Mutates: self.pos: advanced past the statement. The returned node: `line` and
                 `source_file` when its line was 0 (for `#line` injection at emit), then
                 `col`, `end_line`, `end_col` where each is still empty, so a finer
                 stamp from a construction site survives.
        Fails:   a node that refuses an attribute keeps it unset; the error is swallowed.
        Errors:  none of its own; _parse_stmt_dispatch's diagnostics and SyntaxError propagate.

        `source_file` stays coupled to the `line == 0` guard. Decoupling it adds `#line` rows that
        the golden baseline does not have (95 -> 103 in stringKeyedDictSmoke alone, drift across 40
        modules), so whether a pre-stamped statement should emit `#line` is an emit question for a
        deliberate re-baseline.
        """
        _start_tok = self.peek()
        _start_line = _start_tok.line
        result = self._parse_stmt_dispatch()
        if result is not None:
            # Statements get their range HERE rather than at ~100
            # construction sites. This back-fill is already the single choke
            # point every statement passes through, so one edit covers them all
            # and no statement START LINE moves — which is the property golden
            # can see, via the `(file, line)` #line dedup key.
            #
            # `source_file` STAYS COUPLED to the `line == 0` guard. Decoupling
            # it looks like a fix — a statement whose line was already stamped
            # currently never gets its file, so `_line_directive` (which needs
            # BOTH) emits nothing for it. But that behaviour is baked into the
            # golden baseline: decoupling ADDED `#line` rows, 95 -> 103 in
            # stringKeyedDictSmoke alone and drift across 40 modules.
            #
            # The MIRROR of this is just as real: pre-stamping
            # `line` makes the guard skip, so `source_file` is never set and
            # `#line` rows DISAPPEAR. Same coupling, opposite direction.
            #
            # So this is a real question — should a pre-stamped statement emit a
            # `#line`? — but it is an EMIT question with a deliberate
            # re-baseline, not something to change alongside span stamping.
            if getattr(result, "line", 0) == 0:
                try:
                    result.line = _start_line
                    result.source_file = self.source_file
                except (AttributeError, Exception):
                    pass
            # Fill only what is still empty, so a construction site that stamped
            # a PRECISE range keeps it — the statement-level extent is the
            # coarser approximation and must never overwrite the finer one.
            _end = self.tokens[self.pos - 1] if self.pos > 0 else _start_tok
            for _f, _v in (
                ("col", _start_tok.col),
                ("end_line", _end.end_line or _end.line),
                ("end_col", _end.end_col or _end.col),
            ):
                if hasattr(result, _f) and not getattr(result, _f, 0):
                    try:
                        setattr(result, _f, _v)
                    except (AttributeError, Exception):
                        pass
        return result

    # Keywords that are valid only at class scope (not inside a
    # method body or any other statement context). Seeing one of these
    # at statement-dispatch is almost certainly a missing-`}` symptom —
    # an inner block ate the parent's closing brace and parsing drifted
    # upward. We don't list CONSTANT here (it is valid as a
    # method-local).
    _CLASS_LEADER_KEYWORDS: frozenset[str] = frozenset(
        {
            "METHOD",
            "INIT",
            "CLEANUP",
            "FOREIGN_TYPE",
            "OVERRIDE",
            "FINAL",
            "ABSTRACT",
            "DEPRECATED",
            "AUTO",
            "PROTECTED",
        }
    )

    def _parse_keyword_leading_stmt(self, t) -> "Stmt | None":
        """Does:    dispatches a keyword-leading statement: CONSTANT, RETURN, the control-flow and
                 loop forms, ASSERT, UNREACHABLE!, SNAPSHOT, STACKTRACE, MATCH, WHEN, PANIC, LABEL,
                 TRY, BREAK, CONTINUE, SUPER(...), `UNSAFE { }`, and the `UNSAFE.<NAME>` and C-ABI
                 array (`C.size_t[] sizes`) local declarations.
        When:    _parse_stmt_dispatch, first after its missing-brace checks (extracted from it).
        Expects: t: the current token, not yet consumed.
        Returns: the parsed Stmt; BreakStmt / ContStmt with the optional same-line label;
                 None when `t` is not a keyword handled here, so the caller falls through to its
                 FOREIGN / INTERNAL / REFERENCE / MUTABLE branches.
        Mutates: self.pos: advanced past the statement.
        Fails:   returns None for an unhandled token.
        Errors:  E1163 through report_error for a reserved-but-unimplemented keyword
                 (NO_RETURN, FREEZE, POISON, FENCE, FOREACH); E1164 through report_error for a bare
                 `UNREACHABLE` (situation unreachable_bang) and for `THROW` (renamed to PANIC,
                 situation throw_to_panic); each stops the pass, so the build fails, then a
                 SyntaxError. E4004 for an unlabelled BREAK and E4005 for an unlabelled CONTINUE
                 outside any loop, through report_error with stop_compilation=False: counted, so
                 the build fails, while parsing goes on and the statement is marked `refused`
                 (its follower is not E4001). The dispatched parsers' diagnostics propagate.

        A labelled BREAK is legal inside a labelled bare block, and whether a labelled CONTINUE's
        label names a loop (E4035) only the analyzer knows, so the loop-depth checks apply to the
        unlabelled forms only. A scalar `C.size_t n` stays a parse error (I.D.x: only the array form
        is a local declaration).
        """
        if t.kind == TK.KEYWORD:
            # Reserved-but-unimplemented failure-vocabulary names. The
            # bare keyword is claimed (so it can't be an identifier) but has
            # no V1 semantics. `NO_RETURN`'s verified-divergence modifier is
            # deferred to V3; FREEZE/POISON/FENCE are
            # reserved LLVM low-level vocabulary with no surface yet.
            if t.value in _RESERVED_UNIMPLEMENTED_KEYWORDS:
                _detail = _RESERVED_UNIMPLEMENTED_KEYWORDS[t.value]
                if ces._ces:
                    ces._ces.report_error(
                        1163,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        detail=f"{t.value}: {_detail}",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: `{t.value}` is a reserved keyword with no "
                    f"V1 implementation ({_detail}). It is reserved so programs "
                    f"cannot bind it as an identifier."
                )
            if t.value == "CONSTANT":
                return self.parse_local_constant()
            if t.value == "RETURN":
                return self.parse_return()
            if t.value == "IF":
                return self.parse_if()
            if t.value == "WHILE":
                return self.parse_while()
            if t.value == "SYNCHRONIZED":
                return self.parse_synchronized()
            # V1 Part E — `UNSAFE { ... }` block. Only when UNSAFE is
            # followed by `{`; `UNSAFE.<NAME>` (DOT) falls through to the
            # vardecl path (`parse_typeref` consumes the runtime-adjective
            # prefix). The two never collide.
            if t.value == "UNSAFE" and self.peek_ahead(1).kind == TK.LBRACE:
                return self.parse_unsafe_block()
            if t.value == "CONCURRENT":
                return self.parse_concurrent()
            if t.value == "DETACHED":
                return self.parse_concurrent_detached()
            if t.value == "PARALLEL":
                return self.parse_parallel()
            if t.value == "FOR":
                return self.parse_for()
            if t.value == "HOTLOOP":
                return self.parse_hotloop()
            if t.value == "LOOP":
                return self.parse_loop_stmt()
            if t.value in ("ASSERT", "ASSERT!"):
                return self.parse_assert()
            if t.value == "UNREACHABLE!":
                return self.parse_unreachable()
            if t.value == "UNREACHABLE":
                if ces._ces:
                    ces._ces.report_error(
                        1164,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        situation="unreachable_bang",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: `UNREACHABLE` is not a statement — did you "
                    f"mean `UNREACHABLE!` (the always-on impossible-marker)? The "
                    f"`!` is required."
                )
            if t.value == "SNAPSHOT":
                return self.parse_snapshot()
            if t.value == "STACKTRACE":
                return self.parse_stacktrace()
            if t.value == "UNTIL":
                return self.parse_until_loop()
            if t.value == "DO":
                return self.parse_do_while()
            if t.value == "REPEAT":
                return self.parse_repeat()
            if t.value == "MATCH":
                return self.parse_match()
            if t.value == "WHEN":
                return self.parse_when_implements()
            if t.value == "PANIC":
                return self.parse_throw()
            if t.value == "THROW":
                if ces._ces:
                    ces._ces.report_error(
                        1164,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        situation="throw_to_panic",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: `THROW` has been renamed to `PANIC` (#4, "
                    f"2026-06-26) — same mechanism, update the keyword. "
                    f"`TRY`/`FINALLY` are unchanged; `CATCH` is now `RECOVER`."
                )
            if t.value == "LABEL":
                return self.parse_label_stmt()
            if t.value == "TRY":
                return self.parse_try()
            if t.value == "BREAK":
                # `BREAK <label>`: the optional identifier names a lexically
                # enclosing LABEL block. Whether it encloses (E4023) is checked
                # in analyze, the only phase that knows the label set. A bare BREAK is unchanged.
                _br_tok = self.advance()
                _br_label = None
                _nxt = self.peek()
                if _nxt.kind == TK.IDENT and _nxt.line == _br_tok.line:
                    _br_label = self.advance().value
                # 4004: BREAK outside any loop — but a LABELLED break is legal
                # inside a labelled BARE BLOCK, which is not a loop, so the
                # depth check applies to the UNLABELLED form only.
                #
                # Reported WITHOUT stopping the parse (as E1184 is): a fatal here unwound to the
                # class-member recovery, which drops the whole method (E6020 for a TaskStarter
                # missing start()) and, from inside a nested block, resyncs on the wrong `}`
                # (E1001 at top level). The mistake is one statement; the parse around it is
                # sound, so it is reported once and the statement is kept, marked `refused`.
                if ces._ces and _br_label is None and self._loop_depth == 0:
                    ces._ces.report_error(
                        4004,
                        self.source_file,
                        _br_tok.line,
                        getattr(_br_tok, "col", 0),
                        stop_compilation=False,
                        at=_br_tok,
                    )
                    return BreakStmt(label=_br_label, refused=True)
                return BreakStmt(label=_br_label)
            if t.value == "CONTINUE":
                # `CONTINUE <label>` names a lexically enclosing LABEL LOOP.
                # Unlike BREAK, the label must belong to a loop —
                # a bare block has no "top" to return to — but that is checked in
                # analyze, where the label's target is known.
                _cont_tok = self.advance()
                _cont_label = None
                _cnxt = self.peek()
                if _cnxt.kind == TK.IDENT and _cnxt.line == _cont_tok.line:
                    _cont_label = self.advance().value
                # 4005: CONTINUE outside any loop — UNLABELLED form only. A
                # labelled CONTINUE also requires a loop, but only the ANALYZER
                # knows whether the named label belongs to one; firing 4005 here
                # preempted the specific E4035 ("CONTINUE needs a label that
                # names a loop") and told the developer the wrong thing. The
                # parser cannot see the label's target, so it defers.
                # Not stopping the parse, for the reason given at E4004 above.
                if ces._ces and _cont_label is None and self._loop_depth == 0:
                    ces._ces.report_error(
                        4005,
                        self.source_file,
                        _cont_tok.line,
                        getattr(_cont_tok, "col", 0),
                        stop_compilation=False,
                        at=_cont_tok,
                    )
                    return ContStmt(label=_cont_label, refused=True)
                return ContStmt(label=_cont_label)
            if t.value == "SUPER" and self.peek_ahead(1).kind == TK.LPAREN:
                return self.parse_super_stmt()
            # `UNSAFE.<NAME> name = ...` local
            # declaration. UNSAFE.HANDLE / UNSAFE.MUTEX / UNSAFE.CONDVAR
            # at statement-leading position routes through parse_vardecl
            # (which calls parse_typeref, which already accepts the
            # UNSAFE prefix).
            if t.value == "UNSAFE" and self.peek_ahead(1).kind == TK.DOT:
                return self.parse_vardecl()
            # A native array of a C-ABI type (`C.size_t[] sizes`) is a local
            # declaration (I.D.x): its element size comes
            # from the target's C type, and an element read into Envzn becomes a
            # fixed-width integer. Only the ARRAY form — a scalar `C.size_t n` stays a
            # parse error, as I.D.x's example says.
            if t.value in self._C_ABI_TYPE_NAMES and self.peek_ahead(1).kind == TK.LBRACKET:
                return self.parse_vardecl()
        return None

    def _parse_brace_leading_stmt(self, t) -> Stmt:
        """Does:    parses a `{`-leading statement as an anonymous block.
        When:    _parse_stmt_dispatch, after the keyword and `.`-leading forms (extracted from it,
                 T1-E.3).
        Expects: t: the current token, not yet consumed.
        Returns: a BlockStmt holding the block's statements when `t` is `{`; None otherwise
                 (annotated as Stmt).
        Mutates: self.pos: advanced past the block.
        Fails:   returns None when `t` is not `{`.
        Errors:  none of its own; parse_block's diagnostics and SyntaxError propagate.

        Envzn has no set literal, so `{` at statement position means scope and nothing else (the
        set-literal scan and its E1165 / E1166 are retired). An empty
        `{ }` is a lint advisory (W10066, analyze/empty_block_diagnostics.py), not a parse rule.
        """
        if t.kind == TK.LBRACE:
            # Otherwise — anonymous block. An empty `{ }` is a semantic smell,
            # not a parse rule: the `envzn lint` advisory detector owns it now
            # (W10066, analyze/empty_block_diagnostics.py), per the phase-
            # responsibility contract that keeps Envzn rules out of the parser.
            body = self.parse_block()
            return BlockStmt(body)

        return None  # type: ignore[return-value]

    # E1139. Envzn keywords are UPPERCASE, so a lowercase `if`/`while`/`for`
    # tokenises as an ordinary IDENT. `if (x > 3) { ... }` then parsed as a CALL to an
    # undefined function `if` followed by a DETACHED block — and emitted exactly that:
    # `if_((x > 3)); { ... }`, which drops the condition and runs the body
    # UNCONDITIONALLY. A typo silently changed the program's meaning. Catch it in the
    # parser and say what is wrong.
    #
    # Scoped DELIBERATELY to statement-INTRODUCING keywords. A blanket "lowercase form of
    # any keyword" rule would be wrong: STEP, VALUE, TYPE, FROM, TO, GROUP and VERSION are
    # all keywords AND perfectly good variable names (`int32 step = 1` must keep working).
    # The words below are ones no one names a variable, and the follow-token guard means a
    # bare `match = 3` (assignment to a variable called `match`) still parses fine.
    _STMT_KEYWORDS_LOWER = frozenset(
        {
            "if",
            "else",
            "while",
            "for",
            "foreach",
            "when",
            "match",
            "return",
            "repeat",
            "loop",
            "try",
            "catch",
            "finally",
            "throw",
            "break",
            "continue",
            "panic",
            "unreachable",
            "assert",
            "recover",
            "cleanup",
        }
    )

    def _reject_lowercase_keyword(self, t) -> None:
        """Does:    reports a lowercase statement keyword (`if`, `while`, `return`, ...) used as
                 one.
        When:    _parse_ident_leading_stmt, on every IDENT that leads a statement.
        Expects: t: the leading IDENT token.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when the word is not in _STMT_KEYWORDS_LOWER, or when the next token
                 is not `(`, an identifier or `{`, so `match = 3` still assigns to a variable.
        Errors:  E1139 through report_error, which stops the pass, so the build fails; reported only
                 when a CES engine is active.

        Without it, `if (x > 3) { ... }` parsed as a call to an undefined function `if` followed by
        a detached block, emitted `if_((x > 3)); { ... }`, and ran the body unconditionally.
        """
        word = t.value
        if word not in self._STMT_KEYWORDS_LOWER:
            return
        # Only when it is being USED as a statement keyword: followed by `(` (if/while),
        # an identifier (`return x`, `for i`), or `{`. An assignment/field/index/call-arrow
        # follow-token means it is genuinely an identifier, so leave it alone.
        nxt = self.peek_ahead(1)
        if nxt.kind not in (TK.LPAREN, TK.IDENT, TK.LBRACE):
            return
        if ces._ces:
            ces._ces.report_error(
                1139,
                self.source_file,
                t.line,
                getattr(t, "col", 0),
                detail=(
                    f"'{word}' is not a keyword — Envzn keywords are UPPERCASE. "
                    f"Did you mean '{word.upper()}'? As written it reads as a call to "
                    f"an undefined function named '{word}'."
                ),
                at=t,
            )

    def _parse_ident_leading_stmt(self, t) -> "Stmt | None":
        """Does:    dispatches an IDENT-leading statement: a local declaration, an indexed or
                 indexed-field store, an assignment or field-path assignment, a bare-name
                 multi-assign, a call, a compound assignment, a method-call chain, or postfix
                 `++` / `--`.
        When:    _parse_stmt_dispatch, after the keyword, `.`, `{` and `$?` forms (extracted from
                 it).
        Expects: t: the current token, not yet consumed.
        Returns: the parsed Stmt (an ExprStmt for call chains, `Tools.shout(3)` and
                 `_ev_getArrAt` / `_ev_setArrAt` / `_ev_takeArrAt`); None when `t` is not an IDENT
                 or no IDENT shape matched, so the caller falls through to its final
                 unexpected-token error.
        Mutates: self.pos: advanced past the statement.
        Fails:   returns None when no shape matches.
        Errors:  E1139 through _reject_lowercase_keyword; the dispatched parsers' diagnostics and
                 SyntaxError propagate.

        `name[...]` is told apart from `int32[N] arr` by walking past every chained bracket pair
        (_peek_past_chained_brackets) and reading the token after it.
        """
        if t.kind == TK.IDENT:
            self._reject_lowercase_keyword(t)
            nxt = self.peek_ahead(1)
            if nxt.kind == TK.LBRACKET:
                # Disambiguate type-decl (`int32[N] arr`) from cell-assign
                # (`arr[i] op rhs`, possibly chained `arr[i][j] op rhs`).
                # Walk past every chained `[...]` pair starting at
                # peek_ahead(1) and inspect the token immediately after.
                # If it's an assign op → cell-assign; otherwise vardecl.
                pos = self._peek_past_chained_brackets(start=1)
                after = self.peek_ahead(pos).kind if pos >= 0 else None
                if after == TK.DOT:
                    # `arr[i].field[.field…] <op> rhs` — a FIELD STORE rooted at
                    # an indexed cell (struct / value-class element in a value
                    # array). Walk the `.field` chain and inspect the terminal
                    # token: an assign op → indexed field-store; `->` → a method
                    # call on the field path (ExprStmt). Mirrors the bare-name
                    # `name.field <op> rhs` dispatch below.
                    fpos = pos
                    while (
                        self.peek_ahead(fpos).kind == TK.DOT
                        and self.peek_ahead(fpos + 1).kind == TK.IDENT
                    ):
                        fpos += 2
                    tail = self.peek_ahead(fpos).kind
                    if tail in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                        return self.parse_indexed_assign()
                    if tail == TK.ARROW:
                        return ExprStmt(self.parse_expr())
                if after in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                    return self.parse_indexed_assign()
                if after == TK.ARROW:
                    # Static-style method call on a parametric type, e.g.
                    # `Switchboard[T]->getInstance()->...`. Route to the
                    # expression parser; the result is an ExprStmt.
                    return ExprStmt(self.parse_expr())
                return self.parse_vardecl()
            if nxt.kind in (TK.IDENT, TK.QUESTION, TK.LT, TK.KEYWORD, TK.DOUBLE_COLON):
                return self.parse_vardecl()
            if nxt.kind in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                # =@ in assignment position (rebind a HANDLE-mode local).
                return self.parse_assign()
            if nxt.kind == TK.COMMA:
                # E2067 follow-on: bare-name multi-assign to pre-declared
                # locals, `name1, name2(, name3)* <op> expr`. Lets a method
                # body capture a tuple-returning call into return slots
                # without re-declaring (and shadowing) them. Recognise the
                # pattern by lookahead — a sequence of IDENT/COMMA tokens
                # terminated by `=`, `:=`, or `=@`.
                lookahead = self._scan_existing_multi_assign_lookahead()
                if lookahead is not None:
                    return self._parse_existing_multi_assign(lookahead)
            if nxt.kind == TK.LPAREN:
                # A native array's cell accessor in statement position (`_ev_setArrAt(…)`)
                # is an expression, not a call: parse_primary owns its spelling.
                if t.value in ("_ev_getArrAt", "_ev_setArrAt", "_ev_takeArrAt"):
                    return self.spanned(ExprStmt(self.parse_expr()), t)
                return self.parse_call()
            if nxt.kind in (
                TK.PLUS_ASSIGN,
                TK.MINUS_ASSIGN,
                TK.STAR_ASSIGN,
                TK.SLASH_ASSIGN,
                TK.PERCENT_ASSIGN,
            ):
                return self.parse_compound_assign()
            if nxt.kind == TK.ARROW:
                return ExprStmt(self.parse_expr())
            # Chained-LHS shape: `name.field[.field…] <op> rhs` — assignment
            # to a field path on a local var. Walk the chain and route to
            # parse_assign if it terminates in an assign op; an `->` along
            # the way means it's a method-call chain → ExprStmt instead.
            if nxt.kind == TK.DOT:
                pos = 1
                while (
                    self.peek_ahead(pos).kind == TK.DOT
                    and self.peek_ahead(pos + 1).kind == TK.IDENT
                ):
                    pos += 2
                tail = self.peek_ahead(pos).kind
                if tail in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                    return self.parse_assign()
                if tail == TK.ARROW:
                    return ExprStmt(self.parse_expr())
                # `Tools.shout(3)` — a NAMESPACE method called as a statement.
                # The grammar's expr_stmt admits it, but the walk above ended on
                # the `(` and returns nothing, so without this it would fall
                # through to E1032.
                if tail == TK.LPAREN:
                    return ExprStmt(self.parse_expr())
            # Postfix ++/-- as a statement (`i++`).
            if nxt.kind in (TK.PLUSPLUS, TK.MINUSMINUS):
                return ExprStmt(self.parse_expr())
        return None

    def _parse_stmt_dispatch(self) -> Stmt:
        """Does:    picks the statement form from the current token and parses it.
        When:    parse_stmt.
        Expects: nothing; the cursor is at the statement's first token.
        Returns: the parsed Stmt. `REFERENCE T x =@ ...` and `MUTABLE REFERENCE T x =@ ...` come
                 back as a VarDecl with `is_reference` / `is_mutable_reference` set on its type and
                 `binding_form_checked` True, or a MultiAssignStmt with the flag on its first type.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly; a token that starts no statement raises.
        Errors:  E1026 for a stray `;`, reported with a deletion fix and no raise of its
                 own. E1117 for a class-leader keyword or PRIVATE at statement scope while a block
                 is open, at that block's opening. E1141 for INTERNAL on a local (I.N.f).
                 E1111 for a REFERENCE / MUTABLE REFERENCE local bound with anything but `=@`.
                 E1142 for MUTABLE not followed by REFERENCE. E1023 for `=>` outside ASSERT.
                 Each is fatal, so the build fails, and all but E1026 are followed by a
                 SyntaxError. E1167 through report_error for `$?` in any shape but a return
                 discard, then a SyntaxError. Anything else ends in a SyntaxError carrying the
                 token's six-element location tuple, which escapes to parse/driver as E1032. The
                 dispatched parsers' diagnostics propagate.

        The final E1136 branch (`$?` in expression position) cannot fire: every `$?`-leading token
        already returned or raised in the E1167 branch above it.
        """
        t = self.peek()
        # E1026: stray semicolon at statement position. The only
        # legitimate `;` is inside a C-style FOR header (consumed by
        # _parse_cstyle_for); anything else is the legacy "no semicolons in
        # Envzn" violation.
        if t.kind == TK.SEMICOLON:
            if ces._ces:
                # The fix is a DELETION, and it is exact: the offending
                # token is in hand, so the span is its own extent and the replacement
                # is empty. This is the shape every mechanical parse fix takes.
                from compiler.common.fixits import delete

                ces._ces.report_fatal(
                    1026,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    fix=delete(t, "semicolon"),
                    at=t,
                )
        # Class-leader keyword at statement scope — fire E1117
        # pointing at the topmost open scope (the still-open block
        # whose `}` is missing). Only fires when `_open_scopes` is
        # non-empty (meaning we're inside SOME block, which is the only
        # situation where a class-leader-at-statement-scope is a missing-
        # brace symptom rather than a top-of-file syntax error).
        if t.kind == TK.KEYWORD and t.value in self._CLASS_LEADER_KEYWORDS and self._open_scopes:
            top = self._open_scopes[-1]
            if ces._ces:
                ces._ces.report_fatal(1117, self.source_file, top[0], top[1], at=top[3])
            raise SyntaxError(
                f"Line {t.line}: class-leader keyword `{t.value}` seen at "
                f"statement scope; the {top[2]} opened at line {top[0]}:{top[1]} "
                f"is still open — an inner block is likely missing its `}}`."
            )
        # PRIVATE is special — it's both a class-leader modifier AND a
        # legal modifier for class-field declarations, so we only fire
        # E1117 when PRIVATE is followed by METHOD / CONSTANT-less /
        # FINAL / OVERRIDE / etc. (the class-leader contexts). At
        # statement scope, PRIVATE followed by anything is a missing-
        # brace symptom — there's no `PRIVATE` local statement form.
        if t.kind == TK.KEYWORD and t.value == "PRIVATE" and self._open_scopes:
            top = self._open_scopes[-1]
            if ces._ces:
                ces._ces.report_fatal(1117, self.source_file, top[0], top[1], at=top[3])
            raise SyntaxError(
                f"Line {t.line}: class-leader keyword `PRIVATE` seen at "
                f"statement scope; the {top[2]} opened at line {top[0]}:{top[1]} "
                f"is still open — an inner block is likely missing its `}}`."
            )
        r = self._parse_keyword_leading_stmt(t)
        if r is not None:
            return r
        if t.kind == TK.DOT:
            # Disambiguate by walking the chain `.field (.field)*` and
            # peeking what follows:
            #   <chain> ->  ...    → method-call statement (ExprStmt)
            #   <chain> ++ / --    → postfix increment of the field (ExprStmt)
            #   <chain> = / := / =@ → self-assign (chained or bare)
            #   anything else      → fall through; parse_self_assign emits
            #                        a clear error.
            pos = 0
            while self.peek_ahead(pos).kind == TK.DOT and self.peek_ahead(pos + 1).kind == TK.IDENT:
                pos += 2
            if self.peek_ahead(pos).kind in (TK.ARROW, TK.PLUSPLUS, TK.MINUSMINUS):
                return ExprStmt(self.parse_expr())
            return self.parse_self_assign()
        r = self._parse_brace_leading_stmt(t)
        if r is not None:
            return r
        if t.kind == TK.DISCARD:
            # `$?` leading a statement is a return-discard. Two legal shapes:
            #   `$?, ... := f()`  — multi-return destructure with a discarded
            #      slot (any mix of `$?`, bare-IDENT, `Typeref IDENT` slots),
            #      parsed by a dedicated helper (the bare-name lookahead
            #      doesn't accept typed slots).
            #   `$? := call()`    — single-return discard: evaluate the call
            #      and drop its one result. Lowers to a bare ExprStmt.
            # Anything else is a compile error.
            if self.peek_ahead(1).kind == TK.COMMA:
                return self._parse_discard_leading_multi_assign()
            if self.peek_ahead(1).kind in (TK.ASSIGN, TK.DEEP_ASSIGN):
                return self._parse_single_return_discard()
            if ces._ces:
                ces._ces.report_error(1167, self.source_file, t.line, getattr(t, "col", 0), at=t)
            raise SyntaxError(
                f"Line {t.line}: `$?` is valid only as a return discard — "
                f"`$? := call()` (single) or `$?, name := f()` (multi-return slot)"
            )
        r = self._parse_ident_leading_stmt(t)
        if r is not None:
            return r
        # Prefix ++/-- as a statement (`++i`).
        if t.kind in (TK.PLUSPLUS, TK.MINUSMINUS):
            return ExprStmt(self.parse_expr())
        if t.kind == TK.KEYWORD and t.value == "FOREIGN":
            # Inline FOREIGN { ... } statement block — embeds raw C++.
            # The lexer captures the body as a single TK.RAW_TEXT token (see
            # tokens.py FOREIGN-block raw mode); consume it directly.
            if self.peek_ahead(1).kind == TK.LBRACE:
                fb_tok = self.advance()  # consume FOREIGN
                self.expect(TK.LBRACE)
                cpp_text = self.expect(TK.RAW_TEXT).value
                self.expect(TK.RBRACE)
                return ForeignBlockStmt(cpp_text.strip(), line=fb_tok.line)
            # FOREIGN (I.N.h) — `FOREIGN::name(args)` as an expression-statement
            # (return value discarded). Delegates to parse_expr → parse_primary's
            # FOREIGN branch, wrapped in ExprStmt for the void-call case.
            return ExprStmt(self.parse_expr())
        if t.kind == TK.KEYWORD and t.value == "INTERNAL":
            # Visibility (I.N.f): INTERNAL is a top-level modifier only; never
            # permitted on local variable declarations inside a method body.
            if ces._ces:
                ces._ces.report_fatal(
                    1141, self.source_file, t.line, getattr(t, "col", 0), situation="on_local", at=t
                )
            raise SyntaxError(
                f"Line {t.line}: `INTERNAL` may not be applied to local "
                f"variables. It applies only to top-level concrete CLASS / "
                f"ENUM / STRUCT declarations. "
                f"See ENVZN_CONSTITUTION.md §I.N.f."
            )
        if t.kind == TK.KEYWORD and t.value == "REFERENCE":
            # `REFERENCE T x =@ init` — HANDLE-mode local declaration.
            # The canonical bind operator for non-owning references is
            # `=@`. E1111 enforces this: `=` or `:=` on a REFERENCE LHS
            # would imply a copy/move of the referent, which is wrong
            # for non-owning handles. (Earlier preview code silently
            # promoted `=` to `=@`; that hid the bug at primitive-T
            # instantiations where storage emits didn't honor HANDLE
            # registration. The strict-op rule makes the discipline
            # explicit at the source level.)
            ref_tok = self.advance()  # consume REFERENCE
            decl = self.parse_vardecl(_reference_consumed=True)
            if isinstance(decl, VarDecl):
                if decl.op != "=@":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1111,
                            self.source_file,
                            ref_tok.line,
                            getattr(ref_tok, "col", 0),
                            at=ref_tok,
                        )
                    raise SyntaxError(
                        f"Line {ref_tok.line}: REFERENCE types require "
                        f"usage of `=@` for assignment. See E1111."
                    )
                decl.type.is_reference = True
                decl.binding_form_checked = True  # E1111 held (DECLARED_BINDING_FORM)
            elif isinstance(decl, MultiAssignStmt):
                # Multi-decl with REFERENCE on the first slot:
                # `REFERENCE V? handle, STATUS s := recv->call(...)`.
                # Mark the first slot's typeref so the lifetime analyzer
                # records a guarantor for `handle` (the rest of the
                # extras' REFERENCE-ness comes from the per-slot parse
                # path in parse_vardecl). Multi-assign's operator-shape
                # constraint is handled at the analyzer level (the op
                # has to be compatible with REFERENCE on the first slot).
                decl.first_type.is_reference = True
            return decl
        if t.kind == TK.KEYWORD and t.value == "MUTABLE":
            # `MUTABLE REFERENCE T x =@ init` — exclusive-reference local
            # declaration. Same `=@` discipline as REFERENCE (E1111).
            mut_tok = self.peek()
            nxt = self.peek_ahead(1)
            if nxt.kind != TK.KEYWORD or nxt.value != "REFERENCE":
                if ces._ces:
                    ces._ces.report_fatal(
                        1142, self.source_file, mut_tok.line, getattr(mut_tok, "col", 0), at=mut_tok
                    )
                raise SyntaxError(
                    f"Line {mut_tok.line}: MUTABLE must be followed by "
                    f"REFERENCE — write `MUTABLE REFERENCE T name =@ …`. "
                    f"See ENVZN_CONSTITUTION.md §Memory Model."
                )
            self.advance()  # consume MUTABLE
            self.advance()  # consume REFERENCE
            decl = self.parse_vardecl(_reference_consumed=True)
            if isinstance(decl, VarDecl):
                if decl.op != "=@":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1111,
                            self.source_file,
                            mut_tok.line,
                            getattr(mut_tok, "col", 0),
                            at=mut_tok,
                        )
                    raise SyntaxError(
                        f"Line {mut_tok.line}: MUTABLE REFERENCE types "
                        f"require usage of `=@` for assignment. See E1111."
                    )
                decl.type.is_mutable_reference = True
                decl.binding_form_checked = True  # E1111 held (DECLARED_BINDING_FORM)
            elif isinstance(decl, MultiAssignStmt):
                decl.first_type.is_mutable_reference = True
            return decl
        # Reserved-token discipline — `=>` only valid in ASSERT.
        if t.kind == TK.FAT_ARROW:
            if ces._ces:
                ces._ces.report_fatal(
                    1023,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    detail="`=>` is reserved for ASSERT; use LAMBDA for a lambda",
                    at=t,
                )
            raise SyntaxError(
                f"Line {t.line}: `=>` is reserved for ASSERT "
                f'(`ASSERT(cond) => "msg"`). For lambdas use `LAMBDA x: …` '
                f"or `LAMBDA(x, y) {{ … }}`."
            )
        # `$?` is a return-discard marker, not a value — reaching the atom
        # parser means it was written in expression position (a call argument,
        # `obj->foo($?)`, or a sub-expression). It is legal only in return
        # position (`$? := call()` / `a, $? := f()`), both handled in the
        # statement dispatch / multi-assign LHS before parse_expr is reached.
        if t.kind == TK.DISCARD:
            if ces._ces:
                ces._ces.report_fatal(1136, self.source_file, t.line, getattr(t, "col", 0), at=t)
            raise SyntaxError(
                f"Line {t.line}: `$?` is a return-discard, not a value — it "
                f"cannot be a call argument. It may only discard a return: "
                f"`$? := call()` or `$?, name := f()`"
            )
        # Carries the token's START and END in SyntaxError's six-element
        # location tuple, exactly as `expect` does (shell.py): this raise is the
        # expression parser's residual and ESCAPES to E1032. Without the tuple
        # the driver recovered the line from the message text and no column at
        # all, so E1032 rendered at `:N:0` with no source frame and no caret.
        raise SyntaxError(
            f"Line {t.line}: unexpected token {t.kind.value} ({t.value!r})",
            (self.source_file, t.line, t.col, None, t.end_line or t.line, t.end_col or t.col),
        )

    def parse_return(self) -> ReturnStmt | MultiReturnStmt:
        """Does:    parses `RETURN`, `RETURN (expr)` or `RETURN (a, b, ...)`.
        When:    _parse_keyword_leading_stmt, on RETURN.
        Expects: nothing; the cursor is at RETURN.
        Returns: ReturnStmt(None) for a bare RETURN, ReturnStmt(expr) for one value, MultiReturnStmt
                 for several.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E3022 for RETURN inside a CLEANUP block; E7025 when the method has named returns
                 and the RETURN is followed on its line by anything but `(`; each fatal, so the
                 build fails, and reported only when a CES engine is active. SyntaxError from
                 expect; parse_expr's diagnostics propagate.
        """
        return_tok = self.expect(TK.KEYWORD, "RETURN")
        # 3022: RETURN inside a CLEANUP block.
        if ces._ces and self._cleanup_depth > 0:
            ces._ces.report_fatal(
                3022,
                self.source_file,
                return_tok.line,
                getattr(return_tok, "col", 0),
                at=return_tok,
            )
        # 7025: RETURN must use parens when method has named returns.
        if (
            ces._ces
            and self._cur_named_returns > 0
            and self.peek().kind != TK.LPAREN
            and self.peek().line == return_tok.line
        ):
            ces._ces.report_fatal(
                7025,
                self.source_file,
                return_tok.line,
                getattr(return_tok, "col", 0),
                at=return_tok,
            )
        if self.peek().kind == TK.LPAREN:
            self.advance()
            exprs = [self.parse_expr()]
            while self.peek().kind == TK.COMMA:
                self.advance()
                exprs.append(self.parse_expr())
            self.expect(TK.RPAREN)
            if len(exprs) == 1:
                return ReturnStmt(exprs[0])
            return MultiReturnStmt(exprs)
        return ReturnStmt(None)

    def parse_call(self):
        """Does:    parses a bare `name(args)` call statement.
        When:    _parse_ident_leading_stmt, for an IDENT followed by `(`.
        Expects: nothing; the cursor is at the name.
        Returns: an ExprStmt wrapping MethodCallExpr: on `Stdio` with `io_shortcut` set for `print`
                 / `printline` (an implicit `$?` discard), otherwise on SelfRef.
                 Both carry `used_arrow=True`, so the I.F.i dot-vs-arrow check does not fire on a
                 synthetic receiver.
        Mutates: self.pos: advanced past the closing `)`.
        Fails:   never quietly.
        Errors:  SyntaxError from expect; parse_expr's diagnostics propagate.

        A bare `name(args)` statement is the same construct as `name(args)` in expression position,
        and parses to the same node: a bare callee string with no receiver could not be resolved by
        `resolve_params`, and every build_ir normalization pass would skip it. One construct, one
        node.
        """
        _start = self.peek()  # synthetic nodes below
        callee = self.expect(TK.IDENT).value
        self.expect(TK.LPAREN)
        args: list[Expr] = []
        while self.peek().kind != TK.RPAREN:
            args.append(self.parse_expr())
            if self.peek().kind == TK.COMMA:
                self.advance()
        self.expect(TK.RPAREN)
        if callee in ("print", "printline"):
            # A bare `print` / `printline` statement is
            # the one shorthand — it resolves to the `Stdio` singleton
            # (not the implicit-self `CallStmt`) and carries an implicit
            # `$?` discard so the fire-and-forget form needs no explicit
            # consumption. Mirrors the postfix-expression rewrite.
            _mc = self.spanned(
                MethodCallExpr(VarRef("Stdio"), callee, args, used_arrow=True), _start
            )
            _mc.io_shortcut = True
            return ExprStmt(_mc)
        # A bare `name(args)` STATEMENT is the SAME construct as `name(args)` in
        # EXPRESSION position, and parses to the same node. `_parse_postfix`
        # produces `MethodCallExpr(SelfRef(), ...)` for the expression
        # form; a separate statement node whose `callee` is a bare STRING with
        # no receiver could carry no owner, `resolve_params` could not resolve
        # it, and every build_ir normalization pass would silently skip it. One
        # construct, one node.
        #
        # `used_arrow=True` mirrors expr.py exactly: a synthetic implicit-self call
        # has no source `.`, so the I.F.i dot-vs-arrow check must not fire. The
        # `print`/`printline` shortcut above is this same rewrite, applied years
        # ago to the two names that could not work without a real receiver.
        return ExprStmt(
            self.spanned(
                MethodCallExpr(self.spanned(SelfRef(), _start), callee, args, used_arrow=True),
                _start,
            )
        )

    def _lookahead_is_typeref_start(self) -> bool:
        """Does:    decides whether the next multi-assign slot starts a type (the per-slot
                 `Type name` form) or a bare name (the pre-declared-extras form).
        When:    parse_vardecl, after the first comma of a multi-assign;
                 _parse_discard_leading_multi_assign, for each slot after the first.
        Expects: nothing; the cursor is at the slot's first token.
        Returns: True for REFERENCE, MUTABLE or LAMBDA; for `{`; for an IDENT followed by an IDENT,
                 `?`, `[`, `::` or OF. Leading `$?` slots are skipped and the first non-discard
                 slot decides (`int32 a, $?, int32 b := f()` is per-slot). False otherwise,
                 including a `$?` with no comma after it.
        Mutates: nothing; a pure peek.
        Fails:   never.
        Errors:  never.

        `{` still answers True, although the `{T}` and `{K: V}` type shorthands no longer exist.
        """
        idx = 0
        # Skip any leading $? slots (each consumes 2 tokens: DISCARD + COMMA).
        while self.peek_ahead(idx).kind == TK.DISCARD:
            if self.peek_ahead(idx + 1).kind != TK.COMMA:
                # $? at the end — no following slot to decide form on,
                # keep the existing (bare-name) form.
                return False
            idx += 2
        t = self.peek_ahead(idx)
        if t.kind == TK.KEYWORD and t.value in ("REFERENCE", "MUTABLE", "LAMBDA"):
            return True
        if t.kind == TK.LBRACE:
            return True
        if t.kind == TK.IDENT:
            nxt = self.peek_ahead(idx + 1)
            if nxt.kind in (TK.IDENT, TK.QUESTION, TK.LBRACKET, TK.DOUBLE_COLON):
                return True
            if nxt.kind == TK.KEYWORD and nxt.value == "OF":
                return True
        return False

    def _parse_local_typeref_with_reference(self) -> "TypeRef":
        """Does:    parses a local-declaration type that may lead with REFERENCE or MUTABLE
                 REFERENCE (the kernel pattern for multi-assign extras, `REFERENCE T v`).
        When:    parse_vardecl and _parse_discard_leading_multi_assign, for each typed
                 multi-assign slot.
        Expects: nothing; the cursor is at the slot's type.
        Returns: the TypeRef, with `is_reference` / `is_mutable_reference` set for the keyword, and
                 `is_storage` set for a growable `T[]` that is not optional (mirroring
                 parse_vardecl).
        Mutates: self.pos: advanced past the type.
        Fails:   never quietly.
        Errors:  E1142, fatal, so the build fails, for MUTABLE not followed by REFERENCE; then a
                 SyntaxError. parse_typeref's diagnostics propagate.

        The lifetime analyzer reads the reference flag to decide which multi-assign slots get a
        guarantor entry; the emit derives per-slot reference-ness from the method's signature
        registry independently. Without `is_storage`, `$?, opaque[] slot, $? := m->remove(k)`
        reached the emitter without the marker, and its method calls emitted literally against the
        raw std::vector.
        """
        is_ref = False
        is_mut_ref = False
        if self.peek().kind == TK.KEYWORD and self.peek().value == "MUTABLE":
            mut_tok = self.peek()
            nxt = self.peek_ahead(1)
            if nxt.kind != TK.KEYWORD or nxt.value != "REFERENCE":
                if ces._ces:
                    ces._ces.report_fatal(
                        1142, self.source_file, mut_tok.line, getattr(mut_tok, "col", 0), at=mut_tok
                    )
                raise SyntaxError(
                    f"Line {mut_tok.line}: MUTABLE must be followed by "
                    f"REFERENCE — write `MUTABLE REFERENCE T name`. "
                    f"See ENVZN_CONSTITUTION.md §Memory Model."
                )
            self.advance()  # MUTABLE
            self.advance()  # REFERENCE
            is_mut_ref = True
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "REFERENCE":
            self.advance()
            is_ref = True
        tr = self.parse_typeref()
        if is_ref:
            tr.is_reference = True
        if is_mut_ref:
            tr.is_mutable_reference = True
        # A storage-shorthand (`T[]` / `{T}` / `{K:V}`) declared as
        # a typed multi-assign / destructure slot must carry `is_storage` so
        # the emitter's storage method-dispatch fires — mirror parse_vardecl.
        # Without it, e.g. `$?, opaque[] slot, $? := m->remove(k)` reaches the
        # emitter without the marker, the dispatch gate (`is_array and
        # is_storage`) fails, and method calls emit literally against the raw
        # std::vector instead of being translated to its API.
        if tr.is_array and not tr.fixed_dims and not tr.is_optional:
            tr.is_storage = True
        return tr

    def parse_vardecl(self, _reference_consumed: bool = False) -> VarDecl | MultiAssignStmt:
        """Does:    parses a type-led local declaration, with or without an initializer, or a
                 multi-assign led by a typed first slot.
        When:    _parse_stmt_dispatch and _parse_ident_leading_stmt, for local declarations (after
                 REFERENCE / MUTABLE REFERENCE too); _parse_keyword_leading_stmt for
                 `UNSAFE.<NAME>` and C-ABI array locals; _parse_cstyle_for, for the init clause.
        Expects: _reference_consumed: True when the caller has already consumed REFERENCE or
                 MUTABLE REFERENCE, which lifts the E6038 check (such a declaration must use `=@`,
                 E1111).
        Returns: a VarDecl (init None when no operator follows); or a MultiAssignStmt, per-slot
                 (`extra_types` filled, `TypeRef("?")` for a `$?` slot) or pre-declared-extras
                 (`extra_types` empty). A growable `T[]` type gets `is_storage`. A shortcut
                 `CREATE()` takes the declared class name and type params, and becomes
                 EmptyLit for an array with no arguments. A VarDecl's
                 `binding_form_checked` is True unless `_reference_consumed`.
        Mutates: self.pos: advanced past the declaration.
        Fails:   on E2016, the answer A rewrites the initializer to `VarRef(name)`, X exits, B
                 continues with the CREATE kept.
        Errors:  E1005 (situation multi_assign) for a multi-assign with no `=`, `:=` or `=@`, and
                 E6038 for `=@` on an owned local; each fatal, so the build fails, then a
                 SyntaxError. E2016 through report_error for CREATE of a GROUP type (SystemExit(1)
                 on the answer X); with no CES engine, a SyntaxError. SyntaxError from expect;
                 parse_typeref's and parse_expr's diagnostics propagate.

        The String / char var-init form checks (W8001 / E8016 / E2020) moved to the analyzer
        (expr_diagnostics._check_vardecl_init_form) so they recover rather than
        stop on the first. The GROUP CREATE check stays here because its answer A rewrites the AST.
        """
        decl_tok = self.peek()
        type_ref = self.parse_typeref()
        # Storage-shorthand marker on locals: `T[]` / `{T}` / `{K: V}`
        # at local-decl position lower to the same raw containers
        # (std::vector / std::unordered_set / std::unordered_map) as
        # their field-decl counterparts. Set `is_storage` so the method-
        # call dispatch routes through the storage whitelist (insert /
        # insertAt / erase / clear / size / count / [i]) rather than
        # treating the local as a bare vector with no method API.
        if type_ref.is_array and not type_ref.fixed_dims and not type_ref.is_optional:
            type_ref.is_storage = True
        name_tok = self.peek()
        name = self.expect(TK.IDENT).value
        # W10028 (abbreviated-name) is RETIRED: it fired too noisily on
        # legitimate single-letter math idioms (Ryu-style FloatFormat.ev names
        # q/i/j/k/l/m matching the reference paper); a subjective style nag.
        # Catalog entry tombstoned in diagnostic_messages.py; no fire site remains.
        # Check for multi-assign: Type name1, name2 <op> ... or per-slot
        # `Type1 name1, Type2 name2, ... <op> ...` (the kernel's pattern
        # for `REFERENCE T? v, STATUS s := .data->peekFirst()` etc.).
        # Disambiguation at the second slot: if the token after the comma
        # starts a typeref shape (REFERENCE / LAMBDA keyword, `{` brace
        # form, or IDENT followed by another IDENT/QUESTION/LBRACKET/
        # DOUBLE_COLON/OF), it's the per-slot form. Otherwise (IDENT
        # followed by COMMA or assign-op), it's the existing pre-
        # declared-extras form.
        if self.peek().kind == TK.COMMA:
            extra_names = []
            extra_types: list = []
            # Decide the form on the FIRST comma's lookahead.
            self.advance()  # consume the first comma
            per_slot = self._lookahead_is_typeref_start()
            if per_slot:
                # Per-slot form: parse Type+Name per extra slot. `$?` in
                # any slot stands for an intentional discard (no type, no
                # name); emit slot-typer entry is TypeRef("?") sentinel.
                if self.peek().kind == TK.DISCARD:
                    self.advance()
                    extra_types.append(TypeRef("?"))
                    extra_names.append("$?")
                else:
                    tr = self._parse_local_typeref_with_reference()
                    nm = self.expect(TK.IDENT).value
                    extra_types.append(tr)
                    extra_names.append(nm)
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    if self.peek().kind == TK.DISCARD:
                        self.advance()
                        extra_types.append(TypeRef("?"))
                        extra_names.append("$?")
                    else:
                        tr = self._parse_local_typeref_with_reference()
                        nm = self.expect(TK.IDENT).value
                        extra_types.append(tr)
                        extra_names.append(nm)
            else:
                # Existing same-type form: extras are pre-declared names.
                # `$?` in extras position is an intentional discard.
                if self.peek().kind == TK.DISCARD:
                    self.advance()
                    extra_names.append("$?")
                else:
                    extra_names.append(self.expect(TK.IDENT).value)
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    if self.peek().kind == TK.DISCARD:
                        self.advance()
                        extra_names.append("$?")
                    else:
                        extra_names.append(self.expect(TK.IDENT).value)
            if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                # 1005: missing `:=` or `=@` after multi-assignment names.
                if ces._ces:
                    ces._ces.report_fatal(
                        1005,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="multi_assign",
                        at=self.peek(),
                    )
                raise SyntaxError("expected :=, =, or =@ after multi-assign names")
            op_tok = self.advance()
            op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
            rhs = self.parse_expr()
            return MultiAssignStmt(
                type_ref, name, extra_names, rhs, op=op_str, extra_types=extra_types
            )
        # =@ accepted on local var init for non-owning handle binding.
        if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
            return self.spanned(
                VarDecl(
                    type_ref,
                    name,
                    None,  # type: ignore[arg-type]
                    name_ref=name_tok,
                ),
                decl_tok,
            )
        op = self.advance().kind  # consume = or := or =@
        init = self.parse_expr()
        op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op]
        # The String/char var-init form checks (W8001 / E8016 / E2020) moved to
        # the analyzer (expr_diagnostics._check_vardecl_init_form) so they fire
        # as recoverable diagnostics, not stop-on-first parse errors. The
        # GROUP-`CREATE` check below stays in the parser: its CES "A" response
        # rewrites the AST (`init = VarRef(name)`), which doesn't relocate to a
        # pass cleanly.
        if isinstance(init, CreateExpr):
            if (
                type_ref.name in self._user_group_names
                or type_ref.name in primitives.BAKED_GROUP_NAMES
            ):
                ln = self.tokens[self.pos - 1].line
                if ces._ces:
                    resp = ces._ces.report_error(
                        2016,
                        self.source_file,
                        getattr(init, "line", 0) or ln,
                        getattr(init, "col", 0) or 0,
                        at=init,
                    )
                    if resp == "A":
                        init = VarRef(name)  # treat as direct assignment
                    elif resp == "X":
                        sys.exit(1)
                    # B: user will fix CREATE syntax; continue for now
                else:
                    raise SyntaxError(
                        f"Line {ln}: "
                        f"cannot CREATE a Group type '{type_ref.name}' — "
                        f"Groups have no fields or methods; assign a concrete value directly"
                    )
            if init.class_name == "":  # type: ignore[union-attr]
                if type_ref.is_array:
                    # Only convert to
                    # EmptyLit for the zero-arg `CREATE()` form. The
                    # `CREATE(N)` form carries an explicit initial-
                    # capacity argument and must preserve it for the
                    # emit-side `<lhs_cpp>(N)` constructor call
                    # (see `_emit_stmt_VarDecl`'s storage-shorthand
                    # CreateExpr branch). Pre-fix, args were silently
                    # dropped at parse time and the emit produced
                    # `<lhs_cpp> name = {};` regardless of capacity.
                    if not init.args:  # type: ignore[union-attr]
                        init = self.spanned(EmptyLit(), init)
                    # else: keep the bare-CREATE CreateExpr; the
                    # emit handles it via the storage-shorthand
                    # constructor-call branch.
                elif type_ref.namespace:
                    init.class_name = type_ref.name  # type: ignore[union-attr]
                    init.class_namespace = type_ref.namespace  # type: ignore[union-attr]
                else:
                    init.class_name = type_ref.name  # type: ignore[union-attr]
                # Carry the LHS's bound type params onto the
                # shortcut CREATE too. Without this a parametric class-element
                # collection (`Array[H] xs := CREATE()`) keeps empty type_args
                # and the emitter drops the arg → `make_ev_unique<Array>()`
                # (clang: "use of class template 'Array' requires template
                # arguments"). The class_name fill above already infers the
                # base; the params are the other half of the instantiation.
                if (
                    not type_ref.is_array
                    and not getattr(init, "type_args", None)
                    and getattr(type_ref, "params", None)
                ):
                    init.type_args = list(type_ref.params)  # type: ignore[union-attr]
        # `=@` requires a REFERENCE / MUTABLE REFERENCE LHS. The
        # REFERENCE/MUTABLE keyword branches in `_parse_stmt_dispatch` pass
        # `_reference_consumed=True` so this check fires only for owned-T LHS
        # — which is the case E6038 targets.
        if op_str == "=@" and not _reference_consumed:
            if ces._ces:
                ces._ces.report_fatal(
                    6038, self.source_file, name_tok.line, getattr(name_tok, "col", 0), at=name_tok
                )
            raise SyntaxError(
                f"Line {name_tok.line}: `=@` requires a REFERENCE or "
                f"MUTABLE REFERENCE LHS — owned-T LHS uses `=` or `:=`. "
                f"See E6038."
            )
        declaration = self.spanned(
            VarDecl(type_ref, name, init, op=op_str, name_ref=name_tok), decl_tok
        )
        # An owned declaration passed E6038 just above; a REFERENCE one is stamped by
        # its caller once E1111 holds (DECLARED_BINDING_FORM).
        declaration.binding_form_checked = not _reference_consumed
        return declaration

    def _peek_past_chained_brackets(self, start: int) -> int:
        """Does:    walks past every chained `[...]` pair from a lookahead offset, respecting nested
                 brackets (`arr[xs[0]]`).
        When:    _parse_ident_leading_stmt, telling a cell assignment (`arr[i] op rhs`) from a typed
                 declaration (`int32[N] arr`).
        Expects: start: the peek_ahead offset of the first `[`.
        Returns: the offset of the first token after the last `]` of the chain; `start` when no `[`
                 is there; the offset of EOF when a bracket never closes.
        Mutates: nothing; a pure peek.
        Fails:   never.
        Errors:  never.

        Only `[` and `]` count toward depth; parens and braces do not.
        """
        pos = start
        while self.peek_ahead(pos).kind == TK.LBRACKET:
            depth = 1
            pos += 1
            while depth > 0:
                tk = self.peek_ahead(pos).kind
                if tk == TK.EOF:
                    return pos
                if tk == TK.LBRACKET:
                    depth += 1
                elif tk == TK.RBRACKET:
                    depth -= 1
                pos += 1
        return pos

    def parse_indexed_assign(self) -> "IndexedAssignStmt":
        """Does:    parses `name[i][j]... op rhs`, `name[i, j] op rhs` and the indexed
                 field store `name[i].field op rhs`.
        When:    _parse_ident_leading_stmt, once the tail after the brackets is `=`, `:=` or `=@`.
        Expects: nothing; the cursor is at the name, and a `[` follows it.
        Returns: an IndexedAssignStmt whose target is IndexExpr / MultiIndexExpr nodes rooted at a
                 VarRef, wrapped in FieldAccess for a trailing `.field` chain (lowered by
                 build_ir/lower_stmt._lower_IndexedAssignStmt).
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  CompilerInvariantError when no `[` follows the name or no assignment operator
                 follows the target: a compiler bug, never a user error (the dispatcher checks both
                 first). SyntaxError from expect; parse_expr's diagnostics propagate.

        Operator semantics on the cell are diagnosed by `fixed_array_diagnostics` (E2048 for `=@` on
        an owning class cell; a cell `:=` is a move).
        """
        head_tok = self.expect(TK.IDENT)
        target = self.spanned(VarRef(head_tok.value), head_tok)
        # Peel off chained `[expr]` index pairs. At least one must be
        # present (parse_stmt's dispatcher guarantees that), but be
        # defensive in case this is called from elsewhere.
        if self.peek().kind != TK.LBRACKET:
            # A CALLER precondition, not a source defect: the dispatcher only
            # routes here when it has already seen the `[`. Reaching this means
            # the parser called itself wrongly, which no `.ev` program can
            # cause — so there is no code, no location worth citing and no
            # remedy. The message names a PYTHON function, which is the tell.
            raise CompilerInvariantError(
                f"Line {head_tok.line}: parse_indexed_assign called without a leading `[`."
            )
        while self.peek().kind == TK.LBRACKET:
            self.advance()  # consume [
            idx = self.parse_expr()
            # `a[i, j] := v` — dense N-D multi-coordinate write target.
            if self.peek().kind == TK.COMMA:
                indices = [idx]
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    indices.append(self.parse_expr())
                self.expect(TK.RBRACKET)
                target = self.spanned(MultiIndexExpr(target, indices), target)  # type: ignore[assignment]
                break
            self.expect(TK.RBRACKET)
            target = self.spanned(IndexExpr(target, idx), target)  # type: ignore[assignment]
        # `arr[i].field[.field…] <op> rhs` — a field store rooted at the indexed
        # cell (a STRUCT / VALUE CLASS element in a value array). Peel the trailing
        # `.field` chain, wrapping the IndexExpr target in FieldAccess nodes. The
        # resulting FieldAccess-rooted target is lowered to the field-store IrAssign
        # path (build_ir/lower_stmt._lower_IndexedAssignStmt), sharing every
        # move/clone carve-out with `obj.field <op> rhs`. Mirrors the self-rooted
        # `.field[i] <op> rhs` handling in parse_self_assign.
        while self.peek().kind == TK.DOT and self.peek_ahead(1).kind == TK.IDENT:
            self.advance()  # consume .
            fname = self.expect(TK.IDENT).value
            target = self.spanned(FieldAccess(target, fname), target)  # type: ignore[assignment]
        if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
            tok = self.peek()
            # UNREACHABLE, so no diagnostic code: BOTH dispatch sites into
            # parse_indexed_assign (in _parse_ident_leading_stmt) test
            # `tail in (ASSIGN, DEEP_ASSIGN, REBIND)` before routing here, so
            # the operator is present by construction. Same footing as the
            # `called without a leading [` invariant a few lines above.
            raise ces.CompilerInvariantError(
                f"parse_indexed_assign reached its operator check with "
                f"{tok.kind.value} ({tok.value!r}); the dispatcher admits only "
                f"= := =@"
            )
        op_tok = self.advance()
        op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
        rhs = self.parse_expr()
        return IndexedAssignStmt(target, rhs, op=op_str)

    def _scan_existing_multi_assign_lookahead(self) -> "list[str] | None":
        """Does:    recognises the bare-name multi-assign `name1, name2(, name3)* <op> expr` by
                 lookahead.
        When:    _parse_ident_leading_stmt, for an IDENT followed by a comma.
        Expects: nothing; peek() is the leading IDENT or `$?` and peek_ahead(1) the comma.
        Returns: the slot names (at least two, `$?` for a discard slot) when IDENT / `$?` slots
                 separated by commas end in `=`, `:=` or `=@`; None for any other shape.
        Mutates: nothing; does not advance.
        Fails:   returns None when the shape does not match.
        Errors:  never.
        """
        if self.peek_ahead(1).kind != TK.COMMA:
            return None
        if self.peek().kind == TK.IDENT:
            names = [self.peek().value]
        elif self.peek().kind == TK.DISCARD:
            names = ["$?"]
        else:
            return None
        idx = 1  # at the comma
        while True:
            if self.peek_ahead(idx).kind != TK.COMMA:
                return None
            slot = self.peek_ahead(idx + 1)
            if slot.kind == TK.IDENT:
                names.append(slot.value)
            elif slot.kind == TK.DISCARD:
                names.append("$?")
            else:
                return None
            idx += 2
            nxt = self.peek_ahead(idx).kind
            if nxt == TK.COMMA:
                continue
            if nxt in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                return names
            return None

    def _parse_single_return_discard(self) -> ExprStmt:
        """Does:    parses `$? := call()` / `$? = call()`, evaluating the call and dropping its one
                 result.
        When:    _parse_stmt_dispatch, for a `$?` followed by `=` or `:=`.
        Expects: nothing; the cursor is at `$?` and the caller has checked the operator.
        Returns: an ExprStmt of the right-hand side; no binding enters scope.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E1138, fatal, so the build fails, when the right-hand side is not a method call, a
                 CREATE or a native-array take (`_ev_takeArrAt`, which yields an owned value); then
                 a SyntaxError. parse_expr's diagnostics propagate.
        """
        first_tok = self.peek()
        first_line = first_tok.line
        self.expect(TK.DISCARD)
        self.advance()  # consume the `=` / `:=` (validated by the caller)
        rhs = self.parse_expr()
        # A take (`_ev_takeArrAt`) yields an owned value too, so it may be discarded:
        # that is how a native array drops one element.
        is_take = isinstance(rhs, ArrayCellExpr) and rhs.op == "take"
        if not isinstance(rhs, (MethodCallExpr, CreateExpr)) and not is_take:
            if ces._ces:
                ces._ces.report_fatal(
                    1138,
                    self.source_file,
                    getattr(rhs, "line", 0) or first_line,
                    getattr(rhs, "col", 0) or 0,
                    at=rhs,
                )
            raise SyntaxError(
                f"Line {first_line}: `$?` discards a call's result — the "
                f"right-hand side is not a call (e.g. `$? := out->append(x)`)"
            )
        return self.spanned(ExprStmt(rhs), first_tok)

    def _parse_discard_leading_multi_assign(self) -> MultiAssignStmt:
        """Does:    parses a multi-assign whose first slot is `$?`; each later slot is `$?`, a
                 pre-declared name, or `Type name` (`$?, int32 x := f()`).
        When:    _parse_stmt_dispatch, for a `$?` followed by a comma.
        Expects: nothing; the cursor is at the leading `$?`.
        Returns: a MultiAssignStmt with first name `$?` and `first_is_existing=False`.
                 `extra_types` is per-slot (TypeRef("?") for discard and bare slots) when any slot
                 is typed, and empty when none is, so the emitter takes the pre-declared-extras
                 path.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E1005, fatal, so the build fails: situation discard_slot for a slot that is none
                 of the three shapes, discard_multi for a missing `=`, `:=` or `=@`; then a
                 SyntaxError. parse_expr's diagnostics propagate.
        """
        first_line = self.peek().line
        # Slot 0 — must be $?.
        self.expect(TK.DISCARD)
        slots: list[tuple] = [(TypeRef("?"), "$?", "discard")]
        any_typed_extra = False
        while self.peek().kind == TK.COMMA:
            self.advance()
            if self.peek().kind == TK.DISCARD:
                self.advance()
                slots.append((TypeRef("?"), "$?", "discard"))
            elif self._lookahead_is_typeref_start():
                tr = self._parse_local_typeref_with_reference()
                nm = self.expect(TK.IDENT).value
                slots.append((tr, nm, "typed"))
                any_typed_extra = True
            elif self.peek().kind == TK.IDENT:
                nm = self.advance().value
                slots.append((TypeRef("?"), nm, "bare"))
            else:
                if ces._ces:
                    ces._ces.report_fatal(
                        1005,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="discard_slot",
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {self.peek().line}: unexpected token "
                    f"{self.peek().value!r} in `$?`-leading multi-assign"
                )
        if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
            if ces._ces:
                ces._ces.report_fatal(
                    1005,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    situation="discard_multi",
                    at=self.peek(),
                )
            raise SyntaxError(
                f"Line {self.peek().line}: expected =, :=, or =@ after "
                f"`$?`-leading multi-assign LHS"
            )
        op_tok = self.advance()
        op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
        rhs = self.parse_expr()

        # Build the MultiAssignStmt. Slot 0 is always $? here.
        extra_names = [s[1] for s in slots[1:]]
        if any_typed_extra:
            # Per-slot form — every extra has a type entry (TypeRef("?")
            # for discard/bare slots).
            extra_types = [s[0] for s in slots[1:]]
        else:
            # All extras are bare-name (or discard) — leave extra_types
            # empty so the emitter routes through the existing-local
            # path. Discard slots are recognised by their "$?" name.
            extra_types = []
        return MultiAssignStmt(
            first_type=TypeRef("?"),
            first_name="$?",
            extra_names=extra_names,
            rhs=rhs,
            op=op_str,
            extra_types=extra_types,
            first_is_existing=False,
            line=first_line,
        )

    def _parse_existing_multi_assign(self, names: "list[str]") -> MultiAssignStmt:
        """Does:    parses the bare-name multi-assign `name1, name2 <op> expr` that
                 _scan_existing_multi_assign_lookahead already matched.
        When:    _parse_ident_leading_stmt, right after that lookahead.
        Expects: names: the slot names the lookahead returned, `$?` for a discard slot.
        Returns: a MultiAssignStmt with `first_is_existing=True` (the emitter skips the leading
                 slot's declaration) and empty `extra_types`; a `$?` slot keeps the sentinel name,
                 and the emitter skips that slot's get.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  CompilerInvariantError when a consumed token disagrees with `names`: a compiler
                 bug, never a user error. E1005 (situation multi_assign), fatal, so the build
                 fails, when no assignment operator follows; then a SyntaxError. parse_expr's
                 diagnostics propagate.
        """
        for i, expected in enumerate(names):
            if expected == "$?":
                tok = self.advance()
                if tok.kind != TK.DISCARD:
                    # The lookahead scan already accepted this shape, so a
                    # mismatch here means scan and parse disagree — a compiler
                    # bug, not a developer one. No `.ev` source can produce it,
                    # so there is no code to cite and no remedy to offer.
                    raise CompilerInvariantError(
                        f"Line {tok.line}: multi-assign LHS scan/parse "
                        f"mismatch (expected $?, got {tok.value!r})"
                    )
            else:
                tok = self.expect(TK.IDENT)
                if tok.value != expected:  # defensive — lookahead guaranteed alignment
                    raise CompilerInvariantError(
                        f"Line {tok.line}: multi-assign LHS scan/parse mismatch "
                        f"({tok.value!r} vs {expected!r})"
                    )
            if i < len(names) - 1:
                self.expect(TK.COMMA)
        op_tok = self.advance()
        if op_tok.kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
            # E1005 (parse:assignment, I.G) is exactly this rule and already
            # fires at the three sibling multi-assign sites; this one was the
            # odd one out, handing the developer uncoded prose for the same
            # mistake its neighbours diagnose properly.
            if ces._ces:
                ces._ces.report_fatal(
                    1005,
                    self.source_file,
                    op_tok.line,
                    getattr(op_tok, "col", 0),
                    situation="multi_assign",
                    at=op_tok,
                )
            raise SyntaxError(
                f"Line {op_tok.line}: expected =, :=, or =@ after multi-assign LHS names"
            )
        op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
        rhs = self.parse_expr()
        return MultiAssignStmt(
            first_type=TypeRef("?"),  # placeholder; first_is_existing tells emit to ignore
            first_name=names[0],
            extra_names=names[1:],
            rhs=rhs,
            op=op_str,
            extra_types=[],
            first_is_existing=True,
        )

    def parse_assign(self) -> AssignStmt:
        """Does:    parses `name = rhs`, `name := rhs` or `name =@ rhs`, optionally
                 through a field path `name.a.b`.
        When:    _parse_ident_leading_stmt, once it has seen the operator after the name or path.
        Expects: nothing; the cursor is at the name.
        Returns: an AssignStmt with the operator and the field chain.
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  CompilerInvariantError when no assignment operator follows: a compiler bug, never a
                 user error. SyntaxError from expect; parse_expr's diagnostics propagate.
        """
        name = self.expect(TK.IDENT).value
        # Optional chained LHS: `name.field[.field…] <op> rhs`. Mirrors
        # the chained form on parse_self_assign.
        chain: list[str] = []
        while self.peek().kind == TK.DOT and self.peek_ahead(1).kind == TK.IDENT:
            self.advance()  # consume .
            chain.append(self.expect(TK.IDENT).value)
        # =@ is a third assignment operator alongside = and :=.
        if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
            chain_str = "".join(f".{f}" for f in chain)
            # UNREACHABLE, so no diagnostic code: both dispatch sites into
            # parse_assign (in _parse_ident_leading_stmt) test the operator before
            # routing here. Contrast parse_self_assign, which the dispatcher
            # calls as a documented FALL-THROUGH — that one really does fire.
            raise ces.CompilerInvariantError(
                f"parse_assign reached its operator check for "
                f"{name!r}{chain_str}; the dispatcher admits only = := =@"
            )
        op_tok = self.advance()
        op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
        expr = self.parse_expr()
        return AssignStmt(name, expr, op=op_str, chain=chain)

    def parse_compound_assign(self) -> AssignStmt:
        """Does:    parses `name op= rhs` (`+=`, `-=`, `*=`, `/=`, `%=`) as `name = name op rhs`.
        When:    _parse_ident_leading_stmt, for an IDENT followed by a compound operator.
        Expects: nothing; the cursor is at the name and a compound operator follows.
        Returns: an AssignStmt whose value is BinaryExpr(op, VarRef(name), rhs).
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  KeyError when the token after the name is not a compound operator: a compiler bug,
                 never a user error (the dispatcher checks it). SyntaxError from expect;
                 parse_expr's diagnostics propagate.
        """
        _nm_tok = self.peek()  # the target name token
        name = self.expect(TK.IDENT).value
        tok = self.advance()
        op = {
            TK.PLUS_ASSIGN: "+",
            TK.MINUS_ASSIGN: "-",
            TK.STAR_ASSIGN: "*",
            TK.SLASH_ASSIGN: "/",
            TK.PERCENT_ASSIGN: "%",
        }[tok.kind]
        expr = self.parse_expr()
        return AssignStmt(
            name, self.spanned(BinaryExpr(op, self.spanned(VarRef(name), _nm_tok), expr), _nm_tok)
        )

    def parse_self_assign(self):
        """Does:    parses a self-field assignment `.field[.chain] op rhs`, or an indexed one
                 `.field[i] op rhs` / `.field[i, j] op rhs`.
        When:    _parse_stmt_dispatch, for a `.`-leading statement that is not a method-call chain;
                 it is the documented fall-through, so its errors are real user errors.
        Expects: nothing; the cursor is at the leading `.`.
        Returns: a SelfAssignStmt with the field and chain; or, for the indexed form, an
                 IndexedAssignStmt whose target is rooted at FieldAccess(SelfRef, field).
        Mutates: self.pos: advanced past the statement.
        Fails:   never quietly.
        Errors:  E1005 through report_error, which stops the pass, so the build fails, when no `=`,
                 `:=` or `=@` follows (situation indexed_self or self_field); then a SyntaxError.
                 SyntaxError from expect; parse_expr's diagnostics propagate.

        Which operator suits the field's type (a REFERENCE field requires `=@`, any other rejects
        it) is checked in the analyzer.
        """
        _start = self.peek()  # the leading `.`
        self.expect(TK.DOT)
        field = self.expect(TK.IDENT).value
        # Chained LHS — `.field.chain[0].chain[1] <op> rhs`. The chain is
        # collected here; the emitter walks it picking `.` vs `->` per
        # each link's storage shape.
        chain: list[str] = []
        while self.peek().kind == TK.DOT and self.peek_ahead(1).kind == TK.IDENT:
            self.advance()  # consume .
            chain.append(self.expect(TK.IDENT).value)
        # Indexer-write on a SELF-rooted field path:
        # `.field[i] op rhs` (and chained `.field.next[i] op rhs`). Build
        # the LHS as a chained IndexExpr rooted at FieldAccess(SelfRef, ...)
        # and route to IndexedAssignStmt — the same AST node the bare-name
        # `name[i] op rhs` form uses, so the emitter and diagnostics
        # already understand it.
        if self.peek().kind == TK.LBRACKET:
            target = self.spanned(FieldAccess(self.spanned(SelfRef(), _start), field), _start)
            for f in chain:
                target = self.spanned(FieldAccess(target, f), target)
            while self.peek().kind == TK.LBRACKET:
                self.advance()  # consume [
                idx = self.parse_expr()
                # `.field[i, j] := v` — dense N-D multi-coordinate write.
                if self.peek().kind == TK.COMMA:
                    indices = [idx]
                    while self.peek().kind == TK.COMMA:
                        self.advance()
                        indices.append(self.parse_expr())
                    self.expect(TK.RBRACKET)
                    target = self.spanned(MultiIndexExpr(target, indices), target)
                    break
                self.expect(TK.RBRACKET)
                target = self.spanned(IndexExpr(target, idx), target)
            if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
                tok = self.peek()
                if ces._ces:
                    ces._ces.report_error(
                        1005,
                        self.source_file,
                        tok.line,
                        getattr(tok, "col", 0),
                        situation="indexed_self",
                        at=tok,
                    )
                raise SyntaxError(
                    f"Line {tok.line}: expected `=`, `:=`, or `=@` after "
                    f"indexed self-assignment LHS; got {tok.kind.value} "
                    f"({tok.value!r})."
                )
            op_tok = self.advance()
            op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
            rhs = self.parse_expr()
            return IndexedAssignStmt(target, rhs, op=op_str)
        # =, :=, or =@. The check on which operator is appropriate
        # for the field's type (REFERENCE field requires =@; non-REFERENCE
        # field rejects =@) lives in the analyzer.
        if self.peek().kind not in (TK.ASSIGN, TK.DEEP_ASSIGN, TK.REBIND):
            chain_str = "".join(f".{f}" for f in chain)
            if ces._ces:
                ces._ces.report_error(
                    1005,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    situation="self_field",
                    at=self.peek(),
                )
            raise SyntaxError(f"expected =, :=, or =@ in self-assignment to .{field}{chain_str}")
        op_tok = self.advance()
        op_str = {TK.ASSIGN: "=", TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}[op_tok.kind]
        expr = self.parse_expr()
        return SelfAssignStmt(field, expr, op=op_str, chain=chain)
