# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/decl_class.py — recursive-descent parser
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.parse.parser
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Recursive-descent parser. Consumes a Token stream from `compiler.tokens`
#   and produces an AST rooted at a `Program` node (`compiler.common.ast_nodes`).
#   Sole source of truth for Envzn syntax acceptance.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `parse(tokens, headers_mode=, source_file=, single_file_mode=,
#   language_version=)` is the module-level public entry. It constructs a
#   `Parser`, runs `parse_program`, and returns the resulting `Program`.
#
#   The `Parser` class carries one-per-compile state: the token stream and
#   cursor; user-declared GROUP names (`_user_group_names`, used together
#   with `emitter.BAKED_GROUP_NAMES` for in-parse GROUP-typed `CREATE`
#   validation); depth counters used to gate diagnostics (`_loop_depth`,
#   `_method_depth`, `_cleanup_depth`, `_open_scopes`); and a
#   `_file_rule` classification driving §17 file-placement diagnostics.
#
#   Four free-function helpers above the class are reused by call sites that
#   need to lint format-template literals without a Parser instance:
#   `_count_bool_clauses` (W10011 style), `_scan_format_placeholders` +
#   `_lint_format_template` (E8005 / E8011 / E8017), and `_file_rule`.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   `parse_X`   — top-level grammar productions (parse_program, parse_class,
#                 parse_method, parse_expr, parse_stmt, …).
#   `_parse_X`  — internal helpers (typerefs, lookaheads, dispatchers).
#   `_consume_X` / `_expect_X` — token-stream navigation primitives.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   Module-level free functions
#     _count_bool_clauses(expr)                — boolean-clause leaf count
#     _scan_format_placeholders(template)      — extract `$N` nums; `$$` literal
#     _lint_format_template(...)               — E8005 / E8011 / E8017
#     _file_rule(source_file, ...)             — §17 placement classification
#     parse(tokens, ...)                       — public entry (defined at file end)
#
#   class Parser
#     ─ Cursor primitives
#       __init__(...)
#       peek() / peek_ahead(offset) / advance() / expect(kind, value)
#
#     ─ Program + top-level declarations
#       parse_program()                        — module-level walker
#       parse_version()                        — `language_version "X.Y"` clause
#       parse_enum() / parse_interface() / parse_group() / parse_struct()
#       parse_class() / parse_primitive_decl()
#       _parse_deprecated_msg()                — `DEPRECATED("...")` tail
#
#     ─ REFERENCE prefix / returns / params
#       _consume_reference_prefix(...)
#       _check_reference_optionality(...)
#       _parse_returns(...)
#
#     ─ Methods, INIT, fields, locals
#       parse_method_sig() / parse_method() / parse_init() / parse_param()
#       parse_field_decl()
#       _is_constant_legal_type(t)
#       parse_local_constant()
#       _parse_constant_literal(field_name)
#       _validate_constant_type_compat(type_ref, lit_value, ...)
#       _check_constant_literal_trailer(field_name)
#
#     ─ FOREIGN / FOREIGN BIND (V1 Part E)
#       parse_foreign_decl() / _parse_foreign_sentinel()
#       parse_foreign_constant_decl() / parse_foreign_type_bind_decl()
#
#     ─ Type references
#       _consume_opt_q() / _expect_type_name() / _parse_qualified_name()
#       _consume_parent_generic_args(base_name)
#       _consume_optional_generic_tail()
#       _parse_member_name()
#       _parse_typeref_inner() / parse_typeref()
#       _parse_more_fixed_dims()
#       _reject_fixed_dims_at_position(tr, position, ...)
#       _typeref_to_const_dim(tr)
#
#     ─ Statements — dispatch
#       parse_stmt() / _parse_stmt_dispatch()
#       parse_return() / parse_call()
#
#     ─ Statements — locals, assignment forms
#       _lookahead_is_typeref_start()
#       _parse_local_typeref_with_reference()
#       parse_vardecl(_reference_consumed)
#       _peek_past_chained_brackets(start)
#       parse_indexed_assign()
#       _scan_existing_multi_assign_lookahead()
#       _parse_discard_leading_multi_assign()
#       _parse_existing_multi_assign(names)
#       parse_assign() / parse_compound_assign() / parse_self_assign()
#
#     ─ Statements — control flow
#       parse_if()
#       _check_decl_placement(decl_kind, t)
#       _enter_loop() / _exit_loop()
#       _render_tokens_verbatim(toks)
#       _capture_balanced(open_kind, close_kind)
#       _consume_open_paren()
#       _validate_compound_paren_rule(cond)
#       _parse_control_flow_cond(marker_keyword)
#       parse_while() / parse_synchronized()
#       parse_for() / _parse_cstyle_for(for_tok, had_paren)
#       parse_assert()
#       parse_loop_stmt() / parse_foreach()
#       parse_super_stmt()
#       parse_until_loop() / parse_do_while() / parse_repeat()
#       parse_match() / _parse_when_pattern(subject) / _parse_implicit_dot(subject)
#       parse_throw()
#       parse_when_implements() / _parse_when_do_else_tail(when_tok, cond)
#       parse_try()
#       _sync_to_class_member_or_end()
#       parse_block(scope_kind)
#
#     ─ Expression — precedence chain (high → low)
#       parse_expr()                            — parse_or, then E1164 on a `??` (not Envzn)
#       parse_or() / parse_and()                — `||`, `&&`
#       _check_bitwise_comparison_mix(op)
#       parse_bor() / parse_bxor() / parse_band() — bitwise `|`, `^`, `&`
#       parse_not()                             — `!`
#       parse_comparison()                      — `==`, `!=`, `<`, `<=`, `>`, `>=`
#       parse_shift()                           — `<<`, `>>`
#       parse_additive()                        — `+`, `-`, `++`, `--`
#       parse_multiplicative()                  — `*`, `/`, `%`
#       parse_hash()                            — `#` (size-of)
#       parse_unary()                           — unary `-`, `!`
#       parse_primary()                         — literals, names, parens, CREATE
#       _parse_postfix(expr)                    — `.field`, `->method()`, `[i]`, `()`
#       parse_lambda()
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.parser — recursive-descent parser.
Public entries: `parse(tokens, headers_mode=, source_file=)` and
the underlying `Parser` class. Parser tracks user-declared GROUPs in
`self._user_group_names` for in-parse type-validity checks; combined with
`emitter.BAKED_GROUP_NAMES` for the full set.
"""

from __future__ import annotations

from compiler.common import ces
from compiler.parse.tokens import TK
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._surface import ParserSurface

    _MixinBase = ParserSurface
else:
    _MixinBase = object


def _supertype_ref(name: str, params: list) -> TypeRef:
    """Does:    builds the TypeRef for an EXTENDS / IMPLEMENTS supertype, shaped as every other
             TypeRef position shapes a qualified name: `ENVZN::Array[T]` is namespace "ENVZN", name
             "Array", params [T].
    When:    _parse_class_unspanned, for the EXTENDS parent and each IMPLEMENTS interface;
             _parse_interface_unspanned (decl_toplevel.py), for each parent interface.
    Expects: name: the supertype's base name, possibly `mod::Name`. params: its type arguments as
             TypeRefs.
    Returns: the TypeRef; namespace unset when the name is unqualified.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Fused into `name`, a qualified supertype read as an undeclared bare name `ENVZN::Array` (E2103),
    so a module-qualified templated base could not be written at all.
    """
    if "::" in name:
        namespace, bare = name.rsplit("::", 1)
        return TypeRef(bare, params=params, namespace=namespace)
    return TypeRef(name, params=params)


class DeclClassMixin(_MixinBase):
    # ── V1 Part I (language_version 2.0): template qualifier preamble ──────────
    #
    # `TEMPLATE: GIVEN TYPE T IS <atoms>:` (single) or
    # `TEMPLATE: GIVEN TYPES K, V; K IS <atoms>; V IS <atoms>:` (multi).
    # Sits immediately above every templated CLASS; the parser attaches the
    # parsed Qualifier to the resulting ClassDecl via parse_program's dispatch
    # branch. Atoms = bare name (class/abstract/interface/group/PRIMITIVE)
    # with optional `(EXCEPT a, b)` carve-out, OR a parenthesized
    # `(X AND Y AND Z)` AND-group. Comma at top level = OR.

    def parse_template_block(self) -> Qualifier:
        """Does:    parses a TEMPLATE qualifier line (V1 Part I): `TEMPLATE: GIVEN TYPE T IS
                 <atoms>:` or `TEMPLATE: GIVEN TYPES K, V; K IS <atoms>; V IS <atoms>:`, where the
                 atoms are a comma-separated OR list of alternatives.
        When:    parse_program, above a CLASS, INTERFACE, PRIMITIVE or generic FOREIGN BIND;
                 _parse_generic_method (decl_method.py), above a generic METHOD.
        Expects: nothing; the cursor is at TEMPLATE.
        Returns: the Qualifier: its type parameters and one TypeConstraint per parameter, located at
                 the TEMPLATE line and file.
        Mutates: self: consumes the line through its closing `:`; the caller goes on to the
                 declaration.
        Fails:   never quietly.
        Errors:  E1145 for anything but TYPE / TYPES after GIVEN or a non-name in a constraint
                 clause; E1147 for GIVEN TYPES with one parameter; E1146 for a constraint naming an
                 undeclared parameter, a duplicate constraint, or a missing one. Each is fatal, so
                 the build fails (a SyntaxError with no CES engine). The constraint helpers'
                 diagnostics and expect's SyntaxError propagate.
        """
        template_tok = self.peek()
        template_line = template_tok.line
        template_file = self.source_file
        self.expect(TK.KEYWORD, "TEMPLATE")
        self.expect(TK.COLON)
        self.expect(TK.KEYWORD, "GIVEN")
        kw = self.peek()
        if kw.kind == TK.KEYWORD and kw.value == "TYPE":
            self.advance()
            is_multi = False
        elif kw.kind == TK.KEYWORD and kw.value == "TYPES":
            self.advance()
            is_multi = True
        else:
            if ces._ces:
                ces._ces.report_fatal(
                    1145,
                    self.source_file,
                    kw.line,
                    getattr(kw, "col", 0),
                    situation="after_given",
                    at=kw,
                )
            raise SyntaxError(
                f"Line {kw.line}: expected TYPE or TYPES after GIVEN in TEMPLATE "
                f"block, got {kw.value!r}"
            )
        type_params: list[str] = [self._expect_qualifier_type_param()]
        constraints: list[TypeConstraint] = []
        if not is_multi:
            is_tok = self.peek()
            self.expect(TK.KEYWORD, "IS")
            alts = self._parse_constraint_alternatives()
            constraints.append(
                TypeConstraint(
                    type_param=type_params[0],
                    alternatives=alts,
                    line=is_tok.line,
                )
            )
            self.expect(TK.COLON)
        else:
            while self.peek().kind == TK.COMMA:
                self.advance()
                type_params.append(self._expect_qualifier_type_param())
            if len(type_params) < 2:
                if ces._ces:
                    ces._ces.report_fatal(
                        1147,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="given_types_one",
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {template_line}: GIVEN TYPES requires at least two "
                    f"type parameters; use GIVEN TYPE for a single-param template"
                )
            self.expect(TK.SEMICOLON)
            declared = set(type_params)
            seen: set[str] = set()
            for i in range(len(type_params)):
                ctok = self.peek()
                if ctok.kind != TK.IDENT:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1145,
                            self.source_file,
                            ctok.line,
                            getattr(ctok, "col", 0),
                            situation="param_name",
                            at=ctok,
                        )
                    raise SyntaxError(
                        f"Line {ctok.line}: expected type-parameter name in "
                        f"TEMPLATE constraint clause, got {ctok.value!r}"
                    )
                cname = self.advance().value
                if cname not in declared:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1146,
                            self.source_file,
                            ctok.line,
                            getattr(ctok, "col", 0),
                            situation="unknown_param",
                            at=ctok,
                        )
                    raise SyntaxError(
                        f"Line {ctok.line}: TEMPLATE constraint names {cname!r} "
                        f"which is not in the GIVEN TYPES list {type_params!r}"
                    )
                if cname in seen:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1146,
                            self.source_file,
                            ctok.line,
                            getattr(ctok, "col", 0),
                            situation="duplicate",
                            at=ctok,
                        )
                    raise SyntaxError(
                        f"Line {ctok.line}: TEMPLATE has duplicate constraint "
                        f"for type parameter {cname!r}"
                    )
                seen.add(cname)
                self.expect(TK.KEYWORD, "IS")
                alts = self._parse_constraint_alternatives()
                constraints.append(
                    TypeConstraint(
                        type_param=cname,
                        alternatives=alts,
                        line=ctok.line,
                    )
                )
                if i < len(type_params) - 1:
                    self.expect(TK.SEMICOLON)
            missing = declared - seen
            if missing:
                if ces._ces:
                    ces._ces.report_fatal(
                        1146,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="missing",
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {template_line}: TEMPLATE missing constraint(s) for "
                    f"type parameter(s) {sorted(missing)!r}"
                )
            self.expect(TK.COLON)
        return Qualifier(
            type_params=type_params,
            constraints=constraints,
            line=template_line,
            source_file=template_file,
        )

    def _expect_qualifier_type_param(self) -> str:
        """Does:    reads one type-parameter name in `GIVEN TYPE T` / `GIVEN TYPES K, V, H`
                 position.
        When:    parse_template_block.
        Expects: nothing; the cursor is at the name.
        Returns: the name.
        Mutates: self: consumes the name.
        Fails:   never quietly.
        Errors:  E1145 when the token is not an identifier; fatal, so the build fails (a SyntaxError
                 with no CES engine).
        """
        t = self.peek()
        if t.kind != TK.IDENT:
            if ces._ces:
                ces._ces.report_fatal(
                    1145,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    situation="param_name",
                    at=t,
                )
            raise SyntaxError(
                f"Line {t.line}: expected type-parameter name in TEMPLATE block, got {t.value!r}"
            )
        return self.advance().value

    def _skip_optional_article(self) -> None:
        """Does:    skips the optional English article in `IS A <atom>` / `IS AN <atom>`, sugar for
                 `IS <atom>`.
        When:    _parse_constraint_alternatives, before each alternative.
        Expects: nothing; the cursor is at the first token of an alternative.
        Returns: nothing.
        Mutates: self: consumes an `A` or `AN` when a real atom follows it: an identifier, one of
                 PRIMITIVE, CLASS, BLITTABLE, FOREIGN_TYPE, or `(`.
        Fails:   does nothing otherwise, so a type literally named `A` still parses as the atom.
        Errors:  never.
        """
        tk = self.peek()
        if tk.kind == TK.IDENT and tk.value in ("A", "AN"):
            nxt = self.peek_ahead(1)
            if (
                nxt.kind == TK.IDENT
                or (
                    nxt.kind == TK.KEYWORD
                    and nxt.value in ("PRIMITIVE", "CLASS", "BLITTABLE", "FOREIGN_TYPE")
                )
                or nxt.kind == TK.LPAREN
            ):
                self.advance()

    def _parse_constraint_alternatives(self) -> list[ConstraintConjunction]:
        """Does:    parses the right-hand side of one `T IS ...`: a comma-separated OR list of
                 conjunctions.
        When:    parse_template_block, once per constraint.
        Expects: nothing; the cursor is just past IS.
        Returns: the alternatives, at least one.
        Mutates: self: consumes the list.
        Fails:   never quietly.
        Errors:  none of its own; _parse_constraint_conjunction's diagnostics propagate.
        """
        self._skip_optional_article()
        alts: list[ConstraintConjunction] = [self._parse_constraint_conjunction()]
        while self.peek().kind == TK.COMMA:
            self.advance()
            self._skip_optional_article()
            alts.append(self._parse_constraint_conjunction())
        return alts

    def _parse_constraint_conjunction(self) -> ConstraintConjunction:
        """Does:    parses one OR alternative: a parenthesised AND-group `(X AND Y ...)` or a bare
                 atom with an optional `(EXCEPT a, b)` carve-out.
        When:    _parse_constraint_alternatives.
        Expects: nothing; the cursor is at the alternative's first token. A `(` there is always an
                 AND-group, since EXCEPT only follows an atom name.
        Returns: the ConstraintConjunction: the group's atoms, or the one bare atom.
        Mutates: self: consumes the alternative.
        Fails:   never quietly.
        Errors:  E1145 when an AND-group member is followed by neither AND nor `)`; E1147 for an
                 AND-group of one atom. Each is fatal, so the build fails (a SyntaxError with no CES
                 engine). The atom parsers' diagnostics propagate.
        """
        first = self.peek()
        line = first.line
        if first.kind == TK.LPAREN:
            # Leading LPAREN at an alternative boundary is always the AND-group
            # form. EXCEPT(...) only appears after an atom name.
            self.advance()
            atoms: list[ConstraintAtom] = [self._parse_constraint_atom_bare()]
            while self.peek().kind == TK.KEYWORD and self.peek().value == "AND":
                self.advance()
                atoms.append(self._parse_constraint_atom_bare())
            if self.peek().kind != TK.RPAREN:
                t = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1145,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        situation="and_group_sep",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: expected AND or `)` inside parenthesized "
                    f"AND-group in TEMPLATE qualifier, got {t.value!r}"
                )
            self.advance()  # consume RPAREN
            if len(atoms) < 2:
                if ces._ces:
                    ces._ces.report_fatal(
                        1147,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="and_group_one",
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {line}: parenthesized AND-group requires at least "
                    f"two atoms; use a bare name for a single constraint"
                )
            return ConstraintConjunction(atoms=atoms, line=line)
        return ConstraintConjunction(
            atoms=[self._parse_constraint_atom_with_except()],
            line=line,
        )

    def _parse_constraint_atom_bare(self) -> ConstraintAtom:
        """Does:    parses one atom inside an `(X AND Y)` AND-group, where no EXCEPT is allowed: a
                 meta-category keyword (PRIMITIVE, CLASS, BLITTABLE, FOREIGN_TYPE) or a type name
                 with an optional type-argument tail, so `(Cloneable AND Equatable[K])` parses.
        When:    _parse_constraint_conjunction.
        Expects: nothing; the cursor is at the atom.
        Returns: the ConstraintAtom with its name, type arguments and span.
        Mutates: self: consumes the atom.
        Fails:   never quietly.
        Errors:  E1145 for a token that is not a type name or one of PRIMITIVE, CLASS, BLITTABLE,
                 FOREIGN_TYPE; fatal, so the build fails (a SyntaxError with no CES engine).
                 _consume_atom_type_args' diagnostics propagate.
        """
        tk = self.peek()
        if tk.kind == TK.KEYWORD and tk.value in (
            "PRIMITIVE",
            "CLASS",
            "BLITTABLE",
            "FOREIGN_TYPE",
        ):
            self.advance()
            return ConstraintAtom(
                name=tk.value,
                line=tk.line,
                col=getattr(tk, "col", 0),
                end_line=getattr(tk, "end_line", 0) or tk.line,
                end_col=getattr(tk, "end_col", 0),
            )
        if tk.kind == TK.IDENT:
            self.advance()
            # Same tail as the bare position — an AND-group atom names an
            # interface too, so `(Cloneable AND Equatable[K])` must parse.
            return ConstraintAtom(
                name=tk.value,
                type_args=self._consume_atom_type_args(),
                line=tk.line,
                col=getattr(tk, "col", 0),
                end_line=getattr(tk, "end_line", 0) or tk.line,
                end_col=getattr(tk, "end_col", 0),
            )
        if ces._ces:
            ces._ces.report_fatal(
                1145,
                self.source_file,
                tk.line,
                getattr(tk, "col", 0),
                situation="constraint_atom",
                at=tk,
            )
        raise SyntaxError(
            f"Line {tk.line}: expected a constraint atom (type name, "
            f"PRIMITIVE, CLASS, BLITTABLE, or FOREIGN_TYPE) inside AND-group, got {tk.value!r}"
        )

    def _consume_atom_type_args(self) -> list:
        """Does:    reads the `[A, B]` or `OF A` tail on a qualifier atom. Both spellings are
                 accepted because an atom names an interface, written the same way here as in an
                 IMPLEMENTS or EXTENDS clause.
        When:    _parse_constraint_atom_bare and _parse_constraint_atom_with_except.
        Expects: nothing; the cursor is just past the atom's name.
        Returns: the argument names as plain strings, since an atom is matched by name against the
                 symbol universe, never resolved as a TypeRef; empty when there is no tail.
        Mutates: self: consumes the tail.
        Fails:   returns an empty list when no tail is present. Inside the brackets the commas are
                 optional: `[A B]` reads as two names.
        Errors:  none of its own; _expect_type_name's diagnostics (E1014, E1019, E1020) and expect's
                 SyntaxError propagate.
        """
        args: list = []
        if self.peek().kind == TK.LBRACKET:
            self.advance()
            while self.peek().kind != TK.RBRACKET:
                args.append(self._expect_type_name())
                if self.peek().kind == TK.COMMA:
                    self.advance()
            self.expect(TK.RBRACKET)
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "OF":
            self.advance()
            args.append(self._expect_type_name())
        return args

    def _parse_constraint_atom_with_except(self) -> ConstraintAtom:
        """Does:    parses one bare-position atom: a meta-category keyword or a type name, an
                 optional type-argument tail, and an optional `(EXCEPT a, b, ...)` carve-out.
        When:    _parse_constraint_conjunction, for an alternative that does not start with `(`.
        Expects: nothing; the cursor is at the atom.
        Returns: the ConstraintAtom with its name, except members, type arguments and span.
        Mutates: self: consumes the atom.
        Fails:   never quietly.
        Errors:  E1145 for a token that is not a type name or one of PRIMITIVE, CLASS, BLITTABLE,
                 FOREIGN_TYPE; fatal, so the build fails (a SyntaxError with no CES engine).
                 _consume_atom_type_args' and _expect_except_member's diagnostics and expect's
                 SyntaxError propagate.
        """
        tk = self.peek()
        if tk.kind == TK.KEYWORD and tk.value in (
            "PRIMITIVE",
            "CLASS",
            "BLITTABLE",
            "FOREIGN_TYPE",
        ):
            self.advance()
            name = tk.value
        elif tk.kind == TK.IDENT:
            self.advance()
            name = tk.value
        else:
            if ces._ces:
                ces._ces.report_fatal(
                    1145,
                    self.source_file,
                    tk.line,
                    getattr(tk, "col", 0),
                    situation="constraint_atom",
                    at=tk,
                )
            raise SyntaxError(
                f"Line {tk.line}: expected a constraint atom (type name, "
                f"PRIMITIVE, CLASS, BLITTABLE, or FOREIGN_TYPE) in TEMPLATE qualifier, got "
                f"{tk.value!r}"
            )
        type_args = self._consume_atom_type_args()
        except_members: list[str] = []
        if self.peek().kind == TK.LPAREN:
            self.advance()
            self.expect(TK.KEYWORD, "EXCEPT")
            except_members.append(self._expect_except_member())
            while self.peek().kind == TK.COMMA:
                self.advance()
                except_members.append(self._expect_except_member())
            self.expect(TK.RPAREN)
        return ConstraintAtom(
            name=name,
            except_members=except_members,
            type_args=type_args,
            line=tk.line,
            col=getattr(tk, "col", 0),
            end_line=getattr(tk, "end_line", 0) or tk.line,
            end_col=getattr(tk, "end_col", 0),
        )

    def _expect_except_member(self) -> str:
        """Does:    reads one name in an EXCEPT (...) list; primitive type names (boolean, opaque,
                 int8, ...) and class names all lex as identifiers here.
        When:    _parse_constraint_atom_with_except.
        Expects: nothing; the cursor is at the name.
        Returns: the name.
        Mutates: self: consumes the name.
        Fails:   never quietly.
        Errors:  E1145 when the token is not an identifier; fatal, so the build fails (a SyntaxError
                 with no CES engine).
        """
        t = self.peek()
        if t.kind == TK.IDENT:
            return self.advance().value
        if ces._ces:
            ces._ces.report_fatal(
                1145,
                self.source_file,
                t.line,
                getattr(t, "col", 0),
                situation="except_member",
                at=t,
            )
        raise SyntaxError(f"Line {t.line}: expected a member name in EXCEPT list, got {t.value!r}")

    def _parse_class_modifiers(self):
        """Does:    reads the modifiers before CLASS (ABSTRACT, FINAL, DEPRECATED, INTERNAL,
                 SINGLETON, SHARED, HIDDEN, VALUE, IMMUTABLE, in any order) and checks how they
                 combine. Extracted from parse_class (T1-E.5).
        When:    _parse_class_unspanned.
        Expects: nothing; the cursor is at the first modifier or at CLASS.
        Returns: (is_abstract, is_final, is_deprecated, is_internal, is_singleton, is_shared,
                 is_hidden, is_value, is_immutable): is_deprecated is the DEPRECATED message (""
                 without one) or None.
        Mutates: self: consumes the modifiers, leaving CLASS for the caller to expect.
        Fails:   never quietly.
        Errors:  E1141 for INTERNAL with ABSTRACT; E1099 for SINGLETON with ABSTRACT or SINGLETON
                 not followed by CLASS; each is fatal. E1172 for HIDDEN or VALUE not followed by
                 CLASS and E1173 for VALUE with ABSTRACT or SINGLETON, each reported with
                 stop_compilation set, so fatal. Each fails the build and is a SyntaxError with no
                 CES engine. IMMUTABLE's rules are the analyzer's (E6114-E6118, I.K.i(c)), and
                 HIDDEN's IMPLEMENTS / EXTENDS rule is hidden_class_diagnostics' (E1130).
        """
        is_abstract = False
        is_final = False
        is_deprecated: str | None = None
        is_internal = False
        is_singleton = False
        is_shared = False
        is_hidden = False
        is_value = False
        is_immutable = False
        # Pre-class modifiers
        while self.peek().kind == TK.KEYWORD and self.peek().value in (
            "ABSTRACT",
            "FINAL",
            "DEPRECATED",
            "INTERNAL",
            "SINGLETON",
            "SHARED",
            "HIDDEN",
            "VALUE",
            "IMMUTABLE",
        ):
            kw = self.peek().value
            if kw == "IMMUTABLE":
                # I.K.i(c): the five rules are the analyzer's (E6114–E6118).
                self.advance()
                is_immutable = True
                continue
            if kw == "SHARED":
                self.advance()
                is_shared = True
                continue
            if kw == "HIDDEN":
                self.advance()
                is_hidden = True
                continue
            if kw == "VALUE":
                # VALUE CLASS — the value-semantics type-kind. Constraints
                # (must precede CLASS; not ABSTRACT/SINGLETON — a value class is a
                # concrete inheritance leaf) are validated post-loop so modifier
                # order doesn't matter.
                self.advance()
                is_value = True
                continue
            if kw == "ABSTRACT":
                if is_internal:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1141,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            situation="with_abstract",
                            at=self.peek(),
                        )
                    raise SyntaxError(
                        f"Line {self.peek().line}: INTERNAL may not be combined with ABSTRACT "
                        f"— INTERNAL applies only to concrete classes."
                    )
                if is_singleton:
                    # E1099 rule (a): SINGLETON applies only to CLASS, not ABSTRACT CLASS.
                    if ces._ces:
                        ces._ces.report_fatal(
                            1099,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            at=self.peek(),
                        )
                    raise SyntaxError(
                        f"Line {self.peek().line}: SINGLETON may not be combined with ABSTRACT "
                        f"— SINGLETON applies only to CLASS (not ABSTRACT CLASS, ENUM, INTERFACE, or STRUCT). "
                        f"See ENVZN_CONSTITUTION.md §Singleton Classes."
                    )
                self.advance()
                is_abstract = True
            elif kw == "FINAL":
                self.advance()
                is_final = True
            elif kw == "INTERNAL":
                if is_abstract:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1141,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            situation="with_abstract",
                            at=self.peek(),
                        )
                    raise SyntaxError(
                        f"Line {self.peek().line}: INTERNAL may not be combined with ABSTRACT "
                        f"— INTERNAL applies only to concrete classes."
                    )
                self.advance()
                is_internal = True
            elif kw == "DEPRECATED":
                is_deprecated = self._parse_deprecated_msg()
            elif kw == "SINGLETON":
                if is_abstract:
                    # E1099 rule (a): catches the reverse order `ABSTRACT SINGLETON ...`.
                    if ces._ces:
                        ces._ces.report_fatal(
                            1099,
                            self.source_file,
                            self.peek().line,
                            getattr(self.peek(), "col", 0),
                            at=self.peek(),
                        )
                    raise SyntaxError(
                        f"Line {self.peek().line}: SINGLETON may not be combined with ABSTRACT "
                        f"— SINGLETON applies only to CLASS (not ABSTRACT CLASS, ENUM, INTERFACE, or STRUCT). "
                        f"See ENVZN_CONSTITUTION.md §Singleton Classes."
                    )
                self.advance()
                is_singleton = True
        # E1099 rule (a): if SINGLETON was set, the next token MUST be CLASS.
        # Catches `SINGLETON ENUM`, `SINGLETON INTERFACE`, `SINGLETON STRUCT`,
        # `SINGLETON GROUP`, etc.
        if is_singleton and not (self.peek().kind == TK.KEYWORD and self.peek().value == "CLASS"):
            if ces._ces:
                ces._ces.report_fatal(
                    1099,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    at=self.peek(),
                )
            actual = (
                self.peek().value if self.peek().kind == TK.KEYWORD else repr(self.peek().value)
            )
            raise SyntaxError(
                f"Line {self.peek().line}: SINGLETON may not be applied to {actual} "
                f"— SINGLETON applies only to CLASS (not ABSTRACT CLASS, ENUM, INTERFACE, or STRUCT). "
                f"See ENVZN_CONSTITUTION.md §Singleton Classes."
            )
        # V1 #16: if HIDDEN was set, the next token MUST be CLASS (after any
        # other modifiers). Catches `HIDDEN ENUM`, `HIDDEN INTERFACE`, etc.
        # The non-empty IMPLEMENTS/EXTENDS requirement is enforced later by
        # hidden_class_diagnostics (E1130), not here.
        if is_hidden and not (self.peek().kind == TK.KEYWORD and self.peek().value == "CLASS"):
            actual = (
                self.peek().value if self.peek().kind == TK.KEYWORD else repr(self.peek().value)
            )
            if ces._ces:
                ces._ces.report_error(
                    1172,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    situation="hidden",
                    detail=f"applied to {actual}",
                    at=self.peek(),
                )
            raise SyntaxError(
                f"Line {self.peek().line}: HIDDEN may not be applied to {actual} "
                f"— HIDDEN applies only to CLASS. See ENVZN_CONSTITUTION.md §11.10."
            )
        # VALUE CLASS constraints (order-independent): a value class is a concrete
        # inheritance leaf, so VALUE may not combine with ABSTRACT or SINGLETON, and
        # VALUE must be followed by CLASS (catches `VALUE ENUM`, `VALUE STRUCT`, …).
        if is_value:
            if is_abstract or is_singleton:
                if ces._ces:
                    ces._ces.report_error(
                        1173,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="abstract" if is_abstract else "singleton",
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {self.peek().line}: VALUE may not be combined with "
                    f"{'ABSTRACT' if is_abstract else 'SINGLETON'} — a VALUE CLASS is a "
                    f"concrete inheritance leaf. See ENVZN_CONSTITUTION.md §I.J."
                )
            if not (self.peek().kind == TK.KEYWORD and self.peek().value == "CLASS"):
                actual = (
                    self.peek().value if self.peek().kind == TK.KEYWORD else repr(self.peek().value)
                )
                if ces._ces:
                    ces._ces.report_error(
                        1172,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        situation="value",
                        detail=f"applied to {actual}",
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {self.peek().line}: VALUE may not be applied to {actual} "
                    f"— VALUE applies only to CLASS. See ENVZN_CONSTITUTION.md §I.J."
                )
        return (
            is_abstract,
            is_final,
            is_deprecated,
            is_internal,
            is_singleton,
            is_shared,
            is_hidden,
            is_value,
            is_immutable,
        )

    def parse_class(self):
        """Does:    parses a CLASS through _parse_class_unspanned and spans the result from its
                 first token: the span-stamping wrapper (#15 Phase 2).
        When:    parse_program, for a CLASS (with or without modifiers, INTERNAL, or a TEMPLATE line
                 above it).
        Expects: nothing; the cursor is at the first modifier or at CLASS.
        Returns: the ClassDecl, spanned; its hand-set `line` is kept.
        Mutates: self: consumes the declaration; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_class_unspanned's diagnostics propagate.

        The body moved to `_parse_class_unspanned` untouched. Wrapping the ENTRY rather than each
        `return ClassDecl(...)` inside it means one edit instead of many, and — as with
        `parse_stmt`'s back-fill — no construction site can be missed or mis-wrapped. `spanned`
        writes only fields the node declares and only where they are still empty, so a finer stamp
        already applied downstream survives.
        """
        _start = self.peek()
        _node = self._parse_class_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_class_unspanned(self) -> ClassDecl:
        """Does:    parses `<modifiers> CLASS Name[T...] [EXTENDS Parent[...]] [IMPLEMENTS I1,
                 I2[...], ...] { body }`.
        When:    parse_class.
        Expects: nothing; the cursor is at the first modifier or at CLASS.
        Returns: the ClassDecl: the modifiers, with class_kind SINGLETON, VALUE_CLASS or REGULAR;
                 the parent and interfaces as fused strings (`Foo<T>`), their arguments, and spanned
                 TypeRefs carrying the base name with the arguments in `params` (gh #220); every
                 member _parse_class_body collected; the line of the first modifier and the doc
                 comment.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E6018 for a comma after the EXTENDS parent (one parent at most), fatal, so the
                 build fails. W10040 for more than twenty methods and W10026 for a name that is not
                 PascalCase, neither in headers mode. The modifier, name, generic-tail and body
                 parsers' diagnostics propagate.

        Each supertype ref holds the BASE name, never the templated string: a TypeRef named
        `Shuffleable<T>` is not resolvable, and these refs reach `_iter_type_refs`, the program-wide
        TypeRef validator, which made the kernel fail on `Array[T] IMPLEMENTS Cloneable, Shuffleable
        OF T`. The span still runs to the last consumed token, so the caret covers the whole
        `Shuffleable OF T`.
        """
        # P1a: source line of the class declaration (for #line injection
        # in the emitted .cpp). Captured at the head of the modifier
        # sequence so the line points at the first keyword.
        _class_decl_line = self.peek().line
        # Doc-comment immediately preceding the class (collated by the
        # tokenizer post-pass). Empty when no `///` lines preceded.
        _class_doc = getattr(self.peek(), "doc_comment", "")
        (
            is_abstract,
            is_final,
            is_deprecated,
            is_internal,
            is_singleton,
            is_shared,
            is_hidden,
            is_value,
            is_immutable,
        ) = self._parse_class_modifiers()
        self.expect(TK.KEYWORD, "CLASS")
        name = self._expect_type_name()
        # DEMAGIC C1: parametric class declaration. `CLASS Foo[T]` /
        # `CLASS Foo[K, V]` (or legacy `CLASS Foo[K: V]` from ENVZN.headers).
        type_params = self._consume_optional_generic_tail()
        extends: str | None = None
        extends_args: list[str] = []
        implements: list[str] = []
        implements_args: list[list[str]] = []  # index-aligned with `implements`
        # #15 — each supertype NAME gets its own span, recorded alongside the
        # plain string. `self.spanned(node, start_tok)` stamps start_tok through
        # the last consumed token, so it covers a qualified `ns::Name` and any
        # `<T>` tail exactly. Without this the only position available for an
        # undeclared supertype is the ClassDecl's, which spans the whole body.
        extends_ref = None
        implements_refs: list = []
        if self.peek().kind == TK.KEYWORD and self.peek().value == "EXTENDS":
            self.advance()
            _sup_tok = self.peek()
            extends = self._parse_qualified_name()
            _base = extends
            extends, extends_args, _ext_arg_refs = self._parent_generic_args(extends)
            # The ref carries the BASE name, not the templated string. A
            # `TypeRef` holds `name` and `params` separately, so a name of
            # `Shuffleable<T>` is not a type this compiler can resolve — and
            # these refs are reachable from `_iter_type_refs`, the program-wide
            # TypeRef validator, which does not strip a generic tail the way
            # `_iter_class_name_refs` does. Storing the templated form made the
            # kernel fail on `Array[T] IMPLEMENTS Cloneable, Shuffleable OF T`.
            # The SPAN still runs to the last consumed token, so the caret
            # covers the whole `Shuffleable OF T`.
            #
            # The ARGUMENTS go in `params` (gh #220) — the field that exists for
            # them — never back into `name`, so the validator failure recorded
            # above cannot recur while the edge stops losing its arguments.
            extends_ref = self.spanned(_supertype_ref(_base, _ext_arg_refs), _sup_tok)
            # 6018: CLASS may EXTENDS at most one parent.
            if ces._ces and self.peek().kind == TK.COMMA:
                ces._ces.report_fatal(
                    6018,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    at=self.peek(),
                )
        if self.peek().kind == TK.KEYWORD and self.peek().value == "IMPLEMENTS":
            self.advance()
            _sup_tok = self.peek()
            iface_name = self._parse_qualified_name()
            _full, _args, _arg_refs = self._parent_generic_args(iface_name)
            implements.append(_full)
            implements_args.append(_args)
            # BASE name in `name`, arguments in `params` — see the EXTENDS note above.
            implements_refs.append(self.spanned(_supertype_ref(iface_name, _arg_refs), _sup_tok))
            while self.peek().kind == TK.COMMA:
                self.advance()
                _sup_tok = self.peek()
                iface_name = self._parse_qualified_name()
                _full, _args, _arg_refs = self._parent_generic_args(iface_name)
                implements.append(_full)
                implements_args.append(_args)
                implements_refs.append(
                    self.spanned(_supertype_ref(iface_name, _arg_refs), _sup_tok)
                )
        (fields, init, extra_inits, methods, cleanup, nested_decls, operators, _close) = (
            self._parse_class_body(extends)
        )
        if ces._ces and not self.headers_mode and len(methods) > 20:
            ces._ces.report_warning(
                10040,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        # 10026: type name not PascalCase (uppercase first, no underscore).
        if (
            ces._ces
            and not self.headers_mode
            and not (name and name[0].isupper() and "_" not in name)
        ):
            ces._ces.report_warning(
                10026,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        return ClassDecl(
            name,
            extends,
            fields,
            init,
            methods,
            extra_inits=extra_inits,
            implements=implements,
            implements_args=implements_args,
            extends_args=extends_args,
            extends_ref=extends_ref,
            implements_refs=implements_refs,
            is_abstract=is_abstract,
            is_final=is_final,
            cleanup=cleanup,
            is_deprecated=is_deprecated,
            is_internal=is_internal,
            class_kind=(
                ClassKind.SINGLETON
                if is_singleton
                else ClassKind.VALUE_CLASS
                if is_value
                else ClassKind.REGULAR
            ),
            is_shared=is_shared,
            is_hidden=is_hidden,
            is_immutable=is_immutable,
            type_params=type_params,
            nested_decls=nested_decls,
            operators=operators,
            line=_class_decl_line,
            source_file=self.source_file,
            doc_comment=_class_doc,
        )

    def _parse_class_body(self, extends):
        """Does:    parses `{ members }`, the one member grammar of a CLASS and a PRIMITIVE (Brian,
                 2026-11-04: a PRIMITIVE body is a CLASS body; only its header differs): methods and
                 OPERATOR members, INITs, a CLEANUP, TEMPLATE-led generic methods, conversion
                 operators, fields (DERIVED, CONSTANT, REFERENCE and modifier-led too), and PRIVATE
                 nested ENUMs and STRUCTs.
        When:    _parse_class_unspanned and parse_primitive_decl.
        Expects: extends: the class's parent name, or None; set as `_class_extends` for the body so
                 SUPER can be checked (E4026).
        Returns: (fields, init, extra_inits, methods, cleanup, nested_decls, operators, closing
                 token): the first INIT is `init` and any later ones are `extra_inits`; `cleanup` is
                 the CLEANUP body's statements.
        Mutates: self: consumes the body; `_class_extends` is restored on exit, also on an error;
                 `_method_depth` and `_cleanup_depth` are raised for the CLEANUP body and lowered
                 after.
        Fails:   a member whose parse raises RecoverableError (a fatal below the --max-errors cap)
                 is skipped through _sync_to_class_member_or_end, and parsing resumes at the next
                 member, so later errors are still collected (Bug #98 follow-up).
        Errors:  E6039 for a nested ENUM or STRUCT that is not exactly PRIVATE; E1024 for a
                 duplicate field name; E1141 for INTERNAL on INIT or CLEANUP; E6028 for a nested
                 CLASS, INTERFACE or GROUP; E1008 for any other token (reported with
                 stop_compilation set when an identifier does not start a field). Each is fatal, so
                 the build fails, and is a SyntaxError with no CES engine except E1024. The member
                 parsers' diagnostics propagate.
        """
        self.expect(TK.LBRACE)
        fields: list[FieldDecl] = []
        _seen_field_names: set[str] = set()  # 1024: duplicate-field tracking
        init: InitDecl | None = None
        extra_inits: list[InitDecl] = []
        methods: list[MethodDecl] = []
        cleanup: list = []
        # PRIVATE nested type declarations (ENUM / STRUCT) declared inside
        # this class body. Class-scoped; never hoisted into the module
        # symbol tables.
        nested_decls: list = []
        # Conversion operators hosted on the class (`OPERATOR AS|INTO (FROM <src>)
        # RETURNS <tgt>`, I.K…(d)): the receiver-class half of conversion lookup.
        operators: list = []
        # Subgroup 9 (4026): record this class's parent for SUPER() gating.
        # Restored on exit so nested/sibling classes don't inherit each other.
        _saved_class_extends = self._class_extends
        self._class_extends = extends
        try:
            while self.peek().kind != TK.RBRACE:
                # Multi-error recovery catch boundary (Bug #98 follow-up).
                # A `RecoverableError` raised by any class-member parse
                # path unwinds here. We advance past the broken site to
                # the next member leader (or the class's closing `}`)
                # via `_sync_to_class_member_or_end` and continue. The
                # try/finally guards inside parse_method / parse_block /
                # _enter_loop / etc. pop their respective stacks on the
                # way up, so internal state is consistent when we resume.
                try:
                    t = self.peek()
                    if (
                        t.kind == TK.KEYWORD
                        and t.value == "OPERATOR"
                        and self.peek_ahead(1).kind == TK.KEYWORD
                        and self.peek_ahead(1).value in ("AS", "INTO")
                    ):
                        # A conversion declared on its class (Constitution I, "(d) Rule").
                        operators.append(self.parse_conversion_op())
                    elif t.kind == TK.KEYWORD and t.value in (
                        "ABSTRACT",
                        "OVERRIDE",
                        "FINAL",
                        "DEPRECATED",
                        "METHOD",
                        "OPERATOR",
                        "AUTO",
                        "MODIFY",
                    ):
                        methods.append(self.parse_method())
                    elif t.kind == TK.KEYWORD and t.value == "INIT":
                        parsed_init = self.parse_init()
                        if init is None:
                            init = parsed_init
                        else:
                            extra_inits.append(parsed_init)
                    elif t.kind == TK.KEYWORD and t.value == "CLEANUP":
                        self.advance()
                        # `.headers` carries a CLEANUP body only for a template
                        # published whole (D-b, #76 §7.4).
                        if not self.headers_mode or self.peek().kind == TK.LBRACE:
                            # Subgroup 9 (1029): CLEANUP is method-like context.
                            # S18 (3022): track cleanup depth for RETURN-in-CLEANUP detection.
                            self._method_depth += 1
                            self._cleanup_depth += 1
                            try:
                                cleanup = self.parse_block(scope_kind="CLEANUP body")
                            finally:
                                self._method_depth -= 1
                                self._cleanup_depth -= 1
                    elif t.kind == TK.KEYWORD and t.value == "TEMPLATE":
                        # 3C.0 (#84): a generic METHOD — `TEMPLATE: GIVEN ...:` above it.
                        methods.append(self._parse_generic_method(t))
                    elif t.kind == TK.KEYWORD and t.value == "DERIVED":
                        # I.P.d — `DERIVED <type> <name>`: a computed field. Skipped on
                        # serialize, computed by RESTORE on reconstruct. An ordinary
                        # field otherwise (no emit change).
                        fields.append(self.parse_field_decl())
                    elif t.kind == TK.KEYWORD and t.value in (
                        "PRIVATE",
                        "SHARED",
                        "PROTECTED",
                        "REFERENCE",
                        "MUTABLE",
                        "CONSTANT",
                    ):
                        # Bug #29: bare `REFERENCE T x` field decl routes here too;
                        # parse_field_decl picks up REFERENCE in its modifier loop.
                        # 2.0 reference checker: `MUTABLE REFERENCE T x` follows the
                        # same path — MUTABLE only valid as the prefix to REFERENCE.
                        # CONSTANT (2026-04-30 plan): same dispatch — parse_field_decl
                        # detects CONSTANT first and follows the constant-field path.
                        # §17 Visibility: PRIVATE / PROTECTED may also prefix a
                        # METHOD. Peek past the modifier chain to dispatch field
                        # vs method, mirroring the INTERNAL branch below.
                        look_i = 1
                        while True:
                            nxt = self.peek_ahead(look_i)
                            if nxt.kind == TK.KEYWORD and nxt.value in (
                                "PRIVATE",
                                "SHARED",
                                "PROTECTED",
                                "OVERRIDE",
                                "FINAL",
                                "DEPRECATED",
                                "REFERENCE",
                                "MUTABLE",
                                "MODIFY",
                                "ABSTRACT",
                            ):
                                # ABSTRACT is included so `PRIVATE ABSTRACT METHOD`
                                # routes to parse_method (which rejects the PRIVATE +
                                # ABSTRACT combination with E6077) rather than falling
                                # into field parsing with a confusing "expected IDENT".
                                look_i += 1
                                continue
                            break
                        if nxt.kind == TK.KEYWORD and nxt.value in ("METHOD", "OPERATOR"):
                            methods.append(self.parse_method())
                        elif (
                            nxt.kind == TK.KEYWORD
                            and nxt.value in ("ENUM", "STRUCT")
                            and t.value == "PRIVATE"
                        ):
                            # PRIVATE nested type declaration. The PRIVATE modifier
                            # chain may only contain PRIVATE itself for nested types
                            # — guard against `PRIVATE SHARED ENUM` and friends.
                            if look_i != 1:
                                if ces._ces:
                                    ces._ces.report_fatal(
                                        6039, self.source_file, t.line, getattr(t, "col", 0), at=t
                                    )
                                raise SyntaxError(
                                    f"Line {t.line}: nested {nxt.value} in CLASS body "
                                    f"accepts only PRIVATE; no other modifiers."
                                )
                            # Consume PRIVATE; parse_enum / parse_struct will pick up
                            # at the ENUM / STRUCT keyword.
                            self.advance()
                            if nxt.value == "ENUM":
                                nested_decls.append(self.parse_enum())
                            else:
                                nested_decls.append(self.parse_struct())
                        elif (
                            nxt.kind == TK.KEYWORD
                            and nxt.value in ("ENUM", "STRUCT")
                            and t.value != "PRIVATE"
                        ):
                            # SHARED ENUM / PROTECTED STRUCT etc. — nested types
                            # accept PRIVATE only.
                            if ces._ces:
                                ces._ces.report_fatal(
                                    6039, self.source_file, t.line, getattr(t, "col", 0), at=t
                                )
                            raise SyntaxError(
                                f"Line {t.line}: nested {nxt.value} in CLASS body "
                                f"must be PRIVATE; {t.value} is not allowed here."
                            )
                        else:
                            _f = self.parse_field_decl()
                            if ces._ces and _f.name in _seen_field_names:
                                ces._ces.report_fatal(
                                    1024, self.source_file, t.line, getattr(t, "col", 0), at=t
                                )
                            _seen_field_names.add(_f.name)
                            fields.append(_f)
                    # DEAD-CANDIDATE 2026-10-13 a `{T}` set field: `{` has not been a type since
                    # #16 (typeref.py rejects it), so this branch could only reach E1032 inside
                    # parse_field_decl. A `{` in a class body now falls to the class-body error:
                    # elif t.kind == TK.LBRACE:
                    #     # {Token} field — Set type
                    #     _f = self.parse_field_decl()
                    #     if ces._ces and _f.name in _seen_field_names:
                    #         ces._ces.report_fatal(1024, self.source_file, t.line, getattr(t, 'col', 0), at=t)
                    #     _seen_field_names.add(_f.name)
                    #     fields.append(_f)
                    elif t.kind == TK.IDENT:
                        nxt = self.peek_ahead(1)
                        # DOUBLE_COLON permits qualified field types like
                        # `Networking::HttpClient client` (§17 name resolution).
                        if nxt.kind in (
                            TK.IDENT,
                            TK.LBRACKET,
                            TK.QUESTION,
                            TK.LT,
                            TK.KEYWORD,
                            TK.DOUBLE_COLON,
                        ):
                            _f = self.parse_field_decl()
                            if ces._ces and _f.name in _seen_field_names:
                                ces._ces.report_fatal(
                                    1024, self.source_file, t.line, getattr(t, "col", 0), at=t
                                )
                            _seen_field_names.add(_f.name)
                            fields.append(_f)
                        else:
                            if ces._ces:
                                ces._ces.report_error(
                                    1008,
                                    self.source_file,
                                    t.line,
                                    getattr(t, "col", 0),
                                    situation="class_body",
                                    detail=f"got {t.value!r}",
                                    at=t,
                                )
                            raise SyntaxError(f"Line {t.line}: unexpected class member {t.value!r}")
                    elif t.kind == TK.KEYWORD and t.value == "INTERNAL":
                        # Bug #24 / §17 Visibility: INTERNAL is now legal on fields and
                        # methods. Peek past INTERNAL and any other prefix modifiers to
                        # decide which parser routine to dispatch to. INIT and CLEANUP
                        # remain ineligible — INTERNAL on them is rejected below.
                        look_i = 1
                        while True:
                            nxt = self.peek_ahead(look_i)
                            if nxt.kind == TK.KEYWORD and nxt.value in (
                                "PRIVATE",
                                "SHARED",
                                "PROTECTED",
                                "OVERRIDE",
                                "FINAL",
                                "DEPRECATED",
                                "REFERENCE",  # Bug #29: REFERENCE composes with INTERNAL
                                "MUTABLE",  # 2.0: MUTABLE REFERENCE composes with INTERNAL
                                "MODIFY",
                            ):  # MODIFY composes with INTERNAL on methods
                                look_i += 1
                                continue
                            break
                        if nxt.kind == TK.KEYWORD and nxt.value in ("METHOD", "OPERATOR"):
                            methods.append(self.parse_method())
                        elif nxt.kind == TK.KEYWORD and nxt.value in ("INIT", "CLEANUP"):
                            if ces._ces:
                                ces._ces.report_fatal(
                                    1141,
                                    self.source_file,
                                    t.line,
                                    getattr(t, "col", 0),
                                    situation="on_lifecycle",
                                    at=t,
                                )
                            raise SyntaxError(
                                f"Line {t.line}: `INTERNAL` may not be applied to "
                                f"{nxt.value} — INIT and CLEANUP are class-lifecycle "
                                f"members, not part of the per-member visibility surface. "
                                f"See ENVZN_CONSTITUTION.md §17 Visibility."
                            )
                        else:
                            # Field declaration — covers INTERNAL FOREIGN_TYPE,
                            # INTERNAL int32 x, INTERNAL VOLATILE byte b, etc.
                            _f = self.parse_field_decl()
                            if ces._ces and _f.name in _seen_field_names:
                                ces._ces.report_fatal(
                                    1024, self.source_file, t.line, getattr(t, "col", 0), at=t
                                )
                            _seen_field_names.add(_f.name)
                            fields.append(_f)
                    elif t.kind == TK.KEYWORD and t.value in ("ENUM", "STRUCT"):
                        # 6039: nested ENUM/STRUCT in a CLASS body must be PRIVATE
                        # (otherwise it belongs in enums.ev / structs.ev).
                        if ces._ces:
                            ces._ces.report_fatal(
                                6039, self.source_file, t.line, getattr(t, "col", 0), at=t
                            )
                        raise SyntaxError(
                            f"Line {t.line}: nested {t.value} in a CLASS body must be "
                            f"PRIVATE; otherwise declare it in enums.ev / structs.ev."
                        )
                    elif t.kind == TK.KEYWORD and t.value in ("CLASS", "INTERFACE", "GROUP"):
                        # 6028: nested CLASS/INTERFACE/GROUP not permitted inside a CLASS body.
                        if ces._ces:
                            ces._ces.report_fatal(
                                6028, self.source_file, t.line, getattr(t, "col", 0), at=t
                            )
                        raise SyntaxError(
                            f"Line {t.line}: nested {t.value} declarations are not permitted inside a CLASS body"
                        )
                    else:
                        # 1008: unexpected token in class body.
                        if ces._ces:
                            ces._ces.report_fatal(
                                1008, self.source_file, t.line, getattr(t, "col", 0), at=t
                            )
                        raise SyntaxError(
                            f"Line {t.line}: unexpected token in class body: {t.kind.value}"
                        )
                except ces.RecoverableError:
                    # Multi-error skip-ahead — advance past the broken
                    # member to the next leader keyword or the class's
                    # closing `}`. The next loop iteration picks up there.
                    self._sync_to_class_member_or_end()
        finally:
            self._class_extends = _saved_class_extends
        _close = self.expect(TK.RBRACE)
        return fields, init, extra_inits, methods, cleanup, nested_decls, operators, _close

    def parse_primitive_decl(self) -> "PrimitiveDecl | ClassDecl":
        """Does:    parses `PRIMITIVE Name[T...] { body }` (V1 Part G), whose body is a CLASS body;
                 the pre-name `METHOD [T] name(...)` form is accepted only here, through
                 `_in_primitive_decl`.
        When:    parse_program, for a PRIMITIVE, with or without a TEMPLATE line above it.
        Expects: nothing; the cursor is at PRIMITIVE.
        Returns: a ClassDecl with is_primitive and is_final set and its end line (for the `.headers`
                 writer) when the primitive has fields, a method body, an INIT, a CLEANUP or type
                 parameters (Approach (a2): a pure-Envzn primitive such as number / complex /
                 decimal128 runs the whole class pipeline); otherwise a PrimitiveDecl,
                 signature-only and backed by a hand-written C++ shim, which is never lowered or
                 emitted.
        Mutates: self: consumes the declaration; `_in_primitive_decl` is set for the body and
                 restored after, also on an error.
        Fails:   never quietly; a signature-only PrimitiveDecl drops any nested declarations and
                 operators the body held.
        Errors:  E1008 for EXTENDS or IMPLEMENTS (a PRIMITIVE neither inherits nor implements;
                 Brian, 2026-11-04), reported with stop_compilation set, so fatal (a SyntaxError
                 with no CES engine). SyntaxError from expect when the name is missing.
                 _parse_class_body's diagnostics propagate.
        """
        _decl_line = self.peek().line
        _decl_doc = getattr(self.peek(), "doc_comment", "")
        self.expect(TK.KEYWORD, "PRIMITIVE")
        name = self.expect(TK.IDENT).value
        # A generic PRIMITIVE, `PRIMITIVE NativeArray[T]` (native-array-primitive-
        # design §19.2): the `[T]` tail a CLASS takes, qualified by the TEMPLATE
        # line above it (decl_toplevel binds it), monomorphized like a class.
        type_params = self._consume_optional_generic_tail()
        if self.peek().kind == TK.KEYWORD and self.peek().value in ("EXTENDS", "IMPLEMENTS"):
            # A PRIMITIVE is a value the language names: it neither inherits a class
            # nor implements an interface (Brian, 2026-11-04).
            t = self.peek()
            if ces._ces:
                ces._ces.report_error(
                    1008,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    situation="primitive_body",
                    detail=f"a PRIMITIVE takes no {t.value}",
                    at=t,
                )
            raise SyntaxError(f"Line {t.line}: a PRIMITIVE takes no {t.value}")
        _saved_flag = self._in_primitive_decl
        self._in_primitive_decl = True
        try:
            (fields, init, extra_inits, methods, cleanup, nested_decls, operators, _close) = (
                self._parse_class_body(None)
            )
        finally:
            self._in_primitive_decl = _saved_flag
        # Approach (a2): a body-bearing PRIMITIVE (fields and/or method bodies —
        # a pure-Envzn primitive like number/complex/decimal128) becomes a
        # ClassDecl(is_primitive=True) so the whole class pipeline (analyzer
        # typing, symbols, build_ir, emit) applies. A signature-only PRIMITIVE
        # (no fields, no method bodies — opaque, backed by a hand-written C++
        # shim) stays a PrimitiveDecl: doc-only, never lowered/emitted.
        _has_bodies = any(getattr(m, "body", None) for m in methods)
        if fields or _has_bodies or init is not None or cleanup or type_params:
            return ClassDecl(
                name=name,
                extends=None,
                fields=fields,
                init=init,
                type_params=type_params,
                extra_inits=extra_inits,
                methods=methods,
                cleanup=cleanup,
                nested_decls=nested_decls,
                operators=operators,
                is_final=True,
                is_primitive=True,
                line=_decl_line,
                source_file=self.source_file,
                # Its extent, so the `.headers` writer can publish a PRIMITIVE
                # with generic members whole (headers_writer._verbatim_template).
                end_line=getattr(_close, "line", 0) or 0,
                doc_comment=_decl_doc,
            )
        return PrimitiveDecl(
            name=name,
            fields=fields,
            methods=methods,
            line=_decl_line,
            source_file=self.source_file,
            doc_comment=_decl_doc,
        )

    def parse_field_decl(self):
        """Does:    parses a field through _parse_field_decl_unspanned and spans the result from its
                 first token: the span-stamping wrapper (#15 Phase 2).
        When:    _parse_class_body; parse_struct, parse_union, parse_namespace_decl,
                 parse_conversions_decl and parse_foreign_type_bind_decl (decl_toplevel.py).
        Expects: nothing; the cursor is at the field's first modifier or its type.
        Returns: the FieldDecl, spanned.
        Mutates: self: consumes the field; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_field_decl_unspanned's diagnostics propagate.

        The body moved to `_parse_field_decl_unspanned` untouched. Wrapping the ENTRY rather than
        each `return FieldDecl(...)` inside it means one edit instead of many, and — as with
        `parse_stmt`'s back-fill — no construction site can be missed or mis-wrapped. `spanned`
        writes only fields the node declares and only where they are still empty, so a finer stamp
        already applied downstream survives.
        """
        _start = self.peek()
        _node = self._parse_field_decl_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_field_decl_unspanned(self) -> FieldDecl:
        """Does:    parses a field: its modifiers (PRIVATE, INTERNAL, SHARED, PROTECTED, REFERENCE,
                 MUTABLE REFERENCE, CONSTANT, DERIVED, in any order), then either an inline
                 `FOREIGN_TYPE (<c++ type>) name` (Bug #22, kernel-only) or `<type> name`, with `=
                 <literal>` for a CONSTANT.
        When:    parse_field_decl.
        Expects: nothing; the cursor is at the first modifier or the type.
        Returns: the FieldDecl: the access modifiers, DERIVED included, on `modifiers`; the
                 reference flags, mirrored onto the TypeRef; a dynamic `T[]`, also an optional one
                 under a reference prefix, marked is_storage (the storage shorthand of Bug #46); a
                 FOREIGN_TYPE field typed `__foreign__` with the C++ text verbatim; a CONSTANT with
                 its literal on constant_value, or with none in headers mode, where the declaring
                 module already checked it.
        Mutates: self: consumes the field.
        Fails:   never quietly.
        Errors:  E1170 for a duplicate CONSTANT (delete fix-it) and E1175 for an empty or pointer
                 FOREIGN_TYPE, each reported with stop_compilation set, so fatal. E1142 for MUTABLE
                 without REFERENCE; E1144 for REFERENCE with MUTABLE REFERENCE, or a reference with
                 FOREIGN_TYPE; E1115 for MUTABLE REFERENCE without SHARED; E1182 for SHARED in any
                 other form (gh #313); E1080 for CONSTANT with PROTECTED, a reference or
                 FOREIGN_TYPE; E1141 for INTERNAL with PRIVATE or SHARED; E1083 for a type a
                 CONSTANT may not have; E1081 for a CONSTANT without `=`, naming `:=` or `=@` when
                 one of those was written instead (2026-09-16). Each is fatal, so the build fails (a
                 SyntaxError with no CES engine). The literal helpers' E1082 / E1084 / E1086 and
                 _check_reference_optionality's E1114 propagate.

        SHARED MUTABLE REFERENCE is the one SHARED field form (V1 Part H, 2026-05-28): SHARED waives
        the exclusivity guarantee, which is sound because the analyzer requires the referent to be a
        SHARED CLASS monitor.
        """
        _field_doc = getattr(self.peek(), "doc_comment", "")
        modifiers = []
        is_internal = False
        is_reference = False
        is_mutable_reference = False
        is_constant = False
        shared_tok = None
        # CONSTANT (2026-04-30 plan, composition rule confirmed 2026-05-04) —
        # class-level compile-time constant. May compose with PRIVATE, SHARED,
        # or INTERNAL (or no access modifier). Combining with VOLATILE,
        # PROTECTED, REFERENCE, or FOREIGN_TYPE is a compile error. Restricted
        # to primitive and String types with a literal RHS.
        constant_start_tok = self.peek()
        # Modifier loop. CONSTANT is recognised here alongside the other field
        # modifiers, so order with PRIVATE/SHARED/INTERNAL is unconstrained.
        modifier_start_tok = self.peek()
        while self.peek().kind == TK.KEYWORD and self.peek().value in (
            "PRIVATE",
            "INTERNAL",
            "SHARED",
            "PROTECTED",
            "REFERENCE",
            "MUTABLE",
            "CONSTANT",
            "DERIVED",
        ):
            kw_tok = self.peek()
            kw = self.advance().value
            if kw == "CONSTANT":
                if is_constant:
                    tok = self.tokens[self.pos - 1]
                    if ces._ces:
                        from compiler.common.fixits import delete

                        ces._ces.report_error(
                            1170,
                            self.source_file,
                            tok.line,
                            getattr(tok, "col", 0),
                            situation="constant",
                            fix=delete(tok, "duplicate CONSTANT"),
                            at=tok,
                        )
                    raise SyntaxError(f"Line {tok.line}: duplicate CONSTANT modifier.")
                is_constant = True
            elif kw == "INTERNAL":
                is_internal = True
            elif kw == "REFERENCE":
                is_reference = True
            elif kw == "MUTABLE":
                # MUTABLE must be immediately followed by REFERENCE.
                nxt = self.peek()
                if nxt.kind != TK.KEYWORD or nxt.value != "REFERENCE":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1142,
                            self.source_file,
                            kw_tok.line,
                            getattr(kw_tok, "col", 0),
                            at=kw_tok,
                        )
                    raise SyntaxError(
                        f"Line {kw_tok.line}: MUTABLE must be followed by "
                        f"REFERENCE — write `MUTABLE REFERENCE T name`. "
                        f"See ENVZN_CONSTITUTION.md §Memory Model."
                    )
                self.advance()  # consume REFERENCE
                is_mutable_reference = True
            else:
                if kw == "SHARED":
                    shared_tok = kw_tok
                modifiers.append(kw)
        # MUTABLE REFERENCE and REFERENCE are mutually exclusive shapes.
        if is_reference and is_mutable_reference:
            if ces._ces:
                ces._ces.report_fatal(
                    1144,
                    self.source_file,
                    modifier_start_tok.line,
                    getattr(modifier_start_tok, "col", 0),
                    situation="with_mutable_reference",
                    at=modifier_start_tok,
                )
            raise SyntaxError(
                f"Line {modifier_start_tok.line}: REFERENCE and MUTABLE "
                f"REFERENCE are mutually exclusive — pick one reference shape."
            )
        # MUTABLE REFERENCE is forbidden on a class instance field (E1115).
        # A mutable reference grants exclusive write access; a field would
        # let the class retain it past the reference's lifetime, breaking
        # the reference checker's shared-XOR-mutable guarantee. MUTABLE
        # REFERENCE is legal only on method parameters, returns, and locals.
        #
        # Carve-out (V1 Part H, 2026-05-28): `SHARED MUTABLE REFERENCE`
        # IS permitted on a field. SHARED waives the exclusivity guarantee
        # (multiple holders may alias) — sound because the referent must be
        # a `SHARED CLASS` monitor that serialises its own access. Lifetime
        # is still checked via the REFERENCE structural conditions. The
        # analyzer verifies the referent is a SHARED CLASS.
        if is_mutable_reference and "SHARED" not in modifiers:
            if ces._ces:
                ces._ces.report_fatal(
                    1115,
                    self.source_file,
                    modifier_start_tok.line,
                    getattr(modifier_start_tok, "col", 0),
                    at=modifier_start_tok,
                )
            raise SyntaxError(
                f"Line {modifier_start_tok.line}: MUTABLE REFERENCE may not "
                f"appear on a class instance field."
            )
        # E1182 (gh #313): SHARED is a CLASS modifier (I.K.ii), not a field
        # modifier. Its one field form is `SHARED MUTABLE REFERENCE` (the V1
        # Part H carve-out above); anything else — including SHARED CONSTANT —
        # is rejected. A developer writing `SHARED int32 n` is almost always
        # reaching for class-level storage, which Envzn does not have.
        if shared_tok is not None and not is_mutable_reference:
            if ces._ces:
                ces._ces.report_fatal(
                    1182,
                    self.source_file,
                    shared_tok.line,
                    getattr(shared_tok, "col", 0),
                    at=shared_tok,
                )
            raise SyntaxError(
                f"Line {shared_tok.line}: SHARED on a field is only valid as "
                f"SHARED MUTABLE REFERENCE — SHARED is a CLASS modifier (I.K.ii)."
            )
        # CONSTANT composition check: per §Classes, CONSTANT composes only with
        # PRIVATE, SHARED, or INTERNAL. VOLATILE / PROTECTED / REFERENCE /
        # FOREIGN_TYPE conflict semantically with compile-time-fixed.
        if is_constant:
            illegal = []
            # VOLATILE retired 2026-05-13 — can no longer reach `modifiers`.
            if "PROTECTED" in modifiers:
                illegal.append("PROTECTED")
            if is_reference:
                illegal.append("REFERENCE")
            if is_mutable_reference:
                illegal.append("MUTABLE REFERENCE")
            if illegal:
                tok = constant_start_tok
                if ces._ces:
                    ces._ces.report_fatal(
                        1080, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                    )
                raise SyntaxError(
                    f"Line {tok.line}: CONSTANT may only compose with PRIVATE, "
                    f"SHARED, or INTERNAL — got {', '.join(illegal)}."
                )
        if is_internal and "PRIVATE" in modifiers:
            if ces._ces:
                ces._ces.report_fatal(
                    1141,
                    self.source_file,
                    modifier_start_tok.line,
                    getattr(modifier_start_tok, "col", 0),
                    situation="with_private",
                    at=modifier_start_tok,
                )
            raise SyntaxError(
                f"Line {modifier_start_tok.line}: INTERNAL and PRIVATE are mutually "
                f"exclusive — pick one. PRIVATE is class-private; INTERNAL is "
                f"module-private. See ENVZN_CONSTITUTION.md §17 Visibility."
            )
        if is_internal and "SHARED" in modifiers:
            if ces._ces:
                ces._ces.report_fatal(
                    1141,
                    self.source_file,
                    modifier_start_tok.line,
                    getattr(modifier_start_tok, "col", 0),
                    situation="with_shared",
                    at=modifier_start_tok,
                )
            raise SyntaxError(
                f"Line {modifier_start_tok.line}: INTERNAL and SHARED are mutually "
                f"exclusive — pick one. "
                f"See ENVZN_CONSTITUTION.md §17 Visibility."
            )
        # Bug #22: FOREIGN_TYPE (cpp-text) <field-name> — kernel-only inline
        # binding to a native C++ type. Captures C++ text verbatim and stamps
        # a sentinel TypeRef so downstream code can recognize and skip it.
        if self.peek().kind == TK.KEYWORD and self.peek().value == "FOREIGN_TYPE":
            if is_constant:
                tok = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1080, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                    )
                raise SyntaxError(
                    f"Line {tok.line}: CONSTANT cannot be combined with FOREIGN_TYPE."
                )
            if is_reference or is_mutable_reference:
                if ces._ces:
                    ces._ces.report_fatal(
                        1144,
                        self.source_file,
                        modifier_start_tok.line,
                        getattr(modifier_start_tok, "col", 0),
                        situation="with_foreign_type",
                        at=modifier_start_tok,
                    )
                raise SyntaxError(
                    f"Line {modifier_start_tok.line}: REFERENCE and FOREIGN_TYPE are "
                    f"mutually exclusive — REFERENCE is a typed non-owning pointer; "
                    f"FOREIGN_TYPE is opaque. Pick one. "
                    f"See ENVZN_CONSTITUTION.md §Memory Model > REFERENCE."
                )
            ft_tok = self.advance()
            self.expect(TK.LPAREN)
            cpp_text = self._capture_balanced(TK.LPAREN, TK.RPAREN)
            if not cpp_text:
                if ces._ces:
                    ces._ces.report_error(
                        1175,
                        self.source_file,
                        ft_tok.line,
                        getattr(ft_tok, "col", 0),
                        situation="empty_parens",
                        at=ft_tok,
                    )
                raise SyntaxError(
                    f"Line {ft_tok.line}: FOREIGN_TYPE requires a C++ type name "
                    f"between the parens — `FOREIGN_TYPE (std::string) field_name`."
                )
            # Pointer-type rejection: trailing token `*` is not allowed.
            if cpp_text.rstrip().endswith("*"):
                if ces._ces:
                    ces._ces.report_error(
                        1175,
                        self.source_file,
                        ft_tok.line,
                        getattr(ft_tok, "col", 0),
                        situation="pointer_type",
                        detail=f"bound {cpp_text!r}",
                        at=ft_tok,
                    )
                raise SyntaxError(
                    f"Line {ft_tok.line}: FOREIGN_TYPE may not bind a pointer "
                    f"type ({cpp_text!r}). Use a value type or a smart-pointer "
                    f"wrapper like `std::unique_ptr<T>`."
                )
            field_name = self.expect(TK.IDENT).value
            return FieldDecl(
                TypeRef("__foreign__"),
                field_name,
                modifiers,
                foreign_cpp_type=cpp_text,
                is_internal=is_internal,
                doc_comment=_field_doc,
            )
        type_ref = self.parse_typeref()
        # Phase 1f: version-gated REFERENCE optionality on field decls.
        # 1.x: REFERENCE field must be optional (E1110). 2.0: REFERENCE
        # field must NOT be optional — reference checker proves validity at
        # every read (E1114).
        self._check_reference_optionality(
            is_reference, is_mutable_reference, type_ref, modifier_start_tok
        )
        # Mirror reference shape onto the TypeRef so downstream consumers can
        # read it directly without consulting the FieldDecl flags.
        if is_reference:
            type_ref.is_reference = True
        if is_mutable_reference:
            type_ref.is_mutable_reference = True
        # Bug #46 Phase 1 / Phase 2 / Phase 3: storage shorthand markers
        # at field-decl position. Three shapes get is_storage=True:
        #   - T[]  (opaque, non-fixed)                          — Phase 1
        #   - {T}  (brace-set)                                   — Phase 2
        #   - {K: V} (brace-map)                                 — Phase 3
        # Each emits the corresponding raw container (std::vector,
        # std::unordered_set, std::unordered_map) and dispatches a
        # storage-specific method API; the wrapper-class equivalents
        # (Array[T], Set[T], Dictionary[K: V]) at param/return/local
        # positions keep the existing wrapper semantics.
        #
        # Path-1A allows `?` on REFERENCE storage fields
        # (`REFERENCE T[]? source`) — the optional marker indicates
        # "REFERENCE may be EMPTY," not that the storage itself is
        # optional. is_storage applies to the underlying shape and
        # is independent of is_optional when is_reference is set.
        _allow_optional_storage = is_reference or is_mutable_reference
        # DEAD-CANDIDATE 2026-10-13 `is_brace` is never set — the `{T}`/`{K: V}` shorthands left in #16:
        # is_brace_storage = (getattr(type_ref, "is_brace", False)
        #                       and (not type_ref.is_optional
        #                            or _allow_optional_storage))
        if (
            type_ref.is_array
            and not type_ref.fixed_dims
            and (not type_ref.is_optional or _allow_optional_storage)
        ):
            #   or is_brace_storage):
            type_ref.is_storage = True
        name = self.expect(TK.IDENT).value
        # CONSTANT post-type validation:
        #   - Type must be primitive or String (E1083).
        #   - `=` initializer required (E1081).
        #   - RHS must be a literal: INT_LIT (with optional leading `-`),
        #     STRING_LIT, CHAR_LIT, or BOOL_LIT keyword (TRUE/FALSE) (E1082).
        # Phase 3 of the plan adds FloatLit support and the literal-vs-LHS
        # type-compatibility check (E1084).
        if is_constant:
            # A CONSTANT in a .headers forward declaration carries no initializer
            # (its value lives in the declaring module's compiled artifact). Accept
            # it as a value-less constant — the declaring module already enforced
            # the legal-type (E1083) and initializer (E1081) rules; here the
            # CONSTANT marker + type are all a consumer needs to bind `Ns.CONST` →
            # `Ns::CONST`. (Covers scalar and array constants alike.)
            if self.headers_mode and self.peek().kind != TK.ASSIGN:
                return FieldDecl(
                    type_ref,
                    name,
                    modifiers,
                    is_internal=is_internal,
                    is_reference=is_reference,
                    is_mutable_reference=is_mutable_reference,
                    is_constant=True,
                    doc_comment=_field_doc,
                )
            if not self._is_constant_legal_type(type_ref):
                if ces._ces:
                    ces._ces.report_fatal(
                        1083,
                        self.source_file,
                        constant_start_tok.line,
                        getattr(constant_start_tok, "col", 0),
                        at=constant_start_tok,
                    )
                raise SyntaxError(
                    f"Line {constant_start_tok.line}: CONSTANT only allowed on "
                    f"primitive and String types; got '{type_ref.name}'."
                )
            if self.peek().kind != TK.ASSIGN:
                tok = self.peek()
                # AN INITIALIZER THAT IS PRESENT BUT BOUND WITH THE WRONG OPERATOR
                # IS NOT A MISSING ONE (2026-09-16). `:=` / `=@` after the field
                # name used to report "CONSTANT field requires an initializer",
                # which is false on its face — the initializer is right there —
                # and sent the reader looking for a missing value instead of a
                # one-character operator. It cost Brian a detour on
                # `epm/src/Fetcher.ev:11`, reading the message as "CONSTANT String
                # is not supported" when `String` is explicitly permitted by
                # I.K(f).
                #
                # `=` is the right operator BECAUSE of what a CONSTANT is: I.K(f)
                # binds it to a LITERAL at its declaration, and `:=` means
                # ownership transfer — there is no ownership to transfer from a
                # compile-time value. So the fix is one character, and the message
                # should say so.
                _wrong_op = {TK.DEEP_ASSIGN: ":=", TK.REBIND: "=@"}.get(tok.kind)
                if ces._ces:
                    ces._ces.report_fatal(
                        1081,
                        self.source_file,
                        tok.line,
                        getattr(tok, "col", 0),
                        detail=(
                            f"`{name}` is initialized with `{_wrong_op}`; a "
                            f"CONSTANT binds a literal VALUE with `=` — it "
                            f"takes no ownership"
                            if _wrong_op
                            else f"`{name}` has no `= <literal>` initializer"
                        ),
                        at=tok,
                    )
                raise SyntaxError(
                    f"Line {tok.line}: CONSTANT field '{name}' "
                    + (
                        f"must use `=`, not `{_wrong_op}`."
                        if _wrong_op
                        else "requires an initializer (`= <literal>`)."
                    )
                )
            self.advance()  # consume `=`
            lit_value = self._parse_constant_literal(name)
            self._check_constant_literal_trailer(name)
            self._validate_constant_type_compat(type_ref, lit_value, name, constant_start_tok)
            return FieldDecl(
                type_ref,
                name,
                modifiers,
                is_internal=is_internal,
                is_reference=is_reference,
                is_mutable_reference=is_mutable_reference,
                is_constant=True,
                constant_value=lit_value,
                doc_comment=_field_doc,
            )
        return FieldDecl(
            type_ref,
            name,
            modifiers,
            is_internal=is_internal,
            is_reference=is_reference,
            is_mutable_reference=is_mutable_reference,
            doc_comment=_field_doc,
        )
