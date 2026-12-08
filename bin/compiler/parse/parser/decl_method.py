# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/decl_method.py — recursive-descent parser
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
from compiler.common import primitives
from compiler.parse.tokens import TK
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._surface import ParserSurface

    _MixinBase = ParserSurface
else:
    _MixinBase = object


class DeclMethodMixin(_MixinBase):
    # ── CONSTANT helpers ──────────────────────────────────────────────────

    # Primitive type names accepted as CONSTANT field types. String is
    # included; class types, structs, enums, optionals, arrays, GROUPs,
    # parametric types — all rejected. Sourced from primitives.py.
    _CONSTANT_LEGAL_TYPES: frozenset[str] = frozenset(p.name for p in primitives.all_active()) | {
        "String"
    }

    def _is_constant_legal_type(self, t: "TypeRef") -> bool:
        """Does:    tells whether a type may be a CONSTANT's type (the E1083 gate): a bare
                 primitive, a String, or a one-dimensional array, dynamic `T[]` or fixed-size
                 `T[N]`, of any bare element type.
        When:    parse_local_constant and the CONSTANT field path of _parse_field_decl_unspanned
                 (decl_class.py), before they report E1083.
        Expects: t: the declared TypeRef.
        Returns: True for a primitive name in `_CONSTANT_LEGAL_TYPES`, for String, and for a `T[]`
                 or single-dimension `T[N]` whose element is not optional, parametric or namespaced;
                 False for anything else, multi-dimensional arrays included.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        `T[N]` is the self-documenting form for lookup tables of known size (UTFCodec's
        256-cell category map, the 108-cell DFA transition table); the literal's count is
        checked against N by _validate_constant_type_compat. Multi-dimensional arrays stay
        out: the emit-side `_ValueArrayConst<T, N>` is single-dimension.

        For the array case the gate is permissive on the element type: the analyzer's
        blittability pass (E2098) is the load-bearing check, since the STRUCT symbol table
        is not available at parse time.
        """
        if getattr(t, "is_optional", False):
            return False
        if getattr(t, "params", None):
            return False
        if getattr(t, "namespace", None):
            return False
        fd = getattr(t, "fixed_dims", None) or []
        if getattr(t, "is_array", False) or fd:
            # Both 1-D dynamic (T[]) and fixed-size (T[N]) arrays are
            # accepted. T[N] is the self-documenting form used for
            # lookup tables of known size (UTFCodec's 256-cell
            # category map, the 108-cell DFA transition table, etc.);
            # the validator checks that the literal's element count
            # matches the declared N. Multi-dim arrays (`fixed_dims`
            # length > 1) stay out of scope — the emit-side
            # `_ValueArrayConst<T, N>` is single-dim, and a 2-D
            # constant lookup hasn't surfaced as a real need yet.
            #
            # AST asymmetry note: `T[]` produces `is_array=True,
            # fixed_dims=[]`; `T[N]` produces `is_array=False,
            # fixed_dims=[IntDim(N)]`. Both are valid CONSTANT
            # array shapes; the disjunction above covers them.
            if len(fd) > 1:
                return False
            # Element-type name resolution and blittability check both
            # defer to the analyzer. Pass anything that names a bare
            # type here.
            return True
        return t.name in self._CONSTANT_LEGAL_TYPES

    def parse_local_constant(self) -> "VarDecl":
        """Does:    parses a method-body `CONSTANT <type> <name> = <literal>` (Bug #97), with the
                 same rules as the class-field CONSTANT path of parse_field_decl: it reuses
                 _is_constant_legal_type, _parse_constant_literal, _check_constant_literal_trailer
                 and _validate_constant_type_compat.
        When:    _parse_keyword_leading_stmt (stmt_simple.py), when a statement starts with
                 CONSTANT.
        Expects: nothing; the cursor is at CONSTANT, peeked but not consumed by the dispatch.
        Returns: a VarDecl spanned from CONSTANT, with is_constant=True and op "=", marked
                 binding_form_checked (the form is held by construction: `=` is required and a
                 CONSTANT is never a REFERENCE). The statement walkers see a regular local, and the
                 emitter lowers it to `static constexpr`.
        Mutates: self: consumes the declaration; a dynamic `T[]` type is marked is_storage so an
                 array literal matches it.
        Fails:   never quietly.
        Errors:  E1083 for a type _is_constant_legal_type refuses; E1081 for a missing `=`; each is
                 fatal, so the build fails (a SyntaxError with no CES engine). E1082, E1084 and
                 E1086 from the literal helpers propagate.
        """
        const_tok = self.expect(TK.KEYWORD, "CONSTANT")
        type_ref = self.parse_typeref()
        # Mark the storage-shorthand `T[]` form so the LHS-vs-RHS shape
        # match in `_validate_constant_type_compat` accepts an
        # ArrayLit RHS for the array case. (Mirrors the
        # `parse_field_decl` flag-set at the field-CONSTANT path.)
        if getattr(type_ref, "is_array", False) and not getattr(type_ref, "fixed_dims", None):
            type_ref.is_storage = True
        name_tok = self.expect(TK.IDENT)
        name = name_tok.value
        if not self._is_constant_legal_type(type_ref):
            if ces._ces:
                ces._ces.report_fatal(
                    1083,
                    self.source_file,
                    const_tok.line,
                    getattr(const_tok, "col", 0),
                    at=const_tok,
                )
            raise SyntaxError(
                f"Line {const_tok.line}: CONSTANT only allowed on "
                f"primitive, String, or array-of-blittable types; got "
                f"'{type_ref.name}'."
            )
        if self.peek().kind != TK.ASSIGN:
            tok = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1081, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                )
            raise SyntaxError(
                f"Line {tok.line}: CONSTANT local '{name}' requires an initializer (`= <literal>`)."
            )
        self.advance()  # consume `=`
        lit_value = self._parse_constant_literal(name)
        self._check_constant_literal_trailer(name)
        self._validate_constant_type_compat(type_ref, lit_value, name, const_tok)
        decl = self.spanned(
            VarDecl(type=type_ref, name=name, init=lit_value, op="=", is_constant=True), const_tok
        )
        # The form is held by construction: `=` is required above (E1081) and a
        # CONSTANT's type is never a REFERENCE (E1083) — DECLARED_BINDING_FORM.
        decl.binding_form_checked = True
        return decl

    def _parse_constant_literal(self, field_name: str):
        """Does:    parses exactly one literal as a CONSTANT's initialiser (the E1082 gate): an
                 integer or float literal, optionally negated; a string or char literal; TRUE /
                 FALSE; an array literal `[...]` of these; a STRUCT-construction literal
                 `Name(<lit>, ...)` with positional arguments; or an enum-case reference
                 `EnumName.CASE`.
        When:    parse_local_constant and the CONSTANT field path of _parse_field_decl_unspanned,
                 and itself for array elements and construction arguments.
        Expects: field_name: the constant's name, for the error text.
        Returns: the literal node, spanned: IntLit, or BinaryLit for a `0x` / `0b` spelling (also
                 negated); FloatLit; StringLit; CharLit; BoolLit; ArrayLit; a CreateExpr for a
                 construction; a FieldAccess on a VarRef for an enum case.
        Mutates: self: consumes the literal.
        Fails:   never quietly.
        Errors:  E1082 for anything that is not a literal, for a `-` not followed by a number, and
                 for an array or construction missing its `,` or closing bracket; fatal, so the
                 build fails (a SyntaxError with no CES engine).

        The struct name and its field types are checked by _validate_constant_type_compat and the
        analyzer, not here. An enum-case reference lowers through the ordinary enum-member access
        path (evir/build_ir/lower_expr.py, `_lower_FieldAccess`).
        """
        tok = self.peek()
        # Enum-case-qualified literal: `<IDENT> . <IDENT>` where the
        # second IDENT is NOT followed by LPAREN (which would make this
        # a method call instead). Triggers before the STRUCT-construction
        # branch so an unambiguous DOT after the first IDENT routes here
        # rather than into the struct-ctor IDENT-LPAREN trigger.
        if (
            tok.kind == TK.IDENT
            and self.peek_ahead(1).kind == TK.DOT
            and self.peek_ahead(2).kind == TK.IDENT
            and self.peek_ahead(3).kind != TK.LPAREN
        ):
            _en_tok = self.peek()
            enum_name = self.advance().value
            self.expect(TK.DOT)
            case_name = self.expect(TK.IDENT).value
            return self.spanned(
                FieldAccess(self.spanned(VarRef(enum_name), _en_tok), case_name), _en_tok
            )
        # STRUCT-construction literal: `<IDENT>(<lit>, <lit>, ...)`.
        # The IDENT-followed-by-LPAREN shape is the unambiguous trigger
        # — a bare IDENT would have been a non-literal expression (a
        # variable reference), and the parser would have rejected it
        # via E1082 below. The actual struct-name resolution and
        # field-type compatibility check happen in
        # `_validate_constant_type_compat` once the symbol table is
        # available; here we just capture the (name, args) shape.
        if tok.kind == TK.IDENT and self.peek_ahead(1).kind == TK.LPAREN:
            name = self.advance().value
            self.expect(TK.LPAREN)
            ctor_args: list = []
            while self.peek().kind != TK.RPAREN:
                ctor_args.append(self._parse_constant_literal(field_name))
                if self.peek().kind == TK.COMMA:
                    self.advance()
                elif self.peek().kind != TK.RPAREN:
                    nxt = self.peek()
                    if ces._ces:
                        ces._ces.report_fatal(
                            1082, self.source_file, nxt.line, getattr(nxt, "col", 0), at=nxt
                        )
                    raise SyntaxError(
                        f"Line {nxt.line}: CONSTANT field '{field_name}' "
                        f"struct-construction expected `,` or `)`, got "
                        f"{nxt.kind.value} ({nxt.value!r})."
                    )
            self.expect(TK.RPAREN)
            return self.spanned(
                CreateExpr(class_name=name, args=ctor_args, was_shortcut=False), tok
            )
        # Array literal `[<lit>, <lit>, ...]`. The LHS-vs-RHS shape match
        # (array-literal must pair with an array LHS) is checked in
        # `_validate_constant_type_compat`; here we just parse the shape.
        if tok.kind == TK.LBRACKET:
            self.advance()
            elements: list = []
            while self.peek().kind != TK.RBRACKET:
                elements.append(self._parse_constant_literal(field_name))
                if self.peek().kind == TK.COMMA:
                    self.advance()
                elif self.peek().kind != TK.RBRACKET:
                    nxt = self.peek()
                    if ces._ces:
                        ces._ces.report_fatal(
                            1082, self.source_file, nxt.line, getattr(nxt, "col", 0), at=nxt
                        )
                    raise SyntaxError(
                        f"Line {nxt.line}: CONSTANT field '{field_name}' "
                        f"array literal expected `,` or `]`, got "
                        f"{nxt.kind.value} ({nxt.value!r})."
                    )
            self.expect(TK.RBRACKET)
            return self.spanned(ArrayLit(elements=elements), tok)
        # Negative numeric: `-` followed by INT_LIT or FLOAT_LIT.
        if tok.kind == TK.MINUS:
            self.advance()
            nxt = self.peek()
            if nxt.kind == TK.INT_LIT:
                self.advance()
                # `-0x7F` is still a bit-pattern SPELLING, so a BinaryLit; the
                # negated value is not an octet, so `literal_types` types it int64.
                literal_class = BinaryLit if nxt.fmt in ("hex", "bin") else IntLit
                return self.spanned(
                    literal_class(
                        value=-int(nxt.value),
                        text="-" + nxt.value,
                        fmt=nxt.fmt,
                        digits=nxt.digits,
                        bits=nxt.bits,
                    ),
                    nxt,
                )
            if nxt.kind == TK.FLOAT_LIT:
                self.advance()
                return self.spanned(FloatLit(value=-float(nxt.value), text="-" + nxt.value), nxt)
            if ces._ces:
                ces._ces.report_fatal(
                    1082, self.source_file, nxt.line, getattr(nxt, "col", 0), at=nxt
                )
            raise SyntaxError(
                f"Line {nxt.line}: CONSTANT field '{field_name}' "
                f"initializer must be a literal value; expected a "
                f"number after `-`, got {nxt.kind.value} ({nxt.value!r})."
            )
        if tok.kind == TK.INT_LIT:
            self.advance()
            literal_class = BinaryLit if tok.fmt in ("hex", "bin") else IntLit
            return self.spanned(
                literal_class(
                    value=int(tok.value),
                    text=tok.value,
                    fmt=tok.fmt,
                    digits=tok.digits,
                    bits=tok.bits,
                ),
                tok,
            )
        if tok.kind == TK.FLOAT_LIT:
            self.advance()
            return self.spanned(FloatLit(value=float(tok.value), text=tok.value), tok)
        if tok.kind == TK.STRING_LIT:
            self.advance()
            return self.spanned(StringLit(value=tok.value), tok)
        if tok.kind == TK.CHAR_LIT:
            self.advance()
            return self.spanned(CharLit(value=tok.value), tok)
        if tok.kind == TK.KEYWORD and tok.value in ("TRUE", "FALSE"):
            self.advance()
            return self.spanned(BoolLit(value=(tok.value == "TRUE")), tok)
        if ces._ces:
            ces._ces.report_fatal(1082, self.source_file, tok.line, getattr(tok, "col", 0), at=tok)
        raise SyntaxError(
            f"Line {tok.line}: CONSTANT field '{field_name}' initializer "
            f"must be a literal value (INT_LIT, FLOAT_LIT, STRING_LIT, "
            f"CHAR_LIT, or TRUE/FALSE); got {tok.kind.value} ({tok.value!r})."
        )

    # Operators that, if seen immediately after a literal, indicate a
    # compound-expression initializer was intended (E1082 reject).
    _CONSTANT_COMPOUND_TRAILERS: frozenset[str] = frozenset(
        {
            "PLUS",
            "MINUS",
            "STAR",
            "SLASH",
            "PERCENT",
            "AND_AND",
            "OR_OR",
            "EQ_EQ",
            "BANG_EQ",
            "LT",
            "GT",
            "LT_EQ",
            "GT_EQ",
            "Q_Q",
            "DOT",
            "ARROW",
            "LBRACKET",
        }
    )

    # CONSTANT plan Phase 3 (2026-04-30): RHS-vs-LHS type-compatibility
    # table for E1084. Each LHS bare type-name maps to the set of literal
    # AST classes accepted on the RHS. `IntLit` widens implicitly to
    # float per the plan ("`CONSTANT float64 PI = 3` accepts the integer
    # literal"); the reverse is rejected ("`CONSTANT int32 N = 3.14`
    # narrowing requires `Convert`"). Range-check for `int8` / `uint8`
    # etc. is V2-deferred — out-of-range literals fall through to the
    # C++ stage today. Built from primitives.py so adding a new active
    # primitive doesn't require editing this site.
    _CONSTANT_TYPE_LITERAL_TABLE: dict = {
        # Integer-shaped primitives — IntLit only (range check deferred).
        # Keys cover canonical names and aliases so user-written `int` /
        # `char` etc. land in the table without needing pre-canonicalization.
        **{
            n: INTEGER_LITERALS
            for p in primitives.all_active()
            if p.kind in {"signed_int", "unsigned_int", "binary"}
            for n in (p.name, *p.aliases)
        },
        # Float-shaped primitives — IntLit (widening) or FloatLit.
        **{
            n: (*INTEGER_LITERALS, FloatLit)
            for p in primitives.all_active()
            if p.kind == "float"
            for n in (p.name, *p.aliases)
        },
        # Booleans, chars, strings — exact match required.
        **{
            n: (BoolLit,)
            for p in primitives.all_active()
            if p.kind == "boolean"
            for n in (p.name, *p.aliases)
        },
        **{
            n: (CharLit,)
            for p in primitives.all_active()
            if p.kind == "char"
            for n in (p.name, *p.aliases)
        },
        "String": (StringLit,),
    }

    def _validate_constant_type_compat(
        self, type_ref: "TypeRef", lit_value, field_name: str, anchor_tok
    ) -> None:
        """Does:    checks that a CONSTANT's literal matches its declared type (the E1084 gate): an
                 integer literal widens to a float type, and every other pairing must match exactly
                 (`_CONSTANT_TYPE_LITERAL_TABLE`); an array type needs an array literal whose
                 elements match its element type.
        When:    parse_local_constant and the CONSTANT field path of _parse_field_decl_unspanned,
                 after the literal.
        Expects: type_ref: the declared type. lit_value: the parsed literal. field_name: the
                 constant's name, for the error text. anchor_tok: the token to locate a report at.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing for a non-array type outside the table (E1083 has already fired), and
                 accepts any CreateExpr or FieldAccess element for an array whose element type is
                 not in the table: struct and enum resolution is left to the analyzer.
        Errors:  E1084 for a non-array literal on an array type, a non-literal element of a
                 struct-or-enum array, or a literal kind the type does not accept; E1086 when a
                 `T[N]` literal's element count is not N. Each is fatal, so the build fails (a
                 SyntaxError with no CES engine).

        A `T[N]` sized by a class CONSTANT (ConstDim) is not counted here; a later analyzer pass
        checks it once class constants resolve.
        """
        # Array LHS: RHS must be an ArrayLit; each element matches the
        # element type table entry. Both `T[]` (is_array=True) and
        # `T[N]` (fixed_dims=[IntDim(N)]) shapes route here — see the
        # AST-asymmetry note in `_is_constant_legal_type`.
        if getattr(type_ref, "is_array", False) or (getattr(type_ref, "fixed_dims", None) or []):
            if not isinstance(lit_value, ArrayLit):
                lit_name = type(lit_value).__name__
                if ces._ces:
                    ces._ces.report_fatal(
                        1084,
                        self.source_file,
                        anchor_tok.line,
                        getattr(anchor_tok, "col", 0),
                        at=anchor_tok,
                    )
                raise SyntaxError(
                    f"Line {anchor_tok.line}: CONSTANT field '{field_name}' has "
                    f"array type `{type_ref.name}[]` but its initializer is a "
                    f"{lit_name}; expected an array literal `[<lit>, <lit>, ...]`."
                )
            # Fixed-size T[N]: validate literal count matches declared N.
            # IntDim only (literal N); ConstDim (class-CONSTANT-referenced
            # size) defers to a later analyzer pass since class constants
            # aren't resolved at parse time.
            fd = getattr(type_ref, "fixed_dims", None) or []
            if len(fd) == 1 and isinstance(fd[0], IntDim):
                declared_n = fd[0].value
                actual_n = len(lit_value.elements)
                if actual_n != declared_n:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1086,
                            self.source_file,
                            anchor_tok.line,
                            getattr(anchor_tok, "col", 0),
                            at=anchor_tok,
                        )
                    raise SyntaxError(
                        f"Line {anchor_tok.line}: CONSTANT field '{field_name}' "
                        f"declared as `{type_ref.name}[{declared_n}]` but its "
                        f"initializer has {actual_n} element{'s' if actual_n != 1 else ''}; "
                        f"expected exactly {declared_n}."
                    )
            accepted = self._CONSTANT_TYPE_LITERAL_TABLE.get(type_ref.name)
            if accepted is None:
                # Element type isn't a primitive / String — treat as a
                # potential STRUCT or ENUM. Accept CreateExpr (struct
                # constructor) and FieldAccess (enum-case-qualified
                # reference, `EnumName.CASE`) elements; defer full
                # name resolution and field-type validation to the
                # analyzer pass (this gate runs at parse time and the
                # struct/enum symbol tables aren't yet available). The
                # analyzer's blittability check (E2098) catches
                # non-blittable struct elements; the emitter catches
                # name-resolution failures with E2031-family
                # diagnostics. A bare-literal element where the LHS
                # expects a STRUCT or ENUM is the one shape we can
                # reject here, since it's unambiguous.
                from compiler.common.ast_nodes import CreateExpr

                for elem in lit_value.elements:
                    if not isinstance(elem, (CreateExpr, FieldAccess)):
                        elem_name = type(elem).__name__
                        if ces._ces:
                            ces._ces.report_fatal(
                                1084,
                                self.source_file,
                                anchor_tok.line,
                                getattr(anchor_tok, "col", 0),
                                at=anchor_tok,
                            )
                        raise SyntaxError(
                            f"Line {anchor_tok.line}: CONSTANT field "
                            f"'{field_name}' declared as `{type_ref.name}[]` "
                            f"expects struct-construction elements "
                            f"(`{type_ref.name}(<lit>, ...)`) or enum-case "
                            f"references (`{type_ref.name}.CASE`); got a "
                            f"{elem_name}."
                        )
                return
            for elem in lit_value.elements:
                if not isinstance(elem, accepted):
                    elem_name = type(elem).__name__
                    if ces._ces:
                        ces._ces.report_fatal(
                            1084,
                            self.source_file,
                            anchor_tok.line,
                            getattr(anchor_tok, "col", 0),
                            at=anchor_tok,
                        )
                    raise SyntaxError(
                        f"Line {anchor_tok.line}: CONSTANT field '{field_name}' "
                        f"declared as `{type_ref.name}[]` has a {elem_name} "
                        f"element; allowed literal kinds: "
                        f"{', '.join(c.__name__ for c in accepted)}."
                    )
            return
        accepted = self._CONSTANT_TYPE_LITERAL_TABLE.get(type_ref.name)
        if accepted is None:
            return  # E1083 already fired for non-primitive/non-String
        if isinstance(lit_value, accepted):
            return
        lit_name = type(lit_value).__name__
        if ces._ces:
            ces._ces.report_fatal(
                1084,
                self.source_file,
                anchor_tok.line,
                getattr(anchor_tok, "col", 0),
                at=anchor_tok,
            )
        raise SyntaxError(
            f"Line {anchor_tok.line}: CONSTANT field '{field_name}' has "
            f"declared type `{type_ref.name}` but its initializer is a "
            f"{lit_name}. Allowed literal kinds for this type: "
            f"{', '.join(c.__name__ for c in accepted)}."
        )

    def _check_constant_literal_trailer(self, field_name: str) -> None:
        """Does:    rejects a CONSTANT initialiser that continues past its single literal into a
                 compound expression (`2 * 3`, a member access, an index): E1082's follow-up.
        When:    parse_local_constant and the CONSTANT field path of _parse_field_decl_unspanned,
                 right after _parse_constant_literal.
        Expects: field_name: the constant's name, for the error text.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when the next token's kind is not in `_CONSTANT_COMPOUND_TRAILERS`.
        Errors:  E1082 when it is, fatal, so the build fails (a SyntaxError with no CES engine).

        The set is matched against TK values. PLUS, MINUS, STAR, SLASH, PERCENT, LT, GT, DOT, ARROW
        and LBRACKET are real TK values; AND_AND, OR_OR, EQ_EQ, BANG_EQ, LT_EQ, GT_EQ and Q_Q are
        not (the lexer spells them EQ, NEQ, LTE, GTE, QCOALESCE), so a literal followed by `==`,
        `!=`, `<=`, `>=` or `??` is not caught here.
        """
        tok = self.peek()
        if tok.kind.value in self._CONSTANT_COMPOUND_TRAILERS:
            if ces._ces:
                ces._ces.report_fatal(
                    1082, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                )
            raise SyntaxError(
                f"Line {tok.line}: CONSTANT field '{field_name}' initializer "
                f"must be a single literal value, not a compound expression. "
                f"Compute the value at the call site or simplify to a literal."
            )

    def parse_init(self):
        """Does:    parses an INIT through _parse_init_unspanned and spans the result from its first
                 token: the span-stamping wrapper (#15 Phase 2).
        When:    _parse_class_body (decl_class.py), at INIT.
        Expects: nothing; the cursor is at INIT.
        Returns: the InitDecl, spanned; its hand-set `line` is kept.
        Mutates: self: consumes the declaration; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_init_unspanned's diagnostics propagate.
        """
        _start = self.peek()
        _node = self._parse_init_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_init_unspanned(self) -> InitDecl:
        """Does:    parses `INIT(params) { body }`, checking where SUPER calls sit in a subclass
                 INIT.
        When:    parse_init.
        Expects: nothing; the cursor is at INIT.
        Returns: the InitDecl with its parameters, body, line and doc comment; in headers mode with
                 no `{` following, a signature-only InitDecl with an empty body (a template
                 published whole, D-b, #76 §7.4, carries its body and is parsed like any other).
        Mutates: self: consumes the declaration; `_method_depth` is raised for the body and lowered
                 again, also on an error.
        Fails:   never quietly.
        Errors:  E1018 for a trailing comma in the parameter list. In a class that EXTENDS: E6033
                 for more than one SUPER call and E6012 for a SUPER call that is not first. Each is
                 fatal, so the build fails. parse_param's and parse_block's diagnostics propagate.

        E6011 (SUPER missing entirely) is deferred: the parser has no class table to tell "needs
        SUPER" from a kernel class with an automatic INIT, and it false-positived on `EXTENDS Error`
        (Networking/NetworkError.ev).
        """
        # P1a: source line of the INIT declaration.
        _init_decl_line = self.peek().line
        _init_doc = getattr(self.peek(), "doc_comment", "")
        self.expect(TK.KEYWORD, "INIT")
        self.expect(TK.LPAREN)
        params: list[Param] = []
        while self.peek().kind != TK.RPAREN:
            params.append(self.parse_param())
            if self.peek().kind == TK.COMMA:
                comma_tok = self.advance()
                # 1018: trailing comma in method/init param list
                if ces._ces and self.peek().kind == TK.RPAREN:
                    ces._ces.report_fatal(
                        1018,
                        self.source_file,
                        comma_tok.line,
                        getattr(comma_tok, "col", 0),
                        at=comma_tok,
                    )
        self.expect(TK.RPAREN)
        # `.headers` is signature-only, EXCEPT a template published whole (D-b,
        # #76 §7.4): there a body follows, and it is parsed like any other.
        if self.headers_mode and self.peek().kind != TK.LBRACE:
            return InitDecl(
                params,
                [],
                line=_init_decl_line,
                source_file=self.source_file,
                doc_comment=_init_doc,
            )
        # Subgroup 9 (1029): mark in-method context for SELF gating.
        self._method_depth += 1
        try:
            body = self.parse_block(scope_kind="method body")
        finally:
            self._method_depth -= 1
        # 6012 / 6033: SUPER call positioning rules in subclass INIT.
        # When SUPER is present, it must be first (6012) and called only once (6033).
        # Note: 6011 (SUPER missing entirely) was DEFERRED — false-positive on
        # `EXTENDS Error` (and other kernel classes with auto-init) because the
        # parser has no class table to distinguish "needs SUPER" from "kernel
        # auto-init". Networking/NetworkError.ev surfaced this regression.
        if ces._ces and self._class_extends is not None and body:
            _super_count = sum(1 for s in body if isinstance(s, SuperInitStmt))
            _first_is_super = isinstance(body[0], SuperInitStmt)
            _ln = self.tokens[self.pos - 1].line
            if _super_count > 1:
                ces._ces.report_fatal(6033, self.source_file, _ln, 0)
            elif _super_count == 1 and not _first_is_super:
                ces._ces.report_fatal(6012, self.source_file, _ln, 0)
        return InitDecl(
            params, body, line=_init_decl_line, source_file=self.source_file, doc_comment=_init_doc
        )

    def _parse_generic_method(self, t):
        """Does:    parses a `TEMPLATE: GIVEN ...:` qualifier line and the METHOD below it inside a
                 CLASS, NAMESPACE or PRIMITIVE body (3C.0, serde #84), and binds the two: `TEMPLATE:
                 GIVEN TYPE T IS Serializable:` over `METHOD parse[T](String text) RETURNS (T value
                 | STATUS status)`.
        When:    _parse_class_body (decl_class.py) and parse_namespace_decl, at TEMPLATE.
        Expects: t: the TEMPLATE token, at the cursor.
        Returns: the MethodDecl with `qualifier` set.
        Mutates: self: consumes the qualifier and the method.
        Fails:   never quietly.
        Errors:  E1148 when no METHOD follows the qualifier (past any modifiers), or when the method
                 declares no type parameters; fatal, so the build fails (a SyntaxError with no CES
                 engine). parse_template_block's and parse_method's diagnostics propagate.

        Bounded genericity (I.K.ix.b) is enforced in both directions: a qualifier above a
        non-generic method is meaningless (E1148 here), and a generic method with no qualifier is
        the unconstrained generic the language refuses (E2110).
        """
        qualifier = self.parse_template_block()
        # Skip the modifier chain to confirm a METHOD follows.
        look_i = 0
        while True:
            nxt = self.peek_ahead(look_i)
            if nxt.kind == TK.KEYWORD and nxt.value in (
                "PRIVATE",
                "PROTECTED",
                "INTERNAL",
                "SHARED",
                "OVERRIDE",
                "FINAL",
                "DEPRECATED",
                "AUTO",
                "MODIFY",
            ):
                look_i += 1
                continue
            break
        if not (nxt.kind == TK.KEYWORD and nxt.value == "METHOD"):
            if ces._ces:
                ces._ces.report_fatal(
                    1148,
                    self.source_file,
                    nxt.line,
                    getattr(nxt, "col", 0),
                    situation="needs_method",
                    at=nxt,
                )
            raise SyntaxError(
                f"Line {nxt.line}: a TEMPLATE qualifier inside a CLASS, NAMESPACE "
                f"or PRIMITIVE body must be followed by a METHOD declaration, "
                f"got {nxt.value!r}."
            )
        m = self.parse_method()
        if not m.type_params:
            if ces._ces:
                ces._ces.report_fatal(
                    1148,
                    self.source_file,
                    t.line,
                    getattr(t, "col", 0),
                    situation="no_type_params",
                    at=t,
                )
            raise SyntaxError(
                f"Line {t.line}: TEMPLATE qualifier above METHOD {m.name!r}, which "
                f"declares no type parameters. Write `METHOD {m.name}[T](...)`, or "
                f"drop the qualifier."
            )
        m.qualifier = qualifier
        return m

    def parse_method(self):
        """Does:    parses a METHOD or OPERATOR member through _parse_method_unspanned and spans the
                 result from its first token: the span-stamping wrapper (#15 Phase 2).
        When:    _parse_class_body (decl_class.py, for CLASS and PRIMITIVE bodies),
                 parse_namespace_decl, parse_conversions_decl and _parse_generic_method.
        Expects: nothing; the cursor is at the member's first modifier or keyword.
        Returns: the MethodDecl, spanned.
        Mutates: self: consumes the member; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_method_unspanned's diagnostics propagate.

        The body moved to `_parse_method_unspanned` untouched. Wrapping the ENTRY rather than
        each `return MethodDecl(...)` inside it means one edit instead of many, and — as with
        `parse_stmt`'s back-fill — no construction site can be missed or mis-wrapped.
        `spanned` writes only fields the node declares and only where they are still empty,
        so a finer stamp already applied downstream survives.
        """
        _start = self.peek()
        _node = self._parse_method_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_method_unspanned(self) -> MethodDecl:
        """Does:    parses a method member: its modifiers (ABSTRACT, OVERRIDE, FINAL, DEPRECATED,
                 INTERNAL, AUTO, MODIFY, PRIVATE, PROTECTED), then `METHOD name[T...](params)
                 [RETURNS ...] { body }` or `OPERATOR <symbol>(params) ...` (Brian, 2026-11-04).
        When:    parse_method.
        Expects: nothing; the cursor is at the first modifier, METHOD or OPERATOR.
        Returns: the MethodDecl, with the modifiers in source order on `descriptors`. An operator's
                 name is mangled (`+` is `__op_plus__`, `[]` is `__op_index__`, `[]=` is
                 `__op_set_index__`, and so on for `-`, `*`, `/`, `~/`, `^`, `<`, `>`, `<=`, `>=`).
                 An ABSTRACT method, and a method in headers mode or a PRIMITIVE body with no `{`
                 after it, has an empty body.
        Mutates: self: consumes the member; `_method_depth` and `_cur_named_returns` are set for the
                 body and restored after, also on an error.
        Fails:   never quietly.
        Errors:  E6077 for PRIVATE ABSTRACT; E6008 for OVERRIDE with FINAL; E1011 for the retired
                 `METHOD operator`, a malformed `OPERATOR []` or a name without `(`; E2061 for an
                 undeclarable operator symbol; E1018 for a trailing parameter comma; E7003 for two
                 variadic parameters and E7002 for one that is not last; E7012 for a parameter named
                 like a named return; E1008 for a body on an ABSTRACT method. Each is fatal. E1180
                 for AUTO on a method other than clone, serialize or reconstruct, or with a
                 non-empty body, reported with stop_compilation set, so fatal. Each fails the build
                 and is a SyntaxError with no CES engine where the code raises one. Warnings on a
                 bodied method: W10007 for more than seven parameters, W10017 for a plain boolean
                 parameter, W10022 / W10008 for a body over 50 / 100 statements, W10027 for a name
                 that is not camelCase (compiler-written `__…__` names exempt, #193), W10029 for a
                 value RETURN with no RETURNS clause.

        ORDERING OPERATORS (2026-08-06, Brian). `<` `>` `<=` `>=` are declarable for the TWO
        DOORS pattern: a domain type whose ordering is PARTIAL — `Money`, where USD vs EUR has
        no answer without a rate — needs `a < b` (boolean, PANICs on a mismatch) beside
        `a->isLessThan(b)` (boolean | STATUS). A pipe-XOR cannot be the result of an operator
        in an `IF`, so the operator must be declarable directly. Declaring `OPERATOR <`
        alone is the recommended form: the emitter derives the other three from it.

        The method-level type parameters come after the name (`METHOD parse[T](...)`, 3C.0,
        grammar V.6, I.K.vi.f); the older pre-name `METHOD [T] name(...)` form is accepted
        only in a PRIMITIVE body. The qualifier that binds T is attached by the caller.
        """
        # P1a: source line of the method declaration (for #line injection
        # at the method-body open in emitted .cpp).
        _method_decl_line = self.peek().line
        _method_doc = getattr(self.peek(), "doc_comment", "")
        is_override = False
        is_final = False
        is_deprecated: str | None = None
        is_internal = False
        is_private = False
        is_protected = False
        is_auto = False
        is_modify = False
        is_abstract = False  # ABSTRACT METHOD — no body; the subclass must implement it
        _descriptors: list[str] = []  # the keywords below, in source order (IDENTITY)
        # Bug #24: INTERNAL is now accepted as a method modifier (§17 Visibility).
        # Bug #23: AUTO is recognised as a method modifier — body is compiler-
        # generated. V1 only legal on clone(); enforced after the name is parsed.
        # MODIFY: marks a method that mutates `*this`. Default is read-only
        # (emits C++ `const`). Required at the source — analyzer rejects
        # writes through `*this` in non-MODIFY methods.
        while self.peek().kind == TK.KEYWORD and self.peek().value in (
            "ABSTRACT",
            "OVERRIDE",
            "FINAL",
            "DEPRECATED",
            "INTERNAL",
            "AUTO",
            "MODIFY",
            "PRIVATE",
            "PROTECTED",
        ):
            kw = self.peek().value
            _descriptors.append(kw)
            if kw == "ABSTRACT":
                self.advance()
                is_abstract = True
            elif kw == "OVERRIDE":
                self.advance()
                is_override = True
            elif kw == "FINAL":
                self.advance()
                is_final = True
            elif kw == "DEPRECATED":
                is_deprecated = self._parse_deprecated_msg()
            elif kw == "INTERNAL":
                self.advance()
                is_internal = True
            elif kw == "AUTO":
                self.advance()
                is_auto = True
            elif kw == "MODIFY":
                self.advance()
                is_modify = True
            elif kw == "PRIVATE":
                # PRIVATE method modifier (§17 Visibility — PUBLIC default;
                # PRIVATE / PROTECTED explicit). Recorded on the MethodDecl;
                # the emitter routes a PRIVATE method into the C++ `private:`
                # section, the same enforcement path PRIVATE fields use.
                self.advance()
                is_private = True
            elif kw == "PROTECTED":
                self.advance()
                is_protected = True
        # PRIVATE + ABSTRACT is contradictory: an ABSTRACT METHOD is a contract
        # the subclasses must implement, but PRIVATE hides it from them entirely.
        # (Contrast INTERNAL ABSTRACT, rejected separately; and MODIFY, which
        # composes fine — `ABSTRACT MODIFY METHOD` is valid.)
        if is_private and is_abstract:
            _pt = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    6077, self.source_file, _pt.line, getattr(_pt, "col", 0), at=_pt
                )
            raise SyntaxError(
                f"Line {_pt.line}: ABSTRACT cannot be combined with PRIVATE — an "
                f"ABSTRACT METHOD is a contract the subclasses must implement, so "
                f"it cannot be PRIVATE (invisible to them). See "
                f"ENVZN_CONSTITUTION.md §I.K."
            )
        # `OPERATOR <symbol>` declares an operator member, with no METHOD before it —
        # like INIT and CLEANUP, it is a member the language calls, never one a
        # caller names (Brian, 2026-11-04). The prefix modifiers above apply as to a
        # METHOD; the symbol is read where an operator method's name is.
        _operator_form = self.peek().kind == TK.KEYWORD and self.peek().value == "OPERATOR"
        if _operator_form:
            self.advance()
        else:
            self.expect(TK.KEYWORD, "METHOD")
        # V1 Part G: optional method-level type parameters between METHOD
        # and the name (`METHOD [T] name(...)` form). Restricted to bodies
        # of PRIMITIVE declarations; CLASS-context parses fall through and
        # the leading `[` would be a syntax error at the IDENT expectation.
        method_type_params: list[str] = []
        if self._in_primitive_decl and not _operator_form and self.peek().kind == TK.LBRACKET:
            self.advance()  # consume `[`
            method_type_params.append(self.expect(TK.IDENT).value)
            while self.peek().kind == TK.COMMA:
                self.advance()
                method_type_params.append(self.expect(TK.IDENT).value)
            self.expect(TK.RBRACKET)
        # 6008: OVERRIDE and FINAL on the same method.
        if ces._ces and is_override and is_final:
            ces._ces.report_fatal(
                6008,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        # Bug #57: operator-method declaration form. `operator` is a contextual
        # keyword in method-name position, followed by an operator token. The
        # internal name is mangled (e.g. `+` → `__op_plus__`) so the rest of
        # the parser / analyzer / emitter machinery treats it as a regular
        # method. Bug #57 closeout (2026-05-22): generalize to `+` AND `-`;
        # the emitter dispatches `a + b` / `a - b` through these methods for
        # any class that declares them.
        #
        # ORDERING OPERATORS (2026-08-06, Brian). `<` `>` `<=` `>=` joined the
        # set, for the TWO DOORS pattern rather than for convenience. A domain
        # type whose ordering is PARTIAL — `Money`, where USD vs EUR has no
        # answer without a rate — needs both doors:
        #     a < b               boolean, PANICs on a mismatch  (the bare door)
        #     a->isLessThan(b)    (boolean | STATUS)             (recoverable)
        # Deriving `<` from the `Comparable` interface cannot express that: the
        # interface method returns pipe-XOR, and a pipe-XOR cannot be the result
        # of an operator sitting in an `IF`. So the operator must be declarable
        # directly, exactly as `operator +` already is alongside `->add()`. It is
        # also why `Money` cannot implement `Arithmetic` — that interface
        # presumes TOTAL semantics, and Money's ordering is partial.
        #
        # Declaring `operator <` ALONE is the recommended form: the emitter
        # derives `>`, `<=` and `>=` from it, so one method carries the ordering
        # logic and a partial-order check cannot drift between four copies.
        if not _operator_form and self.peek().kind == TK.IDENT and self.peek().value == "operator":
            # The lowercase `METHOD operator <symbol>` is retired (Brian, 2026-11-04).
            _old = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1011,
                    self.source_file,
                    _old.line,
                    getattr(_old, "col", 0),
                    detail="an operator is declared `OPERATOR <symbol>(...)`, "
                    "with no METHOD: `METHOD operator` is retired",
                    at=_old,
                )
            raise SyntaxError(
                f"Line {_old.line}: write `OPERATOR {self.peek_ahead(1).value}(...)`, "
                f"not `METHOD operator` (retired)"
            )
        if _operator_form:
            op_tok = self.peek()
            if op_tok.kind == TK.PLUS:
                self.advance()
                name = "__op_plus__"
            elif op_tok.kind == TK.MINUS:
                self.advance()
                name = "__op_minus__"
            elif op_tok.kind == TK.STAR:
                self.advance()
                name = "__op_times__"
            elif op_tok.kind == TK.SLASH:
                self.advance()
                name = "__op_divide__"
            elif op_tok.kind == TK.FLOORDIV:
                self.advance()
                name = "__op_floordiv__"
            elif op_tok.kind == TK.CARET:
                self.advance()
                name = "__op_power__"
            elif op_tok.kind == TK.LT:
                self.advance()
                name = "__op_lt__"
            elif op_tok.kind == TK.GT:
                self.advance()
                name = "__op_gt__"
            elif op_tok.kind == TK.LTE:
                self.advance()
                name = "__op_lte__"
            elif op_tok.kind == TK.GTE:
                self.advance()
                name = "__op_gte__"
            elif op_tok.kind == TK.LBRACKET:
                # `operator []` — bracket-access method. Mangled
                # `__op_index__`. Used by String / StringView /
                # any class that wants `recv[idx]` to be a method
                # call. The emitter's IndexExpr dispatch routes a
                # bare bracket access to this method when the
                # receiver class declares it.
                self.advance()
                if self.peek().kind != TK.RBRACKET:
                    bk_tok = self.peek()
                    if ces._ces:
                        ces._ces.report_fatal(
                            1011,
                            self.source_file,
                            bk_tok.line,
                            getattr(bk_tok, "col", 0),
                            detail="malformed `operator []` signature",
                            at=bk_tok,
                        )
                    raise SyntaxError(
                        f"Line {bk_tok.line}: expected ']' after '[' in "
                        f"an `OPERATOR []` declaration."
                    )
                self.advance()
                name = "__op_index__"
                # `operator []=` — the WRITE form, `recv[idx] = value` (Brian,
                # 2026-11-04): a class that grows on a write past its end (the 1-D
                # high-water rule, I.J.i) declares it beside its read `operator []`.
                if self.peek().kind == TK.ASSIGN:
                    self.advance()
                    name = "__op_set_index__"
            else:
                if ces._ces:
                    ces._ces.report_fatal(
                        2061,
                        self.source_file,
                        op_tok.line,
                        getattr(op_tok, "col", 0),
                        detail="declared as an operator METHOD",
                        at=op_tok,
                    )
                raise SyntaxError(
                    f"Line {op_tok.line}: the declarable operators are "
                    f"`OPERATOR +`, `-`, `*`, `/`, `~/`, `^`, `<`, `>`, "
                    f"`<=`, `>=`, `[]` and `[]=`. "
                    f"Got operator token "
                    f"{op_tok.kind.value} ({op_tok.value!r})."
                )
        else:
            name = self.expect(TK.IDENT).value
        # 3C.0 (serde #84): the canonical method-level type-parameter form —
        # brackets AFTER the name, `METHOD parse[T](...)`. This matches grammar
        # V.6 and the call site (`recv->m[T](args)` / `Ns.m[T](args)`, I.K.vi.f),
        # and is legal on any CLASS / NAMESPACE method. The qualifier that binds
        # T (mandatory — bounded genericity, I.K.ix.b) is parsed by the caller
        # from the `TEMPLATE: GIVEN ...:` line above the METHOD and attached to
        # the returned MethodDecl. The older pre-name `METHOD [T] name(...)`
        # form (above) stays PRIMITIVE-block-only.
        if self.peek().kind == TK.LBRACKET:
            self.advance()  # `[`
            method_type_params.append(self.expect(TK.IDENT).value)
            while self.peek().kind == TK.COMMA:
                self.advance()
                method_type_params.append(self.expect(TK.IDENT).value)
            self.expect(TK.RBRACKET)
        # 1011: invalid method signature — METHOD name without `(`.
        if ces._ces and self.peek().kind != TK.LPAREN:
            ces._ces.report_fatal(
                1011,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        method_paren_tok = self.peek()
        self.expect(TK.LPAREN)
        params: list[Param] = []
        while self.peek().kind != TK.RPAREN:
            params.append(self.parse_param())
            if self.peek().kind == TK.COMMA:
                comma_tok = self.advance()
                # 1018: trailing comma in method/init param list
                if ces._ces and self.peek().kind == TK.RPAREN:
                    ces._ces.report_fatal(
                        1018,
                        self.source_file,
                        comma_tok.line,
                        getattr(comma_tok, "col", 0),
                        at=comma_tok,
                    )
        self.expect(TK.RPAREN)
        # 7002: variadic param must be last.
        # 7003: at most one variadic param.
        if ces._ces and params:
            _variadic_count = sum(1 for _p in params if getattr(_p, "variadic", False))
            if _variadic_count > 1:
                ces._ces.report_fatal(
                    7003,
                    self.source_file,
                    method_paren_tok.line,
                    getattr(method_paren_tok, "col", 0),
                    at=method_paren_tok,
                )
            if _variadic_count == 1 and not params[-1].variadic:
                ces._ces.report_fatal(
                    7002,
                    self.source_file,
                    method_paren_tok.line,
                    getattr(method_paren_tok, "col", 0),
                    at=method_paren_tok,
                )
        if self.peek().kind == TK.KEYWORD and self.peek().value == "RETURNS":
            self.advance()
            (
                return_type,
                return_name,
                extra_returns,
                returns_is_reference,
                returns_is_mutable_reference,
                return_is_pipe,
            ) = self._parse_returns()
            # 7012: parameter name duplicates a named return.
            if ces._ces:
                _return_names = {return_name} | {_r.name for _r in extra_returns}
                _return_names.discard("")
                for _p in params:
                    if _p.name in _return_names:
                        ces._ces.report_fatal(
                            7012,
                            self.source_file,
                            method_paren_tok.line,
                            getattr(method_paren_tok, "col", 0),
                            at=method_paren_tok,
                        )
                        break
            # DEAD-CANDIDATE 2026-10-30 program-entry-design: E7014 enforced the retired
            # `start(String[] argv) RETURNS int32` contract, and rejects the new
            # `start(REFERENCE T options) RETURNS STATUS` of TaskStarterWithOptions.
            # if ces._ces and name == "start" and params and return_type.name != "int32":
            #     ces._ces.report_fatal(7014, self.source_file, method_paren_tok.line, getattr(method_paren_tok, 'col', 0), at=method_paren_tok)
        else:
            return_type = TypeRef("void")
            return_name = ""
            extra_returns = []
            returns_is_reference = False
            returns_is_mutable_reference = False
            return_is_pipe = False
        # Bug #23: AUTO is permitted on `clone` and, since the explicit codecs
        # (serde plan Phase 11), on the two codec slots `serialize` / `reconstruct`;
        # the body must be empty. Anything else is a clean parse-time error.
        if is_auto:
            if name not in ("clone", "serialize", "reconstruct"):
                method_tok_line = self.tokens[self.pos - 1].line
                if ces._ces:
                    ces._ces.report_error(
                        1180,
                        self.source_file,
                        method_tok_line,
                        0,
                        situation="not_clone",
                        detail=f"AUTO METHOD {name}",
                    )
                raise SyntaxError(
                    f"Line {method_tok_line}: AUTO is restricted to "
                    f"`clone()`, `serialize` and `reconstruct`; got `AUTO METHOD {name}`. Drop AUTO "
                    f"and provide an explicit body."
                )
        if is_abstract:
            # ABSTRACT METHOD: declares no body — the implementing subclass
            # supplies it. A following `{` is rejected (an abstract method may
            # not carry a body, E1008). Routed to the same signature-only
            # MethodDecl as header/primitive decls, but flagged `is_abstract`
            # for the analyzer (E6006 / must-implement) + the emitter (`= 0`).
            if self.peek().kind == TK.LBRACE:
                _ab_ln = self.peek().line
                if ces._ces:
                    ces._ces.report_fatal(
                        1008,
                        self.source_file,
                        _ab_ln,
                        getattr(self.peek(), "col", 0),
                        at=self.peek(),
                    )
                raise SyntaxError(
                    f"Line {_ab_ln}: ABSTRACT METHOD '{name}' declares no body "
                    f"(the implementing subclass provides it)."
                )
            return MethodDecl(
                name,
                params,
                return_type,
                return_name,
                [],
                extra_returns,
                is_override=is_override,
                is_final=is_final,
                is_deprecated=is_deprecated,
                is_internal=is_internal,
                is_private=is_private,
                is_protected=is_protected,
                is_abstract=True,
                returns_is_reference=returns_is_reference,
                returns_is_mutable_reference=returns_is_mutable_reference,
                return_is_pipe=return_is_pipe,
                is_auto=is_auto,
                is_modify=is_modify,
                type_params=method_type_params,
                descriptors=_descriptors,
                line=_method_decl_line,
                source_file=self.source_file,
                doc_comment=_method_doc,
            )
        if (self.headers_mode or self._in_primitive_decl) and self.peek().kind != TK.LBRACE:
            # Signature-only methods: headers_mode (`ENVZN.headers`) unless a body
            # follows (a template published whole, D-b), and a PRIMITIVE method
            # that declares no body (`opaque`-style, backed by a
            # hand-written C++ shim). Approach (a): a PRIMITIVE method WITH a body
            # (`{...}` follows) falls through to the normal body-parse path below,
            # so `number`/`complex`/`decimal128` can carry emitted Envzn bodies.
            return MethodDecl(
                name,
                params,
                return_type,
                return_name,
                [],
                extra_returns,
                is_override=is_override,
                is_final=is_final,
                is_deprecated=is_deprecated,
                is_internal=is_internal,
                is_private=is_private,
                is_protected=is_protected,
                returns_is_reference=returns_is_reference,
                returns_is_mutable_reference=returns_is_mutable_reference,
                return_is_pipe=return_is_pipe,
                is_auto=is_auto,
                is_modify=is_modify,
                type_params=method_type_params,
                descriptors=_descriptors,
                line=_method_decl_line,
                source_file=self.source_file,
                doc_comment=_method_doc,
            )
        # Subgroup 9 (1029): mark in-method context for SELF gating.
        # Subgroup 21 (7025): set named-return count for parse_return to read.
        self._method_depth += 1
        _saved_named_returns = self._cur_named_returns
        self._cur_named_returns = (1 if return_name else 0) + len(extra_returns)
        try:
            body = self.parse_block()
        finally:
            self._method_depth -= 1
            self._cur_named_returns = _saved_named_returns
        if is_auto and body:
            method_tok_line = self.tokens[self.pos - 1].line
            if ces._ces:
                ces._ces.report_error(
                    1180, self.source_file, method_tok_line, 0, situation="has_body"
                )
            raise SyntaxError(
                f"Line {method_tok_line}: AUTO method bodies are compiler-"
                f"generated; the body must be empty. Drop the body content "
                f"or remove the AUTO modifier."
            )
        if ces._ces:
            # ANCHOR (envzn-internals #193 follow-on): these lints are about the
            # method's SIGNATURE — its name, its parameters, its length — so they
            # anchor to the declaration line, not `self.tokens[self.pos - 1]`,
            # which after parse_block() is the closing `}`. In terminal output
            # that was cosmetic; in the LSP it squiggled a brace many lines below
            # anything the warning was talking about.
            ln = _method_decl_line
            # Empty METHOD body → lint W10067 (analyze/empty_block_diagnostics.py),
            # superseding the old parser-fired W10001 per the phase contract.
            if len(params) > 7:
                ces._ces.report_warning(10007, self.source_file, ln, 0)
            for _p in params:
                # A `boolean[]` / `boolean[N]` param is DATA, not a behaviour
                # switch. The boolean-trap rule is about a flag that selects
                # between two code paths; an array of booleans selects nothing,
                # so it is a false positive by construction.
                if _p.type.name == "boolean" and not _p.type.is_array and not _p.type.fixed_dims:
                    ces._ces.report_warning(10017, self.source_file, ln, 0)
                    break
            if len(body) > 50:
                ces._ces.report_warning(10022, self.source_file, ln, 0)
            # 10008: very long method (>100 lines) — escalation tier above 10022.
            if len(body) > 100:
                ces._ces.report_warning(10008, self.source_file, ln, 0)
            # 10027: method name not camelCase (lowercase first, no underscore).
            # EXEMPTION (envzn-internals #193): a `__…__` name is one the COMPILER
            # wrote, not the developer — `OPERATOR +` is mangled to
            # `__op_plus__` above (see the operator table) so the rest of the
            # pipeline can treat it as an ordinary method. Reporting a style
            # violation for it asks the author to rename something they never
            # typed and cannot change. Same mangled-name shape the LSP filters
            # out of completions (`editors/lsp/completion.py` `_MANGLED`).
            _is_synthesised = len(name) > 4 and name.startswith("__") and name.endswith("__")
            if not _is_synthesised and not (name and name[0].islower() and "_" not in name):
                ces._ces.report_warning(10027, self.source_file, ln, 0)
            # 10029: body returns a value (top-level `RETURN expr` or multi-return)
            # but the method has no RETURNS clause.
            if return_type.name == "void":
                for _s in body:
                    if (isinstance(_s, ReturnStmt) and _s.expr is not None) or isinstance(
                        _s, MultiReturnStmt
                    ):
                        # SPANS PROTOCOL (#15): anchor on the RETURN that
                        # carries the value — it is the evidence, and it has a
                        # real span, where `_method_decl_line` is a bare line
                        # number with no column and no node (this reported
                        # `ln, 0`, so the warning rendered with no caret at
                        # all). The remedy still names the header, which the
                        # detail and the catalog's `corrected` line both say.
                        ces._ces.report_warning(
                            10029,
                            self.source_file,
                            getattr(_s, "line", 0) or ln,
                            getattr(_s, "col", 0) or 0,
                            at=_s,
                            detail=f"`{name}` returns a value but declares no RETURNS",
                        )
                        break
        return MethodDecl(
            name,
            params,
            return_type,
            return_name,
            body,
            extra_returns,
            is_override=is_override,
            is_final=is_final,
            is_deprecated=is_deprecated,
            is_internal=is_internal,
            is_private=is_private,
            is_protected=is_protected,
            returns_is_reference=returns_is_reference,
            returns_is_mutable_reference=returns_is_mutable_reference,
            return_is_pipe=return_is_pipe,
            is_auto=is_auto,
            is_modify=is_modify,
            type_params=method_type_params,
            descriptors=_descriptors,
            line=_method_decl_line,
            source_file=self.source_file,
            doc_comment=_method_doc,
        )

    def parse_param(self, in_foreign_bind: bool = False) -> Param:
        """Does:    parses one parameter through _parse_param_unspanned and spans it from its first
                 token: the span-stamping wrapper (#15 Phase 2).
        When:    the parameter lists of _parse_init_unspanned, _parse_method_unspanned,
                 _parse_method_sig_unspanned, _parse_foreign_decl_unspanned (in_foreign_bind=True)
                 and parse_conversion_op.
        Expects: in_foreign_bind: True only inside a FOREIGN parameter list.
        Returns: the Param, spanned.
        Mutates: self: consumes the parameter; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_param_unspanned's diagnostics propagate.

        511 Params in 40 kernel files were unstamped because no construction site had a token in
        hand.
        """
        _start = self.peek()
        return self.spanned(self._parse_param_unspanned(in_foreign_bind), _start)

    def _parse_param_unspanned(self, in_foreign_bind: bool = False) -> Param:
        """Does:    parses one parameter: an optional mode prefix (`REFERENCE`, `MUTABLE REFERENCE`,
                 or in a FOREIGN BIND the `LOAD` modifier, V1 Part E), the type, an optional `...`
                 for a variadic, and the name.
        When:    parse_param.
        Expects: in_foreign_bind: True only inside a FOREIGN parameter list; it gates LOAD and the
                 FOREIGN reference rule.
        Returns: the Param with its name, type (reference flags mirrored onto the TypeRef),
                 variadic, reference and load flags; `owns` is always False, since nothing sets it
                 since MOVE was retired.
        Mutates: self: consumes the parameter.
        Fails:   never quietly.
        Errors:  E1143 for a REFERENCE / MUTABLE prefix in a FOREIGN list where
                 `_foreign_bind_admits_reference` is off (a legacy FOREIGN; a FOREIGN BIND may pass
                 a STRUCT by reference, §19.6, Brian 2026-11-02, and the analyzer judges the type);
                 E1142 for MUTABLE without REFERENCE; E2100 for LOAD outside a FOREIGN list; E7009
                 for a `&` before the type (Brian, 2026-09-24), with a delete fix-it; E1137 for `$?`
                 as the name. Each is fatal. E1164 for the retired MOVE (param-modes Phase 2,
                 2026-10-01), with a delete fix-it, reported with stop_compilation set, so fatal.
                 Each fails the build and is a SyntaxError with no CES engine.
                 _reject_fixed_dims_at_position's and _check_reference_optionality's diagnostics
                 propagate.

        E2100 used to be hand-written into the raise text, so the battery case passed on the
        substring while the diagnostic was never emitted; it is reported properly now, with the
        raise kept as the no-CES fallback.
        """
        # REFERENCE / MUTABLE REFERENCE are permitted on parameters (per
        # CONSTITUTION §Memory Model > REFERENCE) and lower to `T const*` /
        # `T*`.
        #
        # `in_foreign_bind` is True only when called from `parse_foreign_decl`.
        # It gates the LOAD parameter modifier (V1 Part E) — LOAD is rejected
        # on any non-FOREIGN-BIND parameter slot, diagnostic E2099.
        is_param_reference = False
        is_param_mutable_reference = False
        is_param_move = False
        is_param_load = False
        # A FOREIGN parameter takes no mode (I.I.vi(a)): its shape is the C
        # ABI's. The one exception is a STRUCT (native-array-primitive-design
        # §19.6 item 3, Brian 2026-11-02): `REFERENCE S` crosses as `const S*`,
        # `MUTABLE REFERENCE S` as `S*`. The prefix is read here and the TYPE
        # is judged by the analyzer (foreign_bind_diagnostics, E1143), which
        # knows the module's STRUCTs; only a legacy (non-BIND) FOREIGN still
        # refuses it here.
        if (
            in_foreign_bind
            and self.peek().kind == TK.KEYWORD
            and self.peek().value in ("REFERENCE", "MUTABLE")
            and not getattr(self, "_foreign_bind_admits_reference", False)
        ):
            tok = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1143,
                    self.source_file,
                    tok.line,
                    getattr(tok, "col", 0),
                    situation="on_foreign",
                    at=tok,
                )
            raise SyntaxError(
                f"Line {tok.line}: a FOREIGN parameter takes no mode — its "
                f"shape is the C ABI's; drop `{tok.value}` (I.I.vi(a))."
            )
        if self.peek().kind == TK.KEYWORD and self.peek().value == "REFERENCE":
            self.advance()  # consume REFERENCE
            is_param_reference = True
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "MUTABLE":
            tok = self.peek()
            nxt = self.peek_ahead(1)
            if nxt.kind != TK.KEYWORD or nxt.value != "REFERENCE":
                if ces._ces:
                    ces._ces.report_fatal(
                        1142, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                    )
                raise SyntaxError(
                    f"Line {tok.line}: MUTABLE must be followed by REFERENCE "
                    f"— write `MUTABLE REFERENCE T name`. See "
                    f"ENVZN_CONSTITUTION.md §Memory Model."
                )
            self.advance()  # consume MUTABLE
            self.advance()  # consume REFERENCE
            is_param_mutable_reference = True
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "MOVE":
            # RETIRED (param-modes Phase 2, G6, 2026-10-01): a plain parameter
            # OWNS its argument, so `MOVE` says nothing plain does not. The token
            # stays reserved; on a parameter it is E1164 with a fix-it that
            # deletes it, the way THROW / CATCH were retired.
            tok = self.peek()
            if ces._ces:
                from compiler.common.fixits import delete

                ces._ces.report_error(
                    1164,
                    self.source_file,
                    tok.line,
                    getattr(tok, "col", 0),
                    situation="move_param",
                    fix=delete(tok, "`MOVE` — a plain parameter owns"),
                    at=tok,
                )
            raise SyntaxError(
                f"Line {tok.line}: `MOVE` on a parameter is retired — a plain "
                f"parameter owns its argument; drop `MOVE` (param-modes, 2026-10-01)."
            )
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "LOAD":
            # LOAD parameter modifier — V1 Part E. Valid only inside a
            # FOREIGN BIND parameter list; E2100 outside that context.
            tok = self.peek()
            if not in_foreign_bind:
                # E2100 has a full catalog entry (message + `Move the
                # declaration into a FOREIGN BIND` + II.L). This site used to
                # hand-write "[E2100]" into the raise text instead of reporting
                # it, so the developer got prose with no location, no remedy and
                # a §21 ref that contradicted the catalog's II.L — while the
                # battery case passed on the literal substring "E2100" and the
                # coverage ratchet counted the code as covered. The diagnostic
                # had never actually been emitted. Report it properly; the raise
                # stays as the no-CES-engine fallback.
                if ces._ces:
                    ces._ces.report_fatal(
                        2100, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                    )
                raise SyntaxError(
                    f"Line {tok.line}: `LOAD` is a FOREIGN BIND "
                    f"parameter modifier only — it is not valid on a "
                    f"regular method, INIT, or interface method parameter."
                )
            self.advance()  # consume LOAD
            is_param_load = True
        # `&` before a parameter type is not Envzn (I.I): how an argument is
        # passed comes from the declared type alone — `REFERENCE T`,
        # `MUTABLE REFERENCE T`, `T` — with no marker at the declaration or
        # the call site. `&Type name` is a C++ spelling the constitution rules
        # out (Brian, 2026-09-24): E7009, with a fix-it that deletes the `&`.
        if self.peek().kind == TK.AMP:
            amp = self.peek()
            if ces._ces:
                from compiler.common.fixits import delete

                ces._ces.report_fatal(
                    7009,
                    self.source_file,
                    amp.line,
                    getattr(amp, "col", 0),
                    at=amp,
                    fix=delete(amp, "'&' parameter marker"),
                )
            raise SyntaxError(
                f"Line {amp.line}: `&` is not valid before a parameter — the "
                f"declared type says how an argument is passed (plain T owns, "
                f"REFERENCE T reads, MUTABLE REFERENCE T writes)."
            )
        param_tok = self.peek()
        type_ref = self.parse_typeref()
        self._reject_fixed_dims_at_position(type_ref, "method parameter", param_tok)
        # Mirror the reference flag onto the TypeRef so downstream passes
        # (reference checker / emitter) can read it directly.
        if is_param_reference:
            type_ref.is_reference = True
        if is_param_mutable_reference:
            type_ref.is_mutable_reference = True
        # Under 2.0 the optionality rule inverts: REFERENCE / MUTABLE
        # REFERENCE params must NOT be optional. The shared helper from
        # Phase 1f handles the version-gated check.
        self._check_reference_optionality(
            is_param_reference, is_param_mutable_reference, type_ref, param_tok
        )
        # variadic: Type... name
        variadic = False
        if self.peek().kind == TK.ELLIPSIS:
            self.advance()
            variadic = True
        # `$?` is a return-discard, never a parameter name — a parameter must
        # be named (an unused one is fine) or removed (E1137). A don't-care
        # *input* is never legitimate: the callee relies on what flows in.
        if self.peek().kind == TK.DISCARD:
            dtok = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1137, self.source_file, dtok.line, getattr(dtok, "col", 0), at=dtok
                )
            raise SyntaxError(
                f"Line {dtok.line}: `$?` is not a valid parameter name — "
                f"name the parameter (unused is fine) or drop it"
            )
        name = self.expect(TK.IDENT).value
        return Param(
            name,
            type_ref,
            variadic=variadic,
            is_reference=is_param_reference,
            is_mutable_reference=is_param_mutable_reference,
            owns=is_param_move,
            is_load=is_param_load,
        )

    def _consume_opt_q(self) -> bool:
        """Does:    rejects the removed `?` optional suffix after a type (E1031), consuming it so
                 the rest of the declaration still parses.
        When:    _parse_typeref_inner (typeref.py), after each type form.
        Expects: nothing; the cursor is just past a type.
        Returns: False, always: no type is optional any more.
        Mutates: self: consumes a `?` when present.
        Fails:   with no CES engine a `?` is consumed silently.
        Errors:  E1031 for a `?`, with a delete fix-it; fatal, so the build fails.
        """
        # The `?` optional suffix was removed from Envzn — reject it at
        # parse time (E1031). The `?` is consumed so the rest of the
        # declaration still parses; the recorded fatal stops the build.
        if self.peek().kind == TK.QUESTION:
            q = self.peek()
            if ces._ces:
                from compiler.common.fixits import delete

                ces._ces.report_fatal(
                    1031,
                    self.source_file,
                    q.line,
                    getattr(q, "col", 0),
                    fix=delete(q, "'?' suffix"),
                    at=q,
                )
            self.advance()
        return False

    def _expect_type_name(self) -> str:
        """Does:    reads the name of a declared type (CLASS, INTERFACE, STRUCT, UNION, GROUP, ENUM,
                 NAMESPACE, CONVERSIONS, FOREIGN_TYPE BIND), and each name in a TEMPLATE qualifier
                 atom's type-argument tail.
        When:    the declaration parsers in decl_toplevel.py and _parse_class_unspanned, right after
                 the declaring keyword; _consume_atom_type_args (decl_class.py).
        Expects: nothing; the cursor is at the name.
        Returns: the name.
        Mutates: self: consumes the name.
        Fails:   never quietly.
        Errors:  E1019 for a reserved keyword, E1014 for any other non-identifier, E1020 for a name
                 starting with `_` outside the ENVZN module; each is fatal, so the build fails.
                 SyntaxError from expect when no identifier is there.

        1020 carve-out: the ENVZN kernel OWNS the `_`-reserved namespace, so a `_`-leading
        declared type name is legal there and nowhere else (quad-array de-templatization,
        plan §3 — `CLASS _ValueArray` et al). Scoped to the MODULE, never to a name list, so
        a future `_`-primitive needs no parser edit. `_module_name` is set by parse_program
        before any type declaration is parsed, and is None for a file with no MODULE line
        (`--single` / headers mode) — so the rule holds there too.
        """
        tok = self.peek()
        if ces._ces:
            if tok.kind == TK.KEYWORD:
                ces._ces.report_fatal(
                    1019, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                )
            elif tok.kind != TK.IDENT:
                ces._ces.report_fatal(
                    1014, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                )
            elif (
                isinstance(tok.value, str)
                and tok.value.startswith("_")
                and getattr(self, "_module_name", None) != "ENVZN"
            ):
                ces._ces.report_fatal(
                    1020, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                )
        return self.expect(TK.IDENT).value

    def _parse_qualified_name(self) -> str:
        """Does:    reads `IDENT` or `IDENT::IDENT`.
        When:    every position that names a type and may carry a module qualifier: the MODULE line,
                 CREATE and IDENTITY targets, EXTENDS and IMPLEMENTS parents, MATCH WHEN types, and
                 _parse_parent_type_arg.
        Expects: nothing; the cursor is at the first identifier.
        Returns: the name, joined as `mod::Name` when qualified.
        Mutates: self: consumes the name.
        Fails:   never quietly.
        Errors:  SyntaxError from expect when an identifier is missing.
        """
        name = self.expect(TK.IDENT).value
        if self.peek().kind == TK.DOUBLE_COLON:
            self.advance()
            suffix = self.expect(TK.IDENT).value
            return f"{name}::{suffix}"
        return name

    def _parse_parent_type_arg(self) -> tuple[str, "TypeRef"]:
        """Does:    reads one type argument inside an EXTENDS / IMPLEMENTS tail, which may itself be
                 parameterised, with brackets or OF at any depth: `Comparable OF Node[K, V]`, `A OF
                 B OF C` (right-associative, `A<B<C>>`).
        When:    _consume_parent_generic_args, and itself for nested arguments.
        Expects: nothing; the cursor is at the argument's name.
        Returns: (text, ref): the argument in Envzn form with a C++ angle tail when it has arguments
                 (`Node<K, V>`), and the same argument as a TypeRef whose `params` hold the nested
                 arguments (gh #220). Both come from the same tokens in one pass, so they cannot
                 disagree.
        Mutates: self: consumes the argument.
        Fails:   never quietly.
        Errors:  SyntaxError from expect on a malformed tail.

        Added 2026-09-15. Before this an argument was a bare qualified name, so a class could
        only name its own parametric self-type bare — `VALUE CLASS CollisionNode[K, V, HASH]
        IMPLEMENTS Comparable OF CollisionNode` — and the emitter took it literally,
        producing `Comparable<CollisionNode>`: a template used without arguments, which clang
        rejects inside a kernel header. `OF` nests too since then: the two spellings are
        interchangeable at every level, per the north star (readable / intuitive).

        The text is not lowered: the `.headers` writer round-trips it, so lowering here would
        be irreversible for the reason documented on _consume_parent_generic_args.
        """
        name = self._parse_qualified_name()
        # `OF` NESTS TOO (2026-09-15). `OF` and `[...]` are two spellings of the
        # same thing, and both were already legal at the OUTERMOST level of a
        # parent clause — but only brackets could nest, so
        # `Comparable[OrderedArray OF T]` and `Comparable OF OrderedArray OF T`
        # were rejected while `Comparable[OrderedArray[T]]` and
        # `Comparable OF OrderedArray[T]` were accepted. A reader has no way to
        # predict which half of that rule applies where; per the north star
        # (readable / intuitive) the two spellings are now interchangeable at
        # every level. Right-associative, as the reading demands:
        # `A OF B OF C` is `A<B<C>>`.
        if self.peek().kind == TK.KEYWORD and self.peek().value == "OF":
            self.advance()
            arg, arg_ref = self._parse_parent_type_arg()
            return f"{name}<{arg}>", self._parent_arg_ref(name, [arg_ref])
        if self.peek().kind != TK.LBRACKET:
            return name, self._parent_arg_ref(name, [])
        self.advance()
        inner: list[str] = []
        inner_refs: list = []
        if self.peek().kind != TK.RBRACKET:
            arg, arg_ref = self._parse_parent_type_arg()  # nests, e.g. Foo[Bar[T]]
            inner.append(arg)
            inner_refs.append(arg_ref)
            while self.peek().kind == TK.COMMA:
                self.advance()
                arg, arg_ref = self._parse_parent_type_arg()
                inner.append(arg)
                inner_refs.append(arg_ref)
        self.expect(TK.RBRACKET)
        return (
            f"{name}<{', '.join(inner)}>" if inner else name,
            self._parent_arg_ref(name, inner_refs),
        )

    @staticmethod
    def _parent_arg_ref(name: str, params: list) -> "TypeRef":
        """Does:    builds a parent-clause type argument as a TypeRef, in the shape parse_typeref
                 builds for the same spelling: a `mod::Type` qualifier goes to `namespace`, never
                 into `name`, so the program-wide TypeRef walkers read an argument exactly as they
                 read a field type.
        When:    _parse_parent_type_arg.
        Expects: name: the argument's name, possibly `mod::Name`. params: its own arguments as
                 TypeRefs.
        Returns: the TypeRef, with namespace None when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        namespace, _, base = name.rpartition("::")
        return TypeRef(base, params=params, namespace=namespace or None)

    def _parent_generic_args(self, base_name: str) -> tuple[str, list[str], list]:
        """Does:    reads a parent's optional generic tail through _consume_parent_generic_args and
                 returns the argument list it computed alongside the fused spelling.
        When:    _parse_class_unspanned (EXTENDS and IMPLEMENTS) and _parse_interface_unspanned
                 (EXTENDS); parse_when_implements (stmt_control.py), for the interface's arguments.
        Expects: base_name: the parent's name, already consumed.
        Returns: (full, args, refs): the fused `Foo<A, B>` spelling (or the bare name), the
                 arguments as Envzn-form strings, and the same arguments as TypeRefs (gh #220); the
                 two lists are empty when there is no tail.
        Mutates: self: consumes the tail; removes the entry it added to `_parent_args_sink`, and any
                 a nested parse added after it.
        Fails:   never quietly.
        Errors:  none of its own; _consume_parent_generic_args' SyntaxError propagates.

        The fused spelling is what `.headers` and emit read, and it is unchanged. But the
        args were being built and then dropped on the same line, so every consumer past the
        parser saw only `Foo<A, B>` — a rendering — and a closed-world catalog keyed on it
        would be keyed on a rendering. Handing both back costs nothing and is what
        `IrClass.implements_resolved` was added to carry. The refs keep a nested argument's
        own arguments in `params`, which is what the edge `TypeRef`s carry.
        """
        before = len(self._parent_args_sink)
        full = self._consume_parent_generic_args(base_name)
        # Exactly one entry is appended per call; the slice guards against a nested
        # parse having added its own, which would otherwise be attributed here.
        added = self._parent_args_sink[before:]
        del self._parent_args_sink[before:]
        if not added:
            return full, [], []
        return full, added[0][0], added[0][1]

    def _consume_parent_generic_args(self, base_name: str) -> str:
        """Does:    consumes an optional generic tail after a parent name in EXTENDS / IMPLEMENTS
                 position: the bracket form `Foo[T1, T2, ...]` (DEMAGIC C1) or the single-argument
                 `Foo OF T`; each argument may be qualified or parameterised.
        When:    _parent_generic_args.
        Expects: base_name: the parent's name, already consumed.
        Returns: the base name with the arguments appended in Envzn form (`Foo<T>`, `Foo<binary>`),
                 or the bare name when there is no tail or the brackets are empty.
        Mutates: self: consumes the tail; appends one (args, refs) entry to `_parent_args_sink`,
                 empty when there is no tail, so the sink stays index-aligned with the parents.
        Fails:   never quietly.
        Errors:  SyntaxError from expect on a malformed tail.

        The arguments are not lowered to C++ here: `uint8_t` cannot be un-lowered (uint8, byte and
        binary all share it), so a lowered parent string would corrupt on the `.headers` round-trip.
        emit_class lowers them at codegen.
        """
        args: list[str] = []
        arg_refs: list = []
        if self.peek().kind == TK.LBRACKET:
            self.advance()
            if self.peek().kind != TK.RBRACKET:
                arg, arg_ref = self._parse_parent_type_arg()
                args.append(arg)
                arg_refs.append(arg_ref)
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    arg, arg_ref = self._parse_parent_type_arg()
                    args.append(arg)
                    arg_refs.append(arg_ref)
            self.expect(TK.RBRACKET)
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "OF":
            self.advance()
            arg, arg_ref = self._parse_parent_type_arg()
            args.append(arg)
            arg_refs.append(arg_ref)
        # The structured form, for `_parent_generic_args`. Recorded even when empty
        # so the list stays INDEX-ALIGNED with `implements`: a consumer reading one
        # edge's arguments against another edge's name is the silent mis-resolution
        # this whole exercise exists to remove.
        self._parent_args_sink.append((list(args), list(arg_refs)))
        if args:
            # Keep type-args in their Envzn form (`Foo<binary>`, not
            # `Foo<uint8_t>`). The .headers writer renders the parent
            # faithfully from this string, and emit_class lowers the
            # args to C++ at codegen. Lowering here would be
            # irreversible: `uint8_t` cannot be un-lowered — uint8 /
            # byte / binary all share it — so a lowered parent string
            # corrupts on the .headers round-trip.
            return f"{base_name}<{', '.join(args)}>"
        return base_name

    def _consume_optional_generic_tail(self) -> list[str]:
        """Does:    consumes an optional type-parameter tail on a declaration name and returns the
                 parameter names: `CLASS Foo[T]`, `CLASS Foo[K, V]`, or the single-parameter
                 `INTERFACE Foo OF T`.
        When:    _parse_class_unspanned, parse_primitive_decl (decl_class.py),
                 _parse_interface_unspanned, parse_struct, and _parse_foreign_decl_unspanned for a
                 FOREIGN BIND.
        Expects: nothing; the cursor is just past the declared name.
        Returns: the parameter names; empty when there is no tail or it is an empty `[]`.
        Mutates: self: consumes the tail.
        Fails:   returns an empty list when no tail is present.
        Errors:  E1145 when a parameter name is not an identifier, after OF, at the start of the
                 brackets or after a comma; fatal, so the build fails (a SyntaxError with no CES
                 engine). SyntaxError from expect for an unclosed bracket.

        DEMAGIC C1: this used to swallow the whole bracket tail; the names are now captured so
        emit_class can wrap the class in `template<typename ...>` and emit_type can resolve `Foo[T]`
        inside the body. The OF form takes one parameter; use brackets for more.
        """
        # OF form: `Foo OF T` (single-param convention from §Type System >
        # Collections / Library generics).
        if self.peek().kind == TK.KEYWORD and self.peek().value == "OF":
            self.advance()  # consume OF
            if self.peek().kind != TK.IDENT:
                tok = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1145,
                        self.source_file,
                        tok.line,
                        getattr(tok, "col", 0),
                        situation="param_name",
                        at=tok,
                    )
                raise SyntaxError(
                    f"Line {tok.line}: expected type-parameter identifier "
                    f"after OF, got {tok.kind.value} ({tok.value!r})"
                )
            return [self.advance().value]
        if self.peek().kind != TK.LBRACKET:
            return []
        self.advance()  # consume [
        params: list[str] = []
        if self.peek().kind == TK.RBRACKET:
            self.advance()  # consume ] — empty `[]` is degenerate, return []
            return params
        # First name.
        if self.peek().kind != TK.IDENT:
            tok = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1145,
                    self.source_file,
                    tok.line,
                    getattr(tok, "col", 0),
                    situation="param_name",
                    at=tok,
                )
            raise SyntaxError(
                f"Line {tok.line}: expected type-parameter identifier, "
                f"got {tok.kind.value} ({tok.value!r})"
            )
        params.append(self.advance().value)
        # DEAD-CANDIDATE 2026-10-12 the legacy colon header form `CLASS Foo[K: V]`,
        # replaced by the comma form (Brian, 2026-10-12). No live .ev declares it.
        # while self.peek().kind in (TK.COMMA, TK.COLON):
        #     self.advance()  # consume , or : (legacy `[K: V]` form)
        while self.peek().kind == TK.COMMA:
            self.advance()  # consume ,
            if self.peek().kind != TK.IDENT:
                tok = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1145,
                        self.source_file,
                        tok.line,
                        getattr(tok, "col", 0),
                        situation="param_name",
                        at=tok,
                    )
                raise SyntaxError(
                    f"Line {tok.line}: expected type-parameter identifier "
                    f"after separator, got {tok.kind.value} ({tok.value!r})"
                )
            params.append(self.advance().value)
        self.expect(TK.RBRACKET)
        return params

    # Language-constant keywords that are permissible as declaration-site member
    # names (GROUP members, ENUM cases). These tokens are reserved keywords in
    # expression context but appear as identifier-like names in places like
    # ENVZN.headers's `STRUCT STATUS { GROUP Kind { SUCCESS, FAILURE, ... } }`.
    _DECLARATION_LEGAL_KEYWORDS: frozenset[str] = frozenset(
        {
            "SUCCESS",
            "FAILURE",
            "PARTIAL_SUCCESS",
            "NONE",
            "EMPTY",
        }
    )

    def _parse_member_name(self) -> str:
        """Does:    reads a member name in a GROUP body: an identifier, a qualified `mod::IDENT`, a
                 language-constant keyword allowed as a declared name (SUCCESS, FAILURE,
                 PARTIAL_SUCCESS, NONE, EMPTY), or `UNSAFE.<Name>` (I.I.viii(b)).
        When:    parse_group, once per member.
        Expects: nothing; the cursor is at the member.
        Returns: the name as written (`mod::Name` when qualified); for `UNSAFE.HANDLE` and the like,
                 the bare name after the dot.
        Mutates: self: consumes the name.
        Fails:   never quietly.
        Errors:  E1008 for any other token, reported with stop_compilation set, so fatal (a
                 SyntaxError with no CES engine).
        """
        t = self.peek()
        if t.kind == TK.IDENT:
            name = self.advance().value
            if self.peek().kind == TK.DOUBLE_COLON:
                self.advance()
                suffix = self.expect(TK.IDENT).value
                return f"{name}::{suffix}"
            return name
        if t.kind == TK.KEYWORD and t.value in self._DECLARATION_LEGAL_KEYWORDS:
            self.advance()
            return t.value
        # `UNSAFE.HANDLE` / `UNSAFE.MUTEX` / `UNSAFE.CONDVAR`: the type is its bare
        # name carrying the UNSAFE adjective (I.I.viii(b); primitives.UNSAFE_PRIMITIVE_TYPES),
        # so the member is that name.
        if t.kind == TK.KEYWORD and t.value == "UNSAFE" and self.peek_ahead(1).kind == TK.DOT:
            self.advance()
            self.advance()
            return self.advance().value
        if ces._ces:
            ces._ces.report_error(
                1008,
                self.source_file,
                t.line,
                getattr(t, "col", 0),
                situation="member_name",
                detail=f"got {t.value!r}",
                at=t,
            )
        raise SyntaxError(f"Line {t.line}: expected member name, got {t.kind.value} ({t.value!r})")
