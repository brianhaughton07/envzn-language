# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/decl_toplevel.py — recursive-descent parser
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
import os
import sys

from compiler.common import ces
from compiler.parse.tokens import TK
from compiler.common.ast_nodes import *
from typing import TYPE_CHECKING
from .support import _file_rule
from .decl_class import _supertype_ref

if TYPE_CHECKING:
    from ._surface import ParserSurface

    _MixinBase = ParserSurface
else:
    _MixinBase = object


# A regular file's supporting types and the code each reports when misplaced
# (I.N (g.i)): read by `_check_regular_file_layout`.
_SUPPORTING_TYPE_CODES = {"STRUCT": 9008, "ENUM": 9031}


class DeclToplevelMixin(_MixinBase):
    # ── Top-level ────────────────────────────────────────────────────────────

    def parse_program(self) -> Program:
        """Does:    parses a whole file into a Program: the optional `MODULE` line, the FOREIGN /
                 ALIAS preamble, then every top-level declaration, and checks where each may appear.
        When:    parse in shell.py, once per file; driver/kernel_paths, after parse_version, to read
                 a dependency's `.headers` file.
        Expects: nothing; the cursor is at the start of the file, or just past the MODULE / VERSION
                 lines parse_version consumed.
        Returns: the Program: classes (NAMESPACE, CONVERSIONS and body-bearing PRIMITIVE hosts
                 included), enums, interfaces, structs, groups, unions, aliases, foreigns, foreign
                 constants and type binds, signature-only primitives, the module name (None without
                 a MODULE line), and `conversions`, the classes that carry operators.
        Mutates: self: consumes the file's tokens; sets `_module_name` and `_file_placement_rule`,
                 and clears `_pending_module_name` when parse_version set it; adds each GROUP's name
                 to `_user_group_names`. A TEMPLATE line's doc comment is copied onto the
                 declaration's first token when that token has none.
        Fails:   never quietly.
        Errors:  E1168 for an ALIAS, FOREIGN or FOREIGN_TYPE BIND after the first type declaration,
                 or a FOREIGN after an ALIAS; E1141 for INTERNAL on ABSTRACT, INTERFACE or GROUP, or
                 before anything but a class, NAMESPACE, ENUM or STRUCT; E6077 for PRIVATE ABSTRACT
                 CLASS; E1001 for any other top-level token; E1148 for a TEMPLATE line followed by
                 neither CLASS, INTERFACE nor PRIMITIVE; E6075 for a TEMPLATE qualifier on an
                 ABSTRACT CLASS. Each is fatal, so the build fails; with no CES engine each is a
                 SyntaxError. E9005 / E9008 / E9031 through _check_regular_file_layout, and the
                 placement codes _check_decl_placement reports. W10034 when a regular file's one
                 declaration is not named after the file. The callees' SyntaxErrors and diagnostics
                 propagate.
        """
        classes: list[ClassDecl] = []
        enums: list[EnumDecl] = []
        interfaces: list[InterfaceDecl] = []
        structs: list[StructDecl] = []
        unions: list[UnionDecl] = []  # Stage 0: kernel-internal UNION storage decls
        groups: list[GroupDecl] = []
        # V1 Part G: PRIMITIVE-block declarations (opaque.ev today).
        primitives: list[PrimitiveDecl] = []
        # Optional `MODULE <name>` declaration at the top of a .ev file (§17).
        # Required on every .ev in a shared_library module; optional for
        # single-folder executables. Enforcement across files happens in
        # `compile_module`; the parser just records presence/name here.
        # In headers mode, `parse_version` may already have consumed the
        # MODULE line and stashed the name on `self._pending_module_name`.
        module_name: str | None = getattr(self, "_pending_module_name", None)
        if module_name is not None:
            self._pending_module_name: "str | None" = None
        elif self.peek().kind == TK.KEYWORD and self.peek().value == "MODULE":
            self.advance()
            module_name = self._parse_qualified_name()
        # Kernel-only `_`-leading type names (quad-array de-templatization, plan
        # §3). `_expect_type_name` fires 1020 on any declared type name starting
        # with `_` — the `_` namespace is reserved for compiler-internal types.
        # The kernel module OWNS that namespace, so `CLASS _ValueArray` must be
        # declarable there once the quad becomes `.ev`. `_pending_module_name` is
        # consumed + cleared above and the local dies with this frame, so stash
        # the name where the (much later) type-name checks can see it. Set BEFORE
        # the decl loop below, which is the only caller of `_expect_type_name`.
        # A file with no MODULE line (`--single`, headers mode) leaves this None,
        # so the rule still fires there — the carve-out is opt-IN, never a hole.
        self._module_name: "str | None" = module_name
        foreigns: list[ForeignDecl] = []
        # V1 Part E: FOREIGN BIND CONSTANT and FOREIGN_TYPE BIND declarations,
        # also at file top — same placement rule as `foreigns`.
        foreign_constants: list = []
        foreign_type_binds: list = []
        # #48 ALIAS — file-scoped dep imports, at file top (before any type decl).
        aliases: list = []
        # §17 FOREIGN — declarations must appear after MODULE and before any
        # type declaration (CLASS / STRUCT / ENUM / INTERFACE / GROUP).
        # `past_types` flips True as soon as we parse the first type decl and
        # makes any later FOREIGN a placement error.
        past_types = False
        # Subgroup 5 (9003-9008): file-content placement rules. The file's
        # role ('interfaces'/'structs'/'regular'/None) is stashed on the
        # parser so `_check_decl_placement` can read it without threading.
        # `regular_decls` records each top-level declaration of a regular file
        # as (kind, token), in source order, for the post-loop layout check
        # (`_check_regular_file_layout`: E9005 / E9008 / E9031, I.N (g.i)).
        self._file_placement_rule = _file_rule(
            self.source_file, self.headers_mode, self.single_file_mode
        )
        regular_decls: list = []
        while self.peek().kind != TK.EOF:
            t = self.peek()
            if t.kind == TK.KEYWORD and t.value == "ALIAS":
                # #48 — `ALIAS Mod::Type` / `ALIAS Ns.func`, file top only (after
                # MODULE, before any CLASS/INTERFACE/NAMESPACE/type decl).
                if past_types:
                    if ces._ces:
                        ces._ces.report_error(
                            1168,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="alias",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: ALIAS declarations must appear at the top "
                        f"of the .ev file, after `MODULE` and before any "
                        f"CLASS/INTERFACE/NAMESPACE/type declaration. "
                        f"See ENVZN_CONSTITUTION.md §17 — ALIAS placement."
                    )
                aliases.append(self.parse_alias_decl())
                continue
            # A generic FOREIGN BIND (native-array-primitive-design §16): its
            # TEMPLATE line sits in the FOREIGN preamble, above the binding. Read
            # the qualifier only when a FOREIGN follows it; anything else rewinds
            # and takes the type-declaration TEMPLATE path below.
            if (
                t.kind == TK.KEYWORD
                and t.value == "TEMPLATE"
                and not past_types
                and self._template_heads_foreign()
            ):
                self._refuse_foreign_after_alias(t, aliases)
                qualifier = self.parse_template_block()
                fd = self.parse_foreign_decl()
                fd.qualifier = qualifier
                foreigns.append(fd)
                continue
            if t.kind == TK.KEYWORD and t.value == "FOREIGN":
                self._refuse_foreign_after_alias(t, aliases)
                if past_types:
                    if ces._ces:
                        ces._ces.report_error(
                            1168,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="foreign",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: FOREIGN declarations must appear at the "
                        f"top of the .ev file, after `MODULE` and before any "
                        f"CLASS/STRUCT/ENUM/INTERFACE/GROUP. "
                        f"See ENVZN_CONSTITUTION.md §17 FOREIGN — placement."
                    )
                # V1 Part E: `FOREIGN BIND CONSTANT` → a constant declaration;
                # `FOREIGN BIND <name>` / legacy `FOREIGN <name>` → a function.
                if (
                    self.peek_ahead(1).kind == TK.KEYWORD
                    and self.peek_ahead(1).value == "BIND"
                    and self.peek_ahead(2).kind == TK.KEYWORD
                    and self.peek_ahead(2).value == "CONSTANT"
                ):
                    foreign_constants.append(self.parse_foreign_constant_decl())
                else:
                    foreigns.append(self.parse_foreign_decl())
                continue
            if t.kind == TK.KEYWORD and t.value == "FOREIGN_TYPE":
                # V1 Part E: top-of-file `FOREIGN_TYPE BIND opaque <Name>` /
                # `FOREIGN_TYPE BIND (<cpp>) <Name>`. (The inline
                # `FOREIGN_TYPE (<cpp>) <field>` form lives in class bodies and
                # is parsed by parse_field_decl.)
                self._refuse_foreign_after_alias(t, aliases)
                if past_types:
                    if ces._ces:
                        ces._ces.report_error(
                            1168,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="foreign_type_bind",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: FOREIGN_TYPE BIND declarations must "
                        f"appear at the top of the .ev file, after `MODULE` and "
                        f"before any CLASS/STRUCT/ENUM/INTERFACE/GROUP. "
                        f"See ENVZN_CONSTITUTION.md §17 FOREIGN — placement."
                    )
                foreign_type_binds.append(self.parse_foreign_type_bind_decl())
                continue
            if t.kind == TK.KEYWORD and t.value == "INTERNAL":
                # INTERNAL is a prefix modifier for concrete CLASS / NAMESPACE /
                # ENUM / STRUCT only (§17). Peek ahead to decide which decl parser to invoke
                # and reject application to INTERFACE / GROUP.
                nxt = self.peek_ahead(1)
                if nxt.kind == TK.KEYWORD and nxt.value in (
                    "CLASS",
                    "FINAL",
                    "DEPRECATED",
                    "SINGLETON",
                    "IMMUTABLE",
                ):
                    self._check_decl_placement("CLASS", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("CLASS", t))
                    classes.append(self.parse_class())
                elif nxt.kind == TK.KEYWORD and nxt.value == "ABSTRACT":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1141,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="with_abstract",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: INTERNAL may not be combined with ABSTRACT "
                        f"— INTERNAL applies only to concrete classes, enums, and structs. "
                        f"See ENVZN_CONSTITUTION.md §17 Visibility."
                    )
                elif nxt.kind == TK.KEYWORD and nxt.value == "ENUM":
                    self._check_decl_placement("ENUM", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("ENUM", t))
                    enums.append(self.parse_enum())
                elif nxt.kind == TK.KEYWORD and nxt.value == "STRUCT":
                    self._check_decl_placement("STRUCT", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("STRUCT", t))
                    structs.append(self.parse_struct())
                elif nxt.kind == TK.KEYWORD and nxt.value == "NAMESPACE":
                    # INTERNAL NAMESPACE (I.E, 2026-10-14): free functions visible
                    # inside this module only — the home of a kernel template's C
                    # calls, which an instance emitted in another module could not
                    # bind itself (template-monomorphization R18, Phase 1d).
                    self._check_decl_placement("CLASS", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("NAMESPACE", t))
                    self.advance()  # INTERNAL
                    namespace = self.parse_namespace_decl()
                    namespace.is_internal = True
                    classes.append(namespace)
                elif nxt.kind == TK.KEYWORD and nxt.value == "INTERFACE":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1141,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="on_interface",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: INTERNAL may not be applied to INTERFACE "
                        f"— only concrete classes, enums, and structs. "
                        f"See ENVZN_CONSTITUTION.md §17 Visibility."
                    )
                elif nxt.kind == TK.KEYWORD and nxt.value == "GROUP":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1141,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="on_group",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: INTERNAL may not be applied to GROUP "
                        f"— only concrete classes, enums, and structs."
                    )
                else:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1141,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="wrong_position",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: INTERNAL must precede CLASS, NAMESPACE, ENUM, or STRUCT."
                    )
            elif t.kind == TK.KEYWORD and t.value == "PRIVATE":
                # PRIVATE is a MEMBER access modifier, never a class-level one.
                # The combination the spec calls out is PRIVATE ABSTRACT: an
                # abstract class exists to be extended, so hiding it with PRIVATE
                # is contradictory (E6077). Peek past the modifier chain: if it is
                # `PRIVATE [modifiers incl. ABSTRACT] CLASS`, fire E6077; any other
                # PRIVATE-led top-level form falls to the generic E1001 below.
                _li = 1
                _saw_abstract = False
                while True:
                    _n = self.peek_ahead(_li)
                    if _n.kind == TK.KEYWORD and _n.value in (
                        "ABSTRACT",
                        "FINAL",
                        "DEPRECATED",
                        "SINGLETON",
                        "SHARED",
                        "HIDDEN",
                        "VALUE",
                        "INTERNAL",
                        "IMMUTABLE",
                    ):
                        if _n.value == "ABSTRACT":
                            _saw_abstract = True
                        _li += 1
                        continue
                    break
                if _n.kind == TK.KEYWORD and _n.value == "CLASS" and _saw_abstract:
                    if ces._ces:
                        ces._ces.report_fatal(
                            6077, self.source_file, t.line, getattr(t, "col", 0), at=t
                        )
                    raise SyntaxError(
                        f"Line {t.line}: ABSTRACT cannot be combined with PRIVATE "
                        f"— an abstract class exists to be extended, so it may not "
                        f"be hidden with PRIVATE. See ENVZN_CONSTITUTION.md §I.K."
                    )
                if ces._ces:
                    ces._ces.report_fatal(
                        1001, self.source_file, t.line, getattr(t, "col", 0), at=t
                    )
                raise SyntaxError(
                    f"Line {t.line}: expected CLASS, NAMESPACE, ENUM, INTERFACE, STRUCT, UNION, GROUP, PRIMITIVE, CONVERSIONS, or TEMPLATE, got {t.value!r}"
                )
            elif t.kind == TK.KEYWORD and t.value == "TEMPLATE":
                # V1 Part I (language_version 2.0): TEMPLATE qualifier preamble
                # immediately above a templated CLASS or (V1 #16) a parametric
                # INTERFACE. Parse the qualifier, forward the TEMPLATE token's
                # doc-comment to the declaration-starting token (the decl owns
                # the doc, not the qualifier), then invoke the right parser and
                # attach the qualifier to the result.
                template_doc = getattr(t, "doc_comment", "")
                qualifier = self.parse_template_block()
                nxt = self.peek()
                is_iface_start = nxt.kind == TK.KEYWORD and nxt.value == "INTERFACE"
                is_class_start = nxt.kind == TK.KEYWORD and nxt.value in (
                    "CLASS",
                    "ABSTRACT",
                    "FINAL",
                    "DEPRECATED",
                    "SINGLETON",
                    "INTERNAL",
                    "SHARED",
                    "HIDDEN",
                    "VALUE",
                    "IMMUTABLE",
                )
                is_primitive_start = nxt.kind == TK.KEYWORD and nxt.value == "PRIMITIVE"
                if is_primitive_start:
                    # One qualifier above a PRIMITIVE qualifies every generic METHOD
                    # in it that carries none of its own, as one above a CLASS does
                    # (`Array.ev:69`; Brian, 2026-11-02 — `PRIMITIVE NativeArray`'s
                    # ~20 methods share `T IS CLASS, PRIMITIVE`). A method's own
                    # qualifier still wins. Placement as the bare PRIMITIVE branch.
                    if template_doc and not getattr(nxt, "doc_comment", ""):
                        nxt.doc_comment = template_doc
                    self._check_decl_placement("CLASS", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("PRIMITIVE", t))
                    _pdecl = self.parse_primitive_decl()
                    if isinstance(_pdecl, ClassDecl) and _pdecl.type_params:
                        _pdecl.qualifier = qualifier  # `PRIMITIVE Name[T]`: the class's own
                    for _m in getattr(_pdecl, "methods", None) or []:
                        if (
                            getattr(_m, "type_params", None)
                            and getattr(_m, "qualifier", None) is None
                        ):
                            _m.qualifier = qualifier
                    if isinstance(_pdecl, ClassDecl):
                        classes.append(_pdecl)
                    else:
                        primitives.append(_pdecl)
                    continue
                if not (is_iface_start or is_class_start):
                    if ces._ces:
                        ces._ces.report_fatal(
                            1148,
                            self.source_file,
                            nxt.line,
                            getattr(nxt, "col", 0),
                            situation="needs_class",
                            at=nxt,
                        )
                    raise SyntaxError(
                        f"Line {nxt.line}: TEMPLATE block must be followed by a "
                        f"CLASS or INTERFACE declaration (CLASS optionally with "
                        f"ABSTRACT/FINAL/DEPRECATED/SINGLETON/INTERNAL/SHARED/"
                        f"HIDDEN/VALUE modifiers), got {nxt.value!r}"
                    )
                # Preserve any doc-comment the user wrote between TEMPLATE and
                # the declaration (rare); else forward the upper doc-comment.
                if template_doc and not getattr(nxt, "doc_comment", ""):
                    nxt.doc_comment = template_doc
                if is_iface_start:
                    self._check_decl_placement("INTERFACE", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("INTERFACE", t))
                    iface = self.parse_interface()
                    iface.qualifier = qualifier
                    interfaces.append(iface)
                else:
                    self._check_decl_placement("CLASS", t)
                    if self._file_placement_rule == "regular":
                        regular_decls.append(("CLASS", t))
                    cls = self.parse_class()
                    if cls.is_abstract:
                        # An ABSTRACT CLASS may not carry a TEMPLATE qualifier:
                        # abstract classes are non-generic. Open extension is the
                        # work of interfaces + subtype dispatch, not type parameters
                        # (bounded genericity, I.A / I.K). Rejected here at the
                        # surface; the qualifier-less generic form is caught by the
                        # analyzer's E6075.
                        if ces._ces:
                            ces._ces.report_fatal(
                                6075, self.source_file, cls.line, getattr(cls, "col", 0), at=cls
                            )
                        raise SyntaxError(
                            f"Line {cls.line}: an ABSTRACT CLASS may not carry a "
                            f"TEMPLATE qualifier — abstract classes are non-generic. "
                            f"Open extension is the work of interfaces, not type "
                            f"parameters. See ENVZN_CONSTITUTION.md §I.A / §I.K.ii(b)."
                        )
                    cls.qualifier = qualifier
                    classes.append(cls)
            elif t.kind == TK.KEYWORD and t.value in (
                "CLASS",
                "ABSTRACT",
                "FINAL",
                "DEPRECATED",
                "SINGLETON",
                "SHARED",
                "HIDDEN",
                "VALUE",
                "IMMUTABLE",
            ):
                self._check_decl_placement("CLASS", t)
                if self._file_placement_rule == "regular":
                    regular_decls.append(("CLASS", t))
                classes.append(self.parse_class())
            elif t.kind == TK.KEYWORD and t.value == "NAMESPACE":
                # Namespaced free-function host. Parsed as a SINGLETON
                # ClassDecl (is_namespace=True); lowers to a C++ namespace.
                self._check_decl_placement("CLASS", t)
                if self._file_placement_rule == "regular":
                    regular_decls.append(("NAMESPACE", t))
                namespace = self.parse_namespace_decl()
                classes.append(namespace)
                # A `FOREIGN BIND CONSTANT` member of the namespace stays a
                # member: it is emitted inside the namespace, not into the
                # file-level foreign list (which lands in a header every
                # consumer includes, where two declarers of one C name collide).
            elif t.kind == TK.KEYWORD and t.value == "ENUM":
                self._check_decl_placement("ENUM", t)
                if self._file_placement_rule == "regular":
                    regular_decls.append(("ENUM", t))
                enums.append(self.parse_enum())
            elif t.kind == TK.KEYWORD and t.value == "INTERFACE":
                self._check_decl_placement("INTERFACE", t)
                if self._file_placement_rule == "regular":
                    regular_decls.append(("INTERFACE", t))
                interfaces.append(self.parse_interface())
            elif t.kind == TK.KEYWORD and t.value == "STRUCT":
                self._check_decl_placement("STRUCT", t)
                if self._file_placement_rule == "regular":
                    regular_decls.append(("STRUCT", t))
                structs.append(self.parse_struct())
            elif t.kind == TK.KEYWORD and t.value == "UNION":
                # Stage 0: kernel-internal UNION storage decl (value-type-ish).
                # Placement not gated here; the kernel-only legality check is
                # the analyzer pass union_diagnostics (E6061).
                unions.append(self.parse_union())
            elif t.kind == TK.KEYWORD and t.value == "GROUP":
                self._check_decl_placement("GROUP", t)
                g = self.parse_group()
                groups.append(g)
                self._user_group_names.add(g.name)
            elif t.kind == TK.KEYWORD and t.value == "PRIMITIVE":
                # V1 Part G + Approach (a2): a PRIMITIVE block parses to a
                # ClassDecl(is_primitive=True) when body-bearing (pure-Envzn
                # value-class — number/complex/decimal128) so it flows through
                # the full class pipeline; or a PrimitiveDecl when signature-
                # only (opaque — hand-written C++ shim, doc-only, emit-skipped).
                #
                # Counted as a CLASS for placement (#57): a PRIMITIVE is
                # class-like, so it is barred from interfaces.ev / structs.ev /
                # enums.ev and occupies the one top-level decl a regular file
                # gets. This branch used to do NEITHER, so two PRIMITIVEs in one
                # file slipped past E9005 and hit an uncoded raise in
                # analyze/module_structure_diagnostics._validate_file_org with a raw traceback.
                self._check_decl_placement("CLASS", t)
                if self._file_placement_rule == "regular":
                    regular_decls.append(("PRIMITIVE", t))
                _pdecl = self.parse_primitive_decl()
                if isinstance(_pdecl, ClassDecl):
                    classes.append(_pdecl)
                else:
                    primitives.append(_pdecl)
            elif t.kind == TK.KEYWORD and t.value == "CONVERSIONS":
                # V1 Part F piece 4: CONVERSIONS block — a typeless registry
                # of OPERATOR AS/INTO conversion operators, lowering to a C++
                # namespace. Reached at a use site via `x AS T` / `x INTO T`.
                # Registered in BOTH indexes — one OBJECT, two views, not two
                # representations. `classes` is what the analyzer walks (so the
                # host's helpers get typed and an implicit-self sibling call
                # resolves against it, like any NAMESPACE); `conversions` is the
                # registry view the AS/INTO machinery reads.
                # A conversions host is a NAMESPACE class, so it lives in
                # `classes` — the list the analyzer walks. `program.conversions`
                # is DERIVED from it below (a view, not a second registration),
                # so the registry consumers are unchanged and there is exactly
                # one representation of the host.
                if self._file_placement_rule == "regular":
                    regular_decls.append(("CONVERSIONS", t))
                classes.append(self.parse_conversions_decl())
            else:
                # 1001: top-level expects a type declaration, got something else.
                if ces._ces:
                    ces._ces.report_fatal(
                        1001, self.source_file, t.line, getattr(t, "col", 0), at=t
                    )
                raise SyntaxError(
                    f"Line {t.line}: expected CLASS, NAMESPACE, ENUM, INTERFACE, STRUCT, UNION, GROUP, PRIMITIVE, CONVERSIONS, or TEMPLATE, got {t.value!r}"
                )
            # Reached only when the iteration parsed a type decl (not FOREIGN,
            # which `continue`s above). Any later FOREIGN becomes a placement
            # error on the next pass.
            past_types = True
        # 9005 / 9008 / 9031: the layout of a regular file (I.N (g.i)).
        if ces._ces and self._file_placement_rule == "regular":
            self._check_regular_file_layout(regular_decls)
        # 10034: file name should match the declared class/enum/interface
        # name (regular .ev). Per-interface files like `KeyHasher.ev`
        # follow the same one-decl-named-after-the-file convention.
        if (
            ces._ces
            and not self.headers_mode
            and self._file_placement_rule == "regular"
            and self.source_file
        ):
            _basename = os.path.basename(self.source_file)
            _stem = _basename[:-3] if _basename.endswith(".ev") else _basename
            _decls = classes + enums + interfaces
            if len(_decls) == 1 and _decls[0].name != _stem:
                ces._ces.report_warning(10034, self.source_file, 1, 0)
        return Program(
            classes,
            enums,
            interfaces,
            structs,
            groups,
            unions=unions,
            module_name=module_name,
            aliases=aliases,
            foreigns=foreigns,
            foreign_constants=foreign_constants,
            foreign_type_binds=foreign_type_binds,
            primitives=primitives,
            # Derived view: the NAMESPACE classes carrying operators.
            conversions=[c for c in classes if getattr(c, "operators", None)],
        )

    def _check_regular_file_layout(self, regular_decls: list) -> None:
        """Does:    checks the layout of a regular (non-grouping) module file, I.N (g) and (g.i):
                 one principal declaration — a CLASS, NAMESPACE, PRIMITIVE, CONVERSIONS block or
                 INTERFACE — or a lone STRUCT or ENUM; only a CLASS file may also hold STRUCTs and
                 ENUMs, the class's file-scoped types.
        When:    parse_program, after the declaration loop, for a file whose placement rule is
                 "regular".
        Expects: regular_decls: the file's top-level declarations in source order, as (kind, leading
                 token) pairs.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when no CES engine is active or the layout is legal. Reports at most
                 one diagnostic per file, at the first offending declaration.
        Errors:  E9005 for a second principal; E9008 for a STRUCT, E9031 for an ENUM, sharing a file
                 whose principal is not a CLASS (or a second lone STRUCT / ENUM), with a detail
                 naming the file and the principal. Each is reported with stop_compilation set, so
                 it is fatal and the build fails.

        Using a CLASS file's STRUCT or ENUM from another file is E9073, checked once every file is
        parsed, not here.
        """
        engine = ces._ces
        if engine is None:
            return
        principals = [
            (kind, tok) for kind, tok in regular_decls if kind not in _SUPPORTING_TYPE_CODES
        ]
        supporting = [(kind, tok) for kind, tok in regular_decls if kind in _SUPPORTING_TYPE_CODES]
        if len(principals) > 1:
            _kind, tok = principals[1]
            engine.report_error(9005, self.source_file, tok.line, getattr(tok, "col", 0), at=tok)
            return
        if principals:
            # A class file may hold its own structs and enums; any other principal
            # (an interface, a namespace, a primitive, a conversions block) may not.
            if principals[0][0] == "CLASS":
                return
            offenders = supporting
            shares_with = principals[0][0]
        else:
            # No principal: the first STRUCT or ENUM is the file's lone principal.
            offenders = supporting[1:]
            shares_with = supporting[0][0] if supporting else ""
        if not offenders:
            return
        kind, tok = offenders[0]
        fname = os.path.basename(self.source_file or "")
        name = self._declared_name_after(tok)
        engine.report_error(
            _SUPPORTING_TYPE_CODES[kind],
            self.source_file,
            tok.line,
            getattr(tok, "col", 0),
            at=tok,
            detail=f"{kind} {name} shares {fname} with a {shares_with}; "
            f"only a CLASS file may hold its own structs and enums",
        )

    def _declared_name_after(self, keyword_tok) -> str:
        """Does:    finds the name a STRUCT or ENUM declares, for a diagnostic's detail.
        When:    _check_regular_file_layout, naming the offending declaration.
        Expects: keyword_tok: the declaration's leading token (the keyword, or an INTERNAL before
                 it), which must be one of `self.tokens` (matched by identity).
        Returns: the first identifier among the three tokens after it; "?" when the token is not in
                 the stream or no identifier follows within three tokens.
        Mutates: nothing.
        Fails:   returns "?" rather than raising.
        Errors:  never.
        """
        try:
            start = next(i for i, tok in enumerate(self.tokens) if tok is keyword_tok)
        except StopIteration:
            return "?"
        for tok in self.tokens[start + 1 : start + 4]:
            if tok.kind == TK.IDENT:
                return tok.value
        return "?"

    def parse_version(self) -> str:
        """Does:    parses a `.headers` file's opening lines: an optional `MODULE <name>` and then
                 `VERSION major.minor.patch` with an optional SemVer tail.
        When:    driver/kernel_paths, reading a dependency's `.headers` file before parse_program;
                 tests/test_headers_version_semver.py.
        Expects: nothing; the cursor is at the start of the file.
        Returns: the version as "major.minor.patch" plus any pre-release tail; build metadata after
                 `+` is dropped (SemVer §10: it is ignored when versions are compared).
        Mutates: self: consumes the lines; stashes a MODULE name on `_pending_module_name` for
                 parse_program to pick up.
        Fails:   never quietly.
        Errors:  SyntaxError from expect when VERSION or a number is missing.
        """
        if self.peek().kind == TK.KEYWORD and self.peek().value == "MODULE":
            self.advance()
            self._pending_module_name = self._parse_qualified_name()
        self.expect(TK.KEYWORD, "VERSION")
        major = self.expect(TK.INT_LIT).value
        self.expect(TK.DOT)
        minor = self.expect(TK.INT_LIT).value
        self.expect(TK.DOT)
        patch = self.expect(TK.INT_LIT).value
        # A SemVer tail: the pre-release is part of the version; the build
        # metadata after `+` is not — SemVer §10 says it is ignored when versions
        # are compared, so it is dropped here, where the version is read.
        pre_release = ""
        if self.peek().kind == TK.VERSION_TAIL:
            pre_release = self.advance().value.split("+", 1)[0]
        return f"{major}.{minor}.{patch}{pre_release}"

    def parse_enum(self) -> EnumDecl:
        """Does:    parses `[INTERNAL] ENUM Name { CASE [= [+|-]int], ... }`, giving each case its
                 raw value: an implicit first case is 1, each later implicit case is the previous
                 value plus one, and explicit values may appear anywhere, duplicates allowed.
        When:    parse_program, for a top-level ENUM (also after INTERNAL); parse_namespace_decl,
                 for a PRIVATE nested ENUM; parse_struct and _parse_class_body, for an ENUM in a
                 body.
        Expects: nothing; the cursor is at INTERNAL or ENUM.
        Returns: the EnumDecl, spanned from its first token, with `raw_values` (case -> int)
                 attached.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E6019 for EXTENDS or IMPLEMENTS on an enum; E1021 for a raw value that is not an
                 integer literal or does not fit int64, or an implicit value past int64's largest.
                 Each is fatal, so the build fails. W10026 when the name is not PascalCase (not in
                 headers mode). SyntaxError from expect on a malformed body.
        """
        # #15 Phase 6 — the declaration's first token, so the whole ENUM gets a
        # span. Found by test_span_population; the declaration nodes were never
        # stamped because Phase 2's exit test only checked DECLARED fields.
        _decl_tok = self.peek()
        _enum_doc = getattr(self.peek(), "doc_comment", "")
        is_internal = False
        if self.peek().kind == TK.KEYWORD and self.peek().value == "INTERNAL":
            self.advance()
            is_internal = True
        self.expect(TK.KEYWORD, "ENUM")
        name = self._expect_type_name()
        # 6019: an ENUM may use NEITHER EXTENDS NOR IMPLEMENTS.
        #
        # An enum is a named, ordered list of cases with numbers attached to
        # them. It has no methods, so it has no contract to adopt and nothing
        # to inherit (Brian, 2026-09-15). `EnumDecl` has always agreed — it
        # carries `cases` and nothing else, no `implements`, no `methods`.
        #
        # THE FIX-IT IS GONE, and its removal is the point. It offered to swap
        # `EXTENDS` for `IMPLEMENTS`, on the reasoning that an enum "cannot
        # EXTENDS but CAN IMPLEMENTS". It cannot do either. Swapping the name of
        # one relationship for another was never a repair — the two words mean
        # different things, and an editor applying the swap unattended would
        # have rewritten one illegal construct into a second illegal construct.
        if (
            ces._ces
            and self.peek().kind == TK.KEYWORD
            and self.peek().value in ("EXTENDS", "IMPLEMENTS")
        ):
            _ext = self.peek()
            ces._ces.report_fatal(
                6019,
                self.source_file,
                _ext.line,
                getattr(_ext, "col", 0),
                at=_ext,
                detail=f"ENUM {name!r} declares `{_ext.value}` — an enum is a "
                f"named list of cases, with no methods to inherit and no "
                f"contract to adopt. Remove the clause.",
            )
        self.expect(TK.LBRACE)
        cases: list[str] = []
        raw_values: dict[str, int] = {}
        # Enum value rules (uniform across all enums):
        #   - first implicit case = 1
        #   - each subsequent implicit case = previous_value + 1
        #     (previous may be explicit or previously computed)
        #   - explicit values may appear at any position; duplicates allowed
        last_value: int = 0
        while self.peek().kind != TK.RBRACE:
            case_name = self.expect(TK.IDENT).value
            cases.append(case_name)
            if self.peek().kind == TK.ASSIGN:
                self.advance()
                # Allow optional leading sign on the integer literal.
                sign = 1
                if self.peek().kind == TK.MINUS:
                    self.advance()
                    sign = -1
                elif self.peek().kind == TK.PLUS:
                    self.advance()
                # 1021: ENUM raw value must be an integer literal
                if ces._ces and self.peek().kind != TK.INT_LIT:
                    ces._ces.report_fatal(
                        1021,
                        self.source_file,
                        self.peek().line,
                        getattr(self.peek(), "col", 0),
                        at=self.peek(),
                    )
                _val_tok = self.expect(TK.INT_LIT)
                val = sign * int(_val_tok.value)
                if ces._ces and not (-(2**63) <= val < 2**63):
                    # An enum backs as the narrowest signed width holding every
                    # case (I.K.viii(b)); nothing wider than int64 exists.
                    ces._ces.report_fatal(
                        1021,
                        self.source_file,
                        _val_tok.line,
                        getattr(_val_tok, "col", 0),
                        at=_val_tok,
                        situation="out_of_range",
                        detail=f"`{case_name} = {val}` does not fit int64",
                    )
                raw_values[case_name] = val
                last_value = val
            else:
                last_value = last_value + 1
                if ces._ces and last_value >= 2**63:
                    ces._ces.report_fatal(
                        1021,
                        self.source_file,
                        self.tokens[self.pos - 1].line,
                        getattr(self.tokens[self.pos - 1], "col", 0),
                        at=self.tokens[self.pos - 1],
                        situation="out_of_range",
                        detail=f"`{case_name}` follows int64's largest value",
                    )
                raw_values[case_name] = last_value
            if self.peek().kind == TK.COMMA:
                self.advance()
        self.expect(TK.RBRACE)
        if ces._ces and not self.headers_mode:
            ln = self.tokens[self.pos - 1].line
            # 10026: type name not PascalCase.
            if not (name and name[0].isupper() and "_" not in name):
                ces._ces.report_warning(10026, self.source_file, ln, 0)
        e = EnumDecl(name, cases, is_internal=is_internal, doc_comment=_enum_doc)
        e.raw_values = raw_values  # type: ignore[attr-defined]  # attach dynamically — always populated under new rules
        return self.spanned(e, _decl_tok)

    def parse_interface(self):
        """Does:    parses an INTERFACE through _parse_interface_unspanned and spans the result from
                 its first token: the span-stamping wrapper (#15 Phase 2).
        When:    parse_program, for a top-level INTERFACE, also below a TEMPLATE line.
        Expects: nothing; the cursor is at INTERFACE.
        Returns: the InterfaceDecl, spanned; or the GroupDecl _parse_interface_unspanned returns for
                 a method-less interface answered B.
        Mutates: self: consumes the declaration; the node's empty span fields.
        Fails:   as _parse_interface_unspanned.
        Errors:  none of its own; _parse_interface_unspanned's diagnostics propagate.
        """
        _start = self.peek()
        _node = self._parse_interface_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_interface_unspanned(self) -> InterfaceDecl:
        """Does:    parses `INTERFACE Name[T...] [EXTENDS P1, P2, ...] { METHOD signatures }`.
        When:    parse_interface.
        Expects: nothing; the cursor is at INTERFACE.
        Returns: the InterfaceDecl with its type parameters, parent names (templated C++-shape
                 strings when a parent has arguments), parent TypeRefs carrying the base name and
                 the arguments in `params` (gh #220), and method signatures. A GroupDecl with no
                 members when the interface has no methods and E6001 is answered B.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E6090 for IMPLEMENTS on an interface, fatal, so the build fails; it carries no
                 fix-it, deliberately (Brian, 2026-09-15). E6001 for an interface with no methods,
                 reported with stop_compilation set, so fatal; when an answer is replayed or
                 prompted, B yields the empty GroupDecl and any other answer exits with status 1; a
                 SyntaxError with no CES engine. W10038 for a single-method interface and W10026 for
                 a non-PascalCase name, neither in headers mode.
        """
        _iface_doc = getattr(self.peek(), "doc_comment", "")
        iface_tok = self.expect(TK.KEYWORD, "INTERFACE")
        name = self._expect_type_name()
        # DEMAGIC C1: capture this interface's own type parameters
        # (e.g. `INTERFACE Iterator[T]` → ["T"]).
        type_params = self._consume_optional_generic_tail()
        # Optional parent interface: `INTERFACE X EXTENDS Y { ... }` (or `Y[T]`).
        # The parent name may be module-qualified via `_parse_qualified_name`.
        # `_consume_parent_generic_args` renders the parent as a templated
        # C++-shape string when a generic tail is present (e.g. `Iterator<T>`).
        # ONE OR MORE parent interfaces, comma-separated (Constitution
        # I.K.ii(a)). The comma is the separator rather than `AND`: `AND` keeps
        # its meaning in the TEMPLATE qualifier grammar (I.K.ix, where comma
        # reads as *or* and a parenthesised `AND` group requires every atom),
        # and a supertype list has no *or* reading to disambiguate — every
        # parent is extended, always. One keyword, one meaning.
        extends: list[str] = []
        extends_refs: list = []
        extends_args: list[list[str]] = []
        if self.peek().kind == TK.KEYWORD and self.peek().value == "EXTENDS":
            self.advance()
            while True:
                _sup_tok = self.peek()
                _base = self._parse_qualified_name()
                _full, _args, _arg_refs = self._parent_generic_args(_base)
                extends.append(_full)
                extends_args.append(_args)
                # The ref carries the BASE name, never the templated string —
                # same rule as `parse_class`: a TypeRef named `Equatable<T>` is
                # not a type this compiler can resolve, and these refs are
                # reachable from the program-wide TypeRef validator. The
                # arguments ride in `params` (gh #220). A `mod::` qualifier is
                # split onto `namespace` by the same helper `parse_class` uses,
                # so a class's and an interface's parent refs have one shape.
                extends_refs.append(self.spanned(_supertype_ref(_base, _arg_refs), _sup_tok))
                if self.peek().kind != TK.COMMA:
                    break
                self.advance()
        # An INTERFACE composes with EXTENDS and nothing else: it declares a
        # contract, so it has nothing to implement. E6090.
        if ces._ces and self.peek().kind == TK.KEYWORD and self.peek().value == "IMPLEMENTS":
            _impl_tok = self.peek()
            # NO FIX-IT, deliberately (Brian, 2026-09-15).
            #
            # An earlier revision offered `replace_token(IMPLEMENTS → EXTENDS)`,
            # copying the E6019 pattern above (an ENUM cannot EXTENDS but can
            # IMPLEMENTS, so that site swaps the keyword the other way). The
            # precedent does not transfer, and the reason is worth keeping:
            #
            # E6019's own comment justifies its swap by arguing that a wrong
            # guess "surfaces THAT as its own diagnostic" — swap the keyword on
            # an ENUM and, if the developer meant something else, the resulting
            # program fails somewhere else. That safety net does not exist here.
            # `INTERFACE Readable IMPLEMENTS Tallyable` rewritten to
            # `INTERFACE Readable EXTENDS Tallyable` COMPILES CLEAN (measured).
            # So if the developer actually meant `CLASS Readable IMPLEMENTS
            # Tallyable` — a plausible slip, since IMPLEMENTS is the class
            # keyword — the edit silently produces a different, valid program.
            #
            # And the two keywords are not spellings of one relationship.
            # EXTENDS on an interface composes contracts; IMPLEMENTS on a class
            # promises bodies. Choosing between them is a DESIGN decision, and
            # `fixable=True` licenses an editor to make it unattended. The
            # catalog's `Corrected:` line teaches the shape; the developer
            # decides which relationship they meant.
            _merge = bool(extends)
            ces._ces.report_fatal(
                6090,
                self.source_file,
                _impl_tok.line,
                getattr(_impl_tok, "col", 0),
                at=_impl_tok,
                detail=(
                    f"INTERFACE {name!r} declares `IMPLEMENTS` — an interface "
                    f"is a contract and implements nothing. "
                    + (
                        f"Fold the name(s) into the existing `EXTENDS "
                        f"{', '.join(extends)}` clause as a comma-separated "
                        f"list."
                        if _merge
                        else "Compose contracts with `EXTENDS`, comma-separated."
                    )
                ),
            )
        self.expect(TK.LBRACE)
        methods: list[MethodSig] = []
        while self.peek().kind != TK.RBRACE:
            methods.append(self.parse_method_sig())
        self.expect(TK.RBRACE)
        if not methods:
            ln = self.tokens[self.pos - 1].line
            if ces._ces:
                resp = ces._ces.report_error(6001, self.source_file, ln, 0)
                if resp == "B":
                    return GroupDecl(name, [], doc_comment=_iface_doc)  # type: ignore[return-value]  # treat as empty GROUP; parser continues
                # A or X: stop
                sys.exit(1)
            raise SyntaxError(
                f"INTERFACE '{name}' has no methods — use GROUP to declare a type classifier with no methods"
            )
        if ces._ces and not self.headers_mode and len(methods) == 1:
            ces._ces.report_warning(
                10038,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        # 10026: type name not PascalCase.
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
        return InterfaceDecl(
            name,
            methods,
            extends=extends,
            extends_refs=extends_refs,
            extends_args=extends_args,
            type_params=type_params,
            doc_comment=_iface_doc,
            line=iface_tok.line,
            source_file=self.source_file,
        )

    def parse_group(self) -> GroupDecl:
        """Does:    parses `GROUP Name { Member, mod::Member, ... }`, keeping each member's bare
                 name, its `mod::` qualifier and where its name sits (#14).
        When:    parse_program, for a top-level GROUP; parse_struct, for a nested GROUP.
        Expects: nothing; the cursor is at GROUP.
        Returns: the GroupDecl with members, member_namespaces (None for an unqualified member) and
                 member_spans as (line, col).
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E6002 for a GROUP with no members, fatal, so the build fails (a SyntaxError with no
                 CES engine). W10043 for a single-member group and W10026 for a non-PascalCase name,
                 neither in headers mode.
        """
        _group_doc = getattr(self.peek(), "doc_comment", "")
        group_tok = self.peek()
        self.expect(TK.KEYWORD, "GROUP")
        name = self._expect_type_name()
        self.expect(TK.LBRACE)
        members: list[str] = []
        # #14 — record where each member NAME sits, so a membership diagnostic
        # can point at the offending member rather than at the group. Captured
        # before `_parse_member_name` advances past it; a qualified `mod::Type`
        # anchors on its first token, which is where the reader looks.
        member_spans: list[tuple[int, int]] = []
        # Each member's `mod::` qualifier, parallel to `members`, which hold the
        # bare names (Phase 8 step 4: the qualifier is stored apart).
        member_namespaces: list[str | None] = []
        while self.peek().kind != TK.RBRACE:
            m_tok = self.peek()
            member_namespace, _separator, member = self._parse_member_name().rpartition("::")
            members.append(member)
            member_namespaces.append(member_namespace or None)
            member_spans.append((m_tok.line, getattr(m_tok, "col", 0) or 0))
            if self.peek().kind == TK.COMMA:
                self.advance()
        self.expect(TK.RBRACE)
        if not members:
            # 6002: GROUP must declare at least one member type.
            if ces._ces:
                ces._ces.report_fatal(
                    6002,
                    self.source_file,
                    self.tokens[self.pos - 1].line,
                    0,
                    at=self.tokens[self.pos - 1],
                )
            raise SyntaxError(f"GROUP '{name}' has no members — at least one type is required")
        if ces._ces and not self.headers_mode and len(members) == 1:
            ces._ces.report_warning(
                10043,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        # 10026: type name not PascalCase.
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
        return GroupDecl(
            name,
            members,
            doc_comment=_group_doc,
            line=group_tok.line,
            col=getattr(group_tok, "col", 0) or 0,
            source_file=self.source_file,
            member_namespaces=member_namespaces,
            member_spans=member_spans,
        )

    def parse_conversions_decl(self) -> "ClassDecl":
        """Does:    parses `CONVERSIONS Name { ... }` (V1 Part F piece 4), a typeless registry of
                 `OPERATOR AS/INTO` conversion operators whose body also admits PRIVATE or plain
                 METHOD helpers and CONSTANT fields (admitted 2026-09-08, Brian).
        When:    parse_program, for a top-level CONVERSIONS block.
        Expects: nothing; the cursor is at CONVERSIONS.
        Returns: a ClassDecl of class_kind NAMESPACE, the same shape parse_namespace_decl returns,
                 with the operators on `operators`, the helpers as `methods` and the constants as
                 `fields`.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E1154 for any other member and for a block with no operators, fatal, so the build
                 fails (a SyntaxError with no CES engine). W10026 for a non-PascalCase name, not in
                 headers mode.
        """
        _conv_doc = getattr(self.peek(), "doc_comment", "")
        conv_tok = self.peek()
        self.expect(TK.KEYWORD, "CONVERSIONS")
        name = self._expect_type_name()
        self.expect(TK.LBRACE)
        operators: list = []
        helpers: list = []
        constants: list = []
        while self.peek().kind != TK.RBRACE:
            token = self.peek()
            if token.kind == TK.KEYWORD and token.value == "OPERATOR":
                operators.append(self.parse_conversion_op())
            elif token.kind == TK.KEYWORD and token.value == "CONSTANT":
                # A CONSTANT field — the same `CONSTANT <type> <NAME> = <literal>`
                # a NAMESPACE admits (I.K.ii.d), and for the same reason: the
                # host is a stateless free-function namespace, and a named,
                # typed constant lets an operator body read `INT8_MIN` rather
                # than `-128`. Admitted 2026-09-08 (Brian) so the conversion
                # hosts carry no bare literals in their bodies.
                constants.append(self.parse_field_decl())
            elif token.kind == TK.KEYWORD and token.value in ("PRIVATE", "METHOD"):
                # Shared helper used by the operators (e.g. a digit-building
                # routine reused by several `INTO String` operators). Lowered to
                # a namespace-internal free function. PRIVATE is the idiom (the
                # helper is not part of the conversion surface); plain METHOD is
                # accepted too. The host is stateless, so a helper carries no
                # `this`.
                helpers.append(self.parse_method())
            else:
                if ces._ces:
                    ces._ces.report_fatal(
                        1154,
                        self.source_file,
                        token.line,
                        getattr(token, "col", 0),
                        situation="wrong_member",
                        at=token,
                    )
                raise SyntaxError(
                    f"Line {token.line}: a CONVERSIONS body admits only "
                    f"`OPERATOR AS/INTO (FROM ...) RETURNS ...` operators, "
                    f"`PRIVATE METHOD ...` shared helpers and `CONSTANT` fields, got {token.value!r}."
                )
        self.expect(TK.RBRACE)
        if not operators:
            if ces._ces:
                ces._ces.report_fatal(
                    1154,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    situation="empty",
                    at=self.peek(),
                )
            raise SyntaxError(
                f"CONVERSIONS '{name}' has no operators — declare at least one "
                f"`OPERATOR AS/INTO (FROM ...) RETURNS ...`."
            )
        # 10026: type name not PascalCase.
        if (
            ces._ces
            and not self.headers_mode
            and not (name and name[0].isupper() and "_" not in name)
        ):
            ces._ces.report_warning(10026, self.source_file, conv_tok.line, 0, at=conv_tok)
        # A CONVERSIONS host IS a NAMESPACE — a stateless free-function host that
        # lowers to a C++ `namespace`. It is returned as the SAME ClassDecl shape
        # `parse_namespace_decl` returns, with the operators carried alongside; the
        # PRIVATE helpers are its `methods`, so the analyzer walks them like any
        # namespace's. Previously this was a `ConversionsDecl` the analyzer never
        # saw at all, which is why an implicit-self sibling call inside an operator
        # body had nothing to resolve against.
        return ClassDecl(
            name=name,
            extends=None,
            fields=constants,
            init=None,
            methods=helpers,
            class_kind=ClassKind.NAMESPACE,
            operators=operators,
            line=conv_tok.line,
            source_file=self.source_file,
            doc_comment=_conv_doc,
        )

    def parse_namespace_decl(self) -> "ClassDecl":
        """Does:    parses `NAMESPACE Name { ... }`, a stateless free-function host whose body
                 admits methods (MODIFY too, which namespace_diagnostics rejects as E1108),
                 TEMPLATE-led generic methods, `FOREIGN BIND CONSTANT` members, CONSTANT and other
                 fields (a variable field is rejected by namespace_diagnostics as E1107), and
                 PRIVATE nested ENUMs and STRUCTs.
        When:    parse_program, for NAMESPACE and INTERNAL NAMESPACE.
        Expects: nothing; the cursor is at NAMESPACE (parse_program consumes an INTERNAL first).
        Returns: a ClassDecl of class_kind NAMESPACE, spanned from NAMESPACE, with methods, fields
                 (each FOREIGN BIND CONSTANT as a constant FieldDecl marked is_foreign_bind) and
                 nested_decls.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E1155 for INIT or CLEANUP, for any other member, and for a namespace with neither a
                 method nor a field; each is fatal, so the build fails (a SyntaxError with no CES
                 engine). W10026 for a non-PascalCase name, not in headers mode.

        The analyzer resolves a static `Name` call with no instance; the emitter lowers the host to
        a C++ `namespace Name { inline ... }` and calls to `Name::m(args)`.
        """
        _ns_doc = getattr(self.peek(), "doc_comment", "")
        ns_tok = self.peek()
        self.expect(TK.KEYWORD, "NAMESPACE")
        name = self._expect_type_name()
        self.expect(TK.LBRACE)
        methods: list = []
        fields: list = []
        nested_decls: list = []
        while self.peek().kind != TK.RBRACE:
            t = self.peek()
            if t.kind == TK.KEYWORD and t.value == "FOREIGN":
                # `FOREIGN BIND CONSTANT <type> <NAME>` inside a NAMESPACE: the
                # C macro is read once into `_ev_fbc_<NAME>` exactly as a
                # top-of-file bind is, and the namespace supplies the
                # qualification (`NumericLimits.INT8_MIN`). Only the CONSTANT
                # form is admitted here; a bound FUNCTION stays top-of-file.
                bound = self.parse_foreign_constant_decl()
                fields.append(
                    FieldDecl(
                        type=bound.type,
                        name=bound.name,
                        is_constant=True,
                        is_foreign_bind=True,
                        line=bound.line,
                        source_file=self.source_file,
                        doc_comment=bound.doc_comment,
                    )
                )
            elif t.kind == TK.KEYWORD and t.value in (
                "METHOD",
                "MODIFY",
                "AUTO",
                "OVERRIDE",
                "FINAL",
                "DEPRECATED",
            ):
                # MODIFY here is accepted by the parser; namespace_diagnostics
                # rejects it as E1108 (a NAMESPACE has no instance state).
                methods.append(self.parse_method())
            elif t.kind == TK.KEYWORD and t.value == "TEMPLATE":
                # 3C.0 (#84): a generic METHOD — `TEMPLATE: GIVEN ...:` above it.
                # This is the `Codec.parse[T]` facade's declaration form.
                methods.append(self._parse_generic_method(t))
            elif t.kind == TK.KEYWORD and t.value in ("INIT", "CLEANUP"):
                if ces._ces:
                    ces._ces.report_fatal(
                        1155,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        situation="has_lifecycle",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: a NAMESPACE is stateless — no {t.value} "
                    f"(no instance to construct or tear down)."
                )
            elif t.kind == TK.KEYWORD and t.value in (
                "PRIVATE",
                "PROTECTED",
                "INTERNAL",
                "CONSTANT",
                "MUTABLE",
                "REFERENCE",
                "SHARED",
            ):
                # Peek past the modifier chain to dispatch method vs nested type
                # vs field (mirrors the CLASS-body dispatch).
                look_i = 1
                while True:
                    nxt = self.peek_ahead(look_i)
                    if nxt.kind == TK.KEYWORD and nxt.value in (
                        "PRIVATE",
                        "PROTECTED",
                        "INTERNAL",
                        "OVERRIDE",
                        "FINAL",
                        "DEPRECATED",
                        "MODIFY",
                        "REFERENCE",
                        "MUTABLE",
                        "SHARED",
                        "CONSTANT",
                    ):
                        look_i += 1
                        continue
                    break
                if nxt.kind == TK.KEYWORD and nxt.value == "METHOD":
                    methods.append(self.parse_method())
                elif (
                    nxt.kind == TK.KEYWORD
                    and nxt.value in ("ENUM", "STRUCT")
                    and t.value == "PRIVATE"
                ):
                    self.advance()  # consume PRIVATE
                    nested_decls.append(
                        self.parse_enum() if nxt.value == "ENUM" else self.parse_struct()
                    )
                else:
                    # A field declaration. A NAMESPACE admits only CONSTANT data;
                    # a variable field is parsed here and rejected by
                    # namespace_diagnostics as E1107 (located, with a fix-it).
                    fields.append(self.parse_field_decl())
            elif t.kind == TK.IDENT:
                fields.append(self.parse_field_decl())
            else:
                if ces._ces:
                    ces._ces.report_fatal(
                        1155,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        situation="wrong_member",
                        at=t,
                    )
                raise SyntaxError(
                    f"Line {t.line}: unexpected NAMESPACE member {t.value!r} — "
                    f"a NAMESPACE admits METHOD / PRIVATE METHOD, CONSTANT data "
                    f"fields, and PRIVATE nested ENUM/STRUCT declarations."
                )
        self.expect(TK.RBRACE)
        if not methods and not fields:
            if ces._ces:
                ces._ces.report_fatal(
                    1155,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    situation="empty",
                    at=self.peek(),
                )
            raise SyntaxError(
                f"NAMESPACE '{name}' is empty — declare at least one `METHOD ...` "
                f"or CONSTANT data field."
            )
        # 10026: type name not PascalCase.
        if (
            ces._ces
            and not self.headers_mode
            and not (name and name[0].isupper() and "_" not in name)
        ):
            ces._ces.report_warning(10026, self.source_file, ns_tok.line, 0, at=ns_tok)
        # Spanned, as `parse_class` is: the END line is what publishing a namespace
        # whole reads (§11: a generic method's body travels to its consumers).
        return self.spanned(
            ClassDecl(
                name=name,
                extends=None,
                fields=fields,
                init=None,
                methods=methods,
                class_kind=ClassKind.NAMESPACE,
                nested_decls=nested_decls,
                line=ns_tok.line,
                source_file=self.source_file,
                doc_comment=_ns_doc,
            ),
            ns_tok,
        )

    def parse_conversion_op(self) -> "ConversionOp":
        """Does:    parses one `OPERATOR AS|INTO (FROM <param>) RETURNS <type-or-pipe> { body }`:
                 `AS` is lossy, `INTO` lossless (the loss axis); the fallibility axis comes from the
                 RETURNS shape.
        When:    parse_conversions_decl; _parse_class_body, for an OPERATOR in a class body.
        Expects: nothing; the cursor is at OPERATOR.
        Returns: the ConversionOp, spanned from OPERATOR; its body is empty in headers mode, where
                 the operator is declaration-only.
        Mutates: self: consumes the operator.
        Fails:   never quietly.
        Errors:  E1154 when neither AS nor INTO follows OPERATOR, fatal, so the build fails (a
                 SyntaxError with no CES engine). _parse_returns' and parse_block's diagnostics
                 propagate.
        """
        _op_doc = getattr(self.peek(), "doc_comment", "")
        op_tok = self.peek()
        self.expect(TK.KEYWORD, "OPERATOR")
        kind_tok = self.peek()
        if kind_tok.kind == TK.KEYWORD and kind_tok.value in ("AS", "INTO"):
            kind = kind_tok.value
            self.advance()
        else:
            if ces._ces:
                ces._ces.report_fatal(
                    1154,
                    self.source_file,
                    kind_tok.line,
                    getattr(kind_tok, "col", 0),
                    situation="needs_as_into",
                    at=kind_tok,
                )
            raise SyntaxError(
                f"Line {kind_tok.line}: expected AS or INTO after OPERATOR, got {kind_tok.value!r}."
            )
        self.expect(TK.LPAREN)
        self.expect(TK.KEYWORD, "FROM")
        from_param = self.parse_param()
        self.expect(TK.RPAREN)
        self.expect(TK.KEYWORD, "RETURNS")
        (return_type, return_name, extra_returns, ret_is_ref, ret_is_mut_ref, ret_is_pipe) = (
            self._parse_returns()
        )
        # In headers mode (.headers re-parse) the operator is declaration-only —
        # no body, exactly like methods. The registry needs only the signature.
        if self.headers_mode:
            body = []
        else:
            body = self.parse_block(scope_kind="conversion operator body")
        return self.spanned(
            ConversionOp(
                kind,
                from_param,
                return_type,
                return_name,
                body,
                extra_returns=extra_returns,
                returns_is_reference=ret_is_ref,
                returns_is_mutable_reference=ret_is_mut_ref,
                return_is_pipe=ret_is_pipe,
                line=op_tok.line,
                source_file=self.source_file,
                doc_comment=_op_doc,
            ),
            op_tok,
        )

    def _consume_reference_prefix(
        self, allow_reference: bool, *, position: str
    ) -> tuple[bool, bool]:
        """Does:    consumes an optional `REFERENCE` or `MUTABLE REFERENCE` prefix.
        When:    _parse_returns, its only caller, before the bare return type and before each
                 parenthesised slot.
        Expects: allow_reference: False for FOREIGN callers, which forbid any reference prefix at
                 the C boundary. position: a short label ("return types", "field type") used only in
                 the no-CES error text.
        Returns: (is_reference, is_mutable_reference); (False, False) with no prefix. The two are
                 never both True: MUTABLE REFERENCE gives (False, True), REFERENCE (True, False).
        Mutates: self: consumes the prefix when present.
        Fails:   returns (False, False) and consumes nothing when no prefix is at the cursor.
        Errors:  E1142 for MUTABLE not followed by REFERENCE; E1143 for either prefix when
                 allow_reference is False. Each is fatal, so the build fails (a SyntaxError with no
                 CES engine).
        """
        # MUTABLE must always be immediately followed by REFERENCE.
        if self.peek().kind == TK.KEYWORD and self.peek().value == "MUTABLE":
            mut_tok = self.peek()
            next_tok = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else None
            if next_tok is None or next_tok.kind != TK.KEYWORD or next_tok.value != "REFERENCE":
                if ces._ces:
                    ces._ces.report_fatal(
                        1142, self.source_file, mut_tok.line, getattr(mut_tok, "col", 0), at=mut_tok
                    )
                raise SyntaxError(
                    f"Line {mut_tok.line}: MUTABLE must be followed by "
                    f"REFERENCE — write `MUTABLE REFERENCE T`. MUTABLE is "
                    f"not a standalone qualifier. See ENVZN_CONSTITUTION.md "
                    f"§Memory Model."
                )
            if not allow_reference:
                if ces._ces:
                    ces._ces.report_fatal(
                        1143,
                        self.source_file,
                        mut_tok.line,
                        getattr(mut_tok, "col", 0),
                        situation="on_foreign",
                        at=mut_tok,
                    )
                raise SyntaxError(
                    f"Line {mut_tok.line}: MUTABLE REFERENCE may not appear "
                    f"on FOREIGN {position} — references are compile-time-"
                    f"validated language constructs, not C-level pointer "
                    f"conventions."
                )
            self.advance()  # MUTABLE
            self.advance()  # REFERENCE
            return False, True
        if self.peek().kind == TK.KEYWORD and self.peek().value == "REFERENCE":
            ref_tok = self.peek()
            if not allow_reference:
                if ces._ces:
                    ces._ces.report_fatal(
                        1143,
                        self.source_file,
                        ref_tok.line,
                        getattr(ref_tok, "col", 0),
                        situation="on_foreign",
                        at=ref_tok,
                    )
                raise SyntaxError(
                    f"Line {ref_tok.line}: REFERENCE may not appear on "
                    f"FOREIGN {position} — REFERENCE is a compile-time-"
                    f"validated language reference, not a C-level pointer "
                    f"convention. See ENVZN_CONSTITUTION.md §Memory Model "
                    f"> REFERENCE."
                )
            self.advance()
            return True, False
        return False, False

    def _check_reference_optionality(
        self, is_reference: bool, is_mutable_reference: bool, type_ref: "TypeRef", tok
    ) -> None:
        """Does:    rejects an optional marker on a REFERENCE or MUTABLE REFERENCE type (E1114).
        When:    _parse_returns, for each return slot; the param parser in decl_method.py and the
                 field parser in decl_class.py.
        Expects: is_reference, is_mutable_reference: the prefix flags. type_ref: the parsed type.
                 tok: the type's first token, for the location.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when neither flag is set, in headers mode (the source module enforced
                 its own rule), and when the type is not optional.
        Errors:  E1114 when a reference type arrives with `is_optional` set, fatal, so the build
                 fails (a SyntaxError with no CES engine).

        The `?` optional suffix was removed from Envzn (E1031), so a reference can no longer
        be marked optional in source — the reference checker proves every reference valid at
        every read. This guard remains as defense-in-depth.

        The former 1.x rule "every REFERENCE must be `REFERENCE T?`" (E1110) was retired
        2026-05-15 with the `?` suffix — a rule that *required* `?` became unsatisfiable once
        `?` was banned, and references are no longer version-gated for optionality.
        """
        if not (is_reference or is_mutable_reference):
            return
        if self.headers_mode:
            return
        if type_ref.is_optional:
            if ces._ces:
                ces._ces.report_fatal(
                    1114, self.source_file, tok.line, getattr(tok, "col", 0), at=tok
                )
            raise SyntaxError(
                f"Line {tok.line}: REFERENCE may not be optional — the `?` "
                f"suffix was removed; fallible references use the pipe-return "
                f"form `RETURNS (REFERENCE T t | STATUS s)`. See E1114."
            )

    def _parse_returns(
        self, allow_reference: bool = True
    ) -> tuple["TypeRef", str, list["Param"], bool, bool, bool]:
        """Does:    parses a RETURNS clause (Bug #8), after the keyword has been consumed.
        When:    _parse_method_unspanned, _parse_method_sig_unspanned, parse_conversion_op and
                 _parse_foreign_decl_unspanned (allow_reference only for a generic FOREIGN BIND).
        Expects: allow_reference: False for FOREIGN declarations, whose C boundary cannot validate a
                 reference.
        Returns: (return_type, return_name, extra_returns, returns_is_reference,
                 returns_is_mutable_reference, return_is_pipe): `void` with no name for VOID; a bare
                 type with name "" and no extras for the unparenthesised form; for the parenthesised
                 form the first slot's type and label, the other slots as Params, the first slot's
                 reference flags, and return_is_pipe True when a `|` was seen. Every slot's
                 reference flags are mirrored onto its TypeRef.
        Mutates: self: consumes the clause.
        Fails:   never quietly.
        Errors:  E1143 for REFERENCE VOID; E1152 for `RETURNS T1, T2` without parentheses or a
                 parenthesised slot without a label; E1015 for `RETURNS ()`; E1153 for a second `|`,
                 a separator after the STATUS slot, a non-STATUS slot after `|`, or a STATUS before
                 `|`. Each is fatal, so the build fails (a SyntaxError with no CES engine).
                 _consume_reference_prefix's, _check_reference_optionality's and
                 _reject_fixed_dims_at_position's diagnostics propagate.

        Accepted shapes:
          RETURNS VOID                                       → void
          RETURNS <typeref>                                  → bare
          RETURNS REFERENCE <typeref>                        → bare reference (Bug #33)
          RETURNS MUTABLE REFERENCE <typeref>                → bare mutable reference (V2)
          RETURNS (<typeref> <ident>)                        → single labeled
          RETURNS (<typeref> <ident>, <typeref> <ident>, …)  → multi labeled
          RETURNS (<typeref> <ident>, … | STATUS <ident>)    → pipe: success tuple or STATUS

        Phase 1e: the parenthesised form accepts `,` or `|` as the per-slot separator. The `|`
        appears at most once, is the last separator, and is followed by the STATUS slot. A
        comma tuple carrying a STATUS, `RETURNS (int32 pos, STATUS s)`, is legal (Brian's
        ruling, I.M.i (b)): its E1140 check is commented out as a DEAD-CANDIDATE.
        """
        is_reference = False
        is_mutable_reference = False
        # Pre-LPAREN prefix applies only to the bare-type form. For the
        # parenthesized multi-return form, the prefix is consumed per
        # position inside the loop below.
        if self.peek().kind == TK.KEYWORD and self.peek().value in ("REFERENCE", "MUTABLE"):
            # For REFERENCE, the legacy rule was: don't consume if the very
            # next token is LPAREN (so the parenthesized handler picks it up
            # per position). MUTABLE is always pre-LPAREN-only — MUTABLE
            # before LPAREN would be a parse error anyway.
            if self.peek().value == "REFERENCE":
                if self.tokens[self.pos + 1].kind != TK.LPAREN:
                    is_reference, is_mutable_reference = self._consume_reference_prefix(
                        allow_reference, position="return types"
                    )
            else:
                is_reference, is_mutable_reference = self._consume_reference_prefix(
                    allow_reference, position="return types"
                )
        # RETURNS VOID — explicit void.
        if self.peek().kind == TK.KEYWORD and self.peek().value == "VOID":
            if is_reference or is_mutable_reference:
                tok = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1143,
                        self.source_file,
                        tok.line,
                        getattr(tok, "col", 0),
                        situation="on_void_return",
                        at=tok,
                    )
                raise SyntaxError(
                    f"Line {tok.line}: REFERENCE VOID is not a valid return "
                    f"type — drop the reference prefix."
                )
            self.advance()
            return TypeRef("void"), "", [], False, False, False
        # Bare-type single-value form: RETURNS [[MUTABLE] REFERENCE] <typeref>
        if self.peek().kind != TK.LPAREN:
            ret_tok = self.peek()
            return_type = self.parse_typeref()
            self._reject_fixed_dims_at_position(return_type, "return type", ret_tok)
            # Reject `RETURNS T1, T2` (multi without parens).
            if self.peek().kind == TK.COMMA:
                comma_tok = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1152,
                        self.source_file,
                        comma_tok.line,
                        getattr(comma_tok, "col", 0),
                        situation="needs_parens",
                        at=comma_tok,
                    )
                raise SyntaxError(
                    f"Line {comma_tok.line}: multi-value RETURNS must be parenthesized "
                    f"and every type needs a label — `RETURNS (T1 a, T2 b)`."
                )
            # Phase 1f: version-gated REFERENCE optionality. 1.x requires
            # `?` (E1110); 2.0 rejects `?` and steers to pipe-return (E1114).
            self._check_reference_optionality(
                is_reference, is_mutable_reference, return_type, ret_tok
            )
            # Mirror the reference flag onto the TypeRef itself so downstream
            # passes that read the TypeRef can see it without consulting
            # the MethodDecl flag.
            if is_reference:
                return_type.is_reference = True
            if is_mutable_reference:
                return_type.is_mutable_reference = True
            return return_type, "", [], is_reference, is_mutable_reference, False
        # Parenthesized form. Bug #33 extension: each position may carry
        # an optional REFERENCE prefix. The first position's flags go back
        # as `is_reference` / `is_mutable_reference`; each extra position's
        # flags are recorded on its Param wrapper.
        self.advance()  # consume LPAREN
        # 1015: empty RETURNS () not allowed.
        if ces._ces and self.peek().kind == TK.RPAREN:
            ces._ces.report_fatal(
                1015,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        first_pos_is_reference, first_pos_is_mutable = self._consume_reference_prefix(
            allow_reference, position="return types"
        )
        ret_tok = self.peek()
        return_type = self.parse_typeref()
        self._reject_fixed_dims_at_position(return_type, "return type", ret_tok)
        self._check_reference_optionality(
            first_pos_is_reference, first_pos_is_mutable, return_type, ret_tok
        )
        if first_pos_is_reference:
            return_type.is_reference = True
        if first_pos_is_mutable:
            return_type.is_mutable_reference = True
        if self.peek().kind != TK.IDENT:
            # Bug #8: RETURNS (<typeref>) without a label is rejected.
            tok = self.peek()
            if ces._ces:
                ces._ces.report_fatal(
                    1152,
                    self.source_file,
                    tok.line,
                    getattr(tok, "col", 0),
                    situation="single_unlabelled",
                    at=tok,
                )
            raise SyntaxError(
                f"Line {tok.line}: parenthesized RETURNS requires a label — "
                f"use `RETURNS <typeref>` (no parens) for an unlabeled single return, "
                f"or `RETURNS (<typeref> <name>)` for a labeled return."
            )
        return_name = self.advance().value
        extra_returns: list[Param] = []
        return_is_pipe = False
        pipe_seen = False
        # Multi-value pipe-XOR: a RETURNS clause is either a success
        # tuple (all slots comma-separated, every slot populated) OR a
        # success tuple `|` a single STATUS slot (pipe-XOR — exactly one
        # side populated). The `|` appears at most once and is the last
        # separator; STATUS is never a comma-member.
        while self.peek().kind in (TK.COMMA, TK.PIPE):
            sep_tok = self.peek()
            if sep_tok.kind == TK.PIPE:
                if pipe_seen:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1153,
                            self.source_file,
                            sep_tok.line,
                            getattr(sep_tok, "col", 0),
                            situation="multiple_pipes",
                            at=sep_tok,
                        )
                    raise SyntaxError(
                        f"Line {sep_tok.line}: a RETURNS clause may contain at "
                        f"most one `|` — the success tuple on the left, the "
                        f"STATUS on the right."
                    )
                pipe_seen = True
                return_is_pipe = True
            elif pipe_seen:
                if ces._ces:
                    ces._ces.report_fatal(
                        1153,
                        self.source_file,
                        sep_tok.line,
                        getattr(sep_tok, "col", 0),
                        situation="after_status",
                        at=sep_tok,
                    )
                raise SyntaxError(
                    f"Line {sep_tok.line}: nothing may follow the STATUS slot "
                    f"— `|` is the last separator in a RETURNS clause."
                )
            self.advance()
            extra_is_reference, extra_is_mutable = self._consume_reference_prefix(
                allow_reference, position="return types"
            )
            extra_tok = self.peek()
            extra_type = self.parse_typeref()
            self._reject_fixed_dims_at_position(extra_type, "return type", extra_tok)
            self._check_reference_optionality(
                extra_is_reference, extra_is_mutable, extra_type, extra_tok
            )
            if extra_is_reference:
                extra_type.is_reference = True
            if extra_is_mutable:
                extra_type.is_mutable_reference = True
            if self.peek().kind != TK.IDENT:
                tok = self.peek()
                if ces._ces:
                    ces._ces.report_fatal(
                        1152,
                        self.source_file,
                        tok.line,
                        getattr(tok, "col", 0),
                        situation="slot_unlabelled",
                        at=tok,
                    )
                raise SyntaxError(
                    f"Line {tok.line}: every type in multi-value RETURNS needs a label."
                )
            _en_tok = self.peek()  # #15 Phase 2 — the slot's name token
            extra_name = self.advance().value
            extra_returns.append(
                self.spanned(
                    Param(
                        extra_name,
                        extra_type,
                        is_reference=extra_is_reference,
                        is_mutable_reference=extra_is_mutable,
                    ),
                    _en_tok,
                )
            )
        self.expect(TK.RPAREN)
        # STATUS-placement rule: STATUS is the pipe-XOR failure slot, not
        # an ordinary return value. It is legal only as the sole slot
        # (`RETURNS (STATUS s)`) or as the slot after `|`. It may never
        # be a comma-member of a success tuple.
        _all_slots = [return_type] + [p.type for p in extra_returns]
        if return_is_pipe:
            if _all_slots[-1].name != "STATUS":
                if ces._ces:
                    ces._ces.report_fatal(
                        1153,
                        self.source_file,
                        ret_tok.line,
                        getattr(ret_tok, "col", 0),
                        situation="not_status",
                        at=ret_tok,
                    )
                raise SyntaxError(
                    f"Line {ret_tok.line}: the slot after `|` in a RETURNS clause must be a STATUS."
                )
            for _slot in _all_slots[:-1]:
                if _slot.name == "STATUS":
                    if ces._ces:
                        ces._ces.report_error(
                            1153,
                            self.source_file,
                            ret_tok.line,
                            getattr(ret_tok, "col", 0),
                            situation="status_in_tuple",
                            at=ret_tok,
                        )
                    raise SyntaxError(
                        f"Line {ret_tok.line}: STATUS may only appear as the "
                        f"slot after `|` — not as a success-tuple member."
                    )
        # DEAD-CANDIDATE 2026-11-30 — a comma return carrying a STATUS,
        # `RETURNS (int32 pos, STATUS s)`, is LEGAL (Brian's ruling: the Constitution
        # is right, I.M.i (b)): every comma slot is always populated, the STATUS
        # included, so a parser can return the position it reached together with
        # how it ended. E1140 refused that shape; remove after a clean full run.
        # elif len(_all_slots) > 1:
        #     for _slot in _all_slots:
        #         if _slot.name == "STATUS":
        #             if ces._ces:
        #                 ces._ces.report_fatal(1140, self.source_file,
        #                                       ret_tok.line, 0, at=ret_tok)
        #             raise SyntaxError(
        #                 f"Line {ret_tok.line}: STATUS may not be a comma-member "
        #                 f"of a RETURNS tuple — separate it with `|` "
        #                 f"(`RETURNS (a, b | STATUS s)`)."
        #             )
        return (
            return_type,
            return_name,
            extra_returns,
            first_pos_is_reference,
            first_pos_is_mutable,
            return_is_pipe,
        )

    def parse_method_sig(self):
        """Does:    parses an interface method signature through _parse_method_sig_unspanned and
                 spans the result from its first token: the span-stamping wrapper (#15 Phase 2).
        When:    _parse_interface_unspanned, once per signature in the body.
        Expects: nothing; the cursor is at MODIFY or METHOD.
        Returns: the MethodSig, spanned.
        Mutates: self: consumes the signature; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_method_sig_unspanned's diagnostics propagate.
        """
        _start = self.peek()
        _node = self._parse_method_sig_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_method_sig_unspanned(self) -> MethodSig:
        """Does:    parses `[MODIFY] METHOD name(params) [RETURNS ...]`, an interface method
                 signature with no body; MODIFY marks the contract for the concrete implementations.
        When:    parse_method_sig.
        Expects: nothing; the cursor is at MODIFY or METHOD.
        Returns: the MethodSig; with no RETURNS, a `void` return with no name.
        Mutates: self: consumes the signature.
        Fails:   never quietly.
        Errors:  E1011 when `(` does not follow the name; E1018 for a trailing comma in the
                 parameter list; E6021 when a body `{` follows. Each is fatal, so the build fails.
                 parse_param's and _parse_returns' diagnostics and expect's SyntaxError propagate.
        """
        # MODIFY allowed on interface method declarations: marks the contract
        # for concrete implementations.
        _sig_doc = getattr(self.peek(), "doc_comment", "")
        is_modify = False
        if self.peek().kind == TK.KEYWORD and self.peek().value == "MODIFY":
            self.advance()
            is_modify = True
        self.expect(TK.KEYWORD, "METHOD")
        name = self.expect(TK.IDENT).value
        # 1011: invalid method signature — METHOD name without `(`.
        if ces._ces and self.peek().kind != TK.LPAREN:
            ces._ces.report_fatal(
                1011,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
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
        else:
            return_type = TypeRef("void")
            return_name = ""
            extra_returns = []
            returns_is_reference = False
            returns_is_mutable_reference = False
            return_is_pipe = False
        # 6021: interface method may not have a body.
        if ces._ces and self.peek().kind == TK.LBRACE:
            ces._ces.report_fatal(
                6021,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        return MethodSig(
            name,
            params,
            return_type,
            return_name,
            extra_returns,
            returns_is_reference=returns_is_reference,
            returns_is_mutable_reference=returns_is_mutable_reference,
            return_is_pipe=return_is_pipe,
            is_modify=is_modify,
            doc_comment=_sig_doc,
        )

    def parse_foreign_decl(self):
        """Does:    parses a FOREIGN declaration through _parse_foreign_decl_unspanned and spans the
                 result from its first token: the span-stamping wrapper (#15 Phase 2).
        When:    parse_program, for a top-level FOREIGN and for one below a TEMPLATE line.
        Expects: nothing; the cursor is at FOREIGN.
        Returns: the ForeignDecl, spanned.
        Mutates: self: consumes the declaration; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; _parse_foreign_decl_unspanned's diagnostics propagate.
        """
        _start = self.peek()
        _node = self._parse_foreign_decl_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _refuse_foreign_after_alias(self, t, aliases) -> None:
        """Does:    rejects a FOREIGN or FOREIGN_TYPE declaration that follows an ALIAS: the top of
                 a file reads `MODULE`, then every FOREIGN / FOREIGN_TYPE binding, then every ALIAS,
                 then the types (I.N (d.iv)) — the native surface first, the shorthands after.
        When:    parse_program, before parsing each FOREIGN, FOREIGN_TYPE or FOREIGN-headed
                 TEMPLATE.
        Expects: t: the declaration's leading token. aliases: the file's ALIAS declarations so far.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when no ALIAS has been seen.
        Errors:  E1168, reported with stop_compilation set, so it is fatal and the build fails; a
                 SyntaxError with no CES engine.
        """
        if not aliases:
            return
        if ces._ces:
            ces._ces.report_error(
                1168,
                self.source_file,
                t.line,
                getattr(t, "col", 0),
                situation="foreign_after_alias",
                at=t,
            )
        raise SyntaxError(
            f"Line {t.line}: FOREIGN declarations must come before every ALIAS: "
            f"the top of a file reads MODULE, then FOREIGN, then ALIAS. "
            f"See ENVZN_CONSTITUTION.md I.N (d.iv)."
        )

    def _template_heads_foreign(self) -> bool:
        """Does:    tells whether the `TEMPLATE: ... :` line at the cursor is followed by FOREIGN,
                 without consuming anything.
        When:    parse_program, deciding whether a TEMPLATE line qualifies a generic FOREIGN BIND
                 (native-array-primitive-design §16) or a type declaration.
        Expects: nothing; the cursor is at TEMPLATE.
        Returns: True when the first token on a later line (or EOF) is the FOREIGN keyword; else
                 False.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        It treats the whole qualifier as the TEMPLATE token's line: it skips every token on that
        line, not only up to the closing `:`.
        """
        i = 1
        line = self.peek().line
        while True:
            tok = self.peek_ahead(i)
            if tok.kind == TK.EOF or tok.line != line:
                return tok.kind == TK.KEYWORD and tok.value == "FOREIGN"
            i += 1

    def _parse_foreign_decl_unspanned(self) -> ForeignDecl:
        """Does:    parses a §17 FOREIGN declaration: legacy `FOREIGN funcname(...) [RETURNS ...]`
                 or V1 Part E `FOREIGN BIND name[T...](...) RETURNS T [SETS_ERRNO(<lit>)]
                 [CALLED_BY_EMITTER] [$* | $(<freer>)]`, the trailing markers in any order, each
                 once.
        When:    parse_foreign_decl.
        Expects: nothing; the cursor is at FOREIGN.
        Returns: the ForeignDecl: params; for a generic bind its type parameters and its
                 compiler-filled `LAYOUT OF T` / `ELEMENT OF T` facts with their positions; the
                 return shape (void without RETURNS); the SETS_ERRNO sentinel; owned_return ("free"
                 for `$*`, the freer's name for `$(name)`, else None); called_by_emitter.
        Mutates: self: consumes the declaration; sets `_foreign_bind_admits_reference` around each
                 parameter and resets it to False after, also on an error.
        Fails:   never quietly.
        Errors:  E1018 for a trailing comma in the parameter list, fatal. E1169 for
                 CALLED_BY_EMITTER, SETS_ERRNO or an owned-return marker on a non-BIND FOREIGN, and
                 E1170 (with a delete fix-it) for a duplicated one, each reported with
                 stop_compilation set, so fatal; a SyntaxError with no CES engine. parse_param's and
                 _parse_returns' diagnostics propagate.

        Its shape mirrors parse_method_sig with no body. Boundary type-rule enforcement happens in
        the analyzer, not here.
        """
        _foreign_doc = getattr(self.peek(), "doc_comment", "")
        _foreign_line = self.peek().line
        self.expect(TK.KEYWORD, "FOREIGN")
        is_bind = False
        if self.peek().kind == TK.KEYWORD and self.peek().value == "BIND":
            self.advance()
            is_bind = True
        name = self.expect(TK.IDENT).value
        # `FOREIGN BIND name[T](...)` — a generic binding (§16); legacy FOREIGN has none.
        type_params = self._consume_optional_generic_tail() if is_bind else []
        self.expect(TK.LPAREN)
        params: list[Param] = []
        facts: list[Param] = []
        while self.peek().kind != TK.RPAREN:
            _fact_tok = self.peek()
            if (
                type_params
                and _fact_tok.kind == TK.IDENT
                and _fact_tok.value in ("LAYOUT", "ELEMENT")
                and self.peek_ahead(1).kind == TK.KEYWORD
                and self.peek_ahead(1).value == "OF"
            ):
                # `LAYOUT OF T` / `ELEMENT OF T`: a compiler-filled parameter, no name.
                self.advance()
                self.advance()
                _t_tok = self.expect(TK.IDENT)
                facts.append(
                    self.spanned(
                        Param(
                            f"{_fact_tok.value.lower()}Of{_t_tok.value}",
                            TypeRef(_t_tok.value),
                            fact=_fact_tok.value.lower(),
                            fact_pos=len(params) + len(facts),
                            line=_fact_tok.line,
                        ),
                        _fact_tok,
                    )
                )
            else:
                self._foreign_bind_admits_reference = is_bind
                try:
                    params.append(self.parse_param(in_foreign_bind=True))
                finally:
                    self._foreign_bind_admits_reference = False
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
        if self.peek().kind == TK.KEYWORD and self.peek().value == "RETURNS":
            self.advance()
            # A FOREIGN return is a value, except a generic bind's `[MUTABLE] REFERENCE
            # T`: the address of a T that C owns (§2.1); the analyzer judges its type.
            (
                return_type,
                return_name,
                extra_returns,
                returns_is_reference,
                returns_is_mutable_reference,
                return_is_pipe,
            ) = self._parse_returns(allow_reference=bool(type_params))
        else:
            returns_is_reference = returns_is_mutable_reference = False
            return_type = TypeRef("void")
            return_name = ""
            extra_returns = []
            return_is_pipe = False
        # V1 Part E: trailing markers on a FOREIGN BIND function — SETS_ERRNO
        # and the `$*` / `$(freer)` owned-return marker. Any order, each once.
        sets_errno_sentinel = None
        owned_return = None
        called_by_emitter = False
        while True:
            p = self.peek()
            if p.kind == TK.KEYWORD and p.value == "CALLED_BY_EMITTER":
                if not is_bind:
                    if ces._ces:
                        ces._ces.report_error(
                            1169,
                            self.source_file,
                            p.line,
                            getattr(p, "col", 0),
                            at=p,
                            situation="called_by_emitter",
                        )
                    raise SyntaxError(
                        f"Line {p.line}: CALLED_BY_EMITTER is only valid on a "
                        f"`FOREIGN BIND` declaration."
                    )
                if called_by_emitter:
                    if ces._ces:
                        from compiler.common.fixits import delete

                        ces._ces.report_error(
                            1170,
                            self.source_file,
                            p.line,
                            getattr(p, "col", 0),
                            at=p,
                            situation="called_by_emitter",
                            fix=delete(p, "duplicate modifier"),
                        )
                    raise SyntaxError(f"Line {p.line}: duplicate CALLED_BY_EMITTER.")
                self.advance()
                called_by_emitter = True
                continue
            if p.kind == TK.KEYWORD and p.value == "SETS_ERRNO":
                if not is_bind:
                    if ces._ces:
                        ces._ces.report_error(
                            1169,
                            self.source_file,
                            p.line,
                            getattr(p, "col", 0),
                            at=p,
                            situation="sets_errno",
                        )
                    raise SyntaxError(
                        f"Line {p.line}: SETS_ERRNO is only valid on a `FOREIGN BIND` declaration."
                    )
                if sets_errno_sentinel is not None:
                    if ces._ces:
                        from compiler.common.fixits import delete

                        ces._ces.report_error(
                            1170,
                            self.source_file,
                            p.line,
                            getattr(p, "col", 0),
                            at=p,
                            situation="sets_errno",
                            fix=delete(p, "duplicate modifier"),
                        )
                    raise SyntaxError(f"Line {p.line}: duplicate SETS_ERRNO.")
                self.advance()
                self.expect(TK.LPAREN)
                sets_errno_sentinel = self._parse_foreign_sentinel()
                self.expect(TK.RPAREN)
                continue
            if p.kind in (TK.OWNED_DEFAULT, TK.OWNED_NAMED):
                if not is_bind:
                    if ces._ces:
                        ces._ces.report_error(
                            1169,
                            self.source_file,
                            p.line,
                            getattr(p, "col", 0),
                            at=p,
                            situation="owned_return",
                        )
                    raise SyntaxError(
                        f"Line {p.line}: the `$*` / `$(...)` owned-return marker "
                        f"is only valid on a `FOREIGN BIND` declaration."
                    )
                if owned_return is not None:
                    if ces._ces:
                        from compiler.common.fixits import delete

                        ces._ces.report_error(
                            1170,
                            self.source_file,
                            p.line,
                            getattr(p, "col", 0),
                            at=p,
                            situation="owned_return",
                            fix=delete(p, "duplicate modifier"),
                        )
                    raise SyntaxError(f"Line {p.line}: duplicate owned-return marker.")
                if p.kind == TK.OWNED_DEFAULT:
                    self.advance()
                    owned_return = "free"
                else:
                    self.advance()  # consume `$(`
                    owned_return = self.expect(TK.IDENT).value
                    # optional `()` after the freer name: `$(sqlite3_free())`
                    if self.peek().kind == TK.LPAREN:
                        self.advance()
                        self.expect(TK.RPAREN)
                    self.expect(TK.RPAREN)  # closes the `$(`
                continue
            break
        return ForeignDecl(
            name,
            params,
            return_type,
            return_name,
            extra_returns,
            is_bind=is_bind,
            return_is_pipe=return_is_pipe,
            type_params=type_params,
            facts=facts,
            returns_is_reference=returns_is_reference,
            returns_is_mutable_reference=returns_is_mutable_reference,
            sets_errno_sentinel=sets_errno_sentinel,
            owned_return=owned_return,
            called_by_emitter=called_by_emitter,
            line=_foreign_line,
            doc_comment=_foreign_doc,
        )

    def _parse_foreign_sentinel(self) -> "int | str":
        """Does:    parses the sentinel inside `SETS_ERRNO(...)` (V1 Part E): an integer literal,
                 optionally negated (`-1`, `0`), or `EMPTY` — the NULL a C function returning a
                 pointer gives on failure (`fopen`, `dlopen`; Brian, 2026-11-02).
        When:    _parse_foreign_decl_unspanned, after SETS_ERRNO and its `(`.
        Expects: nothing; the cursor is at the sentinel.
        Returns: the integer, or the string "EMPTY".
        Mutates: self: consumes the sentinel.
        Fails:   never quietly.
        Errors:  SyntaxError from expect when the sentinel is neither EMPTY nor an integer literal.
        """
        if self.peek().kind == TK.KEYWORD and self.peek().value == "EMPTY":
            self.advance()
            return "EMPTY"
        neg = False
        if self.peek().kind == TK.MINUS:
            self.advance()
            neg = True
        tok = self.expect(TK.INT_LIT)
        val = int(tok.value)
        return -val if neg else val

    def parse_foreign_constant_decl(self) -> ForeignConstantDecl:
        """Does:    parses `FOREIGN BIND CONSTANT` through _parse_foreign_constant_decl_unspanned
                 and spans the result from its first token: the span-stamping wrapper (#15 Phase 2).
        When:    parse_program, for a top-level `FOREIGN BIND CONSTANT`; parse_namespace_decl, for
                 one inside a NAMESPACE.
        Expects: nothing; the cursor is at FOREIGN.
        Returns: the ForeignConstantDecl, spanned.
        Mutates: self: consumes the declaration; the node's empty span fields.
        Fails:   never quietly.
        Errors:  none of its own; expect's SyntaxError and parse_typeref's diagnostics propagate.

        Its sibling `parse_foreign_decl` has been wrapped since Phase 2 and this one never
        was, so a `ForeignConstantDecl` reached the analyzer with no span: E2095 reported
        `file:LINE:0` with no gutter and no caret while every other FOREIGN code rendered a
        range. The omission was invisible because a diagnostic that still names the right
        LINE looks fine until you read one. (2026-09-23.)
        """
        _start = self.peek()
        _node = self._parse_foreign_constant_decl_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_foreign_constant_decl_unspanned(self) -> ForeignConstantDecl:
        """Does:    parses `FOREIGN BIND CONSTANT <type> <NAME>` (V1 Part E).
        When:    parse_foreign_constant_decl.
        Expects: nothing; the cursor is at FOREIGN.
        Returns: the ForeignConstantDecl with its type, name, line and doc comment.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  SyntaxError from expect on a missing keyword or name; parse_typeref's diagnostics
                 propagate. The type is not checked here.
        """
        _doc = getattr(self.peek(), "doc_comment", "")
        line = self.peek().line
        self.expect(TK.KEYWORD, "FOREIGN")
        self.expect(TK.KEYWORD, "BIND")
        self.expect(TK.KEYWORD, "CONSTANT")
        type_ref = self.parse_typeref()
        name = self.expect(TK.IDENT).value
        return ForeignConstantDecl(type_ref, name, line=line, doc_comment=_doc)

    def parse_alias_decl(self) -> "AliasDecl":
        """Does:    parses an ALIAS (#48): `ALIAS Mod::Type` (a dependency's type), `ALIAS Ns.func`
                 (a NAMESPACE free function) or bare `ALIAS Ns` (every function of the namespace,
                 bare-callable).
        When:    parse_program, for each ALIAS at the top of a file.
        Expects: nothing; the cursor is at ALIAS.
        Returns: the AliasDecl with the qualified name, the bound short name (the last segment),
                 which form it is, and the source file, so resolution stays per-file.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  SyntaxError from expect when a name is missing.
        """
        line = self.peek().line
        self.expect(TK.KEYWORD, "ALIAS")
        head = self.expect(TK.IDENT).value
        if self.peek().kind == TK.DOUBLE_COLON:
            self.advance()
            tail = self.expect(TK.IDENT).value
            return AliasDecl(
                qualified_name=f"{head}::{tail}",
                short_name=tail,
                qualified_name_namespace=head,
                is_namespace_func=False,
                source_file=self.source_file,
                line=line,
            )
        if self.peek().kind == TK.DOT:
            self.advance()
            tail = self.expect(TK.IDENT).value
            return AliasDecl(
                qualified_name=f"{head}.{tail}",
                short_name=tail,
                is_namespace_func=True,
                source_file=self.source_file,
                line=line,
            )
        # Bare `ALIAS Math` (a single name, no member) — the WHOLE-NAMESPACE form:
        # import every function of the namespace as a bare-callable name.
        return AliasDecl(
            qualified_name=head,
            short_name=head,
            is_whole_namespace=True,
            source_file=self.source_file,
            line=line,
        )

    def parse_foreign_type_bind_decl(self) -> ForeignTypeBindDecl:
        """Does:    parses a top-of-file `FOREIGN_TYPE BIND opaque <Name>` or `FOREIGN_TYPE BIND
                 (<c++ type>) <Name> [{ fields }]` (V1 Part E).
        When:    parse_program, for a top-level FOREIGN_TYPE.
        Expects: nothing; the cursor is at FOREIGN_TYPE.
        Returns: the ForeignTypeBindDecl: kind "opaque" with no C++ text, or "concrete" with the C++
                 text verbatim (a trailing `*` marks a pointer handle, none a value handle) and the
                 readable fields of the typed handle, each a plain `<Type> <name>` named after its C
                 member.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E1171 for empty parentheses or any other form, reported with stop_compilation set,
                 so fatal; a SyntaxError with no CES engine. parse_field_decl's diagnostics
                 propagate.
        """
        _doc = getattr(self.peek(), "doc_comment", "")
        line = self.peek().line
        self.expect(TK.KEYWORD, "FOREIGN_TYPE")
        self.expect(TK.KEYWORD, "BIND")
        p = self.peek()
        if p.kind == TK.IDENT and p.value == "opaque":
            self.advance()
            name = self._expect_type_name()
            return ForeignTypeBindDecl(
                name, "opaque", None, line=line, source_file=self.source_file, doc_comment=_doc
            )
        if p.kind == TK.LPAREN:
            self.advance()  # consume `(`
            cpp_text = self._capture_balanced(TK.LPAREN, TK.RPAREN)
            if not cpp_text:
                if ces._ces:
                    ces._ces.report_error(
                        1171,
                        self.source_file,
                        p.line,
                        getattr(p, "col", 0),
                        situation="empty_parens",
                        at=p,
                    )
                raise SyntaxError(
                    f"Line {p.line}: FOREIGN_TYPE BIND requires a C++ type name "
                    f"between the parens — `FOREIGN_TYPE BIND (std::mutex) Name`."
                )
            # bind-spec §4.1 / §16 (option 2): the trailing `*` in the bound C
            # type is the value-vs-pointer signal. `(struct stat)` is a VALUE
            # handle (caller-owned; `LOAD` passes `&value` = `T*`, fields via `.`);
            # `(struct addrinfo *)` is a POINTER handle (callee-allocated/opaque;
            # `LOAD` passes `&pointer` = `T**`, fields via `->`). The cpp text is
            # carried verbatim — the emitter no longer auto-appends `*`.
            name = self._expect_type_name()
            # V1 Part E typed handle: an optional `{ field-list }` body
            # declares readable members of the bound C struct. Each field is
            # a plain `<Type> <name>` (no modifiers / INIT / methods); the
            # Envzn field name IS the C member name. A field read lowers to
            # `(recv)->name` for a pointer handle, `(recv).name` for a value.
            fields: list = []
            if self.peek().kind == TK.LBRACE:
                self.advance()  # consume `{`
                while self.peek().kind != TK.RBRACE:
                    fields.append(self.parse_field_decl())
                self.expect(TK.RBRACE)
            return ForeignTypeBindDecl(
                name,
                "concrete",
                cpp_text,
                fields=fields,
                line=line,
                source_file=self.source_file,
                doc_comment=_doc,
            )
        if ces._ces:
            ces._ces.report_error(
                1171, self.source_file, p.line, getattr(p, "col", 0), situation="bad_form", at=p
            )
        raise SyntaxError(
            f"Line {p.line}: FOREIGN_TYPE BIND expects `opaque <Name>` or `(<c++ type>) <Name>`."
        )

    def parse_struct(self) -> StructDecl:
        """Does:    parses `[INTERNAL] STRUCT Name[T...] { fields, nested GROUP / ENUM }`; nested
                 declarations are kept on the StructDecl, not hoisted into the program.
        When:    parse_program, for a top-level STRUCT (also after INTERNAL); parse_namespace_decl,
                 for a PRIVATE nested STRUCT; _parse_class_body, for a STRUCT in a class body.
        Expects: nothing; the cursor is at INTERNAL or STRUCT.
        Returns: the StructDecl, spanned from its first token, with fields, nested_decls and
                 type_params (Bug #47: the `[T]` form only).
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E6005 for EXTENDS or IMPLEMENTS; E6031 for INIT; E6004 for METHOD, OVERRIDE, FINAL,
                 DEPRECATED or CLEANUP; E6030 for PRIVATE, PROTECTED or SHARED on a field (no
                 fix-it, Brian, 2026-09-15); E1143 for REFERENCE on a field (Bug #29); E6016 for a
                 struct with no field or nested declaration (not in headers mode). Each is fatal, so
                 the build fails. W10026 for a non-PascalCase name, not in headers mode.
        """
        _decl_tok = self.peek()
        _struct_doc = getattr(self.peek(), "doc_comment", "")
        is_internal = False
        if self.peek().kind == TK.KEYWORD and self.peek().value == "INTERNAL":
            self.advance()
            is_internal = True
        self.expect(TK.KEYWORD, "STRUCT")
        name = self._expect_type_name()
        # Bug #47: parametric STRUCT declaration. `STRUCT Foo[T]` /
        # `STRUCT Foo[K, V]`. Spec recommends the `[T]` bracket form for
        # consistency with CLASS; `OF T` (the INTERFACE form) is not
        # accepted on STRUCT to avoid ambiguity.
        type_params = self._consume_optional_generic_tail()
        # 6005: STRUCT may not use EXTENDS or IMPLEMENTS.
        if (
            ces._ces
            and self.peek().kind == TK.KEYWORD
            and self.peek().value in ("EXTENDS", "IMPLEMENTS")
        ):
            ces._ces.report_fatal(
                6005,
                self.source_file,
                self.peek().line,
                getattr(self.peek(), "col", 0),
                at=self.peek(),
            )
        self.expect(TK.LBRACE)
        fields: list[FieldDecl] = []
        nested_decls: list = []
        while self.peek().kind != TK.RBRACE:
            t = self.peek()
            # Nested GROUP / ENUM inside a STRUCT body (e.g. ENVZN's STATUS).
            # Preserved on the StructDecl but not hoisted into the enclosing
            # program. Emission for user modules is unsupported today — the
            # only in-tree consumer is ENVZN.headers, which is declaration-only.
            if t.kind == TK.KEYWORD and t.value == "GROUP":
                nested_decls.append(self.parse_group())
            elif t.kind == TK.KEYWORD and t.value == "ENUM":
                nested_decls.append(self.parse_enum())
            else:
                # 6031: STRUCT may not declare INIT — auto-generated from fields.
                if ces._ces and t.kind == TK.KEYWORD and t.value == "INIT":
                    ces._ces.report_fatal(
                        6031, self.source_file, t.line, getattr(t, "col", 0), at=t
                    )
                # 6004: STRUCT may not declare other methods/CLEANUP — use CLASS.
                if (
                    ces._ces
                    and t.kind == TK.KEYWORD
                    and t.value in ("METHOD", "OVERRIDE", "FINAL", "DEPRECATED", "CLEANUP")
                ):
                    ces._ces.report_fatal(
                        6004, self.source_file, t.line, getattr(t, "col", 0), at=t
                    )
                # 6030: STRUCT fields may not have visibility modifiers (all public).
                if (
                    ces._ces
                    and t.kind == TK.KEYWORD
                    and t.value in ("PRIVATE", "PROTECTED", "SHARED")
                ):
                    # NO FIX-IT (Brian, 2026-09-15). This site used to offer
                    # `delete(t, "<modifier> modifier")`, on the reasoning that
                    # "STRUCT fields are all public, so the modifier is simply
                    # surplus — deletion, no judgement required."
                    #
                    # Judgement IS required. `STRUCT Point { PRIVATE int32 x }`
                    # has two readings: drop the modifier, or make it a CLASS —
                    # and wanting a hidden field is exactly the signal that the
                    # wrong construct was reached for, since a STRUCT is data
                    # with no encapsulation. Deleting the keyword picks the
                    # first reading, and the result COMPILES CLEAN (measured),
                    # so a wrong guess is silent. What it silently discards is
                    # encapsulation: state the author marked private becomes
                    # public, applied unattended by an editor through the LSP
                    # TextEdit in `diagnostic_json`.
                    #
                    # `Corrected:` still teaches `STRUCT Point { int32 x }`; the
                    # detail below names the other reading. The developer picks.
                    #
                    # `at=t` stays — the caret on the whole keyword is the spans
                    # protocol and is unaffected: a Token has carried
                    # line/col/end_line/end_col since #15 Phase 1, exactly the
                    # shape `span_of` reads.
                    ces._ces.report_fatal(
                        6030,
                        self.source_file,
                        t.line,
                        getattr(t, "col", 0),
                        at=t,
                        detail=f"STRUCT fields carry no visibility — every field "
                        f"is public. Drop `{t.value}`, or declare a CLASS "
                        f"if the field is meant to be hidden.",
                    )
                # Bug #29: REFERENCE on STRUCT fields is rejected — REFERENCE
                # applies only to class instance fields.
                if t.kind == TK.KEYWORD and t.value == "REFERENCE":
                    if ces._ces:
                        ces._ces.report_fatal(
                            1143,
                            self.source_file,
                            t.line,
                            getattr(t, "col", 0),
                            situation="on_struct_field",
                            at=t,
                        )
                    raise SyntaxError(
                        f"Line {t.line}: REFERENCE may not be applied to "
                        f"STRUCT fields. STRUCTs are value types with no "
                        f"identity; REFERENCE applies only to class instance "
                        f"fields. See ENVZN_CONSTITUTION.md §Memory Model > REFERENCE."
                    )
                _f = self.parse_field_decl()
                # 6017 (VOLATILE on STRUCT field requires primitive type) —
                # retired 2026-05-13. VOLATILE no longer accepted as a
                # field modifier; the keyword is reserved for future use
                # per CONSTITUTION §Memory Model > Reference Checker > Reserved.
                fields.append(_f)
        self.expect(TK.RBRACE)
        # 6016: STRUCT must declare at least one field.
        if ces._ces and not self.headers_mode and not fields and not nested_decls:
            ces._ces.report_fatal(
                6016,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        # 10026: type name not PascalCase.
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
        return self.spanned(
            StructDecl(
                name,
                fields,
                is_internal=is_internal,
                nested_decls=nested_decls,
                type_params=type_params,
                doc_comment=_struct_doc,
            ),
            _decl_tok,
        )

    def parse_union(self) -> UnionDecl:
        """Does:    parses `UNION Name { <typed arms> }` (Stage 0, the number/complex substrate): a
                 kernel-internal storage construct holding one arm at a time with no discriminant of
                 its own, lowered to a C++ `union`.
        When:    parse_program, for a top-level UNION.
        Expects: nothing; the cursor is at UNION.
        Returns: the UnionDecl with its arms as fields.
        Mutates: self: consumes the declaration.
        Fails:   never quietly.
        Errors:  E6004 for METHOD, INIT, OVERRIDE, FINAL, DEPRECATED or CLEANUP in the body; E6016
                 for a union with no arm (not in headers mode). Each is fatal, so the build fails.
                 The kernel-only legality check is analyze/union_diagnostics (E6061).
        """
        # Stage 0 (number/complex substrate): `UNION Name { <typed arms> }`.
        # A kernel-internal storage construct — holds exactly one arm at a
        # time, no own discriminant (the enclosing value-class owns the tag),
        # lowers to a C++ `union`. Mirrors parse_struct but: no type params,
        # no EXTENDS/IMPLEMENTS, no nested GROUP/ENUM, no methods/INIT. The
        # kernel-only legality check lives in analyze/union_diagnostics (E6061).
        _union_doc = getattr(self.peek(), "doc_comment", "")
        union_tok = self.expect(TK.KEYWORD, "UNION")
        name = self._expect_type_name()
        self.expect(TK.LBRACE)
        fields: list[FieldDecl] = []
        while self.peek().kind != TK.RBRACE:
            t = self.peek()
            # 6004: UNION may not declare methods/INIT/CLEANUP — value arms only.
            if (
                ces._ces
                and t.kind == TK.KEYWORD
                and t.value in ("METHOD", "INIT", "OVERRIDE", "FINAL", "DEPRECATED", "CLEANUP")
            ):
                ces._ces.report_fatal(6004, self.source_file, t.line, getattr(t, "col", 0), at=t)
            fields.append(self.parse_field_decl())
        self.expect(TK.RBRACE)
        # 6016: UNION must declare at least one arm.
        if ces._ces and not self.headers_mode and not fields:
            ces._ces.report_fatal(
                6016,
                self.source_file,
                self.tokens[self.pos - 1].line,
                0,
                at=self.tokens[self.pos - 1],
            )
        return UnionDecl(
            name, fields, doc_comment=_union_doc, line=union_tok.line, source_file=self.source_file
        )

    def _parse_deprecated_msg(self) -> str | None:
        """Does:    consumes DEPRECATED and an optional `("message")`.
        When:    _parse_class_modifiers in decl_class.py and _parse_method_unspanned in
                 decl_method.py, at a DEPRECATED modifier.
        Expects: nothing; the cursor is at DEPRECATED.
        Returns: the message; "" when no parenthesised message follows. Never None, despite the
                 annotation.
        Mutates: self: consumes the modifier.
        Fails:   never quietly.
        Errors:  SyntaxError from expect when the parentheses hold anything but one string literal.
        """
        self.expect(TK.KEYWORD, "DEPRECATED")
        if self.peek().kind == TK.LPAREN:
            self.advance()
            msg = self.expect(TK.STRING_LIT).value
            self.expect(TK.RPAREN)
            return msg
        return ""
