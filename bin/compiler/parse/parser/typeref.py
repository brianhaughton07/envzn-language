# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/parser/typeref.py — type references
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   TypeRefMixin: type references, including N-d array types and fixed
#   array dimensions.
#   One of the seven mixins that `shell.Parser` composes. It reads and writes the shared
#   parser state through `self` (typed for mypy by `_surface.ParserSurface`).
#
# ── Table of contents ────────────────────────────────────────────────────────
#   class TypeRefMixin
#     parse_typeref() / _parse_typeref_inner()
#     _ndarray_brackets_ahead() / _ndarray_slots_unambiguous()
#     _parse_ndarray_type()
#     _parse_more_fixed_dims() / _reject_fixed_dims_at_position()
#     _typeref_to_const_dim()
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.parse.parser.typeref — type references."""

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


class TypeRefMixin(_MixinBase):
    # Source-level alias resolution for type names. Built from primitives.py
    # so the canonical alias list lives in one place. Includes both Rust-style
    # short forms (`i32`, `u8`, `f32`) and full-name aliases (`integer`, `int`,
    # `uint`, `float`, `character`). `bool` and `double` are intentionally
    # absent — `boolean` and `float64` are canonical Envzn.
    _TYPEREF_ALIASES = {alias: p.name for p in primitives.PRIMITIVES for alias in p.aliases}

    # The C-ABI boundary types (`C.size_t` &c.) arrive from the lexer as
    # ONE fused KEYWORD token — `C` is NOT a namespace, so there is no
    # qualifier to split and no DOT to consume at type position. Derived from
    # primitives.py's `c_abi` kind so the names live in exactly one place.
    _C_ABI_TYPE_NAMES: frozenset[str] = frozenset(
        p.name for p in primitives.all_active() if p.kind == "c_abi"
    )

    # E2030: type names reserved against use in V1 — the primitives primitives.py
    # marks `state="reserved"` (`bigint`, `rational`, `bit`), so the names live in
    # exactly one place. Each has no C++ spelling, so without this refusal it reached
    # emit and died as the E9039 catch-all. `complex_*` has its own code (2009),
    # `Cursor` / `Stream` likewise (2027 / 2028).
    _V2_RESERVED_TYPE_NAMES: frozenset[str] = frozenset(
        p.name
        for p in primitives.PRIMITIVES
        if p.state == "reserved" and not p.name.startswith("complex_")
    )

    def parse_typeref(self):
        """Does:    parses one type reference and stamps its source span.
        When:    every production that reads a type: fields, params and RETURNS (decl_class,
                 decl_method, decl_toplevel), locals (stmt_simple, stmt_control), CREATE and casts
                 (expr), and the type parameters inside a type itself.
        Expects: nothing; the cursor is at the first token of the type.
        Returns: the TypeRef, its span filled where still empty.
        Mutates: self.pos: advanced past the type. self._nest_depth: raised and restored.
        Fails:   never quietly.
        Errors:  none of its own; _parse_typeref_inner's diagnostics and SyntaxError propagate.

        The body moved to `_parse_typeref_unspanned` untouched. Wrapping the ENTRY rather than each
        `return TypeRef(...)` inside it means one edit instead of many, and, as with `parse_stmt`'s
        back-fill, no construction site can be missed or mis-wrapped. `spanned` writes only fields
        the node declares and only where they are still empty, so a finer stamp already applied
        downstream survives.
        """
        _start = self.peek()
        _node = self._parse_typeref_unspanned()
        return self.spanned(_node, _start) if _node is not None else _node

    def _parse_typeref_unspanned(self) -> TypeRef:
        # Guard type nesting (`Array[Array[ … ]]`) — the recursive
        # type-param calls below re-enter through this wrapper, so the shared
        # nesting counter tracks bracket depth. Body is `_parse_typeref_inner`.
        """Does:    parses one type reference under the nesting guard.
        When:    parse_typeref, which then stamps the span.
        Expects: nothing; the cursor is at the first token of the type.
        Returns: the TypeRef from _parse_typeref_inner.
        Mutates: self.pos: advanced past the type. self._nest_depth: raised on entry and lowered on
                 every exit, including a raise.
        Fails:   never quietly.
        Errors:  E1118, fatal, so the build fails, when type nesting (`Array[Array[ ... ]]`) passes
                 the maximum depth (through _enter_nest); _parse_typeref_inner's diagnostics and
                 SyntaxError propagate.

        The recursive type-parameter calls re-enter through parse_typeref, so the shared nesting
        counter tracks bracket depth.
        """
        self._enter_nest("type", self.peek())
        try:
            return self._parse_typeref_inner()
        finally:
            self._nest_depth -= 1

    def _parse_typeref_inner(self) -> TypeRef:
        # The `{T}` brace-set and `{K: V}` brace-map storage shorthands were
        # both gone: Set and Dictionary are ordinary parametric
        # types (Set[V, H] / Dictionary[K, V, H]) backed by pure-Envzn impls,
        # with no compiler special-casing. A `{` in type position is not a type.

        # Paren-wrapping for nested OF types — Constitution I.772: "the OF form
        # parenthesizes an inner parameterized type" (e.g. `Foo OF (Bar OF Baz)`).
        # Only one `_parse_typeref_inner` may exist: a second def would silently
        # shadow this paren handling and disable the spec form (mypy reports it as
        # no-redef). The inner type re-enters through `parse_typeref` so the nest
        # guard still tracks it.
        """Does:    parses the body of a type reference: `(T)`, `LAMBDA` and its `LAMBDA(t1) -> r`
                 signature, the `UNSAFE.` adjective, a C-ABI name, `ns::Name`, `Box[T]`, the
                 bracket forms (`T[]`, `T[N]`, `T[N+]`, `T[A, B]`, `T[X][Y]`, N-D `T[,]`) and
                 `X OF Y`.
        When:    _parse_typeref_unspanned; itself, for the element of `X OF Y` (which skips the
                 nesting guard and span stamp).
        Expects: nothing; the cursor is at the first token of the type.
        Returns: a TypeRef with its name resolved through the source aliases (`i32` -> `int32`).
                 A single `Foo[X]` with an identifier stays parametric: a later pass reclassifies it
                 to a fixed dim when X is a class-scope CONSTANT, and an all-identifier `Foo[A, B]`
                 to N-D when Foo is not generic. Only the bare-name and `Foo[]` returns carry the
                 `UNSAFE` adjective; the other bracket and OF forms drop it.
        Mutates: self.pos: advanced past the type.
        Fails:   never quietly.
        Errors:  E2009 for a `complex_*` name, E2027 for `Cursor`, E2028 for `Stream`, E2070 for
                 `opaque[T]` in type position, E2014 for `Box[T]?`, E1031 for a `?` suffix, and
                 E2030 for a reserved primitive (`bigint`, `rational`, `bit`); each
                 fatal, so the build fails, and each reported only when a CES engine is active.
                 SyntaxError from expect on a missing name or bracket, and after E2030. Callees'
                 diagnostics (_parse_ndarray_type, _parse_more_fixed_dims, _typeref_to_const_dim,
                 _consume_opt_q) propagate.

        The `(T)` form is Constitution I.772 ("the OF form parenthesizes an inner parameterized
        type"). A second `_parse_typeref_inner` would silently shadow this one and disable it
        (mypy: no-redef). There are no `{T}` / `{K: V}` storage shorthands and no
        `Dictionary[K: V]` colon spelling. `UNSAFE.HANDLE[]` keeps its adjective: an array of C
        pointers crosses a FOREIGN BIND as `void **`.
        """
        if self.peek().kind == TK.LPAREN:
            self.advance()
            inner = self.parse_typeref()
            self.expect(TK.RPAREN)
            return inner

        # `LAMBDA` appears as a pseudo-type in ENVZN.headers method signatures
        # (e.g. `METHOD map(LAMBDA func) RETURNS (T[] result)`). Treated as a
        # bare TypeRef for headers-mode parsing; user .ev code should not use
        # it in type position.
        if self.peek().kind == TK.KEYWORD and self.peek().value == "LAMBDA":
            self.advance()
            tref = TypeRef("LAMBDA")
            # Exported cross-module signature `LAMBDA(t1, t2) -> r` (headers form,
            # I.F.v). Source `.ev` writes a bare `LAMBDA f` — the param name, not a
            # `(` — follows, so only parse a signature when `(` immediately follows.
            if self.peek().kind == TK.LPAREN:
                self.advance()
                ptypes = []
                if self.peek().kind != TK.RPAREN:
                    ptypes.append(self.parse_typeref())
                    while self.peek().kind == TK.COMMA:
                        self.advance()
                        ptypes.append(self.parse_typeref())
                self.expect(TK.RPAREN)
                self.expect(TK.ARROW)
                tref.lambda_param_types = ptypes
                tref.lambda_return_type = self.parse_typeref()
            tref.is_optional = self._consume_opt_q()
            return tref

        # Runtime-adjective prefix. `UNSAFE.<NAME>`
        # (e.g. `UNSAFE.HANDLE`, `UNSAFE.MUTEX`, `UNSAFE.CONDVAR`) parses
        # as the bare-name TypeRef plus a `runtime_adjectives=["UNSAFE"]`
        # tag. The keyword + DOT + IDENT shape avoids ambiguity with
        # class field-access. DIRTY / SECRET / ENCRYPTED are reserved
        # keywords today but not yet parsed at type position; their use
        # falls through to "unexpected KEYWORD" until each adjective is
        # parsed here.
        runtime_adjectives: list = []
        if self.peek().kind == TK.KEYWORD and self.peek().value == "UNSAFE":
            self.advance()  # consume UNSAFE
            self.expect(TK.DOT)
            runtime_adjectives.append("UNSAFE")

        ident_tok = self.peek()
        # A fused C-ABI keyword IS the bare name — take it and skip the
        # IDENT path. Everything downstream (array suffixes, `[]`, fixed dims)
        # then applies unchanged, so `LOAD C.size_t` and a future
        # `C.size_t[]` both fall out without further special-casing.
        if ident_tok.kind == TK.KEYWORD and ident_tok.value in self._C_ABI_TYPE_NAMES:
            self.advance()
            name = ident_tok.value
        else:
            name = self.expect(TK.IDENT).value
        # Qualified type: module::Type (namespace prefix)
        namespace: str | None = None
        if self.peek().kind == TK.DOUBLE_COLON:
            self.advance()
            namespace = name
            ident_tok = self.peek()
            name = self.expect(TK.IDENT).value
        # 2009: complex_* numeric types reserved for V2.
        if ces._ces and name.startswith("complex_"):
            ces._ces.report_fatal(
                2009, self.source_file, ident_tok.line, getattr(ident_tok, "col", 0), at=ident_tok
            )
        # 2027: Cursor[T] interface reserved for V2 — use Iterator[T] in V1.
        if ces._ces and name == "Cursor":
            ces._ces.report_fatal(
                2027, self.source_file, ident_tok.line, getattr(ident_tok, "col", 0), at=ident_tok
            )
        # 2028: Stream[T] reserved for V2 — use CHANNEL[T].
        if ces._ces and name == "Stream":
            ces._ces.report_fatal(
                2028, self.source_file, ident_tok.line, getattr(ident_tok, "col", 0), at=ident_tok
            )
        # 2030: a reserved primitive (`bigint`, `rational`, `bit`) is refused at its
        # name; see `_V2_RESERVED_TYPE_NAMES`.
        if name in self._V2_RESERVED_TYPE_NAMES:
            if ces._ces:
                ces._ces.report_fatal(
                    2030,
                    self.source_file,
                    ident_tok.line,
                    getattr(ident_tok, "col", 0),
                    at=ident_tok,
                )
            raise SyntaxError(
                f"Line {ident_tok.line}: type `{name}` is reserved for "
                f"V2 — use the V1 alternatives (`float64` / `int64` / "
                f"`uint64` / `String` as appropriate). [E2030]"
            )
        name = self._TYPEREF_ALIASES.get(name, name)  # resolve aliases early

        # 2070: `opaque` is not parametric — the `opaque[T]` bracket
        # form belongs at the call site (`opaque[T]->wrap(...)` /
        # `opaque[T]->unwrap(d)`), never in type position. The empty
        # bracket `opaque[]` is a different construct entirely — the
        # array shorthand, a vector of `opaque` (same as `Array[opaque]`)
        # — and is legal in type position.
        if (
            ces._ces
            and name == "opaque"
            and self.peek().kind == TK.LBRACKET
            and self.peek_ahead(1).kind != TK.RBRACKET
        ):
            ces._ces.report_fatal(
                2070, self.source_file, ident_tok.line, getattr(ident_tok, "col", 0), at=ident_tok
            )

        # Box[T] — heap-indirection wrapper for recursive GROUP fields.
        # Burn-the-ships slice 2.7: Box no longer has compiler magic.
        # Parses as a normal parametric class (`Box` with type-arg `T`),
        # emits as `std::unique_ptr<Box<T>>` via the standard parametric-
        # class lowering. The transparency rewrites (auto-wrap on
        # assignment, auto-unwrap on read, MATCH transparency) are gone
        # — users call `.value()`, `.set()`, `.valueClone()` explicitly
        # per Box.ev's published surface.
        if name == "Box" and self.peek().kind == TK.LBRACKET:
            self.advance()
            inner = self.parse_typeref()
            self.expect(TK.RBRACKET)
            # 2014: Box[T] cannot be optional — Box always holds a value.
            if ces._ces and self.peek().kind == TK.QUESTION:
                ces._ces.report_fatal(
                    2014,
                    self.source_file,
                    self.peek().line,
                    getattr(self.peek(), "col", 0),
                    at=self.peek(),
                )
            return TypeRef("Box", params=[inner])

        # There is no Dictionary[K: V] colon spelling — Dictionary is
        # a plain parametric interface (Dictionary[K, V, H]) parsed by the
        # generic `Foo[...]` branch below like any other class.

        # `Foo[]` (array shorthand) OR `Foo[T]` / `Foo[K, V]` (parametric
        # instantiation) OR `Foo[N]` / `Foo[N1][N2]...` (fixed-size in-class
        # array).
        #
        # Fixed-array vs parametric disambiguation at parse time:
        #   - `[INT_LIT...]`            ⇒ unambiguously fixed-dim (parametric
        #                                  type args can't be int literals).
        #   - `[X][Y]...` (2+ brackets) ⇒ fixed-dim multi-dim (parametric
        #                                  forms don't chain bracket pairs).
        #   - `[IDENT]` (single)        ⇒ tentatively parametric; a later pass
        #                                  reclassifies to fixed-dim if IDENT
        #                                  resolves to a class-scope CONSTANT.
        if self.peek().kind == TK.LBRACKET:
            # Dense N-D array: a primitive head with a top-level comma (or
            # empty slots) in the brackets is an ND type — primitives are never
            # parametric, so the comma is the unambiguous tell. Covers the type
            # spine `T[,]`, the fixed form `T[3,4]`, and the runtime form
            # `T[m,n]`. A single `[N]` (no comma) stays a 1-D fixed/array below.
            # PROBE 0.1 (ndobject-array design): the head no longer has to be a
            # primitive. A top-level comma is the N-D tell; what the head is only
            # matters for the ONE ambiguous slot shape:
            #
            #   Foo[,]        empty slots   ⇒ N-D. A type-arg list cannot be empty.
            #   Foo[3,4]      int literals  ⇒ N-D. A type-arg cannot be an int literal.
            #   Foo[n+1,m]    an expression ⇒ N-D. A type-arg cannot be an expression.
            #   Foo[A,B]      ALL-IDENT     ⇒ genuinely ambiguous with a parametric
            #                                 generic. Fall through to the parametric
            #                                 branch; the analyzer reclassifies it to
            #                                 N-D iff the head turns out to be a
            #                                 NON-generic type (String/Widget/…), which
            #                                 is the only reading that can be right.
            #                                 Mirrors the existing 1-D fixed-array
            #                                 CONSTANT reclassification (see the comment
            #                                 above + analyze/fixed_array_diagnostics.py).
            if self._ndarray_brackets_ahead() and (
                primitives.is_primitive(name) or self._ndarray_slots_unambiguous()
            ):
                return self._parse_ndarray_type(name, namespace)
            self.advance()
            if self.peek().kind == TK.RBRACKET:
                self.advance()  # `Foo[]` — array
                # `UNSAFE.HANDLE[]` keeps its adjective: an array of C pointers crosses a
                # FOREIGN BIND as `void **`. Dropping it here would make the element read as a
                # bare `HANDLE`, and the declaration E2103.
                return TypeRef(
                    name,
                    is_array=True,
                    is_optional=self._consume_opt_q(),
                    namespace=namespace,
                    runtime_adjectives=runtime_adjectives,
                )
            # `Foo[INT_LIT` — unambiguous fixed-dim path.
            if self.peek().kind == TK.INT_LIT:
                first_dim = IntDim(value=int(self.peek().value))
                self.advance()  # consume the INT_LIT
                # SSO marker `T[N+]`. The `+`
                # immediately after the literal flags small-buffer-
                # optimized storage. SSO admits exactly one dim — no
                # multi-dim chaining.
                if self.peek().kind == TK.PLUS:
                    self.advance()  # consume +
                    self.expect(TK.RBRACKET)
                    return TypeRef(
                        name,
                        is_optional=self._consume_opt_q(),
                        namespace=namespace,
                        start_dims=[first_dim],
                        is_array=True,
                        is_sso=True,
                    )
                self.expect(TK.RBRACKET)
                more = self._parse_more_fixed_dims()
                return TypeRef(
                    name,
                    is_optional=self._consume_opt_q(),
                    namespace=namespace,
                    fixed_dims=[first_dim] + more,
                )
            # IDENT (or recursive type-ref) — could be parametric or could
            # be a fixed-dim with a CONSTANT-name bound. Parse the first
            # bracket content as a TypeRef and disambiguate post-RBRACKET.
            first = self.parse_typeref()
            if self.peek().kind == TK.COMMA:
                # `Foo[A, B]` — parametric multi-arg.
                params: list[TypeRef] = [first]
                while self.peek().kind == TK.COMMA:
                    self.advance()
                    params.append(self.parse_typeref())
                self.expect(TK.RBRACKET)
                # `Foo[A, B][]` — storage shorthand: array of the generic. The args
                # carried a comma (unambiguously parametric) and the trailing pair is
                # empty (unambiguously array), so there is no bracket-overload clash.
                # Mirrors the single-arg `Foo[T][]` handling below; without it the
                # trailing `[]` is left for the caller, which expects an identifier.
                if (
                    self.peek().kind == TK.LBRACKET
                    and self.tokens[self.pos + 1].kind == TK.RBRACKET
                ):
                    self.advance()  # consume [
                    self.advance()  # consume ]
                    return TypeRef(
                        name,
                        is_array=True,
                        is_optional=self._consume_opt_q(),
                        params=params,
                        namespace=namespace,
                    )
                # `Foo[A, B][N+]` (SSO) / `Foo[A, B][N]` (fixed-dim) — storage
                # shorthand with an inline/fixed capacity on the array-of-generic.
                # The args carried a comma (unambiguously parametric) and the
                # trailing bracket leads with an INT_LIT, so there is no
                # bracket-overload clash. Mirrors the single-arg INT_LIT/SSO path.
                if self.peek().kind == TK.LBRACKET and self.tokens[self.pos + 1].kind == TK.INT_LIT:
                    self.advance()  # consume [
                    dim = IntDim(value=int(self.peek().value))
                    self.advance()  # consume INT_LIT
                    if self.peek().kind == TK.PLUS:
                        self.advance()  # consume +  (SSO marker `T[N+]`)
                        self.expect(TK.RBRACKET)
                        return TypeRef(
                            name,
                            is_optional=self._consume_opt_q(),
                            namespace=namespace,
                            params=params,
                            start_dims=[dim],
                            is_array=True,
                            is_sso=True,
                        )
                    self.expect(TK.RBRACKET)
                    more = self._parse_more_fixed_dims()
                    return TypeRef(
                        name,
                        is_optional=self._consume_opt_q(),
                        namespace=namespace,
                        params=params,
                        fixed_dims=[dim] + more,
                    )
                return TypeRef(
                    name, is_optional=self._consume_opt_q(), params=params, namespace=namespace
                )
            # SSO marker `T[CAP+]` where CAP is a
            # previously-declared CONSTANT. `first` was tentatively parsed
            # as a parametric arg; a trailing `+` reveals it's actually a
            # ConstDim for SSO storage. `_typeref_to_const_dim` enforces
            # that `first` is a bare IDENT (rejects qualified / parametric
            # / optional forms).
            if self.peek().kind == TK.PLUS:
                self.advance()  # consume +
                self.expect(TK.RBRACKET)
                first_dim = self._typeref_to_const_dim(first)  # type: ignore[assignment]
                return TypeRef(
                    name,
                    is_optional=self._consume_opt_q(),
                    namespace=namespace,
                    start_dims=[first_dim],
                    is_array=True,
                    is_sso=True,
                )
            self.expect(TK.RBRACKET)
            # Single bracket pair, content was IDENT-shaped. If a second
            # `[` follows, disambiguate by peeking at the next-next token:
            #   `Foo[T][]` (empty pair) → storage shorthand: Array of Foo[T].
            #   `Foo[T][N]` (non-empty)  → fixed-dim continuation.
            if self.peek().kind == TK.LBRACKET:
                if self.tokens[self.pos + 1].kind == TK.RBRACKET:
                    self.advance()  # consume [
                    self.advance()  # consume ]
                    return TypeRef(
                        name,
                        is_array=True,
                        is_optional=self._consume_opt_q(),
                        params=[first],
                        namespace=namespace,
                    )
                first_dim = self._typeref_to_const_dim(first)  # type: ignore[assignment]
                more = self._parse_more_fixed_dims()
                return TypeRef(
                    name,
                    is_optional=self._consume_opt_q(),
                    namespace=namespace,
                    fixed_dims=[first_dim] + more,
                )
            # Bare `Foo[X]` — leave as parametric. A later pass reclassifies
            # if X resolves to a class-scope CONSTANT.
            return TypeRef(
                name, is_optional=self._consume_opt_q(), params=[first], namespace=namespace
            )

        # X OF Y forms
        if self.peek().kind == TK.KEYWORD and self.peek().value == "OF":
            self.advance()  # consume OF
            if name == "Array":
                elem = self._parse_typeref_inner()
                is_opt = self._consume_opt_q()
                return TypeRef(elem.name, is_array=True, is_optional=is_opt, params=elem.params)
            else:
                # Set/Queue/Stack/Deque/LinkedList/SortedList/Iterator/BidirectionalIterator OF T
                # (there is no `Dictionary OF K AND V` — Dictionary is a comma-form
                # parametric interface Dictionary[K, V, H].)
                elem = self._parse_typeref_inner()
                return TypeRef(name, is_optional=self._consume_opt_q(), params=[elem])

        if self.peek().kind == TK.QUESTION:
            # The `?` optional suffix was removed from Envzn — reject it (E1031).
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

        # The bare-name return path is the only legal
        # landing for a `UNSAFE.<NAME>` prefix today (UNSAFE applies to
        # primitive type names only — UNSAFE.HANDLE / MUTEX / CONDVAR).
        # The parametric/array/OF branches above don't propagate
        # `runtime_adjectives`; if a future form needs UNSAFE on a
        # complex type, attach there. For now, complex-type usage with
        # UNSAFE prefix is unsupported (the prefix would be silently
        # dropped at those branches — flag as a non-issue under V1
        # because the surface is intentionally narrow).
        return TypeRef(name, namespace=namespace, runtime_adjectives=runtime_adjectives)

    # ── ND-array type parsing ───────────────────────────────────────────────

    def _ndarray_brackets_ahead(self) -> bool:
        """Does:    looks ahead from the current `[` for a top-level comma before the matching
                 `]`, the dense N-D tell (`T[,]`, `T[m,n]`, `T[3,4]`).
        When:    _parse_typeref_inner, at a `[` after a type name.
        Expects: nothing; self.peek() is the `[`.
        Returns: True when a comma appears at bracket depth 1 before the bracket closes; False when
                 it closes first or the stream ends.
        Mutates: nothing; a pure peek.
        Fails:   never.
        Errors:  never.
        """
        depth = 0
        i = self.pos
        n = len(self.tokens)
        while i < n:
            k = self.tokens[i].kind
            if k in (TK.LBRACKET, TK.LPAREN):
                depth += 1
            elif k in (TK.RBRACKET, TK.RPAREN):
                depth -= 1
                if depth == 0:
                    return False  # bracket closed, no top-level comma
            elif k == TK.COMMA and depth == 1:
                return True
            i += 1
        return False

    def _ndarray_slots_unambiguous(self) -> bool:
        """Does:    tests whether the comma-separated slots after the current `[` have a shape
                 no parametric type-argument list could have, so the N-D reading is the only one.
        When:    _parse_typeref_inner, when the head is not a primitive and
                 _ndarray_brackets_ahead found a top-level comma.
        Expects: nothing; self.peek() is the `[`.
        Returns: True when some slot is empty (`Foo[,]`, `Foo[m,]`), starts with an int literal
                 (`Foo[3,4]`) or anything but an identifier, or holds a token a type-ref cannot
                 (`Foo[n+1,m]`); False for the ALL-IDENT shape (`Foo[A,B]`, `String[m,n]`),
                 which is token-identical to a parametric generic and can only be settled once the
                 class table exists.
        Mutates: nothing; a pure peek.
        Fails:   never.
        Errors:  never.

        A type-arg is richer than a lone IDENT: it may be namespaced (`A::B`), itself parametric
        (`A[B]`), optional (`A?`), or carry a qualifier keyword (`Dictionary[String, DataValue,
        DefaultHasher OF String]` in the KERNEL's own headers lexes `OF` as a KEYWORD), so those
        tokens do not decide a slot.
        """
        depth = 0
        i = self.pos
        n = len(self.tokens)
        slot_start = True  # at the first token of a slot?
        slot_len = 0  # tokens seen in the current slot
        while i < n:
            k = self.tokens[i].kind
            if k in (TK.LBRACKET, TK.LPAREN):
                depth += 1
                if depth == 1:  # the opening `[` itself — next token starts slot 0
                    slot_start = True
                    slot_len = 0
                    i += 1
                    continue
            elif k in (TK.RBRACKET, TK.RPAREN):
                depth -= 1
                if depth == 0:
                    if slot_len == 0:  # trailing empty slot: `Foo[m,]` / `Foo[,]`
                        return True
                    return False  # closed with every slot a lone IDENT
            elif depth == 1 and k == TK.COMMA:
                if slot_len == 0:  # empty slot: `Foo[,]` / `Foo[,x]`
                    return True
                slot_start = True
                slot_len = 0
                i += 1
                continue

            if depth == 1:
                if slot_start:
                    if k == TK.INT_LIT:  # `Foo[3,4]` — cannot be a type-arg
                        return True
                    if k != TK.IDENT:  # an expression / anything else
                        return True
                    slot_start = False
                    slot_len = 1
                else:
                    slot_len += 1
                    # A slot that is more than a bare type-ref — e.g. `n + 1` — cannot
                    # be a type-arg either. But a type-arg is richer than a lone IDENT:
                    # it may be namespaced (`A::B`), itself parametric (`A[B]`), optional
                    # (`A?`), or carry a qualifier keyword — `Dictionary[String, DataValue,
                    # DefaultHasher OF String]` in the KERNEL's own headers lexes `OF` as a
                    # KEYWORD. Anything OUTSIDE this set (a `+`, a literal) is an
                    # expression, so the N-D reading is the only one.
                    if k not in (
                        TK.DOUBLE_COLON,
                        TK.IDENT,
                        TK.LBRACKET,
                        TK.RBRACKET,
                        TK.DOT,
                        TK.QUESTION,
                        TK.KEYWORD,
                    ):
                        return True
            i += 1
        return False

    def _parse_ndarray_type(self, name, namespace) -> TypeRef:
        """Does:    parses a dense N-D array type's `[ ... ]`, one axis per comma-separated slot.
        When:    _parse_typeref_inner, once the brackets hold a top-level comma and the head is a
                 primitive or the slots are unambiguously N-D.
        Expects: name: the head type name. namespace: its namespace, or None.
        Returns: an `is_ndarray` TypeRef of rank = slot count: the type spine (`T[,]`) when every
                 slot is empty; fixed `nd_dims` when every slot is an int literal (`T[3,4]`);
                 otherwise runtime `nd_dim_exprs` (`T[m,n]`).
        Mutates: self.pos: advanced past the closing `]`.
        Fails:   never quietly.
        Errors:  E1135, fatal, so the build fails, when some but not all slots are empty
                 (`T[m,]`); then a SyntaxError. SyntaxError from expect on a missing bracket;
                 parse_expr's diagnostics propagate.

        The head need not be a primitive (PROBE 0.1, ndobject-array design): what the head is only
        matters for the ambiguous all-identifier shape, which never reaches here.
        """
        lbr = self.expect(TK.LBRACKET)
        slots: list = []  # per axis: None (empty slot) or an Expr
        while True:
            if self.peek().kind in (TK.COMMA, TK.RBRACKET):
                slots.append(None)
            else:
                slots.append(self.parse_expr())
            if self.peek().kind == TK.COMMA:
                self.advance()
                continue
            break
        self.expect(TK.RBRACKET)
        rank = len(slots)
        if all(s is None for s in slots):  # spine `T[,]`
            return TypeRef(name, namespace=namespace, is_ndarray=True, nd_rank=rank)
        if any(s is None for s in slots):  # `T[m,]` — malformed
            if ces._ces:
                ces._ces.report_fatal(
                    1135, self.source_file, lbr.line, getattr(lbr, "col", 0), at=lbr
                )
            raise SyntaxError(
                f"Line {lbr.line}: malformed N-D array type — every axis must be "
                f"either all-empty (the `[,]` type spine) or all-sized. [E1135]"
            )
        if all(isinstance(s, IntLit) for s in slots):  # fixed `T[3,4]`
            nd_dims = [IntDim(value=int(s.value)) for s in slots]
            return TypeRef(
                name, namespace=namespace, is_ndarray=True, nd_rank=rank, nd_dims=nd_dims
            )
        return TypeRef(
            name,
            namespace=namespace,
            is_ndarray=True,  # runtime `T[m,n]`
            nd_rank=rank,
            nd_dim_exprs=slots,
        )

    # ── Fixed-array dim helpers ─────────────────────────────────────────────

    def _parse_more_fixed_dims(self) -> list:
        """Does:    parses zero or more trailing `[INT_LIT]` / `[IDENT]` brackets as
                 fixed-array dims.
        When:    _parse_typeref_inner, after the first dim of a fixed-array chain (`T[N]`,
                 `T[A, B][N]`, `T[X][Y]`).
        Expects: nothing; the cursor is just past the first dim's `]`.
        Returns: the IntDim / ConstDim list, in order; empty when no `[` follows (the caller
                 already has the first dim).
        Mutates: self.pos: advanced past every dim bracket.
        Fails:   never quietly.
        Errors:  E1179 through report_error, which stops the pass, so the build fails: situation
                 nested_brackets for an identifier followed by anything but `]` (`[X, Y]`,
                 `[X[Y]]`), wrong_token for a bracket holding neither an int literal nor an
                 identifier; then a SyntaxError.

        This routine only handles the syntactic shapes. Diagnostics for malformed dims (a negative
        INT_LIT, an unresolved IDENT) fire later, in the analyzer, with their own E-codes.
        """
        dims: list = []
        while self.peek().kind == TK.LBRACKET:
            self.advance()
            tok = self.peek()
            if tok.kind == TK.INT_LIT:
                dims.append(IntDim(value=int(tok.value)))
                self.advance()
                self.expect(TK.RBRACKET)
                continue
            if tok.kind == TK.IDENT:
                ident_name = tok.value
                self.advance()
                # Reject the parametric-arg shapes (`[X, Y]`, `[X: Y]`,
                # `[X[Y]]`) here — they aren't legal as fixed dims, and
                # silently accepting them would mask real syntax errors.
                if self.peek().kind != TK.RBRACKET:
                    if ces._ces:
                        ces._ces.report_error(
                            1179,
                            self.source_file,
                            tok.line,
                            getattr(tok, "col", 0),
                            situation="nested_brackets",
                            at=tok,
                        )
                    raise SyntaxError(
                        f"Line {tok.line}: in a fixed-array dim chain, "
                        f"each `[...]` must contain a single int literal "
                        f"or CONSTANT name; got `{ident_name} {self.peek().value}`."
                    )
                self.advance()  # consume ]
                dims.append(ConstDim(name=ident_name))
                continue
            if ces._ces:
                ces._ces.report_error(
                    1179,
                    self.source_file,
                    tok.line,
                    getattr(tok, "col", 0),
                    situation="wrong_token",
                    detail=f"got {tok.value!r}",
                    at=tok,
                )
            raise SyntaxError(
                f"Line {tok.line}: expected int literal or CONSTANT name "
                f"in fixed-array dim, got {tok.kind.value} ({tok.value!r})."
            )
        return dims

    def _reject_fixed_dims_at_position(self, tr: "TypeRef", position: str, tok) -> None:
        """Does:    rejects a strict fixed-size array type (`T[N]`) where fixed arrays are illegal.
        When:    decl_method.parse_param, for a method parameter; decl_toplevel, for each RETURNS
                 type.
        Expects: tr: the parsed TypeRef. position: "method parameter" or "return type". tok: the
                 token to report at.
        Returns: nothing.
        Mutates: nothing.
        Fails:   does nothing when `tr` has no fixed dims, or is the SSO form `T[N+]`, which is
                 allowed at both positions: it carries growable semantics (heap-spills beyond the
                 inline capacity) and a stable C++ lowering through `_cxx_sso_buffer<T,N>` (kernel
                 ByteBuffer.data(), DynamicByteBuffer.data(), File.read).
        Errors:  E2040 for a method parameter, E2041 for any other position; fatal, so the build
                 fails; then a SyntaxError, so the parser never continues past the illegal shape.

        A single `[IDENT]` dim is not caught here: at parse time it cannot be told from a
        parametric argument, and a later pass reclassifies it.
        """
        if not tr.fixed_dims:
            return
        if getattr(tr, "is_sso", False):
            # `T[N+]` (SSO) is permitted at param / return positions —
            # see kernel ByteBuffer.data() / DynamicByteBuffer.data()
            # and File.read for the canonical usage shapes.
            return
        code = 2040 if position == "method parameter" else 2041
        if ces._ces:
            ces._ces.report_fatal(code, self.source_file, tok.line, getattr(tok, "col", 0), at=tok)
        # Defensive raise in case CES is in a non-fatal mode — keeps
        # the parser from continuing past an illegal shape.
        shape = "][".join(str(d.value) if isinstance(d, IntDim) else d.name for d in tr.fixed_dims)
        raise SyntaxError(
            f"Line {tok.line}: fixed-size arrays (`{tr.name}[{shape}]`) "
            f"are not allowed as a {position}."
        )

    def _typeref_to_const_dim(self, tr: "TypeRef") -> "ConstDim":
        """Does:    converts a TypeRef read in bracket position into a ConstDim.
        When:    _parse_typeref_inner, when a single-argument `Foo[X]` turns out to be the first
                 dim of a fixed array: a trailing `+` (SSO `T[CAP+]`) or a second non-empty `[`.
        Expects: tr: the TypeRef parsed inside the brackets.
        Returns: `ConstDim(name=tr.name)`.
        Mutates: nothing.
        Fails:   never quietly.
        Errors:  E1179 (situation complex_typeref) through report_error, which stops the pass, so
                 the build fails, when `tr` is not a bare name: namespaced (`ns::Const`),
                 parametric, an array, optional or itself fixed-dim, spanning that type; then a
                 SyntaxError.
        """
        if tr.namespace is not None or tr.params or tr.is_array or tr.is_optional or tr.fixed_dims:
            if ces._ces:
                ces._ces.report_error(
                    1179,
                    self.source_file,
                    getattr(tr, "line", 0) or 0,
                    getattr(tr, "col", 0) or 0,
                    situation="complex_typeref",
                    detail=f"got '{tr.name}'",
                    at=tr,
                )
            raise SyntaxError(
                f"fixed-array dim must be a bare CONSTANT name or "
                f"int literal; got a complex type reference '{tr.name}'."
            )
        return ConstDim(name=tr.name)
