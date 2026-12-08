# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/octet_diagnostics.py — the `binary` octet's own rules
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.octet_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   `binary` is an 8-bit OPAQUE OCTET — a bit pattern, not a number (I.D.i).
#   What is defined on it (Brian, 2026-08-29 and 2026-09-08):
#
#       assignment  `=`                      from another octet
#       offset      `+` `-` `&+` `&-`        with an octet OR an integer — the
#                                            result conforms to its slot
#       bitwise     BAND · BOR · BXOR · BNOT · RSHIFT · LSHIFT
#       comparison  ==  !=  <  >  <=  >=     with an octet or an integer
#
#   Nothing else. The refusals, each its own sentence:
#
#   E2135  scaling — `* / ~/ % ^ &*` with an octet operand
#   E2136  a DECIMAL literal in an octet slot — an octet is written 0x / 0b
#          (a bare `0` is allowed: 0 == 0x0)
#   E2137  a shift count that is not `uint8`
#   E2139  an octet is not a NUMBER — an offset/comparison partner that is a
#          float, decimal128, number, boolean, char or opaque; unary minus.
#          (Implicit widening OUT — `int32 n = b` — is the same code, fired
#          from the conversion arms via `report_refused_conversion`.)
#   E2144  an octet is not a COUNTER — a FOR start/bound/step, a REPEAT count,
#          an array index
#   E2145  a number is not an OCTET — a non-literal, non-octet element in an
#          octet array literal (the scalar positions fire from the conversion
#          arms)
#   E2147  a literal outside 0x00..0xFF beside or inside an octet
#   E2149  an octet has no TRUTH value — IF/WHILE condition, NOT, AND/OR
#
#   And, since Phase 8 (2026-09-19), the BOOLEAN's own rules too — I.D.i(b.iii):
#   a boolean carries assignment from a boolean, AND/OR/XOR, NOT, and equality
#   against another boolean. Nothing else.
#
#   E2152  a boolean is not a NUMBER — `+ - * / ~/ %` with a boolean operand,
#          and unary minus on one
#   E2144  generalized again — a boolean array SUBSCRIPT (`xs[ok]`)
#
#   The ORDERING refusal (`< <= > >=` on a boolean, E2118) and the equality
#   refusal against a non-boolean (E2025) live in `expr_diagnostics`' comparison
#   arm instead — that is where the char's own E2025 partner rule already is,
#   and where E2118 already owns the sentence for `complex`.
#
#   ** The MODULE NAME is now a misnomer ** — this pass owns the operand-legality
#   rules of three primitives (`binary`, `char`, `boolean`), not one. It is left
#   named `octet_diagnostics` deliberately: a rename moves the pass registry,
#   `docs/ANALYZER_PIPELINE.md`, COMPILER_INDEX.md and every test that names the
#   module, none of which is this ruling's subject.
#
# ── Why this is one pass ─────────────────────────────────────────────────────
#   Every rule here needs the operand TYPES and nothing else, and every rule is
#   about the same primitive. Splitting them by code would give eight walks of
#   the same tree that must agree on what an octet is; one `_is_octet` is the
#   definition.
#
# ── Why the operator rules are HERE and not in the typer ─────────────────────
#   The typer decides what type an expression HAS; it does not reject. Once
#   `binary` lowers to a C++ enum class, clang would refuse `b1 * b2` on its
#   own — the wrong order, since the compiler must never emit C++ that clang
#   rejects, and after the LLVM cutover there is no clang behind us at all.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   diagnose_octets(program, src)     — the pass entry
# ─────────────────────────────────────────────────────────────────────────────
"""`binary`, `char` and `boolean` operand-legality rules — E2135..E2152."""

from __future__ import annotations

# DEAD-CANDIDATE 2026-10-07 — used only by the retired `_walk` below:
# from dataclasses import fields as dc_fields, is_dataclass

from compiler.common import ces
from compiler.common import primitives
from compiler.analyze.control_flow_scope import body_owner, enclosing_statement, index_for
from compiler.analyze.resolve_names import (
    element_of,
    ensure_expression_types_resolved,
    head_name,
    is_array_like,
    is_dynamic_array,
    resolved_of,
)

# DEAD-CANDIDATE 2026-10-07 — used only by the retired loop below:
# from compiler.analyze.support import _iter_method_stmts_in_order, _operator_scopes
from compiler.common.ast_nodes import (
    INTEGER_LITERALS,
    ArrayLit,
    BinaryExpr,
    ConvertExpr,
    ForStmt,
    TypeRef,
    CharLit,
    IfClause,
    IndexExpr,
    IntLit,
    MethodCallExpr,
    RepeatStmt,
    UnaryExpr,
    WhileStmt,
    MultiIndexExpr,
)

# I.F.ii — the SCALING operators, which an octet does not carry. `+` and `-`
# are deliberately NOT here (Brian, 2026-08-30): offsetting within the octet
# space is meaningful and idiomatic — `c - 0x30` decodes an ASCII digit, and
# every codec in the kernel is written that way. What an octet does not admit
# is being treated as a MAGNITUDE: multiplying, dividing, taking a remainder or
# raising to a power all assume the value counts something, which a bit
# pattern does not. The wrapping product `&*` is still a product.
_SCALING = frozenset({"*", "/", "~/", "%", "^", "&*"})
_OFFSET = frozenset({"+", "-", "&+", "&-"})
_SHIFT = frozenset({"RSHIFT", "LSHIFT", "ASHIFT", "LROTATE", "RROTATE"})  # gh #554
_MASK = frozenset({"BAND", "BOR", "BXOR"})
_COMPARE = frozenset({"==", "!=", "<", ">", "<=", ">="})
_LOGICAL = frozenset({"AND", "OR", "XOR", "&&", "||", "and", "or"})
_INTEGER_KINDS = frozenset({"signed_int", "unsigned_int"})
# E2149's catalog remedy is about `IF count`; a `NOT n` needs the two spellings
# it may have meant, so both `not_operand` sites carry them as the detail line.
_NOT_OPERAND_DETAIL = "the bit complement is BNOT; to test for zero, write n == 0"
_PRESENCE_DETAIL = "to test whether it holds a value, write `x IS VALID` or `x IS NOT VALID`"


def _not_operand_detail(t) -> str:
    """A number's NOT meant BNOT or `== 0`; anything else's meant a presence test."""
    return _NOT_OPERAND_DETAIL if _prim(t) is not None else _PRESENCE_DETAIL


# Partners another code already owns — a String beside an octet is E2002 /
# E2019 / E8013 / E2025's — so this pass stays silent on them rather than
# saying the same thing twice in two voices.
#
# `complex` WAS listed here as "E2120's". It is not: E2120 is the
# unparenthesized-complex-LITERAL rule and never judges an octet partner, so
# `c + b` passed every check and reached clang (primitive matrix, class B,
# 2026-09-24). A complex is a number like any other to this pass — E2139.
_OWNED_ELSEWHERE = frozenset({"String", "DynamicString"})


def _prim(t):
    """The primitive behind a resolved expression type, or None (a class, an
    array, UNKNOWN). Phase 8 of 11, step 10: every type these rules judge is an
    expression's, read from `expr_resolved_types`."""
    if t is None or is_array_like(t):
        return None
    return primitives.get(primitives.canonical(head_name(t) or "") or "")


def _kind(t) -> str | None:
    if t is None:
        return None
    if head_name(t) in _OWNED_ELSEWHERE:
        return "owned"
    p = _prim(t)
    return p.kind if p is not None else None


def _prim_name(t) -> "str | None":
    """The canonical primitive name of a resolved type (its referent's), or None."""
    p = _prim(t)
    return getattr(p, "name", None) if p is not None else None


def _is_octet(t) -> bool:
    """Does this TypeRef name the octet? Reads the canonical name, so an alias
    spelling cannot slip past — and an ARRAY of octets is not itself one."""
    return _kind(t) == "binary"


def _is_char(t) -> bool:
    """Does this TypeRef name a CODE POINT (`char8`/`char16`/`char32`)? Reads
    the canonical name, so an alias spelling cannot slip past — and an ARRAY
    of chars is not itself one."""
    return _kind(t) == "char"


def _is_boolean(t) -> bool:
    """Does this TypeRef name `boolean`? Reads the canonical name, so an alias
    spelling cannot slip past — and an ARRAY of booleans is not itself one
    (`boolean[] flags` is a perfectly ordinary array, I.D.i(b.iii))."""
    return _kind(t) == "boolean"


# Kinds that are not a value at all, or not one this pass can judge yet: an
# unresolved `?`, a template's `T`, a STATUS (which answers a condition, as a
# pipe's status half does), and the analyzer's non-value receivers.
_NO_TRUTH_JUDGMENT = frozenset(
    {"UNKNOWN", "TYPE_PARAM", "STATUS", "VOID", "NAMESPACE", "OPAQUE_DISPATCH", "CXX_RESERVED"}
)


def _has_no_truth_value(t) -> bool:
    """Is this a resolved VALUE that is not a `boolean`? Only a boolean has a
    truth value (I.D.i(b.iii)); every other value — a number, a code point, a
    String, an enum, a struct, an array, and an owning or REFERENCE handle — is
    refused in a condition and as an operand of NOT/AND/OR/XOR (E2149). For a
    handle the question C++ would answer, "is it non-null", is spelled `IS VALID`
    (2026-11-30: `IF w`, `NOT w`, `w AND TRUE` all compiled to a silent null test)."""
    if t is None or _is_boolean(t):
        return False
    kind = getattr(getattr(t, "kind", None), "name", None)
    return kind is not None and kind not in _NO_TRUTH_JUDGMENT


def _is_float(t) -> bool:
    """Does this TypeRef name `float32`/`float64`? Reads the canonical name, so
    an alias spelling cannot slip past — and an ARRAY of floats is not itself
    one. Used ONLY for the INDEX position (Phase 8 family #3, ruling R7a): a
    float is a perfectly ordinary number everywhere else, and it is E4014 rather
    than E2144 in a FOR bound, where the loop-bounds sentence already owns it."""
    return _kind(t) == "float"


# The value-class-backed numbers (I.D.i): `number`, `complex` and `decimal128`.
# None of them is a counter, an index or a truth value, and C++ has no answer
# for any of the three questions — clang refused `xs[m]` and `NOT m` on all
# three (the primitive matrix's last BROKEN rows, 2026-10-27).
_VALUE_CLASS_NUMBER_KINDS = frozenset({"number", "complex", "decimal"})


def _is_value_class_number(t) -> bool:
    """Does this type name `number`, `complex` or `decimal128`? Reads the
    canonical name's primitive kind, so an alias spelling cannot slip past."""
    return _kind(t) in _VALUE_CLASS_NUMBER_KINDS


# I.D.i(b.iii) — the arithmetic operators E2152 answers for on a boolean
# operand. NOT the whole arithmetic set: `^` is already E2084 (the power
# operator needs numeric operands) and `&+ &- &*` are already E2134 (wrapping
# needs fixed-width integers), both fired from `expr_diagnostics`, and a second
# code on the same operand would double-report the same sentence in two voices.
# What this set holds is exactly what the boolean matrix measured as ADMITTED.
_BOOLEAN_ARITH = frozenset({"+", "-", "*", "/", "~/", "%"})

_CHAR_CEILINGS = {8: 0xFF, 16: 0xFFFF, 32: 0x10FFFF}


def _char_ceiling(t) -> "int | None":
    """The largest code unit a char TypeRef can hold — 0xFF / 0xFFFF /
    0x10FFFF. Not `primitives.int_range`'s answer: a char32 is 32 bits wide
    but stops at U+10FFFF, and it is the CODE-UNIT range, not the storage
    width, that the offset owes."""
    p = _prim(t)
    return _CHAR_CEILINGS.get(p.bit_width) if p is not None and p.kind == "char" else None


def _literal_fits_char(literal, t) -> bool:
    """A one-character char literal holds as ONE code unit of the char type `t`
    (`primitives.smallest_char_for`'s ladder: char8 stops at 0x7F, not 0xFF)."""
    narrowest, slot = primitives.get(primitives.smallest_char_for(ord(literal.value))), _prim(t)
    return narrowest is not None and slot is not None and narrowest.bit_width <= slot.bit_width


def _compare_code_points(left, right, lt, rt, s_src, line, node, fire) -> None:
    """I.D.i(b.ii): a code point compares against another of the SAME width. A char
    literal beside one adopts its width, as any literal adopts its partner's type,
    so `c8 == 'é'` is a literal that does not fit (E2151); two typed code points of
    different widths compare only through the INTO/AS door (E10096). Both were
    admitted, and lowered to a comparison of a UTF-8 code unit with a code point."""
    l_lit = isinstance(left, CharLit) and len(left.value) == 1
    r_lit = isinstance(right, CharLit) and len(right.value) == 1
    if l_lit and r_lit:
        return
    if l_lit or r_lit:
        literal, partner = (left, rt) if l_lit else (right, lt)
        if not _literal_fits_char(literal, partner):
            fire(2151, s_src, line, literal)
        return
    lp, rp = _prim(lt), _prim(rt)
    if lp is not None and rp is not None and lp.bit_width != rp.bit_width:
        fire(
            10096,
            s_src,
            line,
            node,
            detail=f"compares a {lp.name} with a {rp.name}; convert one side with INTO or AS",
        )


def _fold_char_offset(node) -> "int | None":
    """The exact code point `<char literal> +/- <integer literal>` names, or
    None when either side is not a literal. Deliberately narrow: this proves a
    known-at-compile-time result, and a variable operand is W10097's job (the
    range prover) or the runtime shim's."""
    if not isinstance(node, BinaryExpr) or node.op not in ("+", "-"):
        return None
    left_char = isinstance(node.left, CharLit) and len(node.left.value) == 1
    right_char = isinstance(node.right, CharLit) and len(node.right.value) == 1
    # EXACTLY one char side: two char literals are the DISTANCE (`'a' - 'z'`
    # is int32 -25, legal and signed by I.D.i(b.ii)), not an offset, and the
    # first draft of this fold folded it and reported E2151 on the smoke's own
    # distance case (2026-09-10).
    if left_char == right_char:
        return None
    char_side, int_side = (node.left, node.right) if left_char else (node.right, node.left)
    n = _literal_value(int_side)
    if n is None:
        return None
    cp = ord(getattr(char_side, "value"))
    return cp + n if node.op == "+" else cp - n


# The operators I.D.i(b.ii) judges on a char operand: the two it ADMITS in a
# particular shape (`+`/`-`) and the scaling/wrapping set it admits in none.
# Comparison is deliberately absent — ordering code points is meaningful and
# already legal.
_CHAR_ARITH = _SCALING | _OFFSET


def _literal(node):
    """The integer literal under `node` (through a unary sign), or None."""
    if isinstance(node, UnaryExpr) and node.op in ("-", "+"):
        node = node.expr
    return node if isinstance(node, INTEGER_LITERALS) else None


def _literal_value(node) -> int | None:
    lit = _literal(node)
    if lit is None:
        return None
    negated = isinstance(node, UnaryExpr) and node.op == "-"
    return -lit.value if negated else lit.value


def _is_octet_value(node, t, resolved_types) -> bool:
    """A typed octet VALUE — the thing these rules are about. Two octet-typed
    shapes are NOT one: a LITERAL (`c == 0x0B` is a literal adopting the char
    beside it), and an INTEGER MASKED BY A LITERAL (`(bits RSHIFT 63) BAND
    0x1` is typed `binary` because the mask fits an octet, but nothing in it
    was ever a bit pattern the developer stored; it is a number, and `== 1`
    on it is a number comparison). The slot-side twin of the second exemption
    is `coercion.py`'s literal-mask admission."""
    if not _is_octet(t) or _literal(node) is not None:
        return False
    if isinstance(node, BinaryExpr) and node.op in _MASK:
        left, right = node.left, node.right
        lit, other = (left, right) if _literal(left) is not None else (right, left)
        if _literal(lit) is not None and _literal(other) is None:
            if _kind(resolved_of(resolved_types, other)) in _INTEGER_KINDS:
                return False
    return True


def _count_is_uint8(right, rt) -> bool:
    """An octet's shift count is a uint8 quantity, or a literal adopting it (E2137)."""
    return (
        isinstance(right, INTEGER_LITERALS) or primitives.canonical(head_name(rt) or "") == "uint8"
    )


def octet_shift_count_legal(shift, resolved_types) -> bool:
    """True when E2137 has nothing to say of `shift`: its left operand is not a typed
    octet value, or its count is a uint8 whose type is known (Phase 9 of 11, step 4)."""
    left, right = shift.left, shift.right
    if not _is_octet_value(left, resolved_of(resolved_types, left), resolved_types):
        return True
    rt = resolved_of(resolved_types, right)
    return rt is not None and _count_is_uint8(right, rt)


# The node kinds the octet visitor rules on.
_JUDGED_KINDS = (
    "BinaryExpr",
    "UnaryExpr",
    "IntLit",
    "ArrayLit",
    "IfClause",
    "WhileStmt",
    "ForStmt",
    "RepeatStmt",
    "IndexExpr",
)


def _line(node, fallback: int) -> int:
    """The expression's OWN line, falling back to the enclosing statement's."""
    return getattr(node, "line", 0) or fallback


def _vouch_written_in_hex(program, literals, findings) -> None:
    """The positive branch of E2136: an integer literal the octet rules judged and
    did not refuse is written as an octet must be — a bit pattern, a bare 0, or a
    number's literal beside a literal-masked integer, which no octet slot holds."""
    ledger = getattr(program, "verdict_ledger", None)
    if ledger is None:
        return
    from compiler.analyze.acceptance import obligations as owed
    from compiler.analyze.acceptance.proof import vouch

    refused = {
        getattr(_literal(at) or at, "nid", None)
        for code, _f, _l, at, *_ in findings
        if code == 2136
    }
    for literal in literals:
        if (
            literal.nid not in refused
            and ledger.has_entry(literal)
            and ledger.entry_of(literal).owes("OCTET_WRITTEN_IN_HEX")
        ):
            vouch(program, literal, owed.OCTET_WRITTEN_IN_HEX, "octet_diagnostics")


def diagnose_octets(program: "object", src: str = "", index=None) -> None:
    """Fire the octet family over every method body.

    Two run contexts, following the analyzer convention: a real compile routes
    each finding through `ces._ces.report_error`; the pass-unit harness runs
    with `ces._ces is None` and RAISES a ValueError naming the fired codes.
    """
    expr_types = getattr(program, "expr_types", None)
    if not expr_types:
        return
    source = src or getattr(program, "source_file", "") or ""
    findings: list = []
    # `_iter_method_stmts_in_order` yields NESTED statements as well as the
    # outer one, and each subtree walk descends through them again — so an
    # expression inside an IF is visited once via the IF and once via itself.
    # Dedupe on `nid` rather than narrowing the walk: the iterator's nesting is
    # what makes the traversal complete, and losing it would lose sites. `nid`
    # is the sanctioned node identity — `id()` on an AST node is whitelisted-only
    # (tests/test_nid_grep_zero.py) because a recycled address is a silent
    # mis-dedupe. Statement nodes without a nid are deduped by identity of the
    # statement object the walk started from (see `_seen_stmts`).
    seen: set = set()
    seen_stmts: list = []
    judged_literals: set = set()  # literal operands `partner_check` already ruled on

    def fire(code: int, s_src, line: int, at, situation=None, detail=None) -> None:
        findings.append((code, s_src, line, at, situation, detail))

    def partner_check(op: str, partner, partner_type, s_src, line) -> None:
        """One octet operand is established; judge the OTHER side."""
        value = _literal_value(partner)
        if value is not None:
            judged_literals.add(getattr(_literal(partner), "nid", None))
            if not 0 <= value <= 0xFF:
                fire(2147, s_src, _line(partner, line), partner)
            elif isinstance(_literal(partner), IntLit) and value != 0:
                # written in DECIMAL (a BinaryLit is the bit spelling); a
                # bare 0 is allowed — 0 == 0x0 (Brian, 2026-09-08)
                fire(2136, s_src, _line(partner, line), partner)
            return
        kind = _kind(partner_type)
        if op == "BXOR" and kind in _INTEGER_KINDS and _prim_name(partner_type) != "uint64":
            # An integer meets an octet in BXOR only as a uint64 — the hash
            # accumulator's word (Brian, 2026-11-21, gh #581); any other width
            # converts first.
            fire(2139, s_src, _line(partner, line), partner)
            return
        if kind in (None, "owned", "binary") or kind in _INTEGER_KINDS:
            return  # an octet or an integer partner is legal
        if op in _MASK and kind != "char":
            return  # a float/boolean/decimal mask is E2031's
        fire(2139, s_src, _line(partner, line), partner)

    def _may_be_pipe(expr) -> bool:
        """A pipe-shaped leaf tests its STATUS, not a truth value: a conversion, a
        subscript, or a call not KNOWN to return a plain value."""
        leaf = _pipe_leaf(expr)
        return isinstance(leaf, (ConvertExpr, IndexExpr, MultiIndexExpr)) or (
            isinstance(leaf, MethodCallExpr)
            and not _returns_plain_value(
                leaf, getattr(program, "symbols", None), expr_types, resolved_types
            )
        )

    def visit(node, stmt, line, s_src):
        nid = getattr(node, "nid", None)
        if nid is not None:
            if nid in seen:
                return
            seen.add(nid)
        elif any(node is s for s in seen_stmts):
            return
        else:
            seen_stmts.append(node)

        if isinstance(node, BinaryExpr):
            op = getattr(node, "op", None)
            left, right = getattr(node, "left", None), getattr(node, "right", None)
            lt, rt = resolved_of(resolved_types, left), resolved_of(resolved_types, right)
            # ── I.D.i(b.ii): a CODE POINT is not a number either ──────────
            # Asked BEFORE the octet gate below, which returns on any pair with
            # no octet VALUE and would take every char pair with it. The two
            # admitted shapes are the typer's — `expr_typing._char_arith_type`
            # answers `char32`/`char8`/... for an OFFSET, `int32` for a
            # DISTANCE, and None for everything else — so the refusal is that
            # one function's None, never a second reading of the same rule.
            # (This rule is a CHAR rule sitting in the octet's pass because
            # both are "a bit pattern / a code point is not a magnitude" and
            # both need exactly the operand types this walker already has;
            # a second walk of the same tree to say the same kind of thing is
            # the thing this module's own header argues against.)
            # ── I.D.i(b.iii): a BOOLEAN is not a number ───────────────────
            # Asked FIRST, for the same reason the char arm is asked before the
            # octet gate: `_is_octet_value` returns on any pair with no octet
            # VALUE and would take every boolean pair with it. `_binop_type`
            # answers UNKNOWN_TYPE for `boolean + int32` (boolean is not in
            # `_NUMERIC_TYPES`), and an UNKNOWN rhs type is exactly what every
            # slot arm returns early on — which is why `boolean r = m + p`,
            # `int32 r = m + p` and `boolean r = m + p` all three admitted
            # while nothing in the compiler had a type for the expression. The
            # refusal belongs on the OPERATOR, not on the slot: one fire site
            # closes all three slots and the E9039 that `boolean + String`
            # reached through the same UNKNOWN.
            # ── I.D.i(b.iii): AND / OR / XOR join TRUTH VALUES ─────────────
            # Each side must be a boolean. A number, a String or a handle has no
            # truth value, and C++'s `&&` would read a handle as "non-null" and
            # a number as "non-zero" without a word (2026-11-30). An octet side
            # answers in the octet arm below with the same code; a side that may
            # be a pipe tests its STATUS, as in a condition.
            if op in _LOGICAL:
                for side, side_t in ((left, lt), (right, rt)):
                    if (
                        _has_no_truth_value(side_t)
                        and not _is_octet(side_t)
                        and not _may_be_pipe(side)
                    ):
                        fire(
                            2149,
                            s_src,
                            _line(side, line),
                            side,
                            situation="logical_operand",
                            detail=None if _prim(side_t) is not None else _PRESENCE_DETAIL,
                        )
                        return
            if op in _BOOLEAN_ARITH and (_is_boolean(lt) or _is_boolean(rt)):
                fire(2152, s_src, _line(node, line), node)
                return
            if op in _CHAR_ARITH and (_is_char(lt) or _is_char(rt)):
                from compiler.analyze.expr_typing import _char_arith_type

                # The typer's own rule, which reads each operand's NAME only: it
                # gets the resolved heads' names as the TypeRefs it reads during
                # typing (Phase 8 of 11, step 10).
                if (
                    lt is None
                    or rt is None
                    or _char_arith_type(
                        op, TypeRef(head_name(lt) or ""), TypeRef(head_name(rt) or "")
                    )
                    is None
                ):
                    fire(2150, s_src, _line(node, line), node)
                    return
                # The offset is admitted — but when BOTH operands fold, the
                # exact result is known now, and a code point outside the
                # width's range is a compile-time fact, not a runtime PANIC to
                # discover. The octet says this with E2147 (`binary d = 0xFF +
                # 1`); the code point says it with E2151. The ceiling is the
                # CHAR operand's own width, which is what makes `char8
                # '\U000000FF' + 1` an error while `char16` of the same sum is
                # not. (2026-09-10, Brian's follow-up: he proved both of these
                # as runtime panics, and a panic a compiler could have
                # prevented is a diagnostic it owes.)
                folded = _fold_char_offset(node)
                if folded is not None:
                    ceiling = _char_ceiling(lt if _is_char(lt) else rt)
                    if ceiling is not None and not 0 <= folded <= ceiling:
                        fire(2151, s_src, _line(node, line), node)
                        return
            if op in _COMPARE and _is_char(lt) and _is_char(rt):
                _compare_code_points(left, right, lt, rt, s_src, _line(node, line), node, fire)
                return
            # A LITERAL octet operand is not an octet VALUE: `c == 0x0B` beside
            # a char, or `n BAND 0xFF` beside a number, is a literal adopting
            # the operand it sits beside (the typer's rule), not a bit pattern
            # meeting a number. Only a typed octet value engages these rules.
            l_oct = _is_octet_value(left, lt, resolved_types)
            r_oct = _is_octet_value(right, rt, resolved_types)
            if not (l_oct or r_oct):
                # An octet-TYPED side that is not an octet VALUE (a literal-
                # masked integer) hands its literal partner its type by
                # adoption; that partner is a number's literal, not a decimal
                # in an octet slot, so the IntLit arm must not judge it.
                for side, other in ((left, right), (right, left)):
                    if _is_octet(resolved_of(resolved_types, side)) and _literal(other) is not None:
                        judged_literals.add(getattr(_literal(other), "nid", None))
                return
            if op in _SCALING:
                fire(2135, s_src, _line(node, line), node)
            elif op in _LOGICAL:
                fire(2149, s_src, _line(node, line), left if l_oct else right)
            elif op in _SHIFT:
                if not l_oct:
                    return  # an octet COUNT on a number's shift is W2137 below
                # The COUNT is a quantity, not a bit pattern — you shift BY an
                # amount. `uint8` is its type (Brian, 2026-08-29): the operand
                # is 8 bits wide, so no wider count can mean anything, and a
                # signed one cannot mean anything at all. A LITERAL count
                # ADOPTS `uint8` — `b RSHIFT 4` is the form every codec is
                # written in. The rule is about a TYPED operand carrying the
                # wrong width, not the shape the developer naturally writes.
                if rt is not None and not _count_is_uint8(right, rt):
                    fire(2137, s_src, _line(node, line), right)
            elif op in _OFFSET or op in _MASK or op in _COMPARE:
                if l_oct and not r_oct:
                    partner_check(op, right, rt, s_src, line)
                elif r_oct and not l_oct:
                    partner_check(op, left, lt, s_src, line)
            return

        if isinstance(node, UnaryExpr):
            operand = getattr(node, "expr", None)
            operand_type = resolved_of(resolved_types, operand)
            # `NOT x` — only a boolean has a truth value to invert. It began with
            # the code point (B3), took the three value classes when the matrix
            # found `NOT m` reaching clang (2026-10-27), and is now every
            # primitive (Brian, 2026-10-30): `NOT n` on an integer and `NOT f`
            # on a float compiled to C++'s `!`, which answers "is it zero" in
            # silence — no matrix could see it, because clang accepts `!`. The
            # bit complement is `BNOT`; a test against zero is `n == 0`. The
            # octet answers below, in its own arm, with the same code. This sits
            # ahead of the literal return, so `NOT 5` is refused too.
            # A PIPE operand is exempt exactly as it is in an IF condition: it is
            # typed by its success slot, and `NOT` tests its STATUS half
            # (`IF NOT (n->find_first_not_of(allowed)) THEN`, epm/src/Externals.ev).
            # A method KNOWN to return a plain value is not a pipe and is judged.
            if (
                node.op in ("NOT", "!", "not")
                and _has_no_truth_value(operand_type)
                and not _is_octet(operand_type)
            ):
                if not _may_be_pipe(operand):
                    fire(
                        2149,
                        s_src,
                        _line(node, line),
                        node,
                        situation="not_operand",
                        detail=_not_operand_detail(operand_type),
                    )
                    return
            if _literal(operand) is not None:
                return  # `-0x01` is a LITERAL: the fit rules own it
            # Unary minus on a boolean — I.D.i(b.iii). `-ok` asks for the
            # negative of a truth value; `NOT ok` is the operator that was
            # meant, and it is spelled differently on purpose.
            if _is_boolean(operand_type) and node.op in ("-", "+"):
                fire(2152, s_src, _line(node, line), node)
                return
            # Unary minus on a code point — I.D.i(b.ii). There is no negative
            # code point, and no operator that would produce one.
            if _is_char(operand_type) and node.op in ("-", "+"):
                fire(2150, s_src, _line(node, line), node)
                return
            if not _is_octet_value(operand, operand_type, resolved_types):
                return
            if node.op in ("-", "+"):
                fire(2139, s_src, _line(node, line), node)
            elif node.op in ("NOT", "!", "not"):
                fire(
                    2149,
                    s_src,
                    _line(node, line),
                    node,
                    situation="not_operand",
                    detail=_NOT_OPERAND_DETAIL,
                )
            return

        if isinstance(node, IntLit):
            # An octet is WRITTEN as a bit pattern. `0xC3` and `0b11000011` say
            # what the value is; `195` says how much it is, which is the one
            # thing an octet does not mean. Since Phase 4b (2026-09-08) a bit
            # pattern is a BinaryLit, a SIBLING node — so a bare IntLit IS the
            # decimal spelling. A bare `0` is allowed: 0 == 0x0.
            if node.nid in judged_literals:
                return  # an operator partner — ruled on with its operator
            if node.value != 0 and _is_octet(resolved_of(resolved_types, node)):
                fire(2136, s_src, _line(node, line), node)
            return

        if isinstance(node, ArrayLit):
            slot = resolved_of(resolved_types, node)
            if not (is_dynamic_array(slot) and _kind(element_of(slot)) == "binary"):
                return
            for element in getattr(node, "elements", None) or []:
                value = _literal_value(element)
                if value is not None:
                    if not 0 <= value <= 0xFF:
                        fire(2147, s_src, _line(element, line), element)
                    # a decimal element is the IntLit arm's (its stamp is the octet)
                    continue
                et = resolved_of(resolved_types, element)
                if et is not None and _kind(et) is not None and not _is_octet(et):
                    fire(2145, s_src, _line(element, line), element)
            return

        if isinstance(node, (IfClause, WhileStmt)):
            cond = getattr(node, "cond", None)
            # A PIPE-shaped condition tests success, not truth: `IF v AS binary
            # THEN` and `IF list->at(0) THEN` are typed by their success slot,
            # which may well be an octet. Only a VALUE in condition position
            # is the refusal — `IF b THEN`.
            leaf = _pipe_leaf(cond)
            # `MultiIndexExpr` JOINED this list 2026-09-20 with the widened rule
            # below. An N-D subscript `IF walk[i, j] THEN` is the same
            # fallible-leaf idiom as the 1-D `IF xs[i] THEN` — a STATUS being
            # tested, not a value — but it is a DIFFERENT node class, so the 1-D
            # exemption never covered it. It did not matter while this rule only
            # refused octet and code-point CONDITIONS (an N-D element is rarely
            # either); the moment the rule became "the condition must be a
            # boolean", the omission turned every N-D subscript test into a false
            # refusal. `smokes/ndObjectArraySmoke:166` was the one site in the
            # whole corpus that caught it.
            # A METHOD CALL is exempt only when it may really be a pipe. A call
            # KNOWN to return a plain value is a value condition like any other
            # (2026-09-23): `IF arr->remove(0) THEN` on a native `String[]` —
            # whose `remove` returns the element, not `(T | STATUS)` — was waved
            # through as a pipe and reached clang. Only `boolean` and `STATUS`
            # (which converts, as a pipe's status half does) answer an IF; a
            # class or any other value does not.
            if isinstance(leaf, MethodCallExpr) and _returns_plain_value(
                leaf, getattr(program, "symbols", None), expr_types, resolved_types
            ):
                _lt = resolved_of(resolved_types, leaf)
                if (
                    _lt is not None
                    and head_name(_lt) not in (None, "?", "STATUS")
                    and not _is_boolean(_lt)
                ):
                    fire(
                        2149,
                        s_src,
                        _line(leaf, line),
                        leaf,
                        situation="plain_method",
                        detail=(
                            f"`{getattr(leaf, 'method', '?')}` returns "
                            f"`{head_name(_lt)}`{'[]' if is_dynamic_array(_lt) else ''}"
                            f" — test what you mean (a comparison, `->isEmpty()`), "
                            f"or bind the value first"
                        ),
                    )
                return
            if isinstance(leaf, (ConvertExpr, MethodCallExpr, IndexExpr, MultiIndexExpr)):
                return
            _ct = resolved_of(resolved_types, cond)
            # WIDENED 2026-09-20 to the whole rule Brian stated: "the expression
            # between the IF and the THEN must evaluate into a boolean value."
            # E2149 began as the octet's alone, gained the code point with the
            # char ruling (B3), and is now the general condition rule — so the
            # test is no longer a list of refused types but the one type that IS
            # allowed. `IF f`, `IF count`, `IF n` each ask a question with no
            # answer in the language: which float, which integer, which `number`
            # counts as true. Only `boolean` answers it.
            #
            # Restricted to PRIMITIVES. A class-typed or unresolved condition is
            # a different rule with its own codes, and silently widening into it
            # here would refuse shapes nobody has ruled on. The fallible-leaf
            # idiom (`IF arr[i] THEN`, `IF x INTO T THEN`) already returned above
            # — that is a STATUS being tested, not a value.
            # WIDENED 2026-11-30 past the primitives: a handle, a String, an enum,
            # a struct or an array in condition position compiled to C++'s
            # truthiness (`if (w)` — a silent null test). No other rule claimed
            # them, so the restriction above protected nothing; presence is
            # spelled `IS VALID`.
            if _has_no_truth_value(_ct):
                fire(
                    2149,
                    s_src,
                    _line(cond, line),
                    cond,
                    detail=None if _prim(_ct) is not None else _PRESENCE_DETAIL,
                )
            return

        if isinstance(node, ForStmt):
            # E2144 is now "an octet OR A CODE POINT is neither counter nor
            # index" (Phase 8, ruling B3): counting asks what a value is WORTH,
            # and a code point is not worth anything any more than a bit
            # pattern is. The DISTANCE `c1 - c2` is an int32 and unaffected.
            for bound in (node.from_expr, node.to_expr, node.step):
                if bound is not None:
                    _bt = resolved_of(resolved_types, bound)
                    if _is_octet(_bt) or _is_char(_bt):
                        fire(2144, s_src, _line(bound, line), bound)
            return

        if isinstance(node, RepeatStmt):
            count = getattr(node, "count", None)
            if count is not None:
                _nt = resolved_of(resolved_types, count)
                if _is_octet(_nt) or _is_char(_nt):
                    fire(2144, s_src, _line(count, line), count)
            return

        if isinstance(node, IndexExpr):
            index = getattr(node, "index", None)
            # An INDEX is a counter position, so E2144's generalized rule
            # (Phase 8, ruling B3) covers a code point here too: `xs[c]` asks
            # a code point how far into the array it points. A BOOLEAN joins
            # the same sentence (Phase 8 family #4, 2026-09-19): `xs[ok]` asks
            # which of two positions TRUE names. So does a FLOAT (Phase 8 family
            # #3, ruling R7a, 2026-09-19): `xs[f]` asks what is 2.5 elements
            # into an array, and C++ answers by truncating toward zero in
            # silence — a float is no more an index than a boolean is. The
            # `FOR` bound position is deliberately NOT extended to either:
            # E4014 owns the loop-bounds sentence for both. A `number`, a
            # `complex` and a `decimal128` are no more an index than a float.
            _it = resolved_of(resolved_types, index)
            if (
                _is_octet(_it)
                or _is_char(_it)
                or _is_boolean(_it)
                or _is_float(_it)
                or _is_value_class_number(_it)
            ):
                fire(2144, s_src, _line(index, line), index)
            return

    # Every node the octet rules judge, off the shared node index (Phase 7 step
    # 6): inside every executable body — METHOD, INIT, CONVERSIONS operator and,
    # new here, CLEANUP — and the value of every CONSTANT, which an octet literal
    # rule holds for as much as a local's initialiser (`CONSTANT binary MARK =
    # 195` is the decimal spelling E2136 refuses). The walk this replaces visited
    # the class bodies through `_iter_method_stmts_in_order` (no WHEN IMPLEMENTS
    # arm) and reached every nested expression twice. The line reported is the
    # enclosing statement's, or the CONSTANT's own.
    index = index_for(program, index, source)
    # Each expression's resolved type (Phase 8 of 11, step 10); the closures above
    # read it.
    resolved_types = ensure_expression_types_resolved(program, index)
    reached_literals: list = []  # every IntLit the octet rules judged
    for entry in index.nodes_of_kind(_JUDGED_KINDS):
        if body_owner(index, entry) is not None:
            stmt = enclosing_statement(index, entry)
            line = (getattr(stmt.node, "line", 0) or 0) if stmt is not None else 0
        else:
            constant = next(
                (
                    a
                    for a in index.ancestors(entry)
                    if a.kind == "FieldDecl" and getattr(a.node, "is_constant", False)
                ),
                None,
            )
            if constant is None:
                continue
            line = getattr(constant.node, "line", 0) or 0
        visit(entry.node, None, line, entry.source_file or source)
        if entry.kind == "IntLit":
            reached_literals.append(entry.node)
    _vouch_written_in_hex(program, reached_literals, findings)

    if ces._ces is None:
        if findings:
            raise ValueError(",".join(f"E{c}" for c, *_ in findings))
        return
    # LITERAL codes, one call each. A `report_*` taking a variable code cannot
    # be validated by run_diagnostic_protocol.sh CHECK B — it can no longer tell
    # whether the code is even in the catalog — so CHECK E ratchets those sites
    # downward and refuses new ones. `at=` is mandatory (Step 5 of
    # adding-a-diagnostic.md): the caret must sit on the offending expression,
    # which is what makes the remedy legible in a dense codec line.
    from compiler.common.ces import RecoverableError

    for code, f, line, at, situation, detail in findings:
        try:
            if code == 2135:
                ces._ces.report_error(2135, f, line, 0, at=at)
            elif code == 2136:
                ces._ces.report_error(2136, f, line, 0, at=at)
            elif code == 2137:
                ces._ces.report_error(2137, f, line, 0, at=at)
            elif code == 2139:
                ces._ces.report_error(2139, f, line, 0, at=at)
            elif code == 2144:
                ces._ces.report_error(2144, f, line, 0, at=at)
            elif code == 2145:
                ces._ces.report_error(2145, f, line, 0, at=at)
            elif code == 2147:
                ces._ces.report_error(2147, f, line, 0, at=at)
            elif code == 2150:
                ces._ces.report_error(2150, f, line, 0, at=at)
            elif code == 2151:
                ces._ces.report_error(2151, f, line, 0, at=at)
            elif code == 10096:
                ces._ces.report_error(10096, f, line, 0, at=at, detail=detail)
            elif code == 2152:
                ces._ces.report_error(2152, f, line, 0, at=at)
            elif code == 2149:
                ces._ces.report_error(2149, f, line, 0, at=at, situation=situation, detail=detail)
            else:
                # gh #288: this used to be `else: report_error(2149, …)`, so the
                # first firing of a NEW code (E2150, 2026-09-10) printed E2149's
                # text under E2150's condition — a wrong diagnostic under the
                # right condition, invisible to the battery (which matches the
                # code STRING). A code this pass collects but does not list is a
                # programming error in THIS file, and the loud form is the
                # correct one.
                raise AssertionError(
                    f"octet_diagnostics: E{code} was collected but has no literal "
                    f"report arm — add one above (gh #288)"
                )
        except RecoverableError:
            pass


def _returns_plain_value(call, tables, expr_types, resolved_types) -> bool:
    """True only when `call` is KNOWN not to return a pipe — a DON'T-KNOW is
    False, so an unresolvable call keeps the pipe exemption and never fires.

    A native array's methods (`remove`, `swap`, `equals`, …) are hand-written
    substrate calls and none of them is a pipe, so an array receiver answers
    directly; `_call_pipe_candidates` deliberately declines those receivers."""
    obj = getattr(call, "obj", None)
    receiver = resolved_of(resolved_types, obj)
    if is_array_like(receiver):
        return True
    from compiler.analyze.pipe_caller_diagnostics import _call_pipe_candidates

    cands = _call_pipe_candidates(call, tables, resolved_types)
    return bool(cands) and not any(getattr(mm, "return_is_pipe", False) for mm in cands)


def _pipe_leaf(cond):
    """`analyzer_support.pipe_cond_leaf` — imported lazily: this module is
    imported by the pass registry before the support module's late names bind."""
    from compiler.common.pipe_shapes import pipe_cond_leaf

    return pipe_cond_leaf(cond)


# DEAD-CANDIDATE 2026-10-27 (Phase 8 step 10) — the element is read from the
# resolved array type (`element_of`); nothing rebuilds a TypeRef for it.
# def _element_ref(array_type):
#     """The element TypeRef of an array TypeRef, for `_kind`."""
#     from compiler.common.ast_nodes import TypeRef
#     return TypeRef(array_type.name, params=array_type.params,
#                    namespace=array_type.namespace)


# ── DEAD-CANDIDATE 2026-10-07 — the per-class body loop the octet family used before the
# node index (Phase 7 step 6). Replaced by `nodes_of_kind(_JUDGED_KINDS)`; remove after a
# clean full-suite run.
# for c in getattr(program, "classes", None) or []:
#     c_src = getattr(c, "source_file", "") or source
#     bodies = list(getattr(c, "methods", None) or [])
#     init = getattr(c, "init", None)
#     if init is not None:
#         bodies.append(init)
#     bodies.extend(getattr(c, "extra_inits", None) or [])
#     # Phase 4d.3 — the OPERATOR bodies of a CONVERSIONS host. `c.methods`
#     # holds only the host's PRIVATE helpers, so every octet rule was blind
#     # inside the very operators that exist to cross into and out of the
#     # octet. The declared-target admission these bodies rely on lives in the
#     # expr/assign arms (`report_refused_conversion` is what emits E2139 /
#     # E2145 there); nothing in THIS pass is a conversion rule — 2135/2136/
#     # 2137/2144/2147 are the octet's own arithmetic, indexing and range
#     # sentences, which hold inside an operator exactly as they do outside.
#     bodies.extend(m for m, _target in _operator_scopes(c))
#     for m in bodies:
#         # `_iter_method_stmts_in_order` walks a STATEMENT LIST, not a decl.
#         for stmt in _iter_method_stmts_in_order(getattr(m, "body", None) or []):
#             line = getattr(stmt, "line", 0) or 0
#             s_src = getattr(stmt, "source_file", "") or c_src
#             _walk(stmt, lambda n, st=stmt, ln=line, sf=s_src: visit(n, st, ln, sf))
#
# def _walk(node, fn):
#     """Every dataclass node in a subtree, pre-order. Small and local by design:
#     the shared walkers all carry a purpose of their own, and this pass needs
#     nothing but 'visit everything once'."""
#     if node is None or isinstance(node, (str, int, float, bool)):
#         return
#     if isinstance(node, (list, tuple)):
#         for it in node:
#             _walk(it, fn)
#         return
#     if not is_dataclass(node):
#         return
#     fn(node)
#     for f in dc_fields(node):
#         _walk(getattr(node, f.name, None), fn)
