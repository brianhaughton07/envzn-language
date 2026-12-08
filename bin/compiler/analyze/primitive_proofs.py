# compiler/analyze/primitive_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Primitives, proven (Phase 9 of 11, step 4, primitives).

An integer literal fits the type it adopts when its value lies in that type's
range; a literal that adopts no octet owes no hex spelling; an index proven an
integer is one. A shift claim is vacuous on an operator that is not a shift and
holds on a rotate of integers, which wraps; an increment claim holds on a numeric
operand of `++`/`--` and vacuously on any other operator. Anything else — a float's finiteness, a char's width, a complex
literal's parentheses — stays owed.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import proven_type, vouch
from compiler.analyze.operator_proofs import _SHIFTS, category
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind

_RULE = "primitive_proofs"
_INCREMENTS = frozenset({"++pre", "--pre", "++post", "--post"})
_ROTATES = frozenset({"LROTATE", "RROTATE"})


def prove_primitives(program, context) -> None:
    """Does:    vouches for every primitive claim that a literal's range, an index's type or the
             operator itself makes true.
    When:    the analyzer pipeline's primitive-proofs pass (pipeline_definition);
             tests/test_primitive_proofs.py.
    Expects: program: the analyzed Program, its verdict ledger open. context: the analysis context,
             carrying `node_index`.
    Returns: nothing.
    Mutates: the verdict ledger: OCTET_WRITTEN_IN_HEX and LITERAL_FITS_SLOT (IntLit),
             LITERAL_FITS_SLOT (BinaryLit), NOT_BACKING_CLASS (VarRef), CHAR_FITS_WIDTH (CharLit),
             SINGLE_CHAR_NOT_FOR_CHAR (StringLit), INIT_LITERAL_FORM (VarDecl), INDEX_IS_INTEGER
             (IndexExpr, MultiIndexExpr), SHIFT_COUNT_LEGAL (BinaryExpr) and INCREMENT_TARGET_LEGAL
             (UnaryExpr).
    Fails:   leaves a claim owed when its proof does not hold (the diagnostic pass reports it); a
             shift's count is left to shift_diagnostics, a rotate's is proven here.
    Errors:  none of its own; the ledger's CompilerInvariantError propagates on a misuse (a compiler
             bug).
    """
    node_index = context.node_index
    for entry in node_index.nodes_of_kind("IntLit"):
        literal = entry.node
        adopted = _referent(proven_type(program, literal))
        kind = category(adopted)
        if kind != "octet":
            vouch(program, literal, owed.OCTET_WRITTEN_IN_HEX, _RULE)
        name = adopted.decl.name if adopted is not None and adopted.decl is not None else None
        if kind in ("integer", "octet") and name:
            low, high = primitives.int_range(primitives.get(primitives.canonical(name) or name))
            if low is not None and high is not None and low <= _signed_value(entry) <= high:
                vouch(program, literal, owed.LITERAL_FITS_SLOT, _RULE)
    backing = {p.backing_class for p in primitives.PRIMITIVES if p.backing_class}
    for entry in node_index.nodes_of_kind("VarRef"):
        if entry.node.name not in backing:
            vouch(program, entry.node, owed.NOT_BACKING_CLASS, _RULE)
    for entry in node_index.nodes_of_kind("BinaryLit"):
        literal = entry.node
        adopted = _referent(proven_type(program, literal))
        kind = category(adopted)
        name = adopted.decl.name if adopted is not None and adopted.decl is not None else None
        if kind in ("integer", "octet") and name:
            low, high = primitives.int_range(primitives.get(primitives.canonical(name) or name))
            if low is not None and high is not None and low <= _signed_value(entry) <= high:
                vouch(program, literal, owed.LITERAL_FITS_SLOT, _RULE)  # E1027 / E2147
    for entry in node_index.nodes_of_kind("CharLit"):
        value = entry.node.value
        if isinstance(value, str) and len(value) == 1:
            narrowest = primitives.get(primitives.smallest_char_for(ord(value)))
            slot = _adopted_char(program, entry)
            # The code point is one code unit of the width it adopts (E2151).
            if narrowest is not None and slot is not None and narrowest.bit_width <= slot.bit_width:
                vouch(program, entry.node, owed.CHAR_FITS_WIDTH, _RULE)
    for entry in node_index.nodes_of_kind("StringLit"):
        # E8016 needs one char. A one-char literal proven a String is a String: every
        # char slot it could reach refuses a String (E10096, E2021, E2017, E8013), and
        # those slots owe their own conversion claims.
        if len(entry.node.value) != 1 or category(proven_type(program, entry.node)) == "text":
            vouch(program, entry.node, owed.SINGLE_CHAR_NOT_FOR_CHAR, _RULE)
    declared = getattr(program, "resolved_declared_types", None) or {}
    for entry in node_index.nodes_of_kind("VarDecl"):
        declaration = entry.node
        literal = type(declaration.init).__name__
        target = declared.get(getattr(declaration.type, "nid", None))
        if literal and _literal_form_fits(literal, target):
            vouch(program, declaration, owed.INIT_LITERAL_FORM, _RULE)
    for entry in node_index.nodes_of_kind("IndexExpr"):
        if category(proven_type(program, entry.node.index)) == "integer":
            vouch(program, entry.node, owed.INDEX_IS_INTEGER, _RULE)
    for entry in node_index.nodes_of_kind("MultiIndexExpr"):
        indices = entry.node.indices or []
        if indices and all(category(proven_type(program, i)) == "integer" for i in indices):
            vouch(program, entry.node, owed.INDEX_IS_INTEGER, _RULE)
    for entry in node_index.nodes_of_kind("BinaryExpr"):
        node = entry.node
        if node.op not in _SHIFTS:
            vouch(program, node, owed.SHIFT_COUNT_LEGAL, _RULE)
        elif node.op in _ROTATES and all(
            category(proven_type(program, side)) == "integer" for side in (node.left, node.right)
        ):
            # A rotate wraps modulo the width, so every integer count is in range;
            # a shift's count is shift_diagnostics' to prove.
            vouch(program, node, owed.SHIFT_COUNT_LEGAL, _RULE)
    for entry in node_index.nodes_of_kind("UnaryExpr"):
        node = entry.node
        if node.op not in _INCREMENTS or category(proven_type(program, node.expr)) in (
            "integer",
            "float",
        ):
            vouch(program, node, owed.INCREMENT_TARGET_LEGAL, _RULE)


# The value classes a number lands in: `number re = 0`, `decimal128 tol := 1e-30`.
def _signed_value(entry) -> int:
    """Does:    reads the value a literal denotes, with a unary minus applied.
    When:    prove_primitives, checking an IntLit's or BinaryLit's range.
    Expects: entry: the literal's node index entry, whose node carries an integer `value`.
    Returns: the negated value when the parent is a `-` UnaryExpr (`-128` arrives as UnaryExpr('-',
             IntLit(128)), and it is -128 that lands in the `int8`); the value otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    parent = entry.parent
    if type(parent).__name__ == "UnaryExpr" and parent.op == "-":
        return -entry.node.value
    return entry.node.value


def _referent(resolved):
    """Does:    unwraps a REFERENCE type to its referent: a literal passed to a REFERENCE slot is
             the referent's value.
    When:    prove_primitives, reading the type an IntLit or BinaryLit adopts.
    Expects: resolved: a ResolvedType, or None.
    Returns: the first type argument of a REFERENCE with arguments (`atRef != 78` beside a
             `REFERENCE int32`, `xs->contains(2.5)` into `REFERENCE T`); otherwise `resolved`
             unchanged, None included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is not None and resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def _adopted_char(program, entry):
    """Does:    finds the char primitive a char literal adopts: the typed code point it is compared
             with or offset from, else its own resolved type.
    When:    prove_primitives, judging CHAR_FITS_WIDTH.
    Expects: program: the analyzed Program. entry: the CharLit's node index entry.
    Returns: the Primitive (`c8 == 'x'` is a char8); None when neither the other operand nor the
             literal is a proven char.
    Mutates: nothing.
    Fails:   returns None when no char type is proven.
    Errors:  never.
    """
    parent = entry.parent
    if type(parent).__name__ == "BinaryExpr":
        other = parent.right if parent.left is entry.node else parent.left
        if type(other).__name__ != "CharLit" and category(proven_type(program, other)) == "char":
            return _char_primitive(proven_type(program, other))
    return _char_primitive(proven_type(program, entry.node))


def _char_primitive(resolved):
    """Does:    maps a resolved char type to its primitive.
    When:    _adopted_char.
    Expects: resolved: a ResolvedType, or None.
    Returns: the Primitive; None when the type is not a char or carries no declaration.
    Mutates: nothing.
    Fails:   returns None for anything but a char.
    Errors:  never.
    """
    if category(resolved) != "char" or resolved is None or resolved.decl is None:
        return None
    return primitives.get(primitives.canonical(resolved.decl.name) or resolved.decl.name)


_NUMERIC_VALUE_KINDS = ("number", "complex", "decimal")
_FORMS = {
    "IntLit": ("integer", "float", "c_abi", *_NUMERIC_VALUE_KINDS),
    "FloatLit": ("float", *_NUMERIC_VALUE_KINDS),
    # A bit pattern names an octet, an integer, or a code unit (`char8 unit = 0xC3`, I.D.i).
    "BinaryLit": ("octet", "integer", "c_abi", "char"),
    "CharLit": ("char",),
    "BoolLit": ("boolean",),
    "ComplexLit": ("complex",),
}


def _literal_form_fits(literal: str, target) -> bool:
    """Does:    tells whether the literal's kind is the declared kind's.
    When:    prove_primitives, judging INIT_LITERAL_FORM for a VarDecl.
    Expects: literal: the initializer's AST class name, e.g. "IntLit". target: the declared type's
             ResolvedType, or None.
    Returns: True for a number into a number (E2145 is a number into an octet), a bit pattern into
             an octet (E2136 is a decimal one), a char into a char, a String into a String (E8016 is
             a one-character string into a char); False otherwise.
    Mutates: nothing.
    Fails:   returns False when the target is None or the literal kind is not in the table.
    Errors:  never.
    """
    if target is None:
        return False
    if literal == "StringLit":
        return getattr(target.decl, "name", "") == "String" if target.decl is not None else False
    kind = category(target)
    if kind is None and target.decl is not None:
        primitive = primitives.get(primitives.canonical(target.decl.name) or "")
        kind = (
            primitive.kind
            if primitive is not None and primitive.kind in _NUMERIC_VALUE_KINDS
            else None
        )
    return kind in _FORMS.get(literal, ())
