# compiler/analyze/operator_proofs.py
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT

"""Operators, proven defined.

Three claims an operator owes: the operator is defined for its operands
(BINARY_OPERATOR_DEFINED / UNARY_OPERATOR_DEFINED), the operands combine under
the conversion table (OPERANDS_COMPATIBLE), and an `==` / `!=` is one the language
defines (EQUALITY_DEFINED). Thirteen refusal codes guard the first, spread across
the expression and octet rules, so the proof is the operator table itself, written
positively from the language's operator table and the rulings the refusals encode: a pair
the table names is proven, and anything else — an untyped operand, a type
parameter, a pair it does not list — stays owed.

An operator whose plan routes it to a method (`number`, `complex`, `decimal128`, a
class's OPERATOR, a handle ordering) is defined exactly when the analyzer recorded
that method's resolution; its operands combine through the widening the plan
names, which is the conversion table's.
"""

from __future__ import annotations

from compiler.analyze.acceptance import obligations as owed
from compiler.analyze.acceptance.proof import proven_type, vouch
from compiler.common import operator_plan as plan_arms
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind

_RULE = "operator_proofs"

# The arms that call a method: defined when the method's resolution is recorded.
_METHOD_ARMS = frozenset(
    {
        plan_arms.APPROX_NUMBER,
        plan_arms.APPROX_DECIMAL,
        plan_arms.COMPLEX,
        plan_arms.NUMBER,
        plan_arms.DECIMAL,
        plan_arms.DECIMAL_COMPARE,
        plan_arms.HANDLE_ORDER,
        plan_arms.CLASS_OPERATOR,
        plan_arms.NEGATE,
    }
)

# Operand categories.
_INTEGER, _FLOAT, _OCTET, _CHAR, _BOOLEAN = "integer", "float", "octet", "char", "boolean"
_C_ABI, _TEXT, _ENUM, _STATUS, _SET = "c_abi", "text", "enum", "status", "set"
# The two value-class-backed numerics: only `==` / `!=` is answered here, with one of
# their own kind (each is an OperatorEquatable member, its `==` measured by the
# primitive matrix); every other operator on them is a method plan's.
_COMPLEX, _NUMBER = "complex", "number"
_NUMERIC = frozenset({_INTEGER, _FLOAT, _C_ABI})
_INTEGRAL = frozenset({_INTEGER, _C_ABI})

_ARITHMETIC = frozenset({"+", "-", "*", "/", "^", "~/"})
_ORDERING = frozenset({"<", "<=", ">", ">="})
_EQUALITY = frozenset({"==", "!="})
_APPROXIMATE = frozenset({"≈", "≉"})
_BIT_EQUALITY = frozenset({"BEQUALS", "BNEQUALS"})
# The parser stores AND as `&&` and OR as `||`; XOR keeps its name.
_LOGICAL = frozenset({"&&", "||", "XOR"})
_BITWISE = frozenset({"BAND", "BOR", "BXOR"})
_SHIFTS = frozenset({"LSHIFT", "RSHIFT", "ASHIFT", "LROTATE", "RROTATE"})
_WRAPPING = frozenset({"&+", "&-", "&*"})
_SET_ALGEBRA = frozenset({"|+|", "|&|", "|-|"})
# Categories `==` compares by value: the numerics as one family, any other only
# with itself. Classes (V1, E2069), arrays (E2168) and Strings (E8013) are absent.
_SAME_CATEGORY_EQUALITY = frozenset({_CHAR, _BOOLEAN, _OCTET, _ENUM, _STATUS, _COMPLEX, _NUMBER})


def category(resolved) -> "str | None":
    """Does:    classifies an operand's type for the operator table: integer, float, octet, char,
             boolean, c_abi, complex, number, text, enum, status or set.
    When:    binary_proof and unary_proof; control_flow_proofs (boolean conditions, integer bounds),
             array_proofs and primitive_proofs (integer indices and the like).
    Expects: resolved: a ResolvedType, or None; one REFERENCE is seen through.
    Returns: the category name, from the primitive's kind for a PRIMITIVE, `text` for String, `set`
             for Set or a Set instance; None for one the table does not judge (a type parameter, an
             object, an array, an unknown) and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved is None:
        return None
    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        resolved = resolved.args[0]
    name = resolved.decl.name if resolved.decl is not None else None
    if resolved.kind is TypeKind.PRIMITIVE and name:
        primitive = primitives.get(primitives.canonical(name) or name)
        kind = primitive.kind if primitive is not None else None
        return {
            "signed_int": _INTEGER,
            "unsigned_int": _INTEGER,
            "float": _FLOAT,
            "binary": _OCTET,
            "char": _CHAR,
            "boolean": _BOOLEAN,
            "c_abi": _C_ABI,
            "complex": _COMPLEX,
            "number": _NUMBER,
        }.get(kind or "")
    if resolved.kind is TypeKind.CLASS and name == "String":
        return _TEXT
    if resolved.kind is TypeKind.ENUM:
        return _ENUM
    if resolved.kind is TypeKind.STATUS:
        return _STATUS
    if resolved.kind is TypeKind.CLASS and name is not None and _is_set(name):
        return _SET
    return None


def _is_set(name: str) -> bool:
    """Does:    tests whether a class name is `Set` or a Set instance
             (`ENVZN:Set[int32,ENVZN:DefaultHasher[int32]]`).
    When:    category, for a CLASS operand.
    Expects: name: a class name.
    Returns: True for `Set` or an instance of the Set template; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common import template_names

    if template_names.is_instance_name(name):
        return template_names.origin(name)[1] == "Set"
    return name == "Set"


def binary_proof(
    op: str, left, right, plan, recorded: bool, left_node=None, right_node=None
) -> tuple[bool, bool, bool]:
    """Does:    decides whether one binary operator is defined for its operands, whether they
             combine, and whether its equality is one the language defines.
    When:    prove_operators, for every BinaryExpr; qualifier_licence, judging a generic body's
             operator on its qualifier's members; tests/test_operator_proofs.py.
    Expects: op: the operator as the parser stores it. left, right: the operands' proven types, or
             None. plan: the operator's plan, or None. recorded: whether a plan's method
             resolution was recorded. left_node, right_node: the operand expressions, when given, to
             tell a literal (which adopts its partner's type) from a typed operand.
    Returns: (defined, compatible, equality). A method-plan arm answers `recorded` for all three
             (equality also True when not owed). An unjudged operand gives (False, False, True
             unless `==`/`!=`). Otherwise defined is the table's answer, compatible requires
             defined, and equality is defined for `==`/`!=`, True for any other operator.
    Mutates: nothing.
    Fails:   answers not-defined, leaving the claim owed, for an untyped operand, a type parameter,
             or a pair the table does not list.
    Errors:  never.

    A bit-pattern literal (`0x30`) beside a number or a char is read as an integer literal,
    as a decimal literal would be, unless its partner is itself an octet.
    """
    equality_owed = op in _EQUALITY
    if plan is not None and plan.arm in _METHOD_ARMS:
        # The method's resolution carries both: it was declared for these operands,
        # and the plan's widening is the conversion table's.
        return recorded, recorded, recorded or not equality_owed
    lc, rc = category(left), category(right)
    if lc is None or rc is None:
        return False, False, not equality_owed
    # A bit-pattern literal (`0x30`) is typed `binary` alone, but beside a number or
    # a char it adopts its partner's type exactly as a decimal literal does: read
    # it as an integer literal unless its partner is itself an octet.
    if lc == _OCTET and rc in (_INTEGER, _CHAR) and type(left_node).__name__ == "BinaryLit":
        lc, left = _INTEGER, None
    if rc == _OCTET and lc in (_INTEGER, _CHAR) and type(right_node).__name__ == "BinaryLit":
        rc, right = _INTEGER, None
    # The integer side is a literal: it adopts its partner's type (a char, an octet).
    literal = (lc == _INTEGER and _is_literal(left_node)) or (
        rc == _INTEGER and _is_literal(right_node)
    )
    defined = _defined(
        op,
        lc,
        rc,
        left,
        right,
        literal,
        char_literal=any(type(n).__name__ == "CharLit" for n in (left_node, right_node)),
    )
    compatible = defined and _compatible(op, lc, rc, left, right)
    return defined, compatible, defined if equality_owed else True


def _is_literal(node) -> bool:
    """Does:    tests whether an operand is an integer literal, signed or not: it adopts the type of
             what it meets.
    When:    binary_proof, deciding whether the integer side is a literal.
    Expects: node: the operand expression, or None.
    Returns: True for an IntLit or BinaryLit, bare or under a unary `-`/`+`; False otherwise and for
             None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if node is None:
        return False
    if type(node).__name__ == "UnaryExpr" and getattr(node, "op", None) in ("-", "+"):
        node = node.expr
    return type(node).__name__ in ("IntLit", "BinaryLit")


def _char_arithmetic(op: str, left, right) -> bool:
    """Does:    applies the typer's own char-arithmetic rule (`expr_typing._char_arith_type`): an
             offset (char ± integer) or a distance (char − char), and nothing else (E2150).
    When:    _defined, for an arithmetic operator with a char operand.
    Expects: op: the arithmetic operator. left, right: the operands' types with REFERENCE stripped,
             or None for an adopted literal (read as int64).
    Returns: True when the typer gives the pair a type; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; _char_arith_type's propagate.
    """
    from compiler.analyze.expr_typing import _char_arith_type
    from compiler.common.ast_nodes import TypeRef

    def name(side) -> str:  # an adopted literal side (None) is an integer
        """Does:    names one side's type for the typer's rule; an adopted literal side (None) is an
                 integer.
        When:    _char_arithmetic, for each side.
        Expects: side: a ResolvedType with a declaration, or None.
        Returns: its declaration's name, or `int64` for None.
        Mutates: nothing.
        Fails:   never.
        Errors:  AttributeError for a type with no declaration; its callers pass only primitives.
        """
        return side.decl.name if side is not None else "int64"

    return _char_arith_type(op, TypeRef(name(left)), TypeRef(name(right))) is not None


def _defined(
    op: str, lc: str, rc: str, left, right, literal: bool, char_literal: bool = False
) -> bool:
    """Does:    decides from the operator table whether a binary operator is defined for two operand
             categories (the language's operator table and the rulings the refusals encode).
    When:    binary_proof, once both operands have a category.
    Expects: op: the operator. lc, rc: the left and right categories. left, right: their types, or
             None for an adopted literal. literal: True when an integer side is a literal.
             char_literal: True when either operand is a CharLit.
    Returns: True for a pair the table names; False otherwise.
    Mutates: nothing.
    Fails:   answers False, leaving the claim owed, for every pair the table does not list.
    Errors:  never.

    The rulings it encodes include I.D.i(b.i) (an octet compares against an octet or any
    integer, and is offset by either), I.D.i(b.ii) (a code point against an integer or
    its own width; a char literal adopts its partner's width), I.D.i(e) (a code point's
    storage bits in a bitwise or shift), a uint64 word folding an octet in with BXOR
    (any other width converts first, E2139), and an octet
    shifted only by a uint8 count (E2137).
    """
    both = {lc, rc}
    if op in _ORDERING | _EQUALITY:
        # I.D.i(b.i): an octet compares against an octet or any integer. (b.ii): a
        # code point against an integer, or another code point of its own width —
        # a char literal adopts its partner's width (E2151 when it does not fit),
        # and two typed widths meet only through INTO/AS (E10096).
        if both in ({_OCTET}, {_OCTET, _INTEGER}, {_CHAR, _INTEGER}):
            return True
        if both == {_CHAR}:
            return char_literal or (
                left is not None and right is not None and _strip(left).decl == _strip(right).decl
            )
    if op in ("+", "-") and lc == _OCTET and rc in (_OCTET, _INTEGER):
        return True  # (b.i): an octet offset by an octet or an integer
    if _CHAR in both and both <= _NUMERIC | {_CHAR} and op in _ARITHMETIC:
        return _char_arithmetic(
            op,
            _strip(left) if left is not None else None,
            _strip(right) if right is not None else None,
        )
    if op in _ORDERING | _EQUALITY and both == {_CHAR, _INTEGER} and literal:
        return True  # `c >= 0x41`: the literal adopts the char
    if op in _BITWISE and both == {_OCTET, _INTEGER} and literal:
        return True  # `b BAND 0x0F`: the literal adopts `binary`
    if op in _SHIFTS and lc == _OCTET and rc == _INTEGER and literal:
        return True  # `b RSHIFT 4`: the literal count adopts `uint8`
    if op == "BXOR" and both == {_OCTET, _INTEGER}:
        # A uint64 word folds an octet in with BXOR;
        # any other integer width converts first (E2139).
        word = right if lc == _OCTET else left
        return word is not None and getattr(_strip(word).decl, "name", None) == "uint64"
    if op in _ARITHMETIC:
        return both <= _NUMERIC or (op == "+" and both == {_TEXT})
    if op == "%":
        return both <= _INTEGRAL
    if op == "#":
        return lc == rc and lc in (_INTEGER, _CHAR, _OCTET)
    if op in _WRAPPING:
        return both <= _INTEGRAL
    if op in _ORDERING:
        return both <= _NUMERIC or lc == rc == _CHAR
    if op in _EQUALITY:
        return both <= _NUMERIC or (lc == rc and lc in _SAME_CATEGORY_EQUALITY)
    if op in _APPROXIMATE:
        return both <= _NUMERIC
    if op in _BIT_EQUALITY:
        return lc == rc and lc in (_INTEGER, _FLOAT, _OCTET, _CHAR)
    if op in _LOGICAL:
        return both == {_BOOLEAN}
    if op in _BITWISE | _SHIFTS and _CHAR in both and both <= _INTEGRAL | {_CHAR}:
        # I.D.i(e): a code point of any width contributes its storage bits to an
        # integer result, beside another code point or an integer (the UTF-8 step
        # `(cp LSHIFT 6) BOR (contUnit BAND 0x3F)`).
        return True
    if op in _BITWISE:
        return both <= _INTEGRAL or both == {_OCTET}
    if op in _SHIFTS:
        # An octet shifts by a uint8 count (E2137); an integer by any integer.
        if lc == _OCTET:
            return (
                rc == _INTEGER
                and right is not None
                and getattr(right.decl, "name", None) == "uint8"
            )
        return lc in _INTEGRAL and rc in _INTEGRAL
    if op in _SET_ALGEBRA:
        return both == {_SET}
    return False


def _compatible(op: str, lc: str, rc: str, left, right) -> bool:
    """Does:    decides whether two operands of a defined binary operator combine under the
             conversion table.
    When:    binary_proof, once the operator is defined.
    Expects: op: the operator. lc, rc: the categories. left, right: the operand types, or None for
             an adopted literal.
    Returns: True unless set algebra joins two Sets of different element types (E2035) or `==`/`!=`
             joins two different enums; an adopted literal always combines.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Within the numeric family every pair combines: a narrower integer or float widens, and
    a mixed-sign integer pair is answered arithmetically (the stamped shim,
    primitives.mixed_sign_compare_mode). Every other defined pair is one category on both
    sides.
    """
    if left is None or right is None:
        return True  # an adopted literal takes its partner's type
    if op in _SET_ALGEBRA:
        # Both Sets of one element type (E2035): one instance, or one argument list.
        left, right = _strip(left), _strip(right)
        return left.decl == right.decl and tuple(left.args) == tuple(right.args)
    if op in _ENUM_SENSITIVE and lc == rc == _ENUM:
        return left.decl == right.decl
    # Within the numeric family every pair combines: a narrower integer or float
    # widens, and a mixed-sign integer pair is answered arithmetically (the
    # stamped shim, primitives.mixed_sign_compare_mode). Every other defined pair
    # is one category on both sides.
    return True


_ENUM_SENSITIVE = _EQUALITY


def _strip(resolved):
    """Does:    sees through one REFERENCE to the type it refers to.
    When:    _defined, _compatible and _value_class_ordering.
    Expects: resolved: a ResolvedType.
    Returns: the referenced type for a REFERENCE with an argument; the type itself otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if resolved.kind is TypeKind.REFERENCE and resolved.args:
        return resolved.args[0]
    return resolved


def unary_proof(op: str, operand, plan, recorded: bool) -> bool:
    """Does:    decides UNARY_OPERATOR_DEFINED for one unary operator.
    When:    prove_operators, for every UnaryExpr; tests/test_operator_proofs.py.
    Expects: op: the parser's spelling (`!` is NOT, `!post` factorial,
             `++pre`/`--pre`/`++post`/`--post` the increments). operand: its proven type, or None.
             plan: the operator plan, or None. recorded: whether a plan's method resolution was
             recorded.
    Returns: `recorded` for a method-plan arm; otherwise True when the operand's category suits the
             operator, False for any other.
    Mutates: nothing.
    Fails:   answers False for an unjudged operand or an unknown operator.
    Errors:  never.
    """
    if plan is not None and plan.arm in _METHOD_ARMS:
        return recorded
    kind = category(operand)
    if kind is None:
        return False
    # The parser's spellings: NOT is `!`, postfix factorial `!post`, and the
    # increments `++pre` / `--pre` / `++post` / `--post`.
    if op in ("-", "+"):
        return kind in _NUMERIC
    if op == "!":
        return kind == _BOOLEAN
    if op == "BNOT":
        return kind in _INTEGRAL or kind == _OCTET
    if op == "!post":
        return kind == _INTEGER
    if op in ("++pre", "--pre", "++post", "--post"):
        return kind in (_INTEGER, _FLOAT)
    if op == "#":
        return kind in (_INTEGER, _CHAR, _OCTET)
    return False


def _value_class_ordering(program, op: str, left, right) -> bool:
    """Does:    tests whether an ordering on a VALUE CLASS is the class's own: it declares the
             ordering's method for the right operand's class, and its C++ operator bridge calls it
             (operator_plans leaves the plan INFIX for a value class).
    When:    prove_operators, for a binary operator the table did not define.
    Expects: program: the analyzed Program, with symbols. op: the operator. left, right: the
             operands' proven types, or None.
    Returns: True when the non-generic value class declares that method or OPERATOR with one
             parameter of the right operand's class.
    Mutates: nothing.
    Fails:   answers False for a non-ordering operator, no tables, a missing or non-value-class
             operand, or a generic class.
    Errors:  never.
    """
    from compiler.analyze.operator_plans import ORDER_METHODS

    method = ORDER_METHODS.get(op)
    tables = getattr(program, "symbols", None)
    if method is None or tables is None or left is None or right is None:
        return False
    left, right = _strip(left), _strip(right)
    if left.kind is not TypeKind.VALUE_CLASS or left.decl is None or right.decl is None:
        return False
    cls = tables.declaration("classes", left.decl.name, left.decl.module)
    if cls is None or getattr(cls, "type_params", None):
        return False
    return any(
        m.name == method
        and len(m.params or []) == 1
        and getattr(m.params[0].type, "name", None) == right.decl.name
        for m in [*(getattr(cls, "methods", None) or []), *(getattr(cls, "operators", None) or [])]
    )


def prove_operators(program, context) -> None:
    """Does:    vouches every operator the table, or a recorded method, defines:
             BINARY_OPERATOR_DEFINED, OPERANDS_COMPATIBLE and EQUALITY_DEFINED on a binary operator,
             UNARY_OPERATOR_DEFINED on a unary one.
    When:    the analyzer pipeline's operator_proofs pass (pipeline_definition), once the verdict
             ledger is open.
    Expects: program: the analyzed Program, carrying the ledger, proven types, operator_plans and
             call_resolutions. context: the analysis context, whose node_index lists the BinaryExpr
             and UnaryExpr nodes.
    Returns: nothing.
    Mutates: the program's verdict ledger: each claim proven is discharged.
    Fails:   leaves owed every operator the table does not define; with no ledger, every vouch does
             nothing.
    Errors:  never.
    """
    plans = getattr(program, "operator_plans", None) or {}
    records = getattr(program, "call_resolutions", None) or {}

    def recorded(node) -> bool:
        """Does:    tests whether the analyzer recorded a method resolution for an operator node.
        When:    prove_operators, for each BinaryExpr and UnaryExpr.
        Expects: node: an operator expression with a `nid`.
        Returns: True when its call_resolutions record names a declaration.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        record = records.get(node.nid)
        return record is not None and getattr(record, "decl", None) is not None

    for entry in context.node_index.nodes_of_kind("BinaryExpr"):
        node = entry.node
        left, right = proven_type(program, node.left), proven_type(program, node.right)
        defined, compatible, equality = binary_proof(
            node.op, left, right, plans.get(node.nid), recorded(node), node.left, node.right
        )
        if not defined and _value_class_ordering(program, node.op, left, right):
            defined = compatible = True
        if defined:
            vouch(program, node, owed.BINARY_OPERATOR_DEFINED, _RULE)
        if compatible:
            vouch(program, node, owed.OPERANDS_COMPATIBLE, _RULE)
        if equality:
            vouch(program, node, owed.EQUALITY_DEFINED, _RULE)
    for entry in context.node_index.nodes_of_kind("UnaryExpr"):
        node = entry.node
        if unary_proof(
            node.op, proven_type(program, node.expr), plans.get(node.nid), recorded(node)
        ):
            vouch(program, node, owed.UNARY_OPERATOR_DEFINED, _RULE)
